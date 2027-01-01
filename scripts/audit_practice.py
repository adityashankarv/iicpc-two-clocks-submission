"""Strict, model-free audit of stored Two Clocks practice evidence.

This verifies the completeness and internal consistency of historical traces;
it does not rerun the target model or establish judge/hidden-trace performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

WORKLOADS = {"burst", "pressure"}
VARIANTS = {"baseline", "optimized", "ablation"}
DEADLINE_MS = 90_000
TOLERANCE_MS = 1e-6


class EvidenceError(ValueError):
    pass


def require(ok, context, message):
    if not ok:
        raise EvidenceError(f"{context}: {message}")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def same(a, b):
    return finite(a) and finite(b) and abs(a - b) <= TOLERANCE_MS


def p95(values):
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1]


def verify_trial(workload, variant, trial, counter_trial, requests, oracle, context):
    require(set(requests), context, "empty request fixture")
    ids = set(requests)
    maps = [trial[k] for k in ("scheduled_arrival_ms", "token_ids", "commit_ms")]
    arrivals, tokens, commits = maps
    for key, value in zip(("scheduled_arrival_ms", "token_ids", "commit_ms"), maps):
        require(isinstance(value, dict) and set(value) == ids, context,
                f"{key} request IDs differ from fixture")
    require(set(oracle) == ids, context, "oracle request IDs differ from fixture")
    require(finite(trial["peak_allocated_mib"]) and trial["peak_allocated_mib"] >= 0,
            context, "invalid peak GPU memory")
    steady = [rid for rid, req in requests.items() if req.get("steady")]
    for rid, req in requests.items():
        budget = req["output_tokens"]
        where = f"{context}/{rid}"
        require(type(budget) is int and 1 <= budget <= 64, where, "invalid output budget")
        require(isinstance(oracle[rid], list) and len(oracle[rid]) == budget
                and all(type(t) is int and t >= 0 for t in oracle[rid]),
                where, "oracle budget or token type mismatch")
        require(tokens[rid] == oracle[rid] and all(type(t) is int for t in tokens[rid]),
                where, "tokens do not equal independent oracle")
        require(isinstance(commits[rid], list) and len(commits[rid]) == budget
                and all(finite(t) and t >= 0 for t in commits[rid]),
                where, "commit count or timestamp invalid")
        require(finite(arrivals[rid]) and 0 <= arrivals[rid] <= commits[rid][0],
                where, "commit precedes scheduled arrival")
        require(all(a <= b for a, b in zip(commits[rid], commits[rid][1:])),
                where, "commit timestamps not monotonic")

    trigger = None
    if workload == "pressure":
        require(steady and all(len(commits[rid]) >= 4 for rid in steady),
                context, "missing pressure steady-stream trigger")
        trigger = min(commits[rid][3] for rid in steady)
        require(same(counter_trial["trigger_ms"], trigger), context, "pressure trigger mismatch")
    else:
        require(counter_trial["trigger_ms"] is None, context, "unexpected burst trigger")
    for rid, req in requests.items():
        expected = req["arrival_ms"]
        if trigger is not None and rid not in steady:
            expected += trigger
        require(same(arrivals[rid], expected), f"{context}/{rid}", "release time does not match fixture")

    replay_ms = counter_trial["replay_ms"]
    require(counter_trial["deadline_exceeded"] is False and finite(replay_ms)
            and max(c[-1] for c in commits.values()) <= replay_ms <= DEADLINE_MS,
            context, "replay deadline exceeded or last commit outside replay")
    ctr = counter_trial["counters"]
    trace = counter_trial["trace"]
    keys = ("steps", "decode_forwards", "decode_tokens", "prefill_chunks",
            "prefill_tokens", "prefix_hit_tokens", "full_prompt_hits")
    require(all(type(ctr[k]) is int and ctr[k] >= 0 for k in keys), context, "invalid counters")
    require(type(counter_trial["steps"]) is int and 0 < len(trace) == ctr["steps"] == counter_trial["steps"],
            context, "step/trace count mismatch")
    for step in trace:
        require(finite(step["t"]) and step["t"] >= 0 and finite(step["dur_ms"])
                and step["dur_ms"] >= 0 and type(step["decode_batch"]) is int
                and 0 <= step["decode_batch"] <= 8 and type(step["decode_forwards"]) is int,
                context, "invalid per-step trace")
        exact_fwd = step.get("exact_stream_forwards", 0)
        require(type(exact_fwd) is int and 0 <= exact_fwd <= step["decode_batch"],
                context, "invalid exact_stream_forwards")
        if variant != "optimized":
            require(exact_fwd == 0, context, "unexpected exact_stream_forwards in non-optimized variant")
            require(step["decode_forwards"] == step["decode_batch"],
                    context, "variant decode-forward accounting mismatch")
        else:
            batched_fwd = 1 if step["decode_batch"] > exact_fwd else 0
            base_fwd = batched_fwd + exact_fwd
            if "rebuild_forwards" in step:
                reb_fwd = step["rebuild_forwards"]
                require(type(reb_fwd) is int and reb_fwd >= 0, context, "invalid rebuild_forwards")
                require(step["decode_forwards"] == base_fwd + reb_fwd,
                        context, "variant decode-forward accounting mismatch")
            elif ctr.get("hedge_extra_forwards", 0) > 0:
                # Legacy trace without per-step rebuild_forwards: re-derivations add one-request forwards
                require(step["decode_forwards"] >= base_fwd,
                        context, "variant decode-forward accounting mismatch")
            else:
                require(step["decode_forwards"] == base_fwd,
                        context, "variant decode-forward accounting mismatch")
        require(step["chunk_rid"] is None or step["chunk_rid"] in ids, context, "unknown prefill request")
    require(all(a["t"] <= b["t"] for a, b in zip(trace, trace[1:])),
            context, "step timestamps not monotonic")
    require(sum(s["decode_batch"] for s in trace) == ctr["decode_tokens"]
            == sum(q["output_tokens"] - 1 for q in requests.values()),
            context, "decode token counter mismatch")
    require(sum(s["decode_forwards"] for s in trace) == ctr["decode_forwards"],
            context, "decode-forward counter mismatch")
    require(sum(s.get("exact_stream_forwards", 0) for s in trace) == ctr.get("exact_stream_forwards", 0),
            context, "exact-stream forward counter mismatch")
    if variant == "optimized":
        if trace and "rebuild_forwards" in trace[0]:
            require(sum(s.get("rebuild_forwards", 0) for s in trace) == ctr.get("hedge_extra_forwards", 0),
                    context, "rebuild-forward counter mismatch")
        else:
            extra = sum(s["decode_forwards"] - ((1 if s["decode_batch"] > s.get("exact_stream_forwards", 0) else 0)
                        + s.get("exact_stream_forwards", 0)) for s in trace)
            require(extra == ctr.get("hedge_extra_forwards", 0),
                    context, "rebuild-forward counter mismatch")
    require(sum(s["chunk_rid"] is not None for s in trace) == ctr["prefill_chunks"],
            context, "prefill-chunk counter mismatch")
    require(ctr["prefill_tokens"] + ctr["prefix_hit_tokens"]
            == sum(len(q["prompt_ids"]) for q in requests.values()),
            context, "prompt-token accounting mismatch")
    require(ctr["full_prompt_hits"] <= len(ids), context, "full-prompt hits exceed requests")
    if variant == "baseline":
        require(ctr["prefix_hit_tokens"] == ctr["full_prompt_hits"] == 0,
                context, "unexpected baseline cache hits")
    result = {
        "ttft_p95_ms": p95([commits[rid][0] - arrivals[rid] for rid in ids]),
        "makespan_ms": max(c[-1] for c in commits.values()) - min(arrivals.values()),
        "peak_allocated_mib": trial["peak_allocated_mib"],
        "decode_forwards": ctr["decode_forwards"],
        "decode_tokens": ctr["decode_tokens"],
    }
    if workload == "pressure":
        result["gap_p95_ms"] = p95([max(b-a for a,b in zip(commits[rid], commits[rid][1:]))
                                   for rid in steady])
    return result


def audit(practice, inputs, oracle_file, counters):
    env = practice["environment"]
    require(env == counters["environment"], "environment", "practice/counter environment mismatch")
    require(env.get("device") == "cuda" and env.get("dtype") == "float16"
            and env.get("gpu") == "Tesla T4"
            and env.get("torch") == "2.12.0+cu126"
            and env.get("transformers") == "5.15.1"
            and env.get("target_revision") == "8faed761d45a263340a0528343f099c05c9a4323"
            and env.get("target") == "Qwen/Qwen2.5-1.5B"
            and env.get("attn_implementation") == "sdpa"
            and env.get("official") is True, "environment", "not the recorded pinned T4 environment")
    require(all(oracle_file.get(k) == env[k] for k in ("device", "dtype")),
            "environment", "independent oracle device/dtype mismatch")
    oracle = oracle_file["oracle"]
    pwork, cwork = practice["workloads"], counters["workloads"]
    require(set(inputs) == set(oracle) == set(pwork) == set(cwork) == WORKLOADS,
            "workloads", "missing or unexpected workloads")
    report = {"scope": "Stored practice evidence only; no model rerun or judged result",
              "recorded_environment": env, "verified_trials": 0, "workloads": {}}
    for workload in sorted(WORKLOADS):
        rows = inputs[workload]
        requests = {q["request_id"]: q for q in rows}
        require(len(requests) == len(rows), workload, "duplicate fixture ID")
        require(set(pwork[workload]) == set(cwork[workload]) == VARIANTS,
                workload, "missing or unexpected variants")
        results = {}
        for variant in sorted(VARIANTS):
            trials = pwork[workload][variant]["trials"]
            ctr_trials = cwork[workload][variant]["trials"]
            require(len(trials) == len(ctr_trials) == 3, f"{workload}/{variant}", "expected exactly three trials")
            metrics = [
                verify_trial(workload, variant, t, ct, requests, oracle[workload],
                             f"{workload}/{variant}/{i+1}")
                for i, (t, ct) in enumerate(zip(trials, ctr_trials))
            ]
            report["verified_trials"] += len(metrics)
            results[variant] = {k: statistics.median(m[k] for m in metrics) for k in metrics[0]}
            results[variant]["exact_fraction_min"] = 1.0
            results[variant]["trials"] = metrics
        base, opt = results["baseline"], results["optimized"]
        key = "ttft_p95_ms" if workload == "burst" else "gap_p95_ms"
        require(opt[key] > 0 and base[key] > 0, workload, "primary latency must be positive")
        guards = {"exact": True, "makespan": opt["makespan_ms"] <= 1.25 * base["makespan_ms"]}
        if workload == "pressure":
            guards["ttft"] = opt["ttft_p95_ms"] <= 1.25 * base["ttft_p95_ms"]
        report["workloads"][workload] = {"variants": results, "primary": key,
            "speedup": base[key] / opt[key], "guards": guards,
            "projected_practice_points": 20 * min(1, base[key] / (2 * max(.001, opt[key])))
            if all(guards.values()) else 0}
    return report


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "JSON", f"duplicate key {key}")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", type=Path, default=Path("results/practice.json"))
    parser.add_argument("--inputs", type=Path, default=Path("data/public-inputs.json"))
    parser.add_argument("--oracle", type=Path, default=Path("results/oracle_t4_fp16.json"))
    parser.add_argument("--counters", type=Path, default=Path("results/practice_counters.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        sys_root = str(Path(__file__).resolve().parents[1])
        import sys
        if sys_root not in sys.path:
            sys.path.insert(0, sys_root)
        from twoclocks.kit import missing_message
        if not args.inputs.is_file():
            raise FileNotFoundError(missing_message(args.inputs))
        files = [args.practice, args.inputs, args.oracle, args.counters]
        blobs = [path.read_bytes() for path in files]
        documents = [json.loads(blob, object_pairs_hook=unique_object) for blob in blobs]
        result = audit(*documents)
        result["sha256_inputs"] = {str(p): hashlib.sha256(b).hexdigest() for p, b in zip(files, blobs)}
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f"Evidence audit FAILED: {exc}\n")
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload)
    print(f"Verified {result['verified_trials']} stored trials against recorded independent oracle.")
    for workload, row in result["workloads"].items():
        print(f"{workload}: {row['speedup']:.4f}x; guards={row['guards']}; "
              f"projected practice points={row['projected_practice_points']:.4f}")
    print("Historical evidence only; no model rerun or judged result.")


if __name__ == "__main__":
    main()
