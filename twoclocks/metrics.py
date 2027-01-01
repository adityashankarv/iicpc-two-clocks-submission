"""Score a practice.json with the official metric definitions (see docs/OFFICIAL_SPEC.md).

  python -m twoclocks.metrics results/practice.json [--oracle results/cpu_twoclocks/oracle_cpu_fp16.json]

Writes <stem>_summary.json and <stem>_summary.md next to the input.
Exactness uses the oracle file if one is given, otherwise the baseline's first trial.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from .kit import read_kit_text


def p95(xs):
    s = sorted(xs)
    return s[math.ceil(0.95 * len(s)) - 1]


def trial_metrics(trial, steady: set[str], oracle: dict | None):
    arr, com, tok = trial["scheduled_arrival_ms"], trial["commit_ms"], trial["token_ids"]
    ttft = {r: com[r][0] - arr[r] for r in arr}
    m = dict(ttft_p95_ms=p95(list(ttft.values())),
             makespan_ms=max(c[-1] for c in com.values()) - min(arr.values()),
             ttft_ms=ttft, peak_allocated_mib=trial.get("peak_allocated_mib"))
    if steady:
        worst = {r: max(b - a for a, b in zip(com[r], com[r][1:])) for r in steady}
        m["steady_worst_gap_ms"] = worst
        m["gap_p95_ms"] = p95(list(worst.values()))
    if oracle is not None:
        m["exact_fraction"] = sum(tok[r] == oracle[r] for r in tok) / len(tok)
        m["inexact_requests"] = sorted(r for r in tok if tok[r] != oracle[r])
    return m


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summarize(practice: dict, inputs: dict, oracle_all: dict | None):
    out = {}
    for wl, variants in practice["workloads"].items():
        steady = {r["request_id"] for r in inputs[wl] if r.get("steady")} if wl == "pressure" else set()
        oracle = (oracle_all or {}).get(wl) or variants["baseline"]["trials"][0]["token_ids"]
        out[wl] = {}
        for v, d in variants.items():
            ms = [trial_metrics(t, steady, oracle) for t in d["trials"]]
            s = dict(trials=ms, n_trials=len(ms),
                     ttft_p95_ms=median([m["ttft_p95_ms"] for m in ms]),
                     makespan_ms=median([m["makespan_ms"] for m in ms]),
                     exact_fraction_min=min(m["exact_fraction"] for m in ms),
                     peak_allocated_mib=median([m["peak_allocated_mib"] for m in ms]))
            if steady:
                s["gap_p95_ms"] = median([m["gap_p95_ms"] for m in ms])
            out[wl][v] = s
        # projected latency points on this practice trace, official formula, optimized vs our baseline
        b, o = out[wl].get("baseline"), out[wl].get("optimized")
        if b and o:
            key = "ttft_p95_ms" if wl == "burst" else "gap_p95_ms"
            guards = dict(all_exact=o["exact_fraction_min"] == 1.0,
                          makespan_ok=o["makespan_ms"] <= 1.25 * b["makespan_ms"])
            if wl == "pressure":
                guards["ttft_ok"] = o["ttft_p95_ms"] <= 1.25 * b["ttft_p95_ms"]
            pts = 20 * min(1.0, b[key] / (2 * max(0.001, o[key])))
            out[wl]["projected"] = dict(primary=key, B=b[key], T=o[key], ratio=b[key] / o[key], guards=guards,
                                        points_if_eligible=pts, points=pts if all(guards.values()) else 0.0)
    return out


def to_markdown(summary, env) -> str:
    L = [f"# Practice summary ({'official T4' if env.get('official') else 'NOT official: ' + str(env.get('gpu'))})", "",
         f"device={env.get('device')} dtype={env.get('dtype')} torch={env.get('torch')} "
         f"transformers={env.get('transformers')} threads={env.get('torch_threads')} at {env.get('measured_at')}", "",
         "Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.", "",
         "| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for wl, vs in summary.items():
        for v, s in vs.items():
            if v == "projected":
                continue
            gap = f"{s['gap_p95_ms']:.0f}" if "gap_p95_ms" in s else "n/a"
            pk = f"{s['peak_allocated_mib']:.0f}" if s["peak_allocated_mib"] is not None else "n/a (CPU)"
            L.append(f"| {wl} | {v} | {s['exact_fraction_min']:.3f} | {s['makespan_ms']:.0f} | {s['ttft_p95_ms']:.0f} | {gap} | {pk} |")
    L += ["", "Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):", ""]
    for wl, vs in summary.items():
        p = vs.get("projected")
        if p:
            L.append(f"- {wl}: {p['primary']} B={p['B']:.0f} ms, T={p['T']:.0f} ms, B/T={p['ratio']:.2f}x, "
                     f"guards={p['guards']}, points={p['points']:.2f}/20 (if eligible {p['points_if_eligible']:.2f})")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("practice", type=Path)
    ap.add_argument("--inputs", type=Path, default=Path("data/public-inputs.json"))
    ap.add_argument("--oracle", type=Path)
    a = ap.parse_args()
    pr = json.loads(a.practice.read_text())
    orc = json.loads(a.oracle.read_text())["oracle"] if a.oracle else None
    s = summarize(pr, json.loads(read_kit_text(a.inputs)), orc)
    a.practice.with_name(a.practice.stem + "_summary.json").write_text(json.dumps(s, indent=1) + "\n")
    md = to_markdown(s, pr["environment"])
    a.practice.with_name(a.practice.stem + "_summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
