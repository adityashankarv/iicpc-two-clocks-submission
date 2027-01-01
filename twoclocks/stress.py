"""Local stress suite for hidden-trace robustness (problem-statement.md, "Run your practice experiment").

Builds valid traces inside the official envelope that the public pair does not cover. Each one is replayed
with the same driver as the practice run (`practice.replay`). It checks:
  * exactness: every request's tokens == the independent one-request-at-a-time oracle (`oracle.run_alone`)
  * contract: exact budgets, <= 8 active, <= 8 commits per request per step (enforced in replay's emit)
  * guards: optimized makespan <= 1.25x baseline; Pressure also p95 TTFT <= 1.25x baseline
  * primary metric ratio (Burst p95 TTFT, Pressure p95 worst steady gap), CPU-labelled

  python -m twoclocks.stress --device cpu --out results/stress_cpu            # all traces
  python -m twoclocks.stress --device cuda --out results/stress_t4            # Colab T4 (NOT RUN yet)
  python -m twoclocks.stress --traces short,prefixes --variants optimized     # subset
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from .kit import read_kit_text
from .metrics import p95
from .oracle import run_alone
from .practice import load_target, make, replay, warmup
from .runner import Runner

VOCAB_SAFE = 151643  # ordinary token ids are [0, 151643); 151643.. are special (EOS etc.)
EOS = 151643


def _text_ids(inputs_path: Path) -> list[list[int]]:
    """Real-text token sequences (the 8 public topic encodings) for realistic prompt content."""
    d = json.loads(read_kit_text(inputs_path))
    seen, out = set(), []
    for r in d["burst"] + d["pressure"]:
        key = tuple(r["prompt_ids"][:40])
        if key not in seen:
            seen.add(key)
            out.append(r["prompt_ids"])
    return out


def build_traces(inputs_path: Path) -> dict[str, dict]:
    rnd = random.Random(20261217)
    texts = _text_ids(inputs_path)

    def text(n, k=None):
        src = texts[rnd.randrange(len(texts)) if k is None else k % len(texts)]
        rot = rnd.randrange(len(src))
        s = src[rot:] + src[:rot]
        return (s * (n // len(s) + 1))[:n]

    def rand_ids(n):
        return [rnd.randrange(VOCAB_SAFE) for _ in range(n)]

    def req(i, n=None, out=None, at=0, prompt=None, steady=False):
        p = prompt if prompt is not None else (text(n) if rnd.random() < 0.6 else rand_ids(n))
        return dict(request_id=f"q{i}", arrival_ms=at, prompt_ids=p, output_tokens=out, steady=steady)

    T = {}
    # 1) very short prompts and mixed budgets, irregular small offsets
    T["short"] = dict(kind="burst", requests=[req(i, rnd.randint(1, 12), rnd.choice([1, 2, 3, 7, 16, 33, 64]),
                                                  rnd.choice([0, 0, 3, 17, 40, 41, 250])) for i in range(10)])
    # 2) non-aligned lengths around chunk boundaries, including 1 and 768
    lens = [1, 127, 128, 129, 255, 257, 383, 511, 513, 767, 768]
    T["nonaligned"] = dict(kind="burst", requests=[req(i, n, [1, 5, 17, 33, 64, 2, 9, 48, 3, 24, 11][i], 10 * (i % 3))
                                                   for i, n in enumerate(lens)])
    # 3) overload: 24 simultaneous requests, so 16 queue behind the 8 active slots
    T["overload24"] = dict(kind="burst", requests=[req(i, rnd.randint(1, 300), rnd.randint(1, 24), 0) for i in range(24)])
    # 4) irregular integer releases across 0-5000 ms, with simultaneous pairs and idle gaps
    at = sorted([rnd.randint(0, 5000) for _ in range(9)] + [1200, 1200, 4999])
    T["irregular"] = dict(kind="burst", requests=[req(i, rnd.randint(1, 768), rnd.randint(1, 64), a) for i, a in enumerate(at)])
    # 5) repeated, prefix-sharing and nearly matching prompts
    base = text(700, 3)
    near_last = base[:256][:-1] + [(base[255] + 1) % VOCAB_SAFE]
    near_130 = base[:400]
    near_130 = near_130[:130] + [(near_130[130] + 7) % VOCAB_SAFE] + near_130[131:]
    near_0 = [(base[0] + 1) % VOCAB_SAFE] + base[1:384]
    variants = [base[:384], base[:384], base[:128], base[:256], near_last, near_130, near_0, base[:700], base[:129],
                base[:384] + rand_ids(50), base[:127], base[:1], base[:640], base[:384]]
    T["prefixes"] = dict(kind="burst", requests=[
        req(i, prompt=p, out=rnd.choice([1, 4, 12, 30, 64]), at=[0, 0, 0, 5, 5, 30, 30, 60, 60, 90, 120, 120, 400, 2500][i])
        for i, p in enumerate(variants)])
    # 6) EOS tokens inside prompts and EOS-heavy content; budgets must still be filled
    eos_prompts = [[EOS] * 3, ([9454, EOS] * 40)[:80], text(60) + [EOS], [EOS] + text(200), text(130)[:129] + [EOS] * 3]
    T["eos"] = dict(kind="burst", requests=[req(i, prompt=p, out=64, at=0) for i, p in enumerate(eos_prompts)])
    # 7) pressure: 4 steady streams (non-uniform), 10 delayed requests incl. prefix sharers and short ones
    steady = [req(i, n, o, 0, steady=True) for i, (n, o) in enumerate([(5, 12), (128, 64), (200, 30), (60, 48)])]
    delayed = [req(4 + i, n, o, off) for i, (n, o, off) in enumerate(
        [(768, 16, 0), (700, 3, 0), (1, 64, 10), (300, 8, 40), (768, 1, 40), (512, 20, 120), (129, 5, 121),
         (640, 12, 300), (10, 2, 301), (768, 16, 900)])]
    delayed[1]["prompt_ids"] = steady[1]["prompt_ids"] + text(572)  # shares a 128-token chunk with steady q1
    T["pressure_mixed"] = dict(kind="pressure", requests=steady + delayed)
    # 8) pressure minimum: 4 steady + 1 delayed long prompt at offset 0
    T["pressure_min"] = dict(kind="pressure", requests=[req(i, 128, 12 + 4 * i, 0, steady=True) for i in range(4)]
                             + [req(4, 768, 16, 0)])
    # 9) single request (batching cannot help: checks there is no regression)
    T["single"] = dict(kind="burst", requests=[req(0, 768, 64, 0)])
    # 10) random mix within the envelope
    T["random_mix"] = dict(kind="burst", requests=[req(i, rnd.randint(1, 768), rnd.randint(1, 64), rnd.randint(0, 800))
                                                   for i in range(16)])
    return T


def metrics(rec, reqs, kind):
    arr, com = rec["scheduled_arrival_ms"], rec["commit_ms"]
    m = dict(makespan_ms=max(c[-1] for c in com.values()) - min(arr.values()),
             ttft_p95_ms=p95([com[r][0] - arr[r] for r in arr]))
    if kind == "pressure":
        st = [r["request_id"] for r in reqs if r["steady"]]
        m["gap_p95_ms"] = p95([max(b - a for a, b in zip(com[r], com[r][1:])) for r in st])
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=Path("data/public-inputs.json"))
    ap.add_argument("--out", type=Path, default=Path("results/stress_cpu"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--traces", default="")
    ap.add_argument("--variants", default="baseline,optimized,ablation")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--reuse", type=Path, help="earlier stress dir: reuse its oracle and baseline runs")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    traces = build_traces(a.inputs)
    names = a.traces.split(",") if a.traces else list(traces)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "traces.json").write_text(json.dumps({n: traces[n] for n in names}) + "\n")
    ctx = load_target(a.device, a.dtype)
    runner = Runner(ctx.target, ctx.device)
    variants = a.variants.split(",")
    for v in variants:
        if not (a.reuse and v == "baseline"):
            warmup(ctx, v)
    summary = {}
    for name in names:
        tr = traces[name]
        reqs, kind = tr["requests"], tr["kind"]
        t0 = time.time()
        old = json.loads((a.reuse / f"{name}.json").read_text()) if a.reuse else None
        if old:
            oracle = old["oracle"]
        else:
            oracle = {r["request_id"]: run_alone(runner, r["prompt_ids"], r["output_tokens"]) for r in reqs}
        res = dict(kind=kind, oracle=oracle, runs={})
        s = dict(kind=kind, n_requests=len(reqs), oracle_eos_tokens=sum(o.count(EOS) for o in oracle.values()))
        if old and "baseline" in old["runs"]:
            res["runs"]["baseline"] = old["runs"]["baseline"]
            s["baseline"] = [dict(x["metrics"], exact=1 - len(x["inexact"]) / len(reqs), inexact=x["inexact"],
                                  counters=x["counters"], reused=True) for x in old["runs"]["baseline"]]
        for v in variants:
            if old and v == "baseline" and "baseline" in old["runs"]:
                continue
            for t in range(a.trials):
                eng = make(ctx, v)
                rec = replay(eng, reqs, pressure=(kind == "pressure"), device=a.device)
                meta = rec.pop("_meta")
                inexact = sorted(r for r in oracle if rec["token_ids"][r] != oracle[r])
                m = metrics(rec, reqs, kind)
                res["runs"].setdefault(v, []).append(dict(rec, meta=meta, counters=eng.counters, inexact=inexact, metrics=m))
                s.setdefault(v, []).append(dict(m, exact=1 - len(inexact) / len(reqs), inexact=inexact,
                                                counters=eng.counters))
        if "baseline" in s and "optimized" in s:
            b = s["baseline"][0]
            o = sorted(s["optimized"], key=lambda x: x["makespan_ms"])[len(s["optimized"]) // 2]
            key = "gap_p95_ms" if kind == "pressure" else "ttft_p95_ms"
            g = dict(makespan_ok=o["makespan_ms"] <= 1.25 * b["makespan_ms"])
            if kind == "pressure":
                g["ttft_ok"] = o["ttft_p95_ms"] <= 1.25 * b["ttft_p95_ms"]
            s["guards"] = g
            s["primary"] = key
            s["ratio_B_over_T"] = b[key] / max(o[key], 1e-3)
        s["all_exact"] = all(x["exact"] == 1.0 for v in variants for x in s.get(v, []))
        summary[name] = s
        (a.out / f"{name}.json").write_text(json.dumps(res) + "\n")
        (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"[{time.strftime('%H:%M:%S')}] {name:15s} {kind:8s} n={len(reqs):2d} exact={s['all_exact']} "
              f"guards={s.get('guards')} ratio={s.get('ratio_B_over_T', 0):.2f} ({time.time() - t0:.0f}s) "
              + " ".join(f"{v}:{[x['inexact'] for x in s[v]]}" for v in variants), flush=True)
    write_md(a.out, summary, a.device, a.dtype, variants)


def write_md(out: Path, summary: dict, device: str, dtype: str, variants):
    hw = "official-style GPU run" if device == "cuda" else "CPU (NOT the official T4)"
    L = [f"# Stress suite results: {hw}, {dtype}", "",
         "Exact = share of requests equal to the one-request-at-a-time oracle on the same device.",
         "Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).", "",
         "| trace | kind | n | " + " | ".join(f"{v} exact" for v in variants)
         + " | base makespan ms | opt makespan ms | guards | primary B/T |",
         "|---|---|---:|" + "---:|" * len(variants) + "---:|---:|---|---:|"]
    for n, s in summary.items():
        ex = " | ".join(f"{min(x['exact'] for x in s[v]):.3f}" for v in variants if v in s)
        bm = f"{s['baseline'][0]['makespan_ms']:.0f}" if "baseline" in s else "-"
        om = f"{s['optimized'][0]['makespan_ms']:.0f}" if "optimized" in s else "-"
        L.append(f"| {n} | {s['kind']} | {s['n_requests']} | {ex} | {bm} | {om} | {s.get('guards', '-')} | "
                 f"{s.get('ratio_B_over_T', float('nan')):.2f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
