"""Microbenchmark: cost of advancing B decoding streams by one token.

Compares B separate `decode_one` forwards (reference/ablation) with one `decode_batch` forward (optimized)
for B = 1..8, at a given context length. Also checks that both give the same tokens.

  python scripts/bench_decode_batch.py --device cpu --ctx 256 --reps 5 --out docs/report_materials/tables/decode_batch_bench_cpu.csv
"""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.practice import load_target  # noqa: E402
from twoclocks.runner import Runner  # noqa: E402


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", default="separate,batched,lean_separate,lean_batched")
    ap.add_argument("--tiny", action="store_true", help="tiny random Qwen2 (Python/launch-overhead proxy)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=32000, hidden_size=256, intermediate_size=512, num_hidden_layers=28,
                          num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa")
        model = Qwen2ForCausalLM(cfg).to(a.device, getattr(torch, a.dtype)).eval()
        r = Runner(model, a.device)
    else:
        ctx = load_target(a.device, a.dtype)
        r = Runner(ctx.target, a.device)
    base = []
    for i in range(8):
        c = r.new_cache()
        p = [(17 * j + 31 * i) % 30000 + 100 for j in range(a.ctx)]
        tok = None
        for s in range(0, a.ctx, 128):
            tok = r.prefill_chunk(c, p[s:s + 128])
        base.append((Runner.snapshot(c), int(tok.item())))
    rows = []
    for b in range(1, 9):
        for mode in a.modes.split(","):
            times, agree = [], True
            for rep in range(a.reps + 1):
                caches = [r.cache_from_snapshot(base[i][0]) for i in range(b)]
                toks = [base[i][1] for i in range(b)]
                sync(a.device)
                t = time.perf_counter()
                if mode == "batched":
                    out = r.decode_batch(caches, toks)
                elif mode == "lean_batched":
                    out = r.decode_lean(caches, toks)
                elif mode == "lean_separate":
                    out = [r.decode_lean([c], [x])[0] for c, x in zip(caches, toks)]
                else:
                    out = [r.decode_one(c, x) for c, x in zip(caches, toks)]
                sync(a.device)
                dt = (time.perf_counter() - t) * 1e3
                if rep:
                    times.append(dt)
                if mode != "separate":
                    ref = [r.decode_one(r.cache_from_snapshot(base[i][0]), base[i][1]) for i in range(b)]
                    agree &= ref == out
            rows.append(dict(batch=b, mode=mode, median_ms=round(statistics.median(times), 2),
                             min_ms=round(min(times), 2), max_ms=round(max(times), 2), reps=a.reps,
                             same_tokens_as_separate=agree if mode != "separate" else ""))
            print(rows[-1], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("device", a.device, a.dtype, torch.__version__, "ctx", a.ctx)


if __name__ == "__main__":
    main()
