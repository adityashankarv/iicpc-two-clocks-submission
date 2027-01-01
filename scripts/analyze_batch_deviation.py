"""How far do batched-decode logits drift from the one-request (oracle-shaped) decode, and how close are top-2 margins?

For every batched decode step of the optimized engine on a stress trace, also run the one-request lean decode on a
copy of each request's cache, then record max |logit difference|, top-2 margin and whether the argmax differs.

  python scripts/analyze_batch_deviation.py --trace overload24 --out docs/report_materials/tables/batch_deviation_cpu.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks.engine import TwoClockEngine  # noqa: E402
from twoclocks.practice import load_target, replay  # noqa: E402
from twoclocks.runner import Runner  # noqa: E402
from twoclocks.stress import build_traces  # noqa: E402


class Probe(Runner):
    rows: list

    def decode_lean_logits(self, caches, tokens):
        if len(caches) > 1:
            clones = [self.cache_from_snapshot(self.snapshot(c)) for c in caches]
            single = [super(Probe, self).decode_lean_logits([c], [t])[0] for c, t in zip(clones, tokens)]
        out = super().decode_lean_logits(caches, tokens)
        if len(caches) > 1:
            for i, s in enumerate(single):
                b = out[i].float()
                s = s.float()
                top = torch.topk(s, 2)
                self.rows.append(dict(batch=len(caches), max_abs_diff=float((b - s).abs().max()),
                                      top1_logit=float(top.values[0]), margin_single=float(top.values[0] - top.values[1]),
                                      margin_batched=float(torch.topk(b, 2).values.diff().abs()[0]),
                                      argmax_differs=int(b.argmax() != s.argmax())))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="overload24")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    ctx = load_target(a.device, a.dtype)
    r = Probe(ctx.target, a.device)
    r.rows = []
    rows = []
    for name in a.trace.split(","):
        tr = build_traces(Path("data/public-inputs.json"))[name]
        r.rows = []
        replay(TwoClockEngine(r), tr["requests"], pressure=tr["kind"] == "pressure", device=a.device)
        rows += [dict(x, trace=name) for x in r.rows]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = sorted(x["max_abs_diff"] for x in rows)
    print(f"n={len(rows)} max|diff| median={d[len(d) // 2]:.4f} p99={d[int(len(d) * .99)]:.4f} max={d[-1]:.4f} "
          f"argmax flips={sum(x['argmax_differs'] for x in rows)}")
    for tau in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        print(f"share of tokens with batched margin <= {tau}: {sum(x['margin_batched'] <= tau for x in rows) / len(rows):.4f}")


if __name__ == "__main__":
    main()
