"""Total deviation of the optimized engine's decode logits from exact (oracle-shaped) logits on the same history.

For each request, replay the engine and record the logits it used for every decode token. Then rebuild the
request alone (128-token chunks, one-token decodes) teacher-forced on the engine's own tokens, and compare
position by position. This covers the batched-GEMM difference of the step plus KV drift from earlier
batched steps.

  python scripts/analyze_drift_vs_oracle.py --trace overload24,pressure_min --out docs/report_materials/tables/drift_vs_oracle_cpu.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoclocks import CHUNK  # noqa: E402
from twoclocks.engine import TwoClockEngine  # noqa: E402
from twoclocks.practice import load_target, replay  # noqa: E402
from twoclocks.runner import Runner  # noqa: E402
from twoclocks.stress import build_traces  # noqa: E402


class Recording(TwoClockEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.logs = {}

    def _decode(self, dec):
        lg = self.runner.decode_lean_logits([r.cache for r in dec], [r.last for r in dec])
        for r, row in zip(dec, lg):
            self.logs.setdefault(r.rid, []).append(row.float().cpu())
        for r, t in zip(dec, lg.argmax(-1).tolist()):
            self._commit(r, int(t))  # _decode commits tokens itself since the host-ready callback fix
        return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="overload24,pressure_min")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    ctx = load_target(a.device, a.dtype)
    run = Runner(ctx.target, a.device)
    rows = []
    for name in a.trace.split(","):
        tr = build_traces(Path("data/public-inputs.json"))[name]
        eng = Recording(run)
        rec = replay(eng, tr["requests"], pressure=tr["kind"] == "pressure", device=a.device)
        for q in tr["requests"]:
            rid, toks = q["request_id"], rec["token_ids"][q["request_id"]]
            c = run.new_cache()
            p = q["prompt_ids"]
            for s in range(0, len(p), CHUNK):
                run.prefill_chunk(c, p[s:s + CHUNK])
            for pos, row in enumerate(eng.logs.get(rid, [])):
                ex = run.decode_lean_logits([c], [toks[pos]])[0].float().cpu()
                top = torch.topk(ex, 2)
                rows.append(dict(trace=name, rid=rid, pos=pos + 1, max_abs_diff=float((row - ex).abs().max()),
                                 diff_at_top=float((row - ex)[top.indices].abs().max()),
                                 margin_exact=float(top.values[0] - top.values[1]),
                                 margin_engine=float(torch.topk(row, 2).values.diff().abs()[0]),
                                 argmax_differs=int(row.argmax() != ex.argmax())))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = sorted(x["diff_at_top"] for x in rows)
    print(f"n={len(rows)} |diff| at top-2 ids: median={d[len(d) // 2]:.4f} p99={d[int(len(d) * .99)]:.4f} "
          f"max={d[-1]:.4f}; argmax differs={sum(x['argmax_differs'] for x in rows)}")
    for x in rows:
        if x["argmax_differs"]:
            print("FLIP", x)
    for tau in (0.02, 0.05, 0.1, 0.15, 0.2):
        n = sum(x["margin_engine"] <= tau for x in rows)
        miss = sum(x["argmax_differs"] and x["margin_engine"] > tau for x in rows)
        print(f"tau={tau}: flagged {n}/{len(rows)} ({n / len(rows):.3%}); flips NOT flagged: {miss}")


if __name__ == "__main__":
    main()
