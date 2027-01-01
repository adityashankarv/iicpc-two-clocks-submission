"""Aggregate raw per-request results into summary.csv / summary.md / summary.json.

Usage: PYTHONPATH=src python3 -m specbench.report results/<run_id> [--baseline baseline]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .scoring import common_prefix_ratio, gsm8k_correct, percentile


def load_raw(run_dir: Path) -> dict[str, list[dict]]:
    out = {}
    for p in sorted(run_dir.glob("raw_*.jsonl")):
        recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        if recs:
            out[recs[0]["config"]] = recs
    return out


def summarize(name: str, recs: list[dict], base: list[dict] | None) -> dict:
    lat = [r["wall_s"] * 1000 for r in recs]
    gen_tok = sum(r["predicted_n"] or 0 for r in recs)
    gen_ms = sum(r["predicted_ms"] or 0 for r in recs)
    comp_tok = sum(r["completion_tokens"] or 0 for r in recs)
    wall = sum(r["wall_s"] for r in recs)
    drafted = sum(r["draft_n"] or 0 for r in recs)
    accepted = sum(r["draft_n_accepted"] or 0 for r in recs)
    gsm = [r for r in recs if r["subset"] == "gsm8k" and r.get("gold") is not None]
    s = {
        "config": name,
        "n_prompts": len(recs),
        "completion_tokens": comp_tok,
        "decode_tok_s": gen_tok / (gen_ms / 1000) if gen_ms else None,
        "e2e_tok_s": comp_tok / wall if wall else None,
        "p50_latency_ms": percentile(lat, 50),
        "p99_latency_ms": percentile(lat, 99),
        "mean_latency_ms": sum(lat) / len(lat),
        "draft_tokens": drafted,
        "draft_accepted": accepted,
        "acceptance_rate": accepted / drafted if drafted else None,
        "gsm8k_n": len(gsm),
        "gsm8k_accuracy": sum(gsm8k_correct(r["text"], r["gold"]) for r in gsm) / len(gsm) if gsm else None,
    }
    if base is not None:
        by_id = {r["id"]: r for r in base}
        pairs = [(r, by_id[r["id"]]) for r in recs if r["id"] in by_id]
        s["exact_match_vs_baseline"] = sum(a["text"] == b["text"] for a, b in pairs) / len(pairs) if pairs else None
        s["mean_prefix_agreement"] = sum(common_prefix_ratio(a["text"], b["text"]) for a, b in pairs) / len(pairs) if pairs else None
        s["mismatched_ids"] = [a["id"] for a, b in pairs if a["text"] != b["text"]]
    return s


def fmt(v, spec: str) -> str:
    return "n/a" if v is None else format(v, spec)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--baseline", default=None, help="config used as baseline (default: first config in the run)")
    args = ap.parse_args(argv)

    raw = load_raw(args.run_dir)
    if not raw:
        raise SystemExit(f"no raw_*.jsonl in {args.run_dir}")
    meta_path = args.run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    order = meta.get("run_order") or sorted(raw)
    args.baseline = args.baseline or next(n for n in order if n in raw)
    base = raw.get(args.baseline)
    rows = [summarize(n, raw[n], base) for n in order if n in raw]
    b = next((r for r in rows if r["config"] == args.baseline), None)
    for r in rows:
        r["decode_speedup"] = (r["decode_tok_s"] / b["decode_tok_s"]) if b and b["decode_tok_s"] and r["decode_tok_s"] else None
        r["e2e_speedup"] = (r["e2e_tok_s"] / b["e2e_tok_s"]) if b and b["e2e_tok_s"] else None

    (args.run_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    cols = ["config", "n_prompts", "completion_tokens", "decode_tok_s", "e2e_tok_s", "decode_speedup",
            "e2e_speedup", "p50_latency_ms", "p99_latency_ms", "mean_latency_ms", "acceptance_rate",
            "draft_tokens", "draft_accepted", "exact_match_vs_baseline", "mean_prefix_agreement",
            "gsm8k_n", "gsm8k_accuracy"]
    with (args.run_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    hw = meta.get("hardware", {})
    lines = [
        f"# Results: {args.run_dir.name}",
        "",
        f"- Hardware: {hw.get('cpu', '?')}, {hw.get('nproc', '?')} threads visible, {hw.get('mem_gib', '?')} GiB RAM, GPU: {hw.get('gpu') or 'none'}",
        f"- llama.cpp commit: `{meta.get('llama_cpp_commit')}`; threads: {meta.get('threads')}; extra server args: {meta.get('extra_server_args') or 'none'}",
        f"- Eval: {meta.get('n_prompts')} prompts from `{meta.get('eval_file')}` (sha256 `{meta.get('eval_sha256', '')[:16]}…`), greedy, seed {meta.get('seed')}, max_tokens {meta.get('max_tokens')}",
        f"- Started (UTC): {meta.get('started_utc')}; load avg before {meta.get('load_avg_before')}, after {meta.get('load_avg_after')}",
        "",
        "| config | target | draft | decode tok/s | e2e tok/s | speedup (decode / e2e) | p50 latency (ms) | p99 latency (ms) | draft acceptance | exact match vs baseline | GSM8K acc |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    cfgs = {c["name"]: c for c in meta.get("configs", [])}
    for r in rows:
        c = cfgs.get(r["config"], {})
        lines.append(
            f"| {r['config']} | {c.get('target', '?')} | {c.get('draft') or '-'} | {fmt(r['decode_tok_s'], '.1f')} | "
            f"{fmt(r['e2e_tok_s'], '.1f')} | {fmt(r['decode_speedup'], '.2f')}x / {fmt(r['e2e_speedup'], '.2f')}x | "
            f"{fmt(r['p50_latency_ms'], '.0f')} | {fmt(r['p99_latency_ms'], '.0f')} | {fmt(r['acceptance_rate'], '.1%')} | "
            f"{fmt(r.get('exact_match_vs_baseline'), '.1%')} | {fmt(r['gsm8k_accuracy'], '.1%')} (n={r['gsm8k_n']}) |")
    lines += ["",
              "decode tok/s = sum(generated tokens) / sum(server decode time); e2e tok/s = sum(completion tokens) / sum(client wall time incl. prompt processing + HTTP).",
              "Latency = client wall time per request (non-streaming). p99 over this few requests is close to the max; treat it as a tail indicator only.",
              ""]
    for r in rows:
        if r.get("mismatched_ids"):
            lines.append(f"- `{r['config']}` outputs differing from baseline ({len(r['mismatched_ids'])}): {', '.join(r['mismatched_ids'])}; mean prefix agreement {r['mean_prefix_agreement']:.3f}")
    names = [r["config"] for r in rows]
    if len(names) > 1:
        lines += ["", "Pairwise exact-match rate of output text (rows vs columns); the baseline-vs-rerun cell is the noise floor:", "",
                  "| | " + " | ".join(names) + " |", "| --- | " + " | ".join("---:" for _ in names) + " |"]
        for a in names:
            ia = {r["id"]: r["text"] for r in raw[a]}
            cells = []
            for b in names:
                ib = {r["id"]: r["text"] for r in raw[b]}
                common = [k for k in ia if k in ib]
                cells.append(f"{sum(ia[k] == ib[k] for k in common) / len(common):.1%}" if common else "n/a")
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.append("")
    (args.run_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
