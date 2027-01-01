# Final T4 report figures (G3_interleave)

Generated 26 Dec 2026 from the canonical final T4 reproduce run:
`results/practice.json`, `results/practice_counters.json`, `results/practice_summary.json`.

That run is the submitted commit `a8a6a23` on `hardening-2026-12-17`, README command, no `TWOCLOCKS_*` environment variables, Tesla T4, FP16. Projected practice score 36.32/40 (Burst p95 TTFT 8266 -> 3645 ms, 2.27x, 20.00/20; Pressure p95 worst steady gap 386 -> 237 ms, 1.63x, 16.32/20). Exact 1.000.

Command:

```
python scripts/make_report_materials.py --practice results/practice.json --inputs data/public-inputs.json --out docs/report_materials_t4_final
```

Use these figures for the 3-5 page report. Older folders are historical:
- `docs/report_materials/` is a CPU debug run.
- `docs/report_materials_t4/` is the 12 Dec cbd4308 T4 run.
- `docs/report_materials_t4_rerun/` is the 25 Dec A_auto rerun.

This folder has no fig7 decode-batch microbenchmark. The T4 microbenchmark stays in `docs/report_materials_t4_rerun/fig7_decode_batch_bench_t4.png`.
