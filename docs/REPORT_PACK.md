# Report evidence pack (facts and pointers, NOT report prose)

The kit requires a **3-5 page PDF written and typed by the team in its own words** (problem-statement.md:123).
This file only collects the outline, numbers with sources, figures and design facts. Aditya writes the text.

Numbers below marked cbd4308 are from the verified Colab T4 FP16 run of the **cbd4308** engine (12 Dec 2026,
now in results/historical_t4_cbd4308/). The hardened engine (lean decode, near-tie guard, host-ready callback fix)
was rerun on a Colab T4 on 25 Dec 2026 at commit `deb63d7`: results/t4_rerun_hardened/.

**Config kept as submission default (26 Dec 2026): G3_interleave.** submission.py defaults with no TWOCLOCKS_*
environment variables: hedge=auto, rolling_checkpoint=1, rebuild_budget=2, defer_prefill_on_rebuild=1,
exact_streams=4, adaptive_exact_streams=1, interleave_batch_prefill=1, lean on, overlap off. Ablation = same
flags, batched_decode=False. Checked by tests/test_submission_defaults.py.

Guard-v3 T4 comparison, 25 Dec 2026, commit `f7b3008` on guard-v2, configs set by environment variables:
results/t4_guard_v3/. That comparison scored G3_interleave at 33.51/40 and is kept as comparison evidence.
results/practice.json is the final T4 reproduce of the submitted commit. Final T4 reproduce of submitted commit a8a6a23 (README command, no env flags, 26 Dec 2026 01:15 IST): pytest 71 passed, Qwen canary fp16 MATCH, exact 1.000 on all 18 trials, Burst 8266 -> 3645 ms (2.27x, 20.00/20), Pressure gap 386 -> 237 ms (1.63x, 16.32/20), total 36.32/40 projected on practice, strict audit rc 0, tokens 216/216 identical to the earlier G3_interleave run.
Raw copy: results/t4_final_reproduce_a8a6a23/. Later commits on hardening-2026-12-17 only add results, docs and tests.
Engine and audit code on hardening-2026-12-17 equal f7b3008; since f7b3008 only submission.py defaults, tests,
results and docs changed.

Previous default: A_auto (`hedge=auto`, lean on, overlap off), results/historical_t4_A_auto_deb63d7/.
B_none (guard off) scored 40.00/40 on the practice traces but its optimized variant was inexact on stress trace
`overload24` (0.958, request q13). See the guard comparison below.

### Guard-v3 comparison (practice traces, T4 FP16, torch 2.12.0+cu126, transformers 5.15.1)

| config | exact | Burst p95 TTFT base -> opt | Burst pts | Pressure p95 gap base -> opt | Pressure pts | total /40 | strict audit | stress optimized exact |
|---|---|---|---:|---|---:|---:|---|---|
| A_auto | 1.000 | 8382 -> 4931 ms (1.70x) | 17.00 | 429 -> 1911 ms (0.22x) | 2.24 | 19.24 | rc 0 | 10/10 |
| G1_rolling | 1.000 | 8232 -> 3649 ms (2.26x) | 20.00 | 399 -> 818 ms (0.49x) | 4.88 | 24.88 | rc 0 | n/a |
| G2_hybrid | 1.000 | 8400 -> 5963 ms (1.41x) | 14.09 | 386 -> 333 ms (1.16x) | 11.62 | 25.71 | rc 0 | 10/10 |
| G3_adaptive | 1.000 | 8364 -> 4000 ms (2.09x) | 20.00 | 343 -> 294 ms (1.17x) | 11.68 | 31.68 | rc 0 | 10/10 |
| **G3_interleave** | 1.000 | 8175 -> 3801 ms (2.15x) | 20.00 | 369 -> 273 ms (1.35x) | 13.51 | **33.51** | rc 0 | 10/10 |

Setup of that run: pytest 69 passed; official Qwen canary float16 optimized and ablation [16, 13, 220, 16] MATCH
(results/t4_guard_v3/notebook_log.json).

Calibration: "batched decode bitwise on this device: False -> hedge=auto guard ON (rebuild)".
Env: device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1, Tesla T4.
New oracle identical to committed T4 oracle: True.

## 1. Outline mapped to the kit's required sections (problem-statement.md:125-129)

### 1 Hypothesis (~0.5 page)
- Trade-off: first-token clock (new requests waiting for prefill) vs decode clock (running streams stalling). Source: problem-statement.md "The problem".
- Expectation on Burst: many requests arrive together; decode forwards dominate steps -> batched decode should cut TTFT.
- Expectation on Pressure: worst steady gap is roughly one decode phase plus one 128-token prefill chunk -> batched decode removes only the decode share; the chunk stays.
- Why not speculative decoding with the 0.5B draft: docs/DECISION.md "Why not speculative decoding".

### 2 Design (~1 page)
- G3_interleave mechanisms (current defaults), line numbers on hardening-2026-12-17 after the guard-v2 merge:
  - rolling exact checkpoint: engine.py:252 `_save_exact_checkpoint`, :363 `_rebuild_base` (replay from latest exact K/V).
  - chunked rebuild, budget 2 per step, shortest remaining first: engine.py:430 `_advance_rebuilds`.
  - deferred prefill on rebuild steps: engine.py:570 `step`, `defer_prefill_on_rebuild`.
  - adaptive exact streams: engine.py `_commit` (pin at first commit), :257 `_update_adaptive_pins`, :289 `_split_decode`,
    :331 `_decode_hybrid`. Pin only if admitted in a small cohort (queue empty, <= 4 active after admission); release
    young pins when first-token work is waiting and > 4 requests are active or queued, unless a pinned request
    emitted >= 4 tokens (ADAPTIVE_ESTABLISHED_TOKENS). Uses admission/queue/progress state, not trace IDs.
  - interleaved prefill: engine.py:526 `step`, `interleave_batch_prefill` (alternate prefill-only and batch-decode-only turns).
  - Pressure practice, optimized, mean per trial: A_auto 13 hedge events, 184 extra forwards; G3_interleave 0 hedge
    events, 0 extra forwards, 188 exact-stream forwards, 21 interleaved prefill steps, 20 interleaved batch steps.
- One step of TwoClockEngine: admit FIFO up to 8, prefix lookup, decode phase, prefill phase. engine.py:503 `step`.
- Decode clock: engine.py:515 collects decoding requests; engine.py:299 `_decode` advances them (engine.py:542 comment).
- First-token clock: engine.py:559 runs 128-token chunks for the oldest prefilling request.
- Batched decode without padding: runner.py:162-201 (lean), runner.py:121-146 (decode_batch). Per-request attention, per-request positions.
- Cache ownership: each Req owns its DynamicCache (engine.py:60-65); prefix snapshots keyed by exact token prefix (engine.py:212, :233-238).
- Exactness: prefill = stock HF forward, oracle chunk boundaries (runner.py:100-107); argmax lowest-ID tie (runner.py:14); EOS ignored (submission.py:80).
- Host-ready callbacks: engine.py:322-328 (per-request loops), :344 (exact streams), :392 (safe batched tokens) and :425 (re-derived tokens) commit each token as soon as it is ready.
- Near-tie guard: engine.py:190-194 (auto calibration), runner.py:49-76, engine.py:368 `_decode_hedged`.
- Ablation: only batched_decode turned off, submission.py:70-72.
- Main files: submission.py, twoclocks/engine.py, twoclocks/runner.py.

### 3 Measurements (~1 page)
Required per variant on both workloads: exact-request fraction, makespan, Burst p95 TTFT, Pressure p95 TTFT and p95 worst gap, peak allocated MiB. Link raw JSON: results/practice.json.

Submitted config G3_interleave, final T4 reproduce of the submitted commit, 26 Dec 2026 (results/practice_summary.md, results/t4_final_reproduce_a8a6a23/):

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11605 | 8266 | n/a | 3145 |
| burst | optimized | 1.000 | 6754 | 3645 | n/a | 3165 |
| burst | ablation | 1.000 | 9768 | 6575 | n/a | 3145 |
| pressure | baseline | 1.000 | 13184 | 11822 | 386 | 3161 |
| pressure | optimized | 1.000 | 10444 | 9467 | 237 | 3241 |
| pressure | ablation | 1.000 | 11675 | 10044 | 281 | 3260 |

Projected practice latency points (G3_interleave, final reproduce): Burst 20.00/20 (2.27x), Pressure 16.32/20 (1.63x), total 36.32/40.
Optimized trials: Burst p95 TTFT 3761.8, 3479.8, 3644.7 ms; Pressure p95 worst gap 264.5, 236.8, 187.6 ms.
The earlier guard-v3 comparison of the same config (f7b3008, env flags, 25 Dec) scored 33.51/40: Burst 8175 -> 3801 ms (2.15x), Pressure 369 -> 273 ms (1.35x). Tokens were identical (216/216); the timings differ between sessions. Use the final reproduce numbers above for results/practice.json.
Strict audit: 18 stored trials verified, rc 0 (results/strict_audit.json).

Previous submitted config A_auto, T4 rerun 25 Dec 2026 (results/historical_t4_A_auto_deb63d7/practice_summary.md, results/t4_rerun_hardened/A_auto/):

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11977 | 8587 | n/a | 3145 |
| burst | optimized | 1.000 | 7957 | 4396 | n/a | 3145 |
| burst | ablation | 1.000 | 10424 | 6996 | n/a | 3145 |
| pressure | baseline | 1.000 | 13821 | 12419 | 430 | 3161 |
| pressure | optimized | 1.000 | 12567 | 11507 | 2190 | 3260 |
| pressure | ablation | 1.000 | 12454 | 10977 | 401 | 3260 |

Projected practice latency points (A_auto): Burst 19.53/20 (1.95x), Pressure 1.96/20 (0.20x), total 21.49/40.

Historical cbd4308 table (results/historical_t4_cbd4308/practice_summary.md):

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11191 | 7591 | n/a | 3071 |
| burst | optimized | 1.000 | 4592 | 2884 | n/a | 3145 |
| burst | ablation | 1.000 | 10739 | 6661 | n/a | 3145 |
| pressure | baseline | 1.000 | 13175 | 11629 | 314 | 3084 |
| pressure | optimized | 1.000 | 6191 | 5070 | 158 | 3260 |
| pressure | ablation | 1.000 | 12946 | 11300 | 399 | 3260 |

Historical projected points: Burst 20.00/20 (2.63x), Pressure 19.80/20 (1.98x), total 39.80/40.

Hardened rerun (results/t4_rerun_hardened/summary_hardened.json):

| config | Burst p95 TTFT base -> opt | Burst pts | Pressure p95 gap base -> opt | Pressure pts | exact min | strict audit |
|---|---|---:|---|---:|---:|---|
| A_auto (hedge=auto) | 8587 -> 4396 ms (1.95x) | 19.53 | 430 -> 2190 ms (0.20x) | 1.96 | 1.000 | rc 0 |
| B_none (guard off) | 8518 -> 2897 ms (2.94x) | 20.00 | 428 -> 137 ms (3.11x) | 20.00 | 1.000 | rc 0 |
| C_overlap (optional) | 8500 -> 4410 ms (1.93x) | 19.28 | 416 -> 2261 ms (0.18x) | 1.84 | 1.000 | rc 0 |
| batched decode bitwise on T4? | False (guard ON for hedge=auto) | | | | | |

Totals: A_auto 21.49/40, B_none 40.00/40, C_overlap 21.12/40.

### Controlled comparison: A_auto vs G1_rolling vs G2_hybrid vs G3_adaptive vs G3_interleave
(same commit f7b3008, same T4 session, 25 Dec 2026; results/t4_guard_v3/)

| measure | A_auto | G1_rolling | G2_hybrid | G3_adaptive | G3_interleave |
|---|---|---|---|---|---|
| flags (rolling, budget, defer, exact_streams, adaptive, interleave) | 0,0,0,0,0,0 | 1,0,0,0,0,0 | 1,2,1,4,0,0 | 1,2,1,4,1,0 | 1,2,1,4,1,1 |
| Burst optimized p95 TTFT trials (ms) | 4931.2, 5359.8, 4471.2 | 3606.0, 3886.2, 3649.3 | 6020.8, 5962.6, 5363.3 | 4000.2, 3595.6, 4274.2 | 3879.5, 3518.3, 3800.9 |
| Burst optimized p95 TTFT median | 4931 ms | 3649 ms | 5963 ms | 4000 ms | 3801 ms |
| Pressure optimized p95 worst gap trials (ms) | 1923.6, 1911.0, 1876.4 | 814.9, 830.8, 818.1 | 269.8, 337.0, 332.6 | 237.9, 294.0, 317.8 | 275.1, 256.6, 273.5 |
| Pressure optimized p95 worst gap median | 1911 ms | 818 ms | 333 ms | 294 ms | 273 ms |
| practice exact min, all variants | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| strict audit | rc 0 | rc 0 | rc 0 | rc 0 | rc 0 |
| Burst optimized decode forwards, mean/trial (276 decode tokens) | 141 | 108 | 246 | 111 | 111 |
| Burst hedge events / extra forwards | 7 / 85 | 7 / 52 | 3 / 22 | 7 / 52 | 7 / 52 |
| Pressure optimized decode forwards, mean/trial (308 decode tokens) | 246 | 138 | 252 | 241 | 240 |
| Pressure hedge events / extra forwards | 13 / 184 | 13 / 76 | 0 / 0 | 0 / 0 | 0 / 0 |
| Pressure exact-stream forwards | 0 | 0 | 212 | 188 | 188 |
| stress suite, optimized exact | 10/10 | n/a | 10/10 | 10/10 | 10/10 |
| projected total /40 | 19.24 | 24.88 | 25.71 | 31.68 | 33.51 |

Stress primary ratio baseline/optimized (results/t4_guard_v3/stress/*/summary.md):

| trace | A_auto | G2_hybrid | G3_adaptive | G3_interleave |
|---|---:|---:|---:|---:|
| short | 1.40 | 1.07 | 0.89 | 0.74 |
| nonaligned | 1.98 | 1.22 | 1.74 | 2.00 |
| overload24 | 1.83 | 1.02 | 1.67 | 1.79 |
| irregular | 3.66 | 1.50 | 1.76 | 1.12 |
| prefixes | 2.37 | 1.77 | 2.42 | 2.12 |
| eos | 1.53 | 1.08 | 1.55 | 1.55 |
| pressure_mixed | 0.27 | 0.96 | 0.17 | 0.26 |
| pressure_min | 0.60 | 1.17 | 1.18 | 0.76 |
| single | 0.97 | 1.03 | 0.82 | 1.02 |
| random_mix | 1.74 | 1.25 | 1.81 | 1.71 |

All rows exact 1.000 for baseline, optimized and ablation.

Mechanism per step of the comparison (facts):
- A_auto -> G1_rolling: same 13 Pressure hedge events, extra forwards 184 -> 76 (replay from the latest exact checkpoint).
- G1_rolling -> G2_hybrid: Pressure hedge events 13 -> 0 (steady streams on exact B=1), gap 818 -> 333 ms; Burst 3649 -> 5963 ms.
- G2_hybrid -> G3_adaptive: Burst 5963 -> 4000 ms (bursts stay batched); Pressure 333 -> 294 ms.
- G3_adaptive -> G3_interleave: Pressure 294 -> 273 ms; Burst 4000 -> 3801 ms.

### Negative results
- Guard off (B_none, deb63d7 rerun): practice 40.00/40, but stress `overload24` optimized exact 0.958 (q13 diverged at token index 13). results/t4_rerun_hardened/stress_t4/hedge_none/.
- Chunked rebuild (G1_chunked: rolling_checkpoint=1, rebuild_budget=2, defer_prefill_on_rebuild=1), earlier T4 run 25 Dec 2026, results/t4_guard_v2_partial/G1_chunked/: Pressure gap 428 -> 2767 ms (0.15x, 1.55/20), worse than A_auto in that run (437 -> 1900 ms, 2.30/20) and G1_rolling (413 -> 907 ms, 4.55/20). Burst 8911 -> 3841 ms (2.32x, 20.00/20). Exact 1.000. Pressure trials 2756.9, 2772.0, 2767.5 ms.
- G2_hybrid: Pressure improved to 333 ms, Burst worsened to 5963 ms (14.09/20).
- 1-forward recompute cannot replace rebuild: at s3 token 27 on CPU FP16 the oracle margin is 0.0 and recompute on drifted K/V flipped the token (docs/GUARD_V2.md section 1).

### Historical controlled comparison: guard on vs guard off (same commit deb63d7, same T4 session, 25 Dec 2026)

| measure | A_auto (guard on) | B_none (guard off) |
|---|---|---|
| Burst optimized p95 TTFT trials (ms) | 5048.0, 4390.9, 4396.4 | 2896.5, 3626.2, 2887.6 |
| Burst optimized p95 TTFT median | 4396 ms | 2897 ms |
| Pressure optimized p95 worst gap trials (ms) | 2160.8, 2189.6, 2240.9 | 133.3, 194.3, 137.4 |
| Pressure optimized p95 worst gap median | 2190 ms | 137 ms |
| practice exact min, all variants | 1.000 | 1.000 |
| strict audit | rc 0 | rc 0 |
| Burst optimized decode forwards (276 decode tokens) | 141 (7 hedge events, 85 extra forwards) | 56 |
| Pressure optimized decode forwards (308 decode tokens) | 246 (13 hedge events, 184 extra forwards) | 62 |
| stress suite, optimized exact | 10/10 traces | 9/10 traces |
| stress overload24 optimized exact | 1.000 | 0.958 (q13) |
| stress pressure_mixed primary B/T | 0.24x | 2.64x |
| stress pressure_min primary B/T | 0.61x | 1.86x |

Sources: results/t4_rerun_hardened/{A_auto,B_none}/, results/t4_rerun_hardened/stress_t4/{default,hedge_none}/summary.{json,md}.
stress_t4/default is the A_auto stress run (no TWOCLOCKS_* overrides).

**Ablation timings.** The ablation rows above come from this 25 Dec rerun, after the host-ready callback fix
(1570c9e). Earlier ablation timings (cbd4308) are historical.

| ablation, A_auto run | makespan ms | p95 TTFT ms | p95 worst steady gap ms |
|---|---:|---:|---:|
| burst | 10424 | 6996 | n/a |
| pressure | 12454 | 10977 | 401 |

| ablation, B_none run | makespan ms | p95 TTFT ms | p95 worst steady gap ms |
|---|---:|---:|---:|
| burst | 10523 | 6637 | n/a |
| pressure | 12599 | 11067 | 299 |

### 4 Analysis (~1 page)
- Win linked to a counter, final T4 reproduce (`results/practice_counters.json`): decode forwards for 276 Burst decode tokens: baseline 276, ablation 276, optimized 111 (includes 7 hedge events and 52 extra rebuild forwards). Pressure, 308 decode tokens: baseline 308, ablation 308, optimized 240 (188 exact-stream forwards, 0 hedge extra forwards). The cbd4308 counters (Burst optimized 56, Pressure optimized 62, docs/report_materials_t4/tables/counters.csv) are historical.
- Prefix cache on Burst: 1024 prefix-hit tokens, 4 full-prompt hits; prefill chunks 30 -> 22 (same table).
- Mean step time, final T4 reproduce, Burst: baseline ~193 ms, optimized ~101-114 ms, ablation ~166-172 ms. Pressure: baseline ~197 ms, optimized ~126 ms, ablation ~185 ms. The cbd4308 mean_step_ms figures in counters.csv are historical.
- Variance, final T4 reproduce: optimized Burst p95 TTFT trials 3762, 3480, 3645 ms; optimized Pressure gap trials 265, 237, 188 ms. The cbd4308 trial tables are historical.
- Final T4 reproduce, ablation Pressure gap median 281 ms is better than baseline 386 ms. The cbd4308 observation that ablation (399 ms) was worse than baseline (314 ms) is historical, from the old callback timing. fig6 is from that historical run.
- Final T4 reproduce: Pressure is short of 20/20. The optimized gap median is 237 ms; full marks need gap <= baseline/2 = 193 ms.
- Hardening limit: on CPU the guard made the practice Pressure gap 1462 -> 4019 ms (results/cpu_twoclocks/guard_run/practice_summary.md). T4 value (25 Dec rerun): A_auto Pressure gap 430 -> 2190 ms; B_none 428 -> 137 ms.
- G3_interleave, final reproduce: Pressure 386 -> 237 ms (1.63x, 16.32/20). Full Pressure marks need gap <= baseline/2 = 193 ms. The earlier comparison run was 369 -> 273 ms (1.35x, 13.51/20).
- G3_interleave stress: slower than A_auto on short (0.74x vs 1.40x) and irregular (1.12x vs 3.66x); exact on all.

### 5 Contributions (~0.25 page)
- Solo entry. Libraries: PyTorch, Hugging Face Transformers (Qwen2 code, SDPA). Kit workloads/canary.
- AI-assisted coding (Grok Bot agent) must be disclosed (problem-statement.md:129).

## 2. Figures
- **Use for the report:** `docs/report_materials_t4_final/`, generated 26 Dec 2026 from the canonical final T4 reproduce (`results/practice.json`, G3_interleave, 36.32/40). fig1-fig6 and `tables/*.csv`. See `docs/report_materials_t4_final/NOTES.md`.
- Historical only: `docs/report_materials_t4/` (cbd4308 T4 run, 12 Dec).
- fig1_primary_metrics.png: primary metrics per variant.
- fig2_burst_ttft_per_request.png: per-request TTFT on Burst.
- fig3_pressure_steady_timeline.png: steady-stream token timeline on Pressure.
- fig4_pressure_gaps.png: worst steady gaps.
- fig5_step_trace_decode_forwards.png: decode forwards per step.
- fig6_step_cost_vs_batch.png: step cost vs decode batch size.
- CPU only: docs/report_materials/fig7_decode_batch_bench_cpu.png. T4 microbenchmark: docs/report_materials_t4_rerun/tables/decode_batch_bench_t4.csv and fig7_decode_batch_bench_t4.png.
- Rerun figures and tables (generated by the notebook from the **A_auto** practice run): docs/report_materials_t4_rerun/ (copy in results/t4_rerun_hardened/report_materials_t4_rerun/).

## Limits (facts)
- Batched decode is not bitwise identical to one-request decode on this T4 (calibration False).
- G3_interleave: practice exact 1.000 in all 3 trials (18 stored trials), stress 10/10 exact, official canary float16 MATCH. Exactness on hidden judge traces is empirical; it is not proven.
- The adaptive pin/release rule depends on observed admission patterns, not trace IDs; hidden traces with other arrival patterns may pin or release differently. Released requests stay behind the near-tie guard.
- results/practice.json is the final T4 reproduce of submitted commit a8a6a23 via the README command (26 Dec 2026, 36.32/40 practice, exact, audit rc 0). The earlier guard-v3 comparison (f7b3008, env flags, 33.51/40) is in results/t4_guard_v3/.
- With the guard off, stress overload24 optimized was inexact (q13).

## 3. Design decisions and trade-offs (bullet facts)
**Two clocks scheduling**
- Same step shape as the reference: decode phase, then one 128-token prefill chunk (engine.py:542-559).
- Keeps oracle chunk boundaries, so prefill numerics match the oracle (engine.py:6-7, :216).
- Smaller chunks would shorten the worst gap but change oracle boundaries (docs/LIVE_CHECK_PREP.md).

**Batched decode exactness**
- One forward for all decoding streams; weights read once per step (runner.py:1-12).
- B=1 is bitwise equal to HF (tests/test_twoclocks.py::test_decode_batch_of_one_is_bitwise_hf).
- B>1 is not guaranteed bitwise: GEMM rounding at M=B and accumulated K/V drift.
- CPU stress suite before guard: optimized inexact on overload24 (0.958) and pressure_min (0.800) (results/stress_cpu/before/summary.md).
- T4 public pair at cbd4308: 1.000 exact in all 18 trials (results/practice_summary.md; results/strict_audit.json).

**Near-tie guard**
- hedge=auto calibrates once per process whether batched decode is bitwise (engine.py:190-194; runner.py:49-76).
- If not, tokens with top-2 margin <= max(0.04, 4 ulp) are re-derived exactly by replaying from the latest exact checkpoint, or the post-prompt snapshot if none exists (engine.py:363-366, :368).
- CPU after guard: 10/10 stress traces exact (results/stress_cpu/after/summary.md), but Pressure ratios fell: pressure_mixed 0.41x, pressure_min 0.88x.
- Trade-off: exactness on rare flips vs rebuild stalls. T4 decides (docs/DECISION.md, 17 Dec section).

**Host-ready callbacks (25 Dec)**
- Rule: emit "as soon as a committed token is host-ready" (problem-statement.md:46).
- Non-batched paths commit each token right after its own forward (engine.py:322-328); the hedged path commits safe tokens before later rebuilds (engine.py:392) and a re-derived token after its own re-derivation (engine.py:425).
- Tests: tests/test_stream_callbacks.py.
