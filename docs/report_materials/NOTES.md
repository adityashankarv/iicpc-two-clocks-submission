# Report materials: data, plots, notes (NOT report prose)

These are raw facts and pointers for Aditya's hand-typed 3-5 page report. **No report text is drafted here**: the
kit requires the narrative and interpretation to be the team's own writing. Everything here is from a **CPU debug
run, not the official Colab T4**. Replace it with T4 data (`docs/report_materials_t4/`, produced by the notebook)
before writing the final numbers.

## Where the numbers come from
- Headline CPU run: `results/practice.json` (copy of `results/cpu_twoclocks/run2_threads6/`). Torch threads=6,
  FP16 on CPU, 7 Dec 2026, Intel Xeon 8 vCPU (AVX-512/AMX, shared VM), torch 2.12.0+cpu, transformers 5.15.1,
  Qwen2.5-1.5B base rev 8faed761.
- Noisier first run (8 threads): `results/cpu_twoclocks/run1_threads8/`.
- CPU oracle (each request alone, 128-token chunks, greedy): `results/cpu_twoclocks/oracle_cpu_fp16.json`.
- Per-step counters and traces: `results/practice_counters.json`. Tables: `tables/*.csv`.
- Decode microbenchmark: `tables/decode_batch_bench_cpu.csv`, `fig7_decode_batch_bench_cpu.png`
  (`scripts/bench_decode_batch.py`, ctx 256, 5 reps, 6 threads).

## Outline items the kit asks for -> material available
| Report section (kit outline) | Material |
|---|---|
| 1 Hypothesis | Trade-off: decode clock (steady gap) vs first-token clock (TTFT). Mechanisms: `docs/DECISION.md`. |
| 2 Design: one step, cache ownership, exactness | `twoclocks/engine.py` `TwoClockEngine.step` (decode phase, then prefill phase); `twoclocks/runner.py` `decode_batch`; per-request DynamicCache owned by `Req.cache`; prefix snapshots in `TwoClockEngine._prefixes`; exactness tests in `tests/test_twoclocks.py` |
| 3 Measurements: exact fraction, makespan, Burst p95 TTFT, Pressure p95 TTFT and p95 worst gap, peak MiB | `tables/summary.csv`, `fig1_primary_metrics.png`; peak MiB is **n/a on CPU** (T4 only) |
| 4 Analysis: one win/regression with counter or trace; one failure mode/limit | `fig5`, `fig6`, `fig7`, `tables/counters.csv`, `fig3`/`fig4` timelines; see facts below |
| 5 Contributions, reused code, AI-assisted coding | Code written with an AI coding agent (Grok Bot) on Aditya's instructions. This **must be disclosed**. Libraries: PyTorch, Transformers. |

## Key numbers (CPU run 2, medians of 3 trials, all variants 100% exact vs CPU oracle in every trial)
| workload | variant | makespan ms | p95 TTFT ms | p95 worst steady gap ms |
|---|---|---:|---:|---:|
| burst | baseline | 40625 | 32454 | - |
| burst | optimized | 17014 | 14259 | - |
| burst | ablation | 39061 | 29077 | - |
| pressure | baseline | 59136 | 54509 | 1486 |
| pressure | optimized | 49033 | 31204 | 944 |
| pressure | ablation | 59242 | 53484 | 1525 |

- Projected practice points with the official formula (our baseline as B): Burst 20/20 (B/T 2.28x), Pressure 15.74/20
  (B/T 1.57x). CPU only, two practice traces only. Not a prediction of the T4 score.
- Counters (`tables/counters.csv`):
  - Burst: decode forwards 276 (baseline) vs 56 (optimized) for the same 276 decode tokens. Prefill chunks 30 vs 22.
    Prefix hits: 1024 tokens, 4 fully cached prompts (b8=b0, b9 is a prefix of b1, b10=b2, b11 is a prefix of b3).
  - Pressure: decode forwards 308 vs 62. Prefill chunks 52 vs 48. Prefix hits: 512 tokens (p2-p5 share their first
    128-token chunk with steady s0-s3).
- Ablation isolates batched decode. Burst p95 TTFT 29077 vs 14259 ms and Pressure gap 1525 vs 944 ms, with
  identical prefix-cache counters. Ablation vs baseline shows the prefix cache alone: Burst TTFT 32454 -> 29077 ms.
- Microbenchmark (CPU, ctx 256): advancing B streams costs 95/187/398/868 ms as separate forwards for B=1/2/4/8,
  vs 96/99/105/158 ms batched. That is a 5.5x cut at B=8. Tokens were identical to separate forwards in every rep.

## Observed limits and surprises (facts to interpret yourself)
- On CPU, one 128-token prefill chunk (~0.6-1.0 s at long context) costs far more than a decode (~0.1 s). The Pressure
  worst gap is therefore set by "batched decode + one chunk", and batched decode removes only the decode share.
  The worst gap still contains one full chunk. Smaller chunks would shrink it but would change the oracle's chunk
  boundaries, with an exactness risk. Not done.
- VM stalls: single steps of 16-70 s appear in some trials (pressure baseline trial 3: max step 70558 ms; optimized
  trial 2: 16551 ms). A max-gap metric is hypersensitive to these. That is why run 1 (8 threads, more contention) has
  very different medians (`results/cpu_twoclocks/run1_threads8/practice_summary.md`).
- On CPU, steps take seconds while the Pressure release offsets are 0-160 ms. All long prompts are effectively
  released at the trigger (`fig3`). On a T4 the offsets matter.
- Exactness of batched decode was 100% on CPU FP16, but **T4 exactness is NOT RUN**. cuBLAS can choose different
  kernels for M=B than for M=1. One flipped argmax makes a trace latency-ineligible (0 latency points), and
  correctness points are lost too.
- Pressure makespan and TTFT guards pass on CPU (optimized is lower than baseline on both).

## Plots
- `fig1_primary_metrics.png`: primary and guard metrics per variant (dots = trials).
- `fig2_burst_ttft_per_request.png`: per-request TTFT, median trial.
- `fig3_pressure_steady_timeline.png`: steady-stream commit timelines, trigger, long-prompt releases.
- `fig4_pressure_gaps.png`: every steady inter-token gap over time.
- `fig5_step_trace_decode_forwards.png`: decode forwards per step (counter), the mechanism trace.
- `fig6_step_cost_vs_batch.png`: step duration vs decode batch size (log scale).
- `fig7_decode_batch_bench_cpu.png`: controlled microbenchmark of the mechanism.
