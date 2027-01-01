# Guard v2: Recovering Pressure Latency While Preserving Exact Greedy Output

## Update 26 Dec 2026: promoted to the submission branch

- The guard-v3 T4 comparison ran on 25 Dec 2026 at `f7b3008` (pinned torch 2.12.0+cu126, transformers 5.15.1, Tesla T4).
  Results: `results/t4_guard_v3/`.

| config | exact | Burst p95 TTFT base -> opt | Burst pts | Pressure p95 gap base -> opt | Pressure pts | total /40 | audit rc | stress |
|---|---|---|---:|---|---:|---:|---|---|
| A_auto | 1.000 | 8382 -> 4931 (1.70x) | 17.00 | 429 -> 1911 (0.22x) | 2.24 | 19.24 | 0 | 10/10 |
| G1_rolling | 1.000 | 8232 -> 3649 (2.26x) | 20.00 | 399 -> 818 (0.49x) | 4.88 | 24.88 | 0 | n/a |
| G2_hybrid | 1.000 | 8400 -> 5963 (1.41x) | 14.09 | 386 -> 333 (1.16x) | 11.62 | 25.71 | 0 | 10/10 |
| G3_adaptive | 1.000 | 8364 -> 4000 (2.09x) | 20.00 | 343 -> 294 (1.17x) | 11.68 | 31.68 | 0 | 10/10 |
| G3_interleave | 1.000 | 8175 -> 3801 (2.15x) | 20.00 | 369 -> 273 (1.35x) | 13.51 | 33.51 | 0 | 10/10 |

- Earlier partial T4 run (`results/t4_guard_v2_partial/`): G1_chunked Pressure 428 -> 2767 ms (1.55/20), worse than
  A_auto (1900 ms) and G1_rolling (907 ms) in that run.
- `guard-v2` was merged into `hardening-2026-12-17` (merge commit `a629672`). `submission.py` defaults are now
  G3_interleave (`020b1e2`); the statement below that defaults are unchanged is historical.
- Added flags since section 3 was written: `adaptive_exact_streams` (cohort-based pins; release rule uses observed
  admission, queue and progress state, not trace IDs) and `interleave_batch_prefill`.
- Final T4 reproduce run of the submitted commit via the README command: NOT RUN.

Sections below are the original guard-v2 design notes (before the T4 runs).

**Branch:** `guard-v2` (branched off `hardening-2026-12-17` at `2b71353`)  
**Status:** Unit-tested (51 tests passing) and CPU-verified on Qwen2.5-1.5B FP16; **Colab T4 GPU run NOT RUN.**

---

## 1. Root Cause of the T4 Pressure Regression in `A_auto`

In the 25 Dec 2026 Colab T4 rerun (`results/t4_rerun_hardened/A_auto/`), calibration found `batch_is_bitwise() == False` on Tesla T4 FP16, turning on the synchronous rebuild guard (`hedge="rebuild"`, `hedge_tau=0.04`, threshold `max(0.04, 4 * ulp)`).

| Config (25 Dec T4) | Burst p95 TTFT (ms) | Burst pts | Pressure p95 gap (ms) | Pressure pts | Exact (practice / 10 stress) |
|---|---:|---:|---:|---:|---|
| Baseline (`ReferenceEngine`) | 8587 | 10.00 | 430 | 10.00 | 1.000 / 10/10 |
| `B_none` (no guard) | 2897 | 20.00 | 137 | 20.00 | 1.000 / **9/10** (`overload24` q13 tok 13 drifted) |
| `A_auto` (sync rebuild from tok 0) | 4396 | 19.53 | **2190** | **1.96** | 1.000 / **10/10** |

Per-step analysis of `results/t4_rerun_hardened/A_auto/practice.json` and `practice_counters.json` (Pressure optimized trial 0, 63 steps, 308 decode tokens) pinpoints three compounding causes:

1. **All 13 hedge events occurred on the 4 steady streams (`s0`–`s3`), with 0 actual token flips.**  
   At Qwen2.5-1.5B logit magnitudes (`top1 ∈ [16, 32)`), `1 ulp = 0.015625`, so `max(0.04, 4 * ulp) = 0.0625`. That fired 13 times (4.2% of decode tokens), exclusively on `s0`–`s3`:
   - `s0`: tokens 7, 11, 15
   - `s1`: token 3
   - `s2`: tokens 1, 9, 27, 32
   - `s3`: tokens 1, 9, 20, 22, 27
2. **Every rebuild replayed from `prompt_snap` (token 0), ignoring recent exact states.**  
   Rebuilding `s3` at token 22 replayed 22 forwards even though `s3` had just been rebuilt exact at token 20 (only 2 tokens of drift). Rebuilding `s3` at token 27 replayed 27 forwards (only 5 tokens since token 22); `s2` at token 32 replayed 32 forwards (only 5 tokens since token 27). Total: **184 extra `B=1` forwards** (~30.6 ms each on T4, `decode_batch_bench_t4.csv`).
3. **Synchronous rebuilds stalled all other streams and cascaded across consecutive steps.**  
   - Step 29: `s2[27]` ran 27 replay forwards (**1314 ms** step), stalling `s0, s1, s3` for ~1210 ms after their step-29 commits.
   - Step 30: `s3[27]` immediately ran 27 replay forwards (**988 ms** step), so `s3` waited ~1210 ms (for `s2`) + ~950 ms (for itself) = **2161–2190 ms** inter-token gap.

### Why 1-forward `recompute` alone cannot replace `rebuild`
A CPU FP16 diagnostic on Qwen2.5-1.5B (`public-inputs.json` Pressure) inspected every near-tie event against both 1-forward `recompute` (on the drifted K/V cache) and full exact `rebuild`:
- At `s3[27]`, the true oracle margin is **0.0** (exact FP16 tie), `d_rec_kv = 0.03125` (2 ulp), and 1-forward `recompute` on the drifted K/V cache **flipped the token** (`rec_ok = False`).
- Across `docs/report_materials/tables/drift_vs_oracle_cpu_more.csv` (1177 tokens), `max_diff_at_top` reached **0.0625** (4 ulp).
- Therefore, both full exact K/V replay on true near-ties and a conservative `4 * ulp` margin remain necessary under the PS1 judge's rule ("Token exactness is non-negotiable for the main solution").

---

## 2. Candidate Designs Ranked by Expected T4 Pressure Gain and Exactness Risk

From `results/t4_rerun_hardened/report_materials_t4_rerun/tables/decode_batch_bench_t4.csv`, T4 median timings are:
- `B=1 lean_separate`: **30.6 ms** (`B=4 lean_separate`: **126.6 ms**)
- `B=4 lean_batched`: **59.8 ms** (`B=7 lean_batched`: **79.4 ms**, `B=8 lean_batched`: **87.8 ms**)
- 128-token prefill chunk: **~35–45 ms**
- Pressure 20/20 threshold (`2.0x` over 430 ms baseline): **≤ 215 ms** worst steady gap.

| Rank | Design | Exactness Class | Expected T4 Pressure Gap / Score (NOT RUN) | Expected T4 Burst Impact | Implemented? |
|---:|---|---|---|---|---|
| **1** | **Hybrid Exact-Stream Isolation (`exact_streams=4`) + Rolling Checkpoint + Chunked Rebuild (`G2_hybrid`)** | **Provably bitwise exact** on oldest `≤4` streams; **empirically exact** (`4*ulp` rebuild guard, same as `A_auto`) on streams `5..8` | **~215–245 ms (~17.5–20.0 / 20)** — `4×31ms` exact + `~55ms` batched `p` + `~40ms` prefill; **0 rebuilds on `s0`–`s3`** | Neutral to mild trade-off (~4200–5200 ms, ~16.5–20/20): pays +60 ms/step on `B=1` for oldest 4, saves ~1800 ms of Burst rebuilds | **Yes** (`exact_streams`) |
| **2** | **Rolling Exact Checkpoint + Chunked Off-Critical-Path Rebuild (`G1_chunked`)** | **Provably equivalent to `A_auto`** (same `4*ulp` trigger, exact replay from latest exact K/V) | **~500–1200 ms (~7–17 / 20)** — eliminates 2190 ms cascades and cuts extra forwards ~56%, but an uncheckpointed 18-token rebuild on a steady stream still delays *that* stream | Faster without `defer_prefill_on_rebuild` (fewer rebuild forwards: 85→52); slightly slower if prefill is deferred on Burst | **Yes** (`rolling_checkpoint`, `rebuild_budget`, `defer_prefill_on_rebuild`) |
| **3** | **Rolling Exact Checkpoint Only (`G1_rolling`)** | **Provably equivalent to `A_auto`** | **~650–900 ms (~9.5–13 / 20)** — cuts Pressure extra forwards 184→~80 with zero downside, but step 29 (`s2[9]→s2[27]`, 18 fwds) still stalls ~650 ms | Strictly faster than `A_auto` (85→52 extra forwards, no deferred prefills) | **Yes** (`rolling_checkpoint=True`) |
| **4** | **Background Exact K/V Shadow (paced replay)** | **Provably exact** if shadow keeps up | Fails to keep up with 4 streams unless running ≥4 `B=1` forwards/step — which degenerates directly into Design 1 (`exact_streams=4`) with extra memory! | Worse than Design 1 | No (strictly dominated by Design 1) |
| **5** | **Custom Batch-Invariant GEMM / Triton Kernel** | **Self-consistent, NOT oracle-equivalent** | ~137–180 ms if fast, **but diverges from the judge's cuBLAS `M=1` FP16 oracle** on near-ties because custom reduction order ≠ cuBLAS GEMV reduction order | High exactness risk against an external cuBLAS oracle | No (solves a different contract; see `docs/PAPER_PLAN.md`) |
| **6** | **Tighter Margin (`hedge_tau < 4*ulp`, e.g. `2*ulp`)** | **Empirically risky** | Reduces false alarms, but `drift_vs_oracle_cpu_more.csv` already measured `diff_at_top = 0.0625 = 4*ulp`; one missed flip zeroes a hidden trace's 5 latency points | Unacceptable exactness risk under PS1 rules | No (flag `TWOCLOCKS_HEDGE_TAU` already exists) |

---

## 3. Implemented Flags on Branch `guard-v2`

All defaults in `twoclocks/engine.py` and `submission.py` remain **unchanged** from `hardening-2026-12-17` (`2b71353`). New opt-in constructor parameters on `TwoClockEngine` (and env-var overrides in `submission.py`):

| Parameter | Env Var | Default | Meaning |
|---|---|---:|---|
| `rolling_checkpoint` | `TWOCLOCKS_ROLLING_CHECKPOINT` | `0` (`False`) | Refresh `r.exact_snap` / `r.exact_emitted` whenever `r.exact_kv` is True (first commit, `B=1` decode, rebuild completion). |
| `rebuild_budget` | `TWOCLOCKS_REBUILD_BUDGET` | `0` | When `> 0`, cap rebuild replay forwards per step (shortest-remaining-first) while other streams continue decoding. Commits immediately when replay completes. |
| `defer_prefill_on_rebuild` | `TWOCLOCKS_DEFER_PREFILL_ON_REBUILD` | `0` (`False`) | Skip prefill chunk in a step that ran rebuild forwards while decoding streams are active. |
| `exact_streams` | `TWOCLOCKS_EXACT_STREAMS` | `0` | When `> 0` and `hedge` is active (non-bitwise device), run oldest `exact_streams` decoding requests on exact `B=1` lean decode; batch the rest behind the rebuild guard. No-op if `batch_is_bitwise() == True`. |

Callback contract (`problem-statement.md`): every committed token is still emitted via `emit(rid, tok)` immediately when host-ready (each `exact_dec` token right after its own `B=1` forward; `batch_dec` right after the batched forward; rebuilding requests right when their final replay forward finishes).

---

## 4. Verification Results (CPU Only — T4 NOT RUN)

- **Unit tests:** `pytest -q tests/` -> **51 passed** (46 existing + 5 new in `tests/test_guard_v2.py` forcing rolling checkpoints, multi-step chunked rebuilds, callback emit order, hybrid exact-stream promotion, and `hedge=None` no-op).
- **Real Qwen2.5-1.5B FP16 CPU exactness check** (1 trial each, vs one-request-at-a-time `run_alone` oracle; CPU timings are CPU-only, NOT T4):

| Trace | Config | Exact | Decode Fwds | Hedge Events (+extra fwds, chg) | Exact-Stream Toks | CPU `gap_p95` (ms) | CPU `max_step` (ms) |
|---|---|---:|---:|---|---:|---:|---:|
| `public_burst` | `A_auto` | **1.000** | 141 | 7 (+85, 0) | 0 | n/a | 2493 |
| `public_burst` | `G1_chunked` | **1.000** | 111 | 7 (+52, 0) | 0 | n/a | 2123 |
| `public_burst` | `G2_hybrid` | **1.000** | 246 | 3 (+22, 0) | 101 | n/a | 1244 |
| `public_pressure` | `A_auto` | **1.000** | 235 | 12 (+173, 0) | 0 | 6405 | 5557 |
| `public_pressure` | `G1_chunked` | **1.000** | 178 | 12 (+76, 0) | 0 | 5003 | **957** |
| `public_pressure` | `G2_hybrid` | **1.000** | 252 | **0 (+0, 0)** | 188 | **4817** | 4047 |
| `stress_pressure_min` | `A_auto` | **1.000** | 45 | 4 (+19, 0) | 0 | 2106 | 2154 |
| `stress_pressure_min` | `G1_chunked` | **1.000** | 45 | 4 (+14, 0) | 0 | 1469 | **864** |
| `stress_pressure_min` | `G2_hybrid` | **1.000** | 83 | **0 (+0, 0)** | 81 | **1119** | 1052 |
| `stress_pressure_mixed` | `A_auto` | **1.000** | 186 | 8 (+107, 0) | 0 | 9066 | 9094 |
| `stress_pressure_mixed` | `G1_chunked` | **1.000** | 174 | 8 (+70, 0) | 0 | 3505 | **871** |
| `stress_pressure_mixed` | `G2_hybrid` | **1.000** | 286 | **1 (+10, 0)** | 236 | **1283** | 1286 |
| `stress_overload24` | `A_auto` | **1.000** | 86 | 3 (+30, 0) | 0 | n/a | 1688 |
| `stress_overload24` | `G1_chunked` | **1.000** | 95 | 3 (+30, 0) | 0 | n/a | 1139 |
| `stress_overload24` | `G2_hybrid` | **1.000** | 261 | 2 (+26, 0) | 76 | n/a | 3300 |

## 5. Next Step: Colab T4 Validation

Run `notebooks/colab_guard_v2_t4.ipynb` on a single Colab T4 to compare `A_auto`, `G1_rolling`, `G1_chunked`, and `G2_hybrid` on both practice workloads (3 trials + strict audit) and all 10 stress traces, then promote the winning exact config into `submission.py` before the 2 Jan 2027 deadline.
