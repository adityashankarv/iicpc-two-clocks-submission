# Drafts on Two Clocks: batched decode + exact prefix reuse for a streaming LLM engine

IICPC Winter AI Hackathon 2026, **Algorithmic Inference & LLM Theory** track, problem *"Drafts on Two Clocks"*.
Solo entry. The project report is [report.pdf](report.pdf). My summary of the official spec, with the
exact metric definitions, is in [`docs/OFFICIAL_SPEC.md`](docs/OFFICIAL_SPEC.md). The track decision is in
[`docs/DECISION.md`](docs/DECISION.md).

> **Status (26 Dec 2026):** this repository's `main` branch (from the original `hardening-2026-12-17` branch). The submission default is now **G3_interleave**, the
> best exact config of the guard-v3 T4 comparison (25 Dec 2026, commit `f7b3008` on `guard-v2`, merged here).
> With no `TWOCLOCKS_*` environment variables, `make_engine(context, "optimized")` builds G3_interleave, and
> `"ablation"` builds the same config with only batched decode turned off.
> `results/practice.json` is the final T4 reproduce run of the submitted commit (below). The guard-v3 comparison run
> of `f7b3008` (env flags, 33.51/40) is kept in `results/t4_guard_v3/`.
> **Final:** Final T4 reproduce of submitted commit a8a6a23 (README command, no env flags, 26 Dec 2026 01:15 IST): pytest 71 passed, Qwen canary fp16 MATCH, exact 1.000 on all 18 trials, Burst 8266 -> 3645 ms (2.27x, 20.00/20), Pressure gap 386 -> 237 ms (1.63x, 16.32/20), total 36.32/40 projected on practice, strict audit rc 0, tokens 216/216 identical to the earlier G3_interleave run. results/practice.json and companions are this run (raw zip copy in results/t4_final_reproduce_a8a6a23/).
> Earlier canonical results: A_auto (guard on) from the 25 Dec rerun of `deb63d7` in
> `results/historical_t4_A_auto_deb63d7/`; the 12 Dec T4 results of the `cbd4308` engine in `results/historical_t4_cbd4308/`.

## The engine

The adapter is [`submission.py`](submission.py): `make_engine(context, variant)`. The engines are in
[`twoclocks/engine.py`](twoclocks/engine.py) and the model execution is in
[`twoclocks/runner.py`](twoclocks/runner.py).

| variant | engine | what it does |
|---|---|---|
| baseline (driver only) | `ReferenceEngine` | Reference from the brief. FIFO admission, at most 8 active. Each step: one forward per decoding request, then one 128-token prefill chunk for the oldest prefilling request. |
| `optimized` | `TwoClockEngine(batched_decode=True, prefix_cache=True)` | Same step shape and the same 128-token chunk boundaries. **All decoding streams advance in one target forward.** Prompts or prefixes already seen in this replay skip prefill. |
| `ablation` | `TwoClockEngine(batched_decode=False, prefix_cache=True)` | Optimized with only the batched-decode mechanism turned off. |

- **Batched decode** (`Runner.decode_batch`, `Runner.decode_lean`): the QKV, O, MLP and LM-head projections run on all
  B streams at once, so the weights are read once per step instead of B times. Attention runs per request against that
  request's own KV cache, so there is no padding and no mask. With B=1 the result is bitwise identical to the stock HF
  forward (unit-tested). Lean decode runs the same tensor ops with fewer Python wrappers.
- **Exact prefix cache** (`TwoClockEngine._lookup/_remember`): saves K/V at every 128-token chunk boundary, keyed by
  the exact token prefix. Reuse happens only at the request's *own* chunk boundaries, so the reused K/V and first-token
  logits are bitwise what the oracle computes. A fully cached prompt commits its first token at admission.
- **Near-tie guard** (`hedge`, default `auto` in `submission.py`): once per process, `Runner.batch_is_bitwise()`
  checks whether batched decode is bitwise equal to one-request decode on this device. If it is, the guard is off.
  If not, a drifted request whose top-2 margin is <= max(0.04, 4 ulp) gets its token re-derived exactly by replaying
  from an exact K/V snapshot (the latest rolling checkpoint by default, see G3_interleave below). On CPU this made 10/10 stress traces exact but added stalls
  (`results/stress_cpu/after/summary.md`). On the T4 the calibration found batched decode not bitwise, so the guard was on (see T4 results).
- **Host-ready callbacks**: each token is emitted as soon as it is host-ready (problem statement). Per-request decode
  loops commit each request right after its own forward.
- **Fallback**: if the model is not on the SDPA path, decode falls back to the stock HF forward instead of failing.
- **Overlapped prefill** (`overlap_prefill`, CUDA only): off by default. Run on the T4 as config C_overlap (below); not better than A_auto.
- **Exactness**: prefill chunks run exactly as the oracle runs them (stock HF forward, 128 tokens). Greedy `argmax`
  breaks ties toward the lowest ID. EOS is ignored and the full budget is emitted.
- **Counters and traces**: per engine `counters` (decode forwards, decode tokens, prefill chunks, prefix-hit tokens,
  guard events) and a per-step `trace`.

Environment overrides for experiments only (judges do not set them): `TWOCLOCKS_LEAN=0/1`, `TWOCLOCKS_OVERLAP=0/1`,
`TWOCLOCKS_HEDGE=auto|rebuild|recompute|none`, `TWOCLOCKS_HEDGE_TAU=<margin>`, `TWOCLOCKS_ROLLING_CHECKPOINT=0/1`,
`TWOCLOCKS_REBUILD_BUDGET=<int>`, `TWOCLOCKS_DEFER_PREFILL_ON_REBUILD=0/1`, `TWOCLOCKS_EXACT_STREAMS=<int>`,
`TWOCLOCKS_ADAPTIVE_EXACT_STREAMS=0/1`, `TWOCLOCKS_INTERLEAVE_BATCH_PREFILL=0/1`.

### Submission default: G3_interleave

Defaults in `submission.py` (no env vars): `hedge=auto`, `rolling_checkpoint=1`, `rebuild_budget=2`,
`defer_prefill_on_rebuild=1`, `exact_streams=4`, `adaptive_exact_streams=1`, `interleave_batch_prefill=1`,
lean decode on, overlap off. `tests/test_submission_defaults.py` checks this in a fresh interpreter.

- **Rolling exact checkpoint** (`rolling_checkpoint`): whenever a request's K/V is exact (first commit, B=1 decode,
  or a finished rebuild), its K/V is snapshotted. A later rebuild replays only the tokens since that checkpoint
  instead of from token 0. Same exact result as a full rebuild.
- **Chunked rebuild** (`rebuild_budget=2`): a rebuild is spread over steps, at most 2 replay forwards per step while
  other streams decode, shortest remaining rebuild first. The rebuilt token is emitted only when its replay finishes.
- **Deferred prefill** (`defer_prefill_on_rebuild`): a step that ran rebuild forwards while streams are decoding skips
  its prefill chunk.
- **Adaptive exact streams** (`exact_streams=4`, `adaptive_exact_streams`): a decoding request is pinned to the exact
  one-request (B=1) lean path only if it was admitted as part of a small cohort (nothing queued, at most 4 active right
  after admission) and, when the pin is decided, nothing is queued and at most 4 requests are active. A pinned request
  keeps exact K/V, so it is bitwise the oracle's computation and never needs a rebuild. Pins are released back to the
  batched guarded path when work is waiting for a first token and more than 4 requests are active or queued, unless
  some pinned request has already emitted 4 tokens. The rule uses observed admission, queue and progress state only,
  not trace IDs or workload names.
- **Interleaved prefill** (`interleave_batch_prefill`): when exact streams, batched decoders and a prefilling request
  are active in the same step, steps alternate between a prefill-only turn and a batched-decode-only turn, each
  alongside the exact streams.
- **Callbacks**: unchanged rule. Each token is emitted as soon as it is host-ready: exact-stream tokens right after
  their own B=1 forward, batched tokens right after the batched forward, rebuilt tokens when the replay finishes.
- **Ablation**: the same flags with `batched_decode=False`. It never batches, so `hedge=auto` resolves to no guard
  and the exact-stream logic is not used.

Design notes and the guard-v2 history: [`docs/GUARD_V2.md`](docs/GUARD_V2.md).

## T4 results: guard-v3 comparison (25 Dec 2026, commit f7b3008 on guard-v2)

Colab Tesla T4, FP16, PyTorch 2.12.0+cu126, Transformers 5.15.1 (pinned; notebook log `results/t4_guard_v3/notebook_log.json`).
Three trials per variant; medians. Each config was selected with `TWOCLOCKS_*` environment variables on `f7b3008`
(config files in `results/t4_guard_v3/<config>/config.json`). Setup: pytest 69 passed; official Qwen canary in float16:
optimized and ablation `[16, 13, 220, 16]`, MATCH. The run's oracle is identical to `results/oracle_t4_fp16.json`.

| config | exact | Burst p95 TTFT base -> opt | Burst pts | Pressure p95 gap base -> opt | Pressure pts | total /40 | strict audit | stress, optimized exact |
|---|---|---|---:|---|---:|---:|---|---|
| A_auto (previous default, guard on) | 1.000 | 8382 -> 4931 ms (1.70x) | 17.00 | 429 -> 1911 ms (0.22x) | 2.24 | 19.24 | rc 0 | 10/10 |
| G1_rolling | 1.000 | 8232 -> 3649 ms (2.26x) | 20.00 | 399 -> 818 ms (0.49x) | 4.88 | 24.88 | rc 0 | n/a (not run) |
| G2_hybrid | 1.000 | 8400 -> 5963 ms (1.41x) | 14.09 | 386 -> 333 ms (1.16x) | 11.62 | 25.71 | rc 0 | 10/10 |
| G3_adaptive | 1.000 | 8364 -> 4000 ms (2.09x) | 20.00 | 343 -> 294 ms (1.17x) | 11.68 | 31.68 | rc 0 | 10/10 |
| **G3_interleave (submission default)** | 1.000 | 8175 -> 3801 ms (2.15x) | 20.00 | 369 -> 273 ms (1.35x) | 13.51 | **33.51** | rc 0 | 10/10 |

Projected practice latency points only, not judged results. Points use each run's own baseline.

G3_interleave per variant, **25 Dec comparison run** (`results/t4_guard_v3/G3_interleave/practice_summary.md`):

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11395 | 8175 | n/a | 3145 |
| burst | optimized | 1.000 | 6692 | 3801 | n/a | 3165 |
| burst | ablation | 1.000 | 9818 | 6490 | n/a | 3145 |
| pressure | baseline | 1.000 | 13286 | 11915 | 369 | 3161 |
| pressure | optimized | 1.000 | 10423 | 9445 | 273 | 3241 |
| pressure | ablation | 1.000 | 11953 | 10503 | 371 | 3260 |

Trial values, optimized: Burst p95 TTFT 3879.5, 3518.3, 3800.9 ms; Pressure p95 worst gap 275.1, 256.6, 273.5 ms.

Counters, mean per trial, optimized (`results/t4_guard_v3/*/practice_counters.json`):

| config | Burst hedge events / extra forwards | Pressure hedge events / extra forwards | Pressure exact-stream forwards |
|---|---|---|---:|
| A_auto | 7 / 85 | 13 / 184 | 0 |
| G1_rolling | 7 / 52 | 13 / 76 | 0 |
| G2_hybrid | 3 / 22 | 0 / 0 | 212 |
| G3_adaptive | 7 / 52 | 0 / 0 | 188 |
| G3_interleave | 7 / 52 | 0 / 0 | 188 |

Stress suite, primary ratio baseline/optimized (`results/t4_guard_v3/stress/*/summary.md`):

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

All optimized, baseline and ablation stress runs in this table were exact (1.000). On the stress traces G3_interleave
is slower than A_auto on `short` (0.74x vs 1.40x) and `irregular` (1.12x vs 3.66x); the stress suite is not scored.

**Exactness evidence for G3_interleave.** Practice: exact 1.000 for every variant in all 3 trials (18 stored trials,
strict audit rc 0). Stress: 10/10 traces exact. Official Qwen canary, float16: optimized and ablation
`[16, 13, 220, 16]`, MATCH (run once per session on `f7b3008`, defaults were A_auto then; the canary is a single
request, so it does not exercise batched decode).

**Negative results.**
- Guard off (B_none, 25 Dec rerun of `deb63d7`): 40.00/40 on practice, but stress `overload24` optimized was inexact
  (0.958; request q13 diverged at token index 13). `results/t4_rerun_hardened/stress_t4/hedge_none/`.
- Chunked rebuild (G1_chunked = rolling checkpoint + `rebuild_budget=2` + `defer_prefill_on_rebuild=1`), earlier T4 run
  of 25 Dec 2026 (`results/t4_guard_v2_partial/`): Pressure gap 428 -> 2767 ms (0.15x, 1.55/20), worse than A_auto
  (437 -> 1900 ms, 2.30/20) and G1_rolling (413 -> 907 ms, 4.55/20) in the same run. Burst 8911 -> 3841 ms (20.00/20).
- G2_hybrid fixed Pressure (333 ms) but lost Burst (8400 -> 5963 ms, 14.09/20), because the oldest 4 decoding requests
  always ran B=1, including in bursts.

### Historical: T4 rerun of the hardened engine (25 Dec 2026, commit deb63d7)

| config | Burst p95 TTFT base -> opt | Burst pts | Pressure p95 gap base -> opt | Pressure pts | practice exact min | strict audit | stress suite, optimized exact |
|---|---|---:|---|---:|---:|---|---|
| A_auto (defaults then, guard on) | 8587 -> 4396 ms (1.95x) | 19.53/20 | 430 -> 2190 ms (0.20x) | 1.96/20 | 1.000 | rc 0 | 10/10 traces |
| B_none (guard off, `TWOCLOCKS_HEDGE=none`) | 8518 -> 2897 ms (2.94x) | 20.00/20 | 428 -> 137 ms (3.11x) | 20.00/20 | 1.000 | rc 0 | **9/10 traces** (overload24 optimized 0.958, request q13) |
| C_overlap (`TWOCLOCKS_OVERLAP=1`, guard on) | 8500 -> 4410 ms (1.93x) | 19.28/20 | 416 -> 2261 ms (0.18x) | 1.84/20 | 1.000 | rc 0 | 10/10 traces |

Projected: A_auto 21.49/40, B_none 40.00/40, C_overlap 21.12/40. Files: `results/t4_rerun_hardened/`,
canonical copy of A_auto in `results/historical_t4_A_auto_deb63d7/`.

**Limits.** Batched decode is not bitwise identical to one-request decode on this T4 (calibration in the 25 Dec rerun:
"batched decode bitwise on this device: False"). Requests on the batched path are protected by the near-tie guard;
exact streams run B=1 on exact K/V. Exactness on the hidden judge traces is backed only by the practice traces, the
stress traces and the canary; it is empirical, not proven. The adaptive pin/release rule depends on observed admission
patterns (queue, active count, tokens emitted), so a hidden trace with a different arrival pattern can pin or release
differently; the guard still applies to released requests. The stored `results/practice.json` is the final T4
reproduce of the submitted commit via the README command (26 Dec 2026, 36.32/40 practice).

### Historical: T4 practice results of the engine at cbd4308 (12 Dec 2026)

Burst p95 TTFT 7,591 -> 2,884 ms (2.63x); Pressure p95 worst steady gap 313.52 -> 158.36 ms (1.98x); exact 1.000;
projected 39.80/40. Files: [`results/historical_t4_cbd4308/`](results/historical_t4_cbd4308/). Historical for this
branch: that engine had no lean decode, no guard, and committed ablation tokens late.

## Hardening checks on CPU (not the official T4)

- Stress suite, 10 traces inside the official envelope (`python -m twoclocks.stress --device cpu`):
  before the guard, optimized was inexact on 2 traces (overload24, pressure_min); after `hedge=auto`, 10/10 exact,
  but Pressure ratios fell (pressure_mixed 0.41x, pressure_min 0.88x). `results/stress_cpu/{before,after}/summary.md`.
- CPU practice with the guard: Pressure gap 1462 -> 4019 ms. `results/cpu_twoclocks/guard_run/`.

## Historical CPU debug run (7 Dec 2026, cbd4308-era engine)

Intel Xeon 8 vCPU, torch 2.12.0+cpu, transformers 5.15.1, FP16. Medians of 3 trials; exact vs the CPU oracle
(`results/cpu_twoclocks/oracle_cpu_fp16.json`). Files: `results/cpu_twoclocks/run2_threads6/`.

| workload | variant | makespan ms | p95 TTFT ms | p95 worst steady gap ms |
|---|---|---:|---:|---:|
| burst | baseline | 40625 | 32454 | - |
| burst | optimized | 17014 | 14259 | - |
| pressure | baseline | 59136 | 54509 | 1486 |
| pressure | optimized | 49033 | 31204 | 944 |

## Canonical final T4 reproduction (26 Dec 2026, a8a6a23)

The final run (no experimental environment flags) is stored in [results/practice_summary.md](results/practice_summary.md) and [results/practice.json](results/practice.json). Medians of three trials, exact fraction is the minimum across trials.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11605 | 8266 | n/a | 3145 |
| burst | optimized | 1.000 | 6754 | 3645 | n/a | 3165 |
| burst | ablation | 1.000 | 9768 | 6575 | n/a | 3145 |
| pressure | baseline | 1.000 | 13184 | 11822 | 386 | 3161 |
| pressure | optimized | 1.000 | 10444 | 9467 | 237 | 3241 |
| pressure | ablation | 1.000 | 11675 | 10044 | 281 | 3260 |

Projected practice latency points: **36.32/40** (Burst 20.00, Pressure 16.32); no judged result. Use this table and `docs/report_materials_t4_final/` for the report.

## Official kit files

The organiser's participant kit and the stress-test inputs derived from it are not included in this repository, because the kit does not specify redistribution terms. To reproduce the practice run, use the "Drafts on Two Clocks" kit that the organisers sent to participants. Copy the files from the extracted `drafts-on-two-clocks/` folder into this repository's `data/` folder:

| Place at | Source |
|---|---|
| `data/public-workloads.json` | `public-workloads.json` from the participant kit |
| `data/adapter-canary.json` | `adapter-canary.json` from the participant kit |
| `data/public-inputs.json` | Generate with `python -m twoclocks.workloads`, or run the kit's `python benchmark/prepare_inputs.py --out public-inputs.json` and copy the output here |
| `data/public-oracle.json` | The Qwen canary file `public-oracle.json` supplied separately by the organisers on 21 Dec 2026; needed only for `scripts/check_public_canary.py` |

From the root of a cloned repository, for example:

    cp /path/to/drafts-on-two-clocks/public-workloads.json /path/to/drafts-on-two-clocks/adapter-canary.json data/
    python -m twoclocks.workloads

These files are ignored by git. The stress suite regenerates its `traces.json` files from `data/public-inputs.json`. Tests that need the kit files are skipped when those files are absent. The engine and the judge adapter do not need them. In Colab, upload the kit files to `/content/` before selecting Runtime -> Run all.

## Reproduce

First add the files described in [Official kit files](#official-kit-files).

Official practice command (Colab T4, writes `results/practice.json`). With no `TWOCLOCKS_*` variables set it runs
the submission defaults (G3_interleave), the config stored in `results/practice.json`:

    pip uninstall -y torchaudio && pip install -r requirements-t4.txt   # pinned torch 2.12.0+cu126, transformers 5.15.1
    python -m twoclocks.practice --out results/practice.json            # baseline, optimized, ablation x burst, pressure x 3
    python -m twoclocks.oracle --out results/oracle_t4_fp16.json        # independent oracle (each request alone)
    python -m twoclocks.metrics results/practice.json --oracle results/oracle_t4_fp16.json
    python scripts/audit_practice.py --out results/strict_audit.json    # strict, model-free evidence audit

In Colab, open [`notebooks/colab_final_reproduce_t4.ipynb`](https://colab.research.google.com/github/adityashankarv/iicpc-two-clocks-submission/blob/main/notebooks/colab_final_reproduce_t4.ipynb),
select a T4 GPU runtime and choose Runtime -> Run all. It clones this repository's `main` branch and runs the checks above. Upload the official kit files to `/content/` before running it. Keep saved benchmark results unchanged until a new run passes all checks.

Tests (CPU, tiny random Qwen2, no model downloads; install CPU PyTorch if not already present):

    pip install torch==2.12.0+cpu --index-url https://download.pytorch.org/whl/cpu

    pip install -r requirements.txt -r requirements-dev.txt
    python -m pytest -q tests

`data/public-inputs.json` is the tokenized public workload.

## Layout

    submission.py            judge adapter (make_engine: optimized / ablation)
    twoclocks/engine.py      ReferenceEngine (baseline) and TwoClockEngine (batched decode + prefix cache + guard)
    twoclocks/runner.py      model execution: prefill_chunk, decode_one, decode_batch, decode_lean, calibration
    twoclocks/practice.py    practice driver: warmup, arrivals, Pressure trigger, timestamps, practice.json
    twoclocks/oracle.py      independent oracle (each request alone, 128-token chunks)
    twoclocks/metrics.py     official metric definitions, guards and projected points
    twoclocks/stress.py      stress suite inside the official envelope
    twoclocks/workloads.py   tokenizes the public workloads
    scripts/audit_practice.py strict evidence audit of stored practice results
    tests/                   engine, scoring, callback-timing and audit tests
    report.pdf               project report
    data/                    SOURCES.md and background datasets; official kit files go here (not committed)
    results/                 practice.json (+ summaries, counters, strict_audit.json) = G3_interleave, final T4 reproduce (26 Dec);
                             t4_guard_v3/ (5 configs, stress/, comparison, notebook log); t4_guard_v2_partial/ (incl. G1_chunked);
                             t4_rerun_hardened/ (deb63d7 rerun, stress_t4/, rerun figures);
                             historical_t4_A_auto_deb63d7/; historical_t4_cbd4308/;
                             stress_cpu/, cpu_twoclocks/
    docs/                    OFFICIAL_SPEC, DECISION, T4_RERUN_RECIPE,
                             REPORT_PACK (evidence only), LIVE_CHECK_PREP, report_materials_t4_final/ (canonical plots, tables)
    notebooks/               colab_two_clocks_t4.ipynb (the 12 Dec T4 run), colab_two_clocks_t4_hardened.ipynb (T4 rerun, run 25 Dec 2026),
                             colab_guard_v2_t4.ipynb (guard-v3 comparison, run 25 Dec 2026), colab_final_reproduce_t4.ipynb (final reproduce, run 26 Dec 2026)

Background only, not part of the submission: the earlier llama.cpp speculative-decoding study (`src/specbench/`,
`configs/`, `results/cpu_*`, `scripts/*.sh`, `notebooks/colab_t4.ipynb`). See
[`docs/BACKGROUND_specbench_README.md`](docs/BACKGROUND_specbench_README.md).

## Not run (optional)

- Speculative decoding with Qwen2.5-0.5B (optional in the kit). Adaptive chunk sizing.

## Credits

PyTorch and Hugging Face Transformers (Qwen2 model code, SDPA attention). Qwen2.5 weights (Apache-2.0) are
downloaded at run time. Public workloads, canary and spec are from the IICPC participant kit. All code in this
repo was written during the hackathon, with AI coding assistance (Grok Bot, Claude, Codex) under my direction.
See the Contributions section of [report.pdf](report.pdf).
