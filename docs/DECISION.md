# Track decision

## Current (7 Dec 2026): Algorithmic Inference & LLM Theory track, problem "Drafts on Two Clocks"

This entry moved to the official **Algorithmic Inference & LLM Theory** track problem
**"Drafts on Two Clocks"** on 7 Dec 2026. The official problem
statement and scoring rules come from the organiser's participant kit, which is not included in this repository. A summary with exact metric definitions is in
[`docs/OFFICIAL_SPEC.md`](OFFICIAL_SPEC.md).

What the official problem fixes:
- Scored on one Colab **T4**, with Qwen/Qwen2.5-1.5B **base** in FP16 on HF Transformers 5.15.1 and
  PyTorch 2.12.0+cu126. Qwen2.5-0.5B is an *optional* draft.
- The deliverable is a `make_engine(context, variant)` adapter in `submission.py` with `optimized` and
  `ablation` variants. It streams token IDs that must exactly match the target's greedy output (30 points).
- Latency score: **Burst p95 TTFT** (20 points) and **Streaming-Pressure p95 worst steady-stream gap** (20
  points), each against the judge's reference baseline. A trace scores only if every output is exact and
  the makespan/TTFT guards pass.
- `results/practice.json` must be measured on a T4. The 3-5 page report is [`report.pdf`](../report.pdf).

What this repo builds for it (`twoclocks/`, `submission.py`):
- **Baseline** (`ReferenceEngine`): the reference engine as specified.
- **Optimized** (`TwoClockEngine`) keeps the reference's step shape and its 128-token prefill chunk
  boundaries, so prefill numerics match the oracle. It adds:
  1. **Batched decode**: all decoding streams advance in one target forward, with per-request KV and
     per-request attention. This is the identified mechanism.
  2. **Chunk-aligned prefix cache**: prompts or prefixes already seen in the replay skip prefill. It
     reuses only at the oracle's chunk boundaries, so the reuse is exact.
- **Ablation**: the optimized engine with batched decode turned off (one forward per decoding request).

Why not speculative decoding with the 0.5B draft (the original brief): the kit makes the draft optional.
The Pressure metric is the *worst* gap between consecutive tokens. Bursts of verified tokens do not shrink
that gap, and verification forwards add work to the step that sets it. A (k+1)-token verify forward also
uses a different kernel shape from the oracle's 1-token decode, which risks argmax flips. Speculation stays
a possible follow-up (NOT RUN).

The earlier llama.cpp speculative-decoding study (`src/specbench/`, `results/cpu_*`, `configs/`) stays in the
repo as background only. It is not part of the submission path.

Constraints followed: all code written fresh during the hackathon, solo. Libraries: PyTorch, Transformers
(model code and SDPA).

## Superseded (6 Dec 2026): inference speedup, then aimed at the GPU Optimisation & Inference track

The first plan was the Assessment track. Aditya then picked an inference-speedup project
aimed at a "GPU Optimisation & Inference" track: llama.cpp speculative decoding of Qwen2.5-1.5B-Instruct with a
0.5B draft, measured on generic metrics (tokens/s, p50/p99 latency, exact match, GSM8K). The official problem
statement had not been read at that time. That framing is replaced by the section above.

## 17 Dec 2026: hardening for the 8 hidden judge traces (stress suite, CPU)

A local stress suite (`twoclocks/stress.py`, 10 traces inside the official envelope) found that **batched decode
can flip tokens** against the one-request oracle on CPU FP16. Two flips occurred: `overload24` q21 and
`pressure_min` q1. On the public pair the T4 runs were 1.000 exact at `cbd4308`.

Change added: a **near-tie guard** (`hedge=auto`, `submission.py`).
- Once per process it calibrates whether batched decode is bitwise equal to one-request decode on this device
  (`Runner.batch_is_bitwise`). If it is, the guard is off and the engine is the `cbd4308` algorithm plus lean decode.
- Otherwise, a drifted request whose top-2 margin is ≤ max(0.04, 4 ulp) gets its token re-derived exactly: the
  exact post-prompt K/V is replayed one token at a time.
- Result on CPU: 10/10 stress traces exact. But the rebuilds add stalls. On the CPU practice Pressure trace the
  optimized p95 worst gap became 4019 ms vs baseline 1462 ms (0.36x). On stress `pressure_mixed` it was 0.41x and
  on `pressure_min` 0.88x.

**Historical recommendation from 17 Dec 2026 (see `docs/T4_RERUN_RECIPE.md`); the submitted default is G3_interleave:** the T4 calibration decides.
- If batched decode is bitwise on the T4, `auto` turns the guard off and there is no cost.
- If it is not bitwise and the T4 practice Pressure gap regresses like it did on CPU, the guard costs more
  latency than the flips it prevents. Flips were rare: 2 of about 1800 decode tokens checked on CPU.
- In that case consider `TWOCLOCKS_HEDGE=none` with the `cbd4308` engine for latency, accepting the rare-flip
  risk.

Other changes: lean decode (same tensor ops as the HF forward with fewer Python wrappers, bitwise-checked on
CPU). A fallback to the stock HF forward if the model is not on the SDPA path, instead of raising. Overlapped
prefill on a second CUDA stream is implemented but off and NOT RUN.
