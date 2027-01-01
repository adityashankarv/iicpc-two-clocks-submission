# Official spec summary: "Drafts on Two Clocks" (Algorithmic Inference & LLM Theory track)

Summary written 7 Dec 2026 from the participant kit. The kit is organiser material and is not included in this repository.

Kit files: `problem-statement.md/.pdf`, `evaluation.md/.pdf`, `submission.py` (adapter stub), `public-workloads.json`,
`adapter-canary.json`, `colab.ipynb`, `benchmark/prepare_inputs.py`, `benchmark/setup_t4.py`,
`benchmark/requirements.txt` (`transformers==5.15.1`), `benchmark/requirements-t4.txt` (torch 2.12.0+cu126,
torchvision 0.27.0+cu126). **No judge harness or driver is supplied**: teams write their own practice driver,
baseline and engine.

## Task
Build an engine that takes tokenized requests as they arrive and streams committed token IDs. Greedy target
output is the correctness contract. Two clocks: time to first token (TTFT) for newcomers and the inter-token gap
for running streams.

## Runtime
- Scored: one Colab **T4**, Qwen/Qwen2.5-1.5B **base** (rev `8faed761d45a263340a0528343f099c05c9a4323`) in **FP16**,
  HF Transformers 5.15.1, PyTorch 2.12.0+cu126, SDPA attention. Optional draft: Qwen/Qwen2.5-0.5B base
  (rev `060db6499f32faf8b98477b0a26969ef7d8b9987`).
- Load and warmup are not timed. At most 8 active requests; queue the rest. 90 s limit per replay.

## Adapter contract (`submission.py`)
- `make_engine(context, variant)` with variant `"optimized"` or `"ablation"` returns a fresh object with
  `step(arrivals, emit)`. `context.target` (FP16 Qwen2ForCausalLM, eval, cuda), `context.device` ("cuda"),
  `context.eos_id`, `context.max_active` (8).
- Request = `request_id`, `arrival_ms`, `prompt_ids` (1-768 IDs), `output_tokens` (1-64).
- Emit exactly `output_tokens` tokens per request, ignoring EOS. At most 8 commits per request per `step`.
  Emit as soon as the token is host-ready, synchronously, with a Python int.
- The output must equal the oracle's per-position argmax, with ties going to the lowest ID.
- Forbidden: buffering output, keying on request IDs, reading future arrivals, reusing state across trials.
  Prefix reuse within one replay is allowed. Queue, KV and prefix cache start empty on each `make_engine`.

## Reference baseline (= judge baseline = oracle chunking)
FIFO admission up to 8. Each step: decode one token for each decoding request in admission order, then run
one 128-token prefill chunk for the oldest request still in prefill. One request per forward. The first token
comes from the final prefill chunk's logits. The oracle runs each request alone with 128-token chunks and
greedy argmax.

## Practice driver rules
- Warmup: two requests at t=0, 32x token 17 and 160x token 21, three tokens each. Then fresh engine, host
  monotonic clock.
- Before each step, pass all due arrivals in scheduled order (ties in fixture order). Timestamp each commit
  inside the callback. Sleep until the next release if no work remains. Stop when every budget is complete.
- Pressure: the trigger is the first commit of a 4th token by any steady stream. Delayed requests are released
  at trigger + offset.
- Three trials per variant per workload: baseline, optimized, ablation. Check tokens against the baseline.

## Public traces (`public-workloads.json`)
- **A Burst:** 12 requests, 24 output tokens each, released at 0/80/160/240 ms, prompts of 128/256/512 tokens.
- **B Pressure:** 4 steady streams at t=0 (128 prompt, 48 output). Two 768-token prompts (16 output) at each of
  +0, +40, +100, +160 ms after the trigger.
- Prompts are rotated record lists tokenized without special tokens, repeated or truncated to length. Topics
  repeat, so some prompts are identical or are prefixes of others.

## Metrics (exact definitions)
- Nearest-rank p95 = value at 1-based index `ceil(0.95*n)`, i.e. the maximum for n <= 19.
- **Burst primary:** p95 over all requests of (first commit time - scheduled release time).
- **Pressure primary:** for each of the 4 steady streams, the largest gap between consecutive commits. Take
  nearest-rank p95 of those 4 maxima, which is the maximum.
- **Makespan:** last commit - earliest scheduled arrival.
- Per trace: median of each metric over 3 runs.
- **Exact (30 pts):** per trace, the fraction of requests matching the oracle exactly. Take the minimum over the
  3 optimized runs and average the 8 traces. A crash, timeout or callback violation scores 0 for that trace.
- **Latency eligibility:** all requests exact in all 3 optimized runs, AND median makespan <= 1.25x baseline.
  Pressure also requires median p95 TTFT (all requests) <= 1.25x baseline.
- **Points per eligible trace:** `20 * min(1, B / (2 * max(0.001, T)))`, with B = baseline median and
  T = optimized median. Averaged over the 4 traces of each family, 20 points max per family. A 2x improvement
  earns full points. Baseline parity earns 10.
- Totals: 70 numerical (30 exact + 20 Burst + 20 Pressure), 20 report/evidence, 10 live check.
  Hidden suite: 4 Burst + 4 Pressure traces within the envelope (1-24 requests, prompts 1-768, outputs 1-64,
  releases 0-5000 ms, shared or repeated prefixes possible).

## Deliverables
- Public GitHub repo (**needs Aditya's explicit yes**) with `README.md` (one command reproducing
  `results/practice.json`), `submission.py`, `requirements.txt`, `report.pdf` (3-5 pages, hand-typed by the team),
  and `results/practice.json` **measured on a Colab T4**.
- practice.json: `environment` {gpu, torch, transformers, target_revision}. `workloads.{burst,pressure}.{baseline,
  optimized,ablation}.trials[3]`. Each trial has `peak_allocated_mib` plus `token_ids`, `scheduled_arrival_ms` and
  `commit_ms`, each keyed by request ID, with times in ms from replay start.
- The report must give exact fraction and makespan (both workloads), Burst p95 TTFT, Pressure p95 TTFT and p95
  worst gap, and peak allocated GPU MiB (reset after warmup).
