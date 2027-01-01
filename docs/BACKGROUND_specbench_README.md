> **Background only.** This is the earlier llama.cpp speculative-decoding study (6 Dec 2026), written before the official
> problem statement was read. The entry now targets "Drafts on Two Clocks"; see the top-level README.md. Paths below
> are relative to the repo root.

# specbench: speculative decoding vs plain decoding for a small LLM

IICPC Winter AI Hackathon 2026 entry, aimed at the **GPU Optimisation & Inference** track.
Solo work. The official problem statement has not been read yet, so the
metrics below are generic inference metrics. See [`docs/DECISION.md`](../docs/DECISION.md).

## What and why

Small models are usually memory-bandwidth bound when generating text. **Speculative
decoding** has a small *draft* model propose several tokens. The *target* model then checks
all of them in one batched forward pass. With greedy decoding the target's output should not
change in exact arithmetic, so any speed gain is free. This repo measures whether that holds
in practice:

- **Baseline:** Qwen2.5-1.5B-Instruct (GGUF Q8_0), plain autoregressive greedy decoding.
- **Speedup:** the same target plus Qwen2.5-0.5B-Instruct (GGUF Q8_0) as the draft model,
  drafting up to 8 tokens (llama.cpp `--spec-type draft-simple`).
- **Frozen eval set:** 60 prompts in [`data/eval_set.jsonl`](../data/eval_set.jsonl): 40 GSM8K
  test questions and 20 HumanEval problems, sampled once with seed 1234. Sources and licences
  are in [`data/SOURCES.md`](../data/SOURCES.md).
- **Generation settings:** greedy (temperature 0, top-k 1), seed 1234, at most 256 new tokens,
  one request at a time, prompt cache off.
- **Metrics:**
  - decode tokens/s and end-to-end tokens/s
  - p50/p99 per-request latency, measured as client wall time
  - draft acceptance rate
  - exact-match rate of the output text against the baseline
  - GSM8K accuracy, as a task-quality score

The harness is a short stdlib-only Python client (`src/specbench/`). It starts one
`llama-server` per config and records per-request JSON, then summarises it. In interleaved
mode it keeps all configs loaded and rotates which config goes first on each prompt, so
drift in machine load affects every config equally.

## Results (CPU, measured 6 Dec 2026)

All numbers are **measured** on the machine below. Qwen2.5-1.5B-Instruct Q8_0 target, Qwen2.5-0.5B-Instruct Q8_0
draft (max 8 drafted tokens), llama.cpp b13024, 6 threads, 60 prompts (40 GSM8K + 20 HumanEval), greedy, at most 256 new
tokens. Hardware: Intel Xeon (8 vCPU, AVX-512 + AMX, no GPU), 15.6 GiB RAM, shared cloud VM.

### Headline: two interleaved runs with a noise floor

| run | config | decode tok/s | e2e tok/s | speedup (decode / e2e) | p50 latency | p99 latency | draft acceptance | exact match vs baseline | GSM8K acc (n=40) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu_main_interleaved` (default, repack on) | baseline | 39.6 | 36.4 | 1.00x | 5.59 s | 9.16 s | n/a | 100% (self) | 60.0% |
| | **spec_draft** | **48.4** | **42.7** | **1.22x / 1.17x** | 4.62 s | 8.92 s | 71.9% | 41.7% | 57.5% |
| | baseline_rerun (noise floor) | 37.5 | 34.7 | 0.95x / 0.95x | 5.43 s | 12.56 s | n/a | **43.3%** | 57.5% |
| `cpu_deterministic` (`--no-repack`) | baseline | 18.6 | 17.3 | 1.00x | 10.97 s | 31.33 s | n/a | 100% (self) | 62.5% |
| | **spec_draft** | **22.6** | **19.8** | **1.22x / 1.15x** | 9.98 s | 25.18 s | 72.4% | **81.7%** | **62.5%** |
| | baseline_rerun (noise floor) | 18.9 | 17.6 | 1.02x / 1.02x | 11.54 s | 25.66 s | n/a | **100%** | 62.5% |

Raw data and full tables: [`results/cpu_main_interleaved/`](../results/cpu_main_interleaved/summary.md) and
[`results/cpu_deterministic/`](../results/cpu_deterministic/summary.md). The earliest run (sequential configs, repack on,
`results/cpu_run1_repack_sequential/`) showed 24.2 vs 36.8 decode tok/s (**1.52x**), but the box was running other
work at the same time (load average about 10 on 8 vCPUs) and the configs ran one after another, so machine drift is mixed
into that ratio. Treat it as an early result, not the headline.

**Reading the numbers.** The speedup is about **1.2x decode throughput** and about 1.15x end to end. Median latency
drops about 10-17% (repack on: 5.59 to 4.62 s); p99 changes are dominated by one or two long requests among 60 and are not
statistically meaningful. Acceptance of drafted tokens is about 72%.

### Quality match and the determinism finding

The greedy baseline is **not run-to-run deterministic on this CPU with default settings.** Running the *same* config
twice gives identical text for only **43.3%** of prompts. llama.cpp's repacked CPU kernels combine floating-point sums in a
thread-timing-dependent order. When two tokens are nearly tied, the arg-max flips, and the text diverges from that point
(mean prefix agreement between two baseline runs is 0.63). So with repack on, speculative decoding's 41.7% exact match is
**indistinguishable from the 43.3% noise floor**: it is no worse than re-running the baseline. Task accuracy is also
within noise (GSM8K 57.5-60.0%, n=40, one prompt = 2.5 points).

With `--no-repack` (about 2x slower in absolute terms) the baseline **is** bit-reproducible: baseline vs rerun matches on
**100%** of 60 prompts (the 60-prompt run; an earlier 2-prompt x 3-repeat check agreed). Under that setting speculative
decoding matches the baseline on **81.7%** of prompts (49/60; mean prefix agreement 0.956) with identical GSM8K accuracy
(62.5%). The remaining 18% differ because the target verifies several drafted tokens in one batched pass, which sums in a
different order than one-token-at-a-time decoding; on near-ties the arg-max differs. This is a numerical effect, not a
logic error (in exact arithmetic the two are identical), but it means the speedup is **not bit-exact** in float.
HumanEval pass@1 was **NOT RUN** (generated code is never executed here).

### What was tried to fix determinism

| setting (2 prompts x 3 repeats, 60 tokens, quick check) | baseline repeats identical? |
| --- | --- |
| default (repack on), 6 threads | no |
| default, 1 thread | yes (but ~4x slower) |
| flash-attn off, 6 threads | no |
| `--no-repack`, 6 threads | yes |

### Dev-set sweep (10 prompts, tuning only, not a result)

`results/dev_sweep/` compared draft length (4/8/16), repack on/off and a 3B Q4_K_M target. Draft length 8 gave the best speedup of the three (sequential runs on a busy box, so directional only), so it
is the default. A 3B Q4_K_M target was slower than the 1.5B Q8_0 baseline (17.5 vs 23.0 decode tok/s with repack off), so the 1.5B target was kept. n=10.

## Reproduce from a clean checkout

You need Linux or macOS, `git`, `cmake`, a C/C++ compiler (`gcc`/`g++` or `clang`), `curl`,
Python ≥ 3.10 (stdlib only, no pip installs), about 3 GB of disk for the models, and about
8 GB of RAM for the interleaved run.

```bash
git clone <this repo> specbench && cd specbench
bash scripts/build_llamacpp.sh        # pinned llama.cpp b13024 (2ed8d09); builds llama-server, ~2 min on 8 cores
bash scripts/download_models.sh       # Qwen2.5 1.5B/0.5B Q8_0 GGUF from the official Qwen HF repos, sha256-checked
python3 -m unittest discover -s tests # scoring/percentile unit tests

# smoke test: first 3 prompts, about 1 minute (a pipeline check only; 3 prompts say nothing about speed)
RUN_ID=smoke LIMIT=3 bash scripts/run_benchmark.sh

# the repack-on CPU run (60 prompts x 3 configs, interleaved, about 45 min on 8 vCPUs)
RUN_ID=cpu_main_interleaved INTERLEAVE=1 THREADS=6 \
  CONFIGS="configs/baseline.json configs/spec_draft.json configs/baseline_rerun.json" \
  bash scripts/run_benchmark.sh

# deterministic setting: weight repacking off (slower, but bit-stable baseline; about 60 min)
RUN_ID=cpu_deterministic INTERLEAVE=1 THREADS=6 \
  CONFIGS="configs/deterministic/baseline_norepack.json configs/deterministic/spec_draft_norepack.json configs/deterministic/baseline_norepack_rerun.json" \
  bash scripts/run_benchmark.sh
```

Each run writes `results/<RUN_ID>/`:

- `raw_<config>.jsonl`: one line per request, with the output text, token counts, server
  timings and draft counts
- `summary.csv`, `summary.json` and `summary.md`: the table above
- `meta.json`: hardware, llama.cpp commit, model and eval-set SHA-256, thread count and load
  average
- `logs/`: the server logs

To regenerate a summary from existing raw files, run
`PYTHONPATH=src python3 -m specbench.report results/<RUN_ID>`.

Environment overrides:

- `MODELS_DIR`: where the weights live
- `LLAMA_CPP_DIR` or `LLAMA_SERVER`: an existing llama.cpp build
- `THREADS`: thread count
- `LIMIT`: run only the first N prompts
- `INTERLEAVE=1`: interleaved mode
- Extra arguments to `run_benchmark.sh` go straight to `llama-server`; for example,
  `-ngl 99 -ngld 99` offloads to a GPU.

**GPU (Colab T4):** [`notebooks/colab_t4.ipynb`](../notebooks/colab_t4.ipynb) builds the same
pinned llama.cpp with CUDA (sm_75) and runs the same configs with full offload. **NOT RUN.**
There are no GPU numbers yet.

The eval set can be rebuilt with `python3 scripts/make_eval_set.py`. The script checks the
source file hashes and reproduces the committed file byte for byte. It also writes a
separate 10-prompt `data/dev_set.jsonl`, which was used only for the tuning sweep.

The steps above (build, download, unit tests, smoke run) were verified on 6 Dec 2026 in a fresh `git clone` of this repo
in a temporary directory.

## Layout

```
configs/            baseline.json, spec_draft.json, baseline_rerun.json (main run); deterministic/ (repack off);
                    spec_ngram.json (optional draft-free n-gram config, not in the main run); sweep/ (dev-set sweep)
data/               eval_set.jsonl (frozen, 60), dev_set.jsonl (10, tuning only), SOURCES.md
docs/DECISION.md    track choice and constraints
notebooks/          colab_t4.ipynb (GPU run, NOT RUN)
results/            one folder per run: raw JSONL, summary.{md,csv,json}, meta.json, logs
scripts/            build_llamacpp.sh, download_models.sh, make_eval_set.py, run_benchmark.sh
src/specbench/      bench.py (runner), server.py (llama-server wrapper), report.py (aggregation), scoring.py
tests/              unit tests for scoring and percentiles
```

## Caveats

- **Small sample and noisy VM.** 60 prompts, one run per config. The box is a shared cloud VM; load average was 7-11 during
  the main runs (interleaving is there to spread that evenly, but it cannot remove it). Absolute tok/s differs between the
  two headline runs (39.6 vs 18.6) for that reason and because `--no-repack` is slower; compare only within a run.
- **p99 over 60 requests is essentially the max.** It is shown because it was asked for, not because it is a stable estimate.
- **Not bit-exact.** Even under the deterministic setting, spec decoding matched the baseline on 81.7% of prompts, not
  100%. Accuracy on GSM8K was unchanged, but n=40 can only see differences of a few points.
- **Greedy arithmetic.** The hardware-specific repack behaviour is specific to this CPU/llama.cpp build; other machines may
  differ.
- **Max 256 new tokens**, so some outputs are truncated (identically in all configs).
- **HumanEval pass@1: NOT RUN.** **Colab T4 / GPU numbers: NOT RUN.** **Draft-free n-gram spec decoding at scale:** only
  a 4-prompt smoke test (about 1.0x, 6% acceptance); no reported run.
- Latency is non-streaming client wall time; time-to-first-token was not measured.
- The official problem statement and scoring metric are not read yet; this report uses generic metrics.

## Credits and licences

- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): inference engine. It is fetched
  and built by script and is not vendored.
- [Qwen2.5-Instruct GGUF](https://huggingface.co/Qwen) weights (Apache-2.0): downloaded by
  script and not committed.
- [GSM8K](https://github.com/openai/grade-school-math) and
  [HumanEval](https://github.com/openai/human-eval) (MIT): the eval prompts.

All code in this repository was written during the hackathon, starting 6 Dec 2026.
