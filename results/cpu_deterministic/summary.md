# Results: cpu_deterministic

- Hardware: Intel(R) Xeon(R) Processor, 8 threads visible, 15.6 GiB RAM, GPU: none
- llama.cpp commit: `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737`; threads: 6; extra server args: none
- Eval: 60 prompts from `data/eval_set.jsonl` (sha256 `fcb722fa00f413b0…`), greedy, seed 1234, max_tokens 256
- Started (UTC): 2026-12-06T09:16:02+00:00; load avg before [11.3095703125, 8.28369140625, 7.07958984375], after [7.37890625, 7.38671875, 7.50634765625]

| config | target | draft | decode tok/s | e2e tok/s | speedup (decode / e2e) | p50 latency (ms) | p99 latency (ms) | draft acceptance | exact match vs baseline | GSM8K acc |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_norepack | qwen2.5-1.5b-instruct-q8_0.gguf | - | 18.6 | 17.3 | 1.00x / 1.00x | 10967 | 31330 | n/a | 100.0% | 62.5% (n=40) |
| spec_draft_norepack | qwen2.5-1.5b-instruct-q8_0.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 22.6 | 19.8 | 1.22x / 1.15x | 9984 | 25181 | 72.4% | 81.7% | 62.5% (n=40) |
| baseline_norepack_rerun | qwen2.5-1.5b-instruct-q8_0.gguf | - | 18.9 | 17.6 | 1.02x / 1.02x | 11538 | 25664 | n/a | 100.0% | 62.5% (n=40) |

decode tok/s = sum(generated tokens) / sum(server decode time); e2e tok/s = sum(completion tokens) / sum(client wall time incl. prompt processing + HTTP).
Latency = client wall time per request (non-streaming). p99 over this few requests is close to the max; treat it as a tail indicator only.

- `spec_draft_norepack` outputs differing from baseline (11): gsm8k-0094, gsm8k-0132, gsm8k-0552, gsm8k-0619, gsm8k-0991, gsm8k-0996, gsm8k-1139, gsm8k-1261, humaneval-19, humaneval-116, humaneval-127; mean prefix agreement 0.956

Pairwise exact-match rate of output text (rows vs columns); the baseline-vs-rerun cell is the noise floor:

| | baseline_norepack | spec_draft_norepack | baseline_norepack_rerun |
| --- | ---: | ---: | ---: |
| baseline_norepack | 100.0% | 81.7% | 100.0% |
| spec_draft_norepack | 81.7% | 100.0% | 81.7% |
| baseline_norepack_rerun | 100.0% | 81.7% | 100.0% |

