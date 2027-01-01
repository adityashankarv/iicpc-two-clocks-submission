# Results: cpu_main_interleaved

- Hardware: Intel(R) Xeon(R) Processor, 8 threads visible, 15.6 GiB RAM, GPU: none
- llama.cpp commit: `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737`; threads: 6; extra server args: none
- Eval: 60 prompts from `data/eval_set.jsonl` (sha256 `fcb722fa00f413b0…`), greedy, seed 1234, max_tokens 256
- Started (UTC): 2026-12-06T08:35:43+00:00; load avg before [1.0537109375, 3.61181640625, 5.49658203125], after [8.45654296875, 7.5341796875, 6.81591796875]

| config | target | draft | decode tok/s | e2e tok/s | speedup (decode / e2e) | p50 latency (ms) | p99 latency (ms) | draft acceptance | exact match vs baseline | GSM8K acc |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | qwen2.5-1.5b-instruct-q8_0.gguf | - | 39.6 | 36.4 | 1.00x / 1.00x | 5589 | 9164 | n/a | 100.0% | 60.0% (n=40) |
| spec_draft | qwen2.5-1.5b-instruct-q8_0.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 48.4 | 42.7 | 1.22x / 1.17x | 4619 | 8915 | 71.9% | 41.7% | 57.5% (n=40) |
| baseline_rerun | qwen2.5-1.5b-instruct-q8_0.gguf | - | 37.5 | 34.7 | 0.95x / 0.95x | 5430 | 12563 | n/a | 43.3% | 57.5% (n=40) |

decode tok/s = sum(generated tokens) / sum(server decode time); e2e tok/s = sum(completion tokens) / sum(client wall time incl. prompt processing + HTTP).
Latency = client wall time per request (non-streaming). p99 over this few requests is close to the max; treat it as a tail indicator only.

- `spec_draft` outputs differing from baseline (35): gsm8k-0015, gsm8k-0029, gsm8k-0035, gsm8k-0063, gsm8k-0094, gsm8k-0129, gsm8k-0132, gsm8k-0171, gsm8k-0185, gsm8k-0201, gsm8k-0234, gsm8k-0304, gsm8k-0484, gsm8k-0552, gsm8k-0619, gsm8k-0726, gsm8k-0902, gsm8k-0949, gsm8k-0954, gsm8k-0985, gsm8k-0991, gsm8k-0996, gsm8k-1030, gsm8k-1054, gsm8k-1108, gsm8k-1185, gsm8k-1192, gsm8k-1261, gsm8k-1276, humaneval-4, humaneval-18, humaneval-63, humaneval-116, humaneval-127, humaneval-150; mean prefix agreement 0.605
- `baseline_rerun` outputs differing from baseline (34): gsm8k-0015, gsm8k-0029, gsm8k-0032, gsm8k-0035, gsm8k-0063, gsm8k-0094, gsm8k-0129, gsm8k-0171, gsm8k-0185, gsm8k-0186, gsm8k-0201, gsm8k-0234, gsm8k-0239, gsm8k-0304, gsm8k-0374, gsm8k-0484, gsm8k-0619, gsm8k-0726, gsm8k-0902, gsm8k-0985, gsm8k-0991, gsm8k-0996, gsm8k-1030, gsm8k-1054, gsm8k-1108, gsm8k-1139, gsm8k-1185, gsm8k-1261, humaneval-4, humaneval-19, humaneval-42, humaneval-85, humaneval-116, humaneval-130; mean prefix agreement 0.630

Pairwise exact-match rate of output text (rows vs columns); the baseline-vs-rerun cell is the noise floor:

| | baseline | spec_draft | baseline_rerun |
| --- | ---: | ---: | ---: |
| baseline | 100.0% | 41.7% | 43.3% |
| spec_draft | 41.7% | 100.0% | 38.3% |
| baseline_rerun | 43.3% | 38.3% | 100.0% |

