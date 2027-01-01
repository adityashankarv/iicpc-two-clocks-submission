# Results: cpu_run1_repack_sequential

- Hardware: Intel(R) Xeon(R) Processor, 8 threads visible, 15.6 GiB RAM, GPU: none
- llama.cpp commit: `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737`; threads: 8; extra server args: none
- Eval: 60 prompts from `data/eval_set.jsonl` (sha256 `fcb722fa00f413b0…`), greedy, seed 1234, max_tokens 256
- Started (UTC): 2026-12-06T07:20:58+00:00; load avg before [2.931640625, 2.55908203125, 2.14697265625], after [9.91259765625, 10.39208984375, 8.33203125]

| config | target | draft | decode tok/s | e2e tok/s | speedup (decode / e2e) | p50 latency (ms) | p99 latency (ms) | draft acceptance | exact match vs baseline | GSM8K acc |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | qwen2.5-1.5b-instruct-q8_0.gguf | - | 24.2 | 23.0 | 1.00x / 1.00x | 7729 | 24831 | n/a | 100.0% | 55.0% (n=40) |
| spec_draft | qwen2.5-1.5b-instruct-q8_0.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 36.8 | 34.4 | 1.52x / 1.50x | 4912 | 17355 | 72.7% | 35.0% | 60.0% (n=40) |
| baseline_rerun | qwen2.5-1.5b-instruct-q8_0.gguf | - | 24.8 | 23.7 | 1.02x / 1.03x | 6376 | 24397 | n/a | 41.7% | 62.5% (n=40) |

decode tok/s = sum(generated tokens) / sum(server decode time); e2e tok/s = sum(completion tokens) / sum(client wall time incl. prompt processing + HTTP).
Latency = client wall time per request (non-streaming). p99 over this few requests is close to the max; treat it as a tail indicator only.

- `spec_draft` outputs differing from baseline (39): gsm8k-0015, gsm8k-0029, gsm8k-0032, gsm8k-0035, gsm8k-0063, gsm8k-0071, gsm8k-0094, gsm8k-0129, gsm8k-0171, gsm8k-0182, gsm8k-0186, gsm8k-0201, gsm8k-0234, gsm8k-0304, gsm8k-0374, gsm8k-0484, gsm8k-0552, gsm8k-0619, gsm8k-0902, gsm8k-0954, gsm8k-0985, gsm8k-0991, gsm8k-0996, gsm8k-1054, gsm8k-1108, gsm8k-1139, gsm8k-1192, gsm8k-1261, gsm8k-1276, humaneval-4, humaneval-18, humaneval-41, humaneval-51, humaneval-68, humaneval-90, humaneval-96, humaneval-116, humaneval-121, humaneval-150; mean prefix agreement 0.567
- `baseline_rerun` outputs differing from baseline (35): gsm8k-0015, gsm8k-0035, gsm8k-0063, gsm8k-0071, gsm8k-0094, gsm8k-0129, gsm8k-0171, gsm8k-0186, gsm8k-0201, gsm8k-0234, gsm8k-0304, gsm8k-0374, gsm8k-0484, gsm8k-0552, gsm8k-0726, gsm8k-0902, gsm8k-0954, gsm8k-0985, gsm8k-0991, gsm8k-0996, gsm8k-1054, gsm8k-1108, gsm8k-1139, gsm8k-1192, gsm8k-1261, gsm8k-1276, humaneval-4, humaneval-19, humaneval-36, humaneval-41, humaneval-90, humaneval-116, humaneval-127, humaneval-130, humaneval-150; mean prefix agreement 0.573

Pairwise exact-match rate of output text (rows vs columns); the baseline-vs-rerun cell is the noise floor:

| | baseline | spec_draft | baseline_rerun |
| --- | ---: | ---: | ---: |
| baseline | 100.0% | 35.0% | 41.7% |
| spec_draft | 35.0% | 100.0% | 40.0% |
| baseline_rerun | 41.7% | 40.0% | 100.0% |

