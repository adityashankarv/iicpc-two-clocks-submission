# Results: dev_sweep

- Hardware: Intel(R) Xeon(R) Processor, 8 threads visible, 15.6 GiB RAM, GPU: none
- llama.cpp commit: `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737`; threads: 6; extra server args: none
- Eval: 10 prompts from `data/dev_set.jsonl` (sha256 `f7b43938313f9cfc…`), greedy, seed 1234, max_tokens 256
- Started (UTC): 2026-12-06T07:56:14+00:00; load avg before [4.595703125, 5.064453125, 6.04345703125], after [7.97021484375, 7.50927734375, 7.04052734375]

| config | target | draft | decode tok/s | e2e tok/s | speedup (decode / e2e) | p50 latency (ms) | p99 latency (ms) | draft acceptance | exact match vs baseline | GSM8K acc |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base15_nr | qwen2.5-1.5b-instruct-q8_0.gguf | - | 23.0 | 21.2 | 1.00x / 1.00x | 9851 | 12430 | n/a | 100.0% | 66.7% (n=6) |
| base15_rp | qwen2.5-1.5b-instruct-q8_0.gguf | - | 45.1 | 42.1 | 1.96x / 1.98x | 4511 | 6296 | n/a | 30.0% | 50.0% (n=6) |
| base3b_nr | qwen2.5-3b-instruct-q4_k_m.gguf | - | 17.5 | 16.5 | 0.76x / 0.78x | 14995 | 15690 | n/a | 0.0% | 16.7% (n=6) |
| base3b_rp | qwen2.5-3b-instruct-q4_k_m.gguf | - | 12.5 | 11.9 | 0.54x / 0.56x | 15622 | 31326 | n/a | 0.0% | 33.3% (n=6) |
| spec15_nr_n16 | qwen2.5-1.5b-instruct-q8_0.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 18.8 | 17.1 | 0.82x / 0.81x | 12607 | 17234 | 55.7% | 70.0% | 66.7% (n=6) |
| spec15_nr_n4 | qwen2.5-1.5b-instruct-q8_0.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 16.1 | 14.7 | 0.70x / 0.69x | 11172 | 38189 | 82.4% | 70.0% | 66.7% (n=6) |
| spec15_nr_n8 | qwen2.5-1.5b-instruct-q8_0.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 22.2 | 19.9 | 0.97x / 0.94x | 11077 | 13918 | 71.8% | 70.0% | 66.7% (n=6) |
| spec15_rp_n4 | qwen2.5-1.5b-instruct-q8_0.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 40.2 | 37.1 | 1.75x / 1.75x | 4796 | 7687 | 80.9% | 40.0% | 66.7% (n=6) |
| spec15_rp_n8 | qwen2.5-1.5b-instruct-q8_0.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 48.5 | 44.8 | 2.11x / 2.11x | 3995 | 6919 | 69.5% | 80.0% | 66.7% (n=6) |
| spec3b_nr_n8 | qwen2.5-3b-instruct-q4_k_m.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 18.0 | 16.7 | 0.79x / 0.79x | 12112 | 23390 | 63.8% | 0.0% | 33.3% (n=6) |
| spec3b_rp_n8 | qwen2.5-3b-instruct-q4_k_m.gguf | qwen2.5-0.5b-instruct-q8_0.gguf | 23.4 | 21.6 | 1.02x / 1.02x | 8966 | 25244 | 63.8% | 0.0% | 33.3% (n=6) |

decode tok/s = sum(generated tokens) / sum(server decode time); e2e tok/s = sum(completion tokens) / sum(client wall time incl. prompt processing + HTTP).
Latency = client wall time per request (non-streaming). p99 over this few requests is close to the max; treat it as a tail indicator only.

- `base15_rp` outputs differing from baseline (7): dev-gsm8k-0059, dev-gsm8k-0164, dev-gsm8k-0313, dev-gsm8k-0734, dev-gsm8k-1176, dev-humaneval-33, dev-humaneval-91; mean prefix agreement 0.519
- `base3b_nr` outputs differing from baseline (10): dev-gsm8k-0059, dev-gsm8k-0164, dev-gsm8k-0313, dev-gsm8k-0459, dev-gsm8k-0734, dev-gsm8k-1176, dev-humaneval-33, dev-humaneval-44, dev-humaneval-91, dev-humaneval-155; mean prefix agreement 0.058
- `base3b_rp` outputs differing from baseline (10): dev-gsm8k-0059, dev-gsm8k-0164, dev-gsm8k-0313, dev-gsm8k-0459, dev-gsm8k-0734, dev-gsm8k-1176, dev-humaneval-33, dev-humaneval-44, dev-humaneval-91, dev-humaneval-155; mean prefix agreement 0.058
- `spec15_nr_n16` outputs differing from baseline (3): dev-gsm8k-0164, dev-gsm8k-0313, dev-gsm8k-1176; mean prefix agreement 0.914
- `spec15_nr_n4` outputs differing from baseline (3): dev-gsm8k-0164, dev-gsm8k-0313, dev-gsm8k-1176; mean prefix agreement 0.914
- `spec15_nr_n8` outputs differing from baseline (3): dev-gsm8k-0164, dev-gsm8k-0313, dev-gsm8k-1176; mean prefix agreement 0.914
- `spec15_rp_n4` outputs differing from baseline (6): dev-gsm8k-0059, dev-gsm8k-0313, dev-gsm8k-0734, dev-gsm8k-1176, dev-humaneval-33, dev-humaneval-91; mean prefix agreement 0.595
- `spec15_rp_n8` outputs differing from baseline (2): dev-gsm8k-0734, dev-gsm8k-1176; mean prefix agreement 0.837
- `spec3b_nr_n8` outputs differing from baseline (10): dev-gsm8k-0059, dev-gsm8k-0164, dev-gsm8k-0313, dev-gsm8k-0459, dev-gsm8k-0734, dev-gsm8k-1176, dev-humaneval-33, dev-humaneval-44, dev-humaneval-91, dev-humaneval-155; mean prefix agreement 0.058
- `spec3b_rp_n8` outputs differing from baseline (10): dev-gsm8k-0059, dev-gsm8k-0164, dev-gsm8k-0313, dev-gsm8k-0459, dev-gsm8k-0734, dev-gsm8k-1176, dev-humaneval-33, dev-humaneval-44, dev-humaneval-91, dev-humaneval-155; mean prefix agreement 0.056
