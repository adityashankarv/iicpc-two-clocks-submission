# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T18:07:54+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11947 | 8382 | n/a | 3145 |
| burst | optimized | 1.000 | 8053 | 4931 | n/a | 3145 |
| burst | ablation | 1.000 | 10451 | 7015 | n/a | 3145 |
| pressure | baseline | 1.000 | 13848 | 12397 | 429 | 3161 |
| pressure | optimized | 1.000 | 12645 | 11583 | 1911 | 3260 |
| pressure | ablation | 1.000 | 12387 | 10918 | 377 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8382 ms, T=4931 ms, B/T=1.70x, guards={'all_exact': True, 'makespan_ok': True}, points=17.00/20 (if eligible 17.00)
- pressure: gap_p95_ms B=429 ms, T=1911 ms, B/T=0.22x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=2.24/20 (if eligible 2.24)
