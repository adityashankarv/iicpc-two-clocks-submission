# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T18:11:41+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11477 | 8232 | n/a | 3145 |
| burst | optimized | 1.000 | 6544 | 3649 | n/a | 3152 |
| burst | ablation | 1.000 | 9923 | 6678 | n/a | 3145 |
| pressure | baseline | 1.000 | 13308 | 11925 | 399 | 3161 |
| pressure | optimized | 1.000 | 8705 | 7472 | 818 | 3276 |
| pressure | ablation | 1.000 | 11961 | 10517 | 364 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8232 ms, T=3649 ms, B/T=2.26x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=399 ms, T=818 ms, B/T=0.49x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=4.88/20 (if eligible 4.88)
