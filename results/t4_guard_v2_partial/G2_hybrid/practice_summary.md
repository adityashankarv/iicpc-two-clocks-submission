# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T15:49:47+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 12089 | 8664 | n/a | 3145 |
| burst | optimized | 1.000 | 10203 | 6180 | n/a | 3152 |
| burst | ablation | 1.000 | 10573 | 6573 | n/a | 3145 |
| pressure | baseline | 1.000 | 14514 | 12825 | 444 | 3161 |
| pressure | optimized | 1.000 | 11378 | 9581 | 341 | 3260 |
| pressure | ablation | 1.000 | 12727 | 10844 | 299 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8664 ms, T=6180 ms, B/T=1.40x, guards={'all_exact': True, 'makespan_ok': True}, points=14.02/20 (if eligible 14.02)
- pressure: gap_p95_ms B=444 ms, T=341 ms, B/T=1.30x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=13.01/20 (if eligible 13.01)
