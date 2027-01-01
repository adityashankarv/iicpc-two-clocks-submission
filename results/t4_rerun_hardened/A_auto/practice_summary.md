# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T11:55:44+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11977 | 8587 | n/a | 3145 |
| burst | optimized | 1.000 | 7957 | 4396 | n/a | 3145 |
| burst | ablation | 1.000 | 10424 | 6996 | n/a | 3145 |
| pressure | baseline | 1.000 | 13821 | 12419 | 430 | 3161 |
| pressure | optimized | 1.000 | 12567 | 11507 | 2190 | 3260 |
| pressure | ablation | 1.000 | 12454 | 10977 | 401 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8587 ms, T=4396 ms, B/T=1.95x, guards={'all_exact': True, 'makespan_ok': True}, points=19.53/20 (if eligible 19.53)
- pressure: gap_p95_ms B=430 ms, T=2190 ms, B/T=0.20x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=1.96/20 (if eligible 1.96)
