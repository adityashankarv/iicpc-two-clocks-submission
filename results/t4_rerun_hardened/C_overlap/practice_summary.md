# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T12:04:13+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11867 | 8500 | n/a | 3145 |
| burst | optimized | 1.000 | 8067 | 4410 | n/a | 3169 |
| burst | ablation | 1.000 | 10499 | 7061 | n/a | 3201 |
| pressure | baseline | 1.000 | 13913 | 12506 | 416 | 3226 |
| pressure | optimized | 1.000 | 12593 | 11469 | 2261 | 3349 |
| pressure | ablation | 1.000 | 12436 | 10887 | 409 | 3382 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8500 ms, T=4410 ms, B/T=1.93x, guards={'all_exact': True, 'makespan_ok': True}, points=19.28/20 (if eligible 19.28)
- pressure: gap_p95_ms B=416 ms, T=2261 ms, B/T=0.18x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=1.84/20 (if eligible 1.84)
