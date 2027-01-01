# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T18:18:49+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11685 | 8364 | n/a | 3145 |
| burst | optimized | 1.000 | 6957 | 4000 | n/a | 3165 |
| burst | ablation | 1.000 | 10170 | 6316 | n/a | 3145 |
| pressure | baseline | 1.000 | 13747 | 12186 | 343 | 3161 |
| pressure | optimized | 1.000 | 10779 | 9517 | 294 | 3260 |
| pressure | ablation | 1.000 | 12212 | 10755 | 376 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8364 ms, T=4000 ms, B/T=2.09x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=343 ms, T=294 ms, B/T=1.17x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=11.68/20 (if eligible 11.68)
