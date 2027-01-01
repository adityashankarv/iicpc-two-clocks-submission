# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T15:42:29+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 12391 | 8402 | n/a | 3145 |
| burst | optimized | 1.000 | 6792 | 3997 | n/a | 3152 |
| burst | ablation | 1.000 | 10697 | 7195 | n/a | 3145 |
| pressure | baseline | 1.000 | 14247 | 12731 | 413 | 3161 |
| pressure | optimized | 1.000 | 9429 | 8321 | 907 | 3276 |
| pressure | ablation | 1.000 | 12708 | 11187 | 386 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8402 ms, T=3997 ms, B/T=2.10x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=413 ms, T=907 ms, B/T=0.46x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=4.55/20 (if eligible 4.55)
