# Practice summary (NOT official: NONE (CPU run, NOT the official Colab T4))

device=cpu dtype=float16 torch=2.12.0+cpu transformers=5.15.1 threads=8 at 2026-12-07T05:34:13+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 75011 | 66299 | n/a | n/a (CPU) |
| burst | optimized | 1.000 | 20354 | 17429 | n/a | n/a (CPU) |
| burst | ablation | 1.000 | 73350 | 48456 | n/a | n/a (CPU) |
| pressure | baseline | 1.000 | 100523 | 93240 | 8133 | n/a (CPU) |
| pressure | optimized | 1.000 | 63811 | 58960 | 6994 | n/a (CPU) |
| pressure | ablation | 1.000 | 96472 | 88625 | 15793 | n/a (CPU) |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=66299 ms, T=17429 ms, B/T=3.80x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=8133 ms, T=6994 ms, B/T=1.16x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=11.63/20 (if eligible 11.63)
