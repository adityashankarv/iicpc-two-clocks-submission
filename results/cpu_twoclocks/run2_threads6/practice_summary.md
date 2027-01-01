# Practice summary (NOT official: NONE (CPU run, NOT the official Colab T4))

device=cpu dtype=float16 torch=2.12.0+cpu transformers=5.15.1 threads=6 at 2026-12-07T06:07:57+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 40625 | 32454 | n/a | n/a (CPU) |
| burst | optimized | 1.000 | 17014 | 14259 | n/a | n/a (CPU) |
| burst | ablation | 1.000 | 39061 | 29077 | n/a | n/a (CPU) |
| pressure | baseline | 1.000 | 59136 | 54509 | 1486 | n/a (CPU) |
| pressure | optimized | 1.000 | 49033 | 31204 | 944 | n/a (CPU) |
| pressure | ablation | 1.000 | 59242 | 53484 | 1525 | n/a (CPU) |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=32454 ms, T=14259 ms, B/T=2.28x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=1486 ms, T=944 ms, B/T=1.57x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=15.74/20 (if eligible 15.74)
