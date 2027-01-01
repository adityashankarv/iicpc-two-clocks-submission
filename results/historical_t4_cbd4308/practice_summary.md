# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-12T20:05:14+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11191 | 7591 | n/a | 3071 |
| burst | optimized | 1.000 | 4592 | 2884 | n/a | 3145 |
| burst | ablation | 1.000 | 10739 | 6661 | n/a | 3145 |
| pressure | baseline | 1.000 | 13175 | 11629 | 314 | 3084 |
| pressure | optimized | 1.000 | 6191 | 5070 | 158 | 3260 |
| pressure | ablation | 1.000 | 12946 | 11300 | 399 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=7591 ms, T=2884 ms, B/T=2.63x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=314 ms, T=158 ms, B/T=1.98x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=19.80/20 (if eligible 19.80)
