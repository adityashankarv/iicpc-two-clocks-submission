# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T11:59:30+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11937 | 8518 | n/a | 3145 |
| burst | optimized | 1.000 | 4539 | 2897 | n/a | 3145 |
| burst | ablation | 1.000 | 10523 | 6637 | n/a | 3145 |
| pressure | baseline | 1.000 | 13864 | 12463 | 428 | 3161 |
| pressure | optimized | 1.000 | 5919 | 4853 | 137 | 3260 |
| pressure | ablation | 1.000 | 12599 | 11067 | 299 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8518 ms, T=2897 ms, B/T=2.94x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=428 ms, T=137 ms, B/T=3.11x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=20.00/20 (if eligible 20.00)
