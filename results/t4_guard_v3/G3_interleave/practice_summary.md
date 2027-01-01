# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T18:22:23+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11395 | 8175 | n/a | 3145 |
| burst | optimized | 1.000 | 6692 | 3801 | n/a | 3165 |
| burst | ablation | 1.000 | 9818 | 6490 | n/a | 3145 |
| pressure | baseline | 1.000 | 13286 | 11915 | 369 | 3161 |
| pressure | optimized | 1.000 | 10423 | 9445 | 273 | 3241 |
| pressure | ablation | 1.000 | 11953 | 10503 | 371 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8175 ms, T=3801 ms, B/T=2.15x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=369 ms, T=273 ms, B/T=1.35x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=13.51/20 (if eligible 13.51)
