# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T18:15:05+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11742 | 8400 | n/a | 3145 |
| burst | optimized | 1.000 | 9880 | 5963 | n/a | 3152 |
| burst | ablation | 1.000 | 10021 | 6639 | n/a | 3145 |
| pressure | baseline | 1.000 | 13747 | 12295 | 386 | 3161 |
| pressure | optimized | 1.000 | 10955 | 9503 | 333 | 3260 |
| pressure | ablation | 1.000 | 12425 | 10940 | 391 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8400 ms, T=5963 ms, B/T=1.41x, guards={'all_exact': True, 'makespan_ok': True}, points=14.09/20 (if eligible 14.09)
- pressure: gap_p95_ms B=386 ms, T=333 ms, B/T=1.16x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=11.62/20 (if eligible 11.62)
