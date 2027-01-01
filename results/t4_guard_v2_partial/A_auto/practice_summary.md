# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T15:38:36+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 12283 | 8133 | n/a | 3145 |
| burst | optimized | 1.000 | 8162 | 4574 | n/a | 3145 |
| burst | ablation | 1.000 | 10705 | 7183 | n/a | 3145 |
| pressure | baseline | 1.000 | 14107 | 12690 | 437 | 3161 |
| pressure | optimized | 1.000 | 12669 | 11450 | 1900 | 3260 |
| pressure | ablation | 1.000 | 12660 | 10883 | 324 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8133 ms, T=4574 ms, B/T=1.78x, guards={'all_exact': True, 'makespan_ok': True}, points=17.78/20 (if eligible 17.78)
- pressure: gap_p95_ms B=437 ms, T=1900 ms, B/T=0.23x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=2.30/20 (if eligible 2.30)
