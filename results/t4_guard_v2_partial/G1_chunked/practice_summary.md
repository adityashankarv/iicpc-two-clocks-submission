# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T15:46:07+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 12409 | 8911 | n/a | 3145 |
| burst | optimized | 1.000 | 7252 | 3841 | n/a | 3155 |
| burst | ablation | 1.000 | 10765 | 6769 | n/a | 3145 |
| pressure | baseline | 1.000 | 14594 | 12984 | 428 | 3161 |
| pressure | optimized | 1.000 | 9261 | 7404 | 2767 | 3278 |
| pressure | ablation | 1.000 | 12863 | 11326 | 407 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8911 ms, T=3841 ms, B/T=2.32x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=428 ms, T=2767 ms, B/T=0.15x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=1.55/20 (if eligible 1.55)
