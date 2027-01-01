# Practice summary (official T4)

device=cuda dtype=float16 torch=2.12.0+cu126 transformers=5.15.1 threads=1 at 2026-12-25T19:41:51+0000

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 11605 | 8266 | n/a | 3145 |
| burst | optimized | 1.000 | 6754 | 3645 | n/a | 3165 |
| burst | ablation | 1.000 | 9768 | 6575 | n/a | 3145 |
| pressure | baseline | 1.000 | 13184 | 11822 | 386 | 3161 |
| pressure | optimized | 1.000 | 10444 | 9467 | 237 | 3241 |
| pressure | ablation | 1.000 | 11675 | 10044 | 281 | 3260 |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=8266 ms, T=3645 ms, B/T=2.27x, guards={'all_exact': True, 'makespan_ok': True}, points=20.00/20 (if eligible 20.00)
- pressure: gap_p95_ms B=386 ms, T=237 ms, B/T=1.63x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=16.32/20 (if eligible 16.32)
