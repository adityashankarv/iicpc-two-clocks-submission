# Practice summary (NOT official: NONE (CPU run, NOT the official Colab T4))

device=cpu dtype=float16 torch=2.12.0+cpu transformers=5.15.1 threads=6 at 2026-12-17T12:42:27+0530

Medians over trials. Exact = min over trials of the fraction of requests that match the oracle.

| workload | variant | exact (min) | makespan ms | p95 TTFT ms | p95 worst steady gap ms | peak MiB |
|---|---|---:|---:|---:|---:|---:|
| burst | baseline | 1.000 | 417279 | 310618 | n/a | n/a (CPU) |
| burst | optimized | 1.000 | 409727 | 290745 | n/a | n/a (CPU) |
| burst | ablation | 1.000 | 611429 | 460417 | n/a | n/a (CPU) |
| pressure | baseline | 1.000 | 64191 | 58984 | 1462 | n/a (CPU) |
| pressure | optimized | 1.000 | 55183 | 51185 | 4019 | n/a (CPU) |
| pressure | ablation | 1.000 | 59928 | 54011 | 1377 | n/a (CPU) |

Projected latency points on the PRACTICE traces (official formula `20*min(1, B/(2T))`, our baseline as B):

- burst: ttft_p95_ms B=310618 ms, T=290745 ms, B/T=1.07x, guards={'all_exact': True, 'makespan_ok': True}, points=10.68/20 (if eligible 10.68)
- pressure: gap_p95_ms B=1462 ms, T=4019 ms, B/T=0.36x, guards={'all_exact': True, 'makespan_ok': True, 'ttft_ok': True}, points=3.64/20 (if eligible 3.64)
