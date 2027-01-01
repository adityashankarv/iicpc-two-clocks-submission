# Stress suite results: CPU (NOT the official T4), float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | baseline exact | optimized exact | ablation exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| short | burst | 10 | 1.000 | 1.000 | 1.000 | 9811 | 8119 | {'makespan_ok': True} | 1.27 |
| nonaligned | burst | 11 | 1.000 | 1.000 | 1.000 | 38936 | 28271 | {'makespan_ok': True} | 1.31 |
| overload24 | burst | 24 | 1.000 | 1.000 | 1.000 | 42973 | 28370 | {'makespan_ok': True} | 1.49 |
| irregular | burst | 12 | 1.000 | 1.000 | 1.000 | 56839 | 41787 | {'makespan_ok': True} | 1.35 |
| prefixes | burst | 14 | 1.000 | 1.000 | 1.000 | 38741 | 25241 | {'makespan_ok': True} | 1.85 |
| eos | burst | 5 | 1.000 | 1.000 | 1.000 | 34849 | 27653 | {'makespan_ok': True} | 1.34 |
| pressure_mixed | pressure | 14 | 1.000 | 1.000 | 1.000 | 53245 | 41547 | {'makespan_ok': True, 'ttft_ok': True} | 0.41 |
| pressure_min | pressure | 5 | 1.000 | 1.000 | 1.000 | 15126 | 10847 | {'makespan_ok': True, 'ttft_ok': True} | 0.88 |
| single | burst | 1 | 1.000 | 1.000 | 1.000 | 12567 | 10030 | {'makespan_ok': True} | 1.70 |
| random_mix | burst | 16 | 1.000 | 1.000 | 1.000 | 78399 | 49275 | {'makespan_ok': True} | 1.52 |
