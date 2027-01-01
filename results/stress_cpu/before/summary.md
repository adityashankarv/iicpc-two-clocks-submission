# Stress suite results: CPU (NOT the official T4), float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | baseline exact | optimized exact | ablation exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| short | burst | 10 | 1.000 | 1.000 | 1.000 | 9811 | 4547 | {'makespan_ok': True} | 2.38 |
| nonaligned | burst | 11 | 1.000 | 1.000 | 1.000 | 38936 | 26905 | {'makespan_ok': True} | 1.36 |
| overload24 | burst | 24 | 1.000 | 0.958 | 1.000 | 42973 | 23992 | {'makespan_ok': True} | 1.67 |
| irregular | burst | 12 | 1.000 | 1.000 | 1.000 | 56839 | 34302 | {'makespan_ok': True} | 1.45 |
| prefixes | burst | 14 | 1.000 | 1.000 | 1.000 | 38741 | 22020 | {'makespan_ok': True} | 1.85 |
| eos | burst | 5 | 1.000 | 1.000 | 1.000 | 34849 | 10516 | {'makespan_ok': True} | 1.38 |
| pressure_mixed | pressure | 14 | 1.000 | 1.000 | 1.000 | 53245 | 32116 | {'makespan_ok': True, 'ttft_ok': True} | 1.69 |
| pressure_min | pressure | 5 | 1.000 | 0.800 | 1.000 | 15126 | 9731 | {'makespan_ok': True, 'ttft_ok': True} | 1.46 |
| single | burst | 1 | 1.000 | 1.000 | 1.000 | 12567 | 9821 | {'makespan_ok': True} | 1.68 |
| random_mix | burst | 16 | 1.000 | 1.000 | 1.000 | 78399 | 44200 | {'makespan_ok': True} | 1.72 |
