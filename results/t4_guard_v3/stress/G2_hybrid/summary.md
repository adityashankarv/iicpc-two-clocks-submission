# Stress suite results: official-style GPU run, float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | baseline exact | optimized exact | ablation exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| short | burst | 10 | 1.000 | 1.000 | 1.000 | 3902 | 3279 | {'makespan_ok': True} | 1.07 |
| nonaligned | burst | 11 | 1.000 | 1.000 | 1.000 | 9527 | 7671 | {'makespan_ok': True} | 1.22 |
| overload24 | burst | 24 | 1.000 | 1.000 | 1.000 | 11378 | 10769 | {'makespan_ok': True} | 1.02 |
| irregular | burst | 12 | 1.000 | 1.000 | 1.000 | 13961 | 11979 | {'makespan_ok': True} | 1.50 |
| prefixes | burst | 14 | 1.000 | 1.000 | 1.000 | 7445 | 6058 | {'makespan_ok': True} | 1.77 |
| eos | burst | 5 | 1.000 | 1.000 | 1.000 | 12264 | 10246 | {'makespan_ok': True} | 1.08 |
| pressure_mixed | pressure | 14 | 1.000 | 1.000 | 1.000 | 12678 | 11364 | {'makespan_ok': True, 'ttft_ok': True} | 0.96 |
| pressure_min | pressure | 5 | 1.000 | 1.000 | 1.000 | 3379 | 2935 | {'makespan_ok': True, 'ttft_ok': True} | 1.17 |
| single | burst | 1 | 1.000 | 1.000 | 1.000 | 2466 | 2186 | {'makespan_ok': True} | 1.03 |
| random_mix | burst | 16 | 1.000 | 1.000 | 1.000 | 19452 | 15825 | {'makespan_ok': True} | 1.25 |
