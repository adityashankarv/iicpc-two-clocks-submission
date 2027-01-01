# Stress suite results: official-style GPU run, float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | baseline exact | optimized exact | ablation exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| short | burst | 10 | 1.000 | 1.000 | 1.000 | 3902 | 2679 | {'makespan_ok': True} | 0.89 |
| nonaligned | burst | 11 | 1.000 | 1.000 | 1.000 | 9527 | 5243 | {'makespan_ok': True} | 1.74 |
| overload24 | burst | 24 | 1.000 | 1.000 | 1.000 | 11378 | 6553 | {'makespan_ok': True} | 1.67 |
| irregular | burst | 12 | 1.000 | 1.000 | 1.000 | 13961 | 11017 | {'makespan_ok': True} | 1.76 |
| prefixes | burst | 14 | 1.000 | 1.000 | 1.000 | 7445 | 5163 | {'makespan_ok': True} | 2.42 |
| eos | burst | 5 | 1.000 | 1.000 | 1.000 | 12264 | 8332 | {'makespan_ok': True} | 1.55 |
| pressure_mixed | pressure | 14 | 1.000 | 1.000 | 1.000 | 12678 | 10357 | {'makespan_ok': True, 'ttft_ok': True} | 0.17 |
| pressure_min | pressure | 5 | 1.000 | 1.000 | 1.000 | 3379 | 2925 | {'makespan_ok': True, 'ttft_ok': True} | 1.18 |
| single | burst | 1 | 1.000 | 1.000 | 1.000 | 2466 | 2628 | {'makespan_ok': True} | 0.82 |
| random_mix | burst | 16 | 1.000 | 1.000 | 1.000 | 19452 | 11256 | {'makespan_ok': True} | 1.81 |
