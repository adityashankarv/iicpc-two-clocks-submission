# Stress suite results: official-style GPU run, float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | baseline exact | optimized exact | ablation exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| short | burst | 10 | 1.000 | 1.000 | 1.000 | 3477 | 1882 | {'makespan_ok': True} | 1.85 |
| nonaligned | burst | 11 | 1.000 | 1.000 | 1.000 | 9545 | 4904 | {'makespan_ok': True} | 1.95 |
| overload24 | burst | 24 | 1.000 | 0.958 | 1.000 | 11566 | 5223 | {'makespan_ok': True} | 2.07 |
| irregular | burst | 12 | 1.000 | 1.000 | 1.000 | 14237 | 7826 | {'makespan_ok': True} | 4.87 |
| prefixes | burst | 14 | 1.000 | 1.000 | 1.000 | 7410 | 4227 | {'makespan_ok': True} | 2.35 |
| eos | burst | 5 | 1.000 | 1.000 | 1.000 | 12536 | 5013 | {'makespan_ok': True} | 1.17 |
| pressure_mixed | pressure | 14 | 1.000 | 1.000 | 1.000 | 12838 | 6140 | {'makespan_ok': True, 'ttft_ok': True} | 2.64 |
| pressure_min | pressure | 5 | 1.000 | 1.000 | 1.000 | 3372 | 1772 | {'makespan_ok': True, 'ttft_ok': True} | 1.86 |
| single | burst | 1 | 1.000 | 1.000 | 1.000 | 2465 | 2337 | {'makespan_ok': True} | 0.73 |
| random_mix | burst | 16 | 1.000 | 1.000 | 1.000 | 20555 | 10201 | {'makespan_ok': True} | 2.21 |
