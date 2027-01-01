# Stress suite results: official-style GPU run, float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | baseline exact | optimized exact | ablation exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| short | burst | 10 | 1.000 | 1.000 | 1.000 | 3477 | 2842 | {'makespan_ok': True} | 1.16 |
| nonaligned | burst | 11 | 1.000 | 1.000 | 1.000 | 9545 | 5002 | {'makespan_ok': True} | 1.94 |
| overload24 | burst | 24 | 1.000 | 1.000 | 1.000 | 11566 | 6191 | {'makespan_ok': True} | 1.86 |
| irregular | burst | 12 | 1.000 | 1.000 | 1.000 | 14237 | 9499 | {'makespan_ok': True} | 4.23 |
| prefixes | burst | 14 | 1.000 | 1.000 | 1.000 | 7410 | 6003 | {'makespan_ok': True} | 2.01 |
| eos | burst | 5 | 1.000 | 1.000 | 1.000 | 12536 | 9923 | {'makespan_ok': True} | 1.53 |
| pressure_mixed | pressure | 14 | 1.000 | 1.000 | 1.000 | 12838 | 10178 | {'makespan_ok': True, 'ttft_ok': True} | 0.24 |
| pressure_min | pressure | 5 | 1.000 | 1.000 | 1.000 | 3372 | 2339 | {'makespan_ok': True, 'ttft_ok': True} | 0.61 |
| single | burst | 1 | 1.000 | 1.000 | 1.000 | 2465 | 2295 | {'makespan_ok': True} | 0.97 |
| random_mix | burst | 16 | 1.000 | 1.000 | 1.000 | 20555 | 10912 | {'makespan_ok': True} | 1.94 |
