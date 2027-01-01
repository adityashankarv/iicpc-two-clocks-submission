# Stress suite results: official-style GPU run, float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | baseline exact | optimized exact | ablation exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| short | burst | 10 | 1.000 | 1.000 | 1.000 | 3902 | 2670 | {'makespan_ok': True} | 1.40 |
| nonaligned | burst | 11 | 1.000 | 1.000 | 1.000 | 9527 | 4873 | {'makespan_ok': True} | 1.98 |
| overload24 | burst | 24 | 1.000 | 1.000 | 1.000 | 11378 | 6138 | {'makespan_ok': True} | 1.83 |
| irregular | burst | 12 | 1.000 | 1.000 | 1.000 | 13961 | 9516 | {'makespan_ok': True} | 3.66 |
| prefixes | burst | 14 | 1.000 | 1.000 | 1.000 | 7445 | 5909 | {'makespan_ok': True} | 2.37 |
| eos | burst | 5 | 1.000 | 1.000 | 1.000 | 12264 | 9975 | {'makespan_ok': True} | 1.53 |
| pressure_mixed | pressure | 14 | 1.000 | 1.000 | 1.000 | 12678 | 9723 | {'makespan_ok': True, 'ttft_ok': True} | 0.27 |
| pressure_min | pressure | 5 | 1.000 | 1.000 | 1.000 | 3379 | 2363 | {'makespan_ok': True, 'ttft_ok': True} | 0.60 |
| single | burst | 1 | 1.000 | 1.000 | 1.000 | 2466 | 2261 | {'makespan_ok': True} | 0.97 |
| random_mix | burst | 16 | 1.000 | 1.000 | 1.000 | 19452 | 11336 | {'makespan_ok': True} | 1.74 |
