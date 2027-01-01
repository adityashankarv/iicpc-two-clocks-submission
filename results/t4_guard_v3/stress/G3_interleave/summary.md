# Stress suite results: official-style GPU run, float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | baseline exact | optimized exact | ablation exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| short | burst | 10 | 1.000 | 1.000 | 1.000 | 3902 | 3111 | {'makespan_ok': True} | 0.74 |
| nonaligned | burst | 11 | 1.000 | 1.000 | 1.000 | 9527 | 4830 | {'makespan_ok': True} | 2.00 |
| overload24 | burst | 24 | 1.000 | 1.000 | 1.000 | 11378 | 6664 | {'makespan_ok': True} | 1.79 |
| irregular | burst | 12 | 1.000 | 1.000 | 1.000 | 13961 | 10944 | {'makespan_ok': True} | 1.12 |
| prefixes | burst | 14 | 1.000 | 1.000 | 1.000 | 7445 | 6043 | {'makespan_ok': True} | 2.12 |
| eos | burst | 5 | 1.000 | 1.000 | 1.000 | 12264 | 8971 | {'makespan_ok': True} | 1.55 |
| pressure_mixed | pressure | 14 | 1.000 | 1.000 | 1.000 | 12678 | 10516 | {'makespan_ok': True, 'ttft_ok': True} | 0.26 |
| pressure_min | pressure | 5 | 1.000 | 1.000 | 1.000 | 3379 | 3225 | {'makespan_ok': True, 'ttft_ok': True} | 0.76 |
| single | burst | 1 | 1.000 | 1.000 | 1.000 | 2466 | 2184 | {'makespan_ok': True} | 1.02 |
| random_mix | burst | 16 | 1.000 | 1.000 | 1.000 | 19452 | 11460 | {'makespan_ok': True} | 1.71 |
