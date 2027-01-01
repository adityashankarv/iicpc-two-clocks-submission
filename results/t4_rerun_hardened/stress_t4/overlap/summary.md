# Stress suite results: official-style GPU run, float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | optimized exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---|---:|
| short | burst | 10 | 1.000 | 3477 | 2772 | {'makespan_ok': True} | 1.20 |
| nonaligned | burst | 11 | 1.000 | 9545 | 5150 | {'makespan_ok': True} | 1.98 |
| overload24 | burst | 24 | 1.000 | 11566 | 6830 | {'makespan_ok': True} | 1.65 |
| irregular | burst | 12 | 1.000 | 14237 | 9975 | {'makespan_ok': True} | 4.55 |
| prefixes | burst | 14 | 1.000 | 7410 | 5402 | {'makespan_ok': True} | 2.21 |
| eos | burst | 5 | 1.000 | 12536 | 10224 | {'makespan_ok': True} | 1.48 |
| pressure_mixed | pressure | 14 | 1.000 | 12838 | 10372 | {'makespan_ok': True, 'ttft_ok': True} | 0.24 |
| pressure_min | pressure | 5 | 1.000 | 3372 | 2412 | {'makespan_ok': True, 'ttft_ok': True} | 0.66 |
| single | burst | 1 | 1.000 | 2465 | 2337 | {'makespan_ok': True} | 0.96 |
| random_mix | burst | 16 | 1.000 | 20555 | 11692 | {'makespan_ok': True} | 1.70 |
