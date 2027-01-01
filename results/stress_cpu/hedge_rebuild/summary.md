# Stress suite results: CPU (NOT the official T4), float16

Exact = share of requests equal to the one-request-at-a-time oracle on the same device.
Ratio = baseline / optimized primary metric (Burst p95 TTFT, Pressure p95 worst steady gap).

| trace | kind | n | optimized exact | base makespan ms | opt makespan ms | guards | primary B/T |
|---|---|---:|---:|---:|---:|---|---:|
| overload24 | burst | 24 | 1.000 | 42973 | 28345 | {'makespan_ok': True} | 1.47 |
| pressure_min | pressure | 5 | 1.000 | 15126 | 11131 | {'makespan_ok': True, 'ttft_ok': True} | 0.83 |
