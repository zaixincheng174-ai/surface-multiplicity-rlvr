# Online Appendix 1: Single-Decision Assay & Independent Replication Data

Generated directly from `results/t1/` via `scripts/reproduce_tables.py`.

## Table OA1.1: Independent BF16 Replication Step-48 Contrasts by Seed

| Assign. | Tags | SGD 201 | SGD 202 | SGD 203 | SGD Mean | SGD FP32 | AdamW 201 | AdamW 202 | AdamW 203 | AdamW Mean | AdamW FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f1 | (J,K) | 0.377 | 0.41 | 0.462 | 0.416 | -0.0165 | -1.153 | -1.736 | -0.716 | -1.201 | -0.1211 |
| f2 | (K,N) | 0.797 | 0.669 | 0.733 | 0.733 | 0.0321 | 1.668 | -0.505 | 0.075 | 0.413 | 0.0727 |
| f3 | (M,P) | -0.489 | -0.355 | -0.283 | -0.376 | -0.0233 | -2.874 | -2.515 | -1.765 | -2.385 | -0.0788 |
| f4 | (N,Q) | 1.156 | 1.298 | 1.235 | 1.229 | 0.069 | 3.488 | 3.808 | 3.648 | 3.648 | 0.1868 |
| f5 | (P,M) | 0.41 | 0.251 | 0.242 | 0.301 | 0.0156 | -0.812 | -1.6 | -1.823 | -1.412 | 0.0314 |
| f6 | (Q,J) | 1.637 | 1.586 | 1.401 | 1.541 | 0.0796 | 3.53 | 3.49 | 2.312 | 3.111 | 0.1695 |

## Table OA1.2: Pre-Training BF16 Disposable-Copy One-Step Forecasts (`mc_count=32`)

| Assign. | Tags | SGD Forecast | SGD s.e. | AdamW Forecast | AdamW s.e. |
|---|---|---:|---:|---:|---:|
| f1 | (J,K) | 0.0066 | 0.0016 | 0.0014 | 0.0017 |
| f2 | (K,N) | 0.013 | 0.0014 | 0.0154 | 0.0018 |
| f3 | (M,P) | -0.027 | 0.0017 | -0.0288 | 0.0015 |
| f4 | (N,Q) | 0.016 | 0.0015 | 0.017 | 0.0015 |
| f5 | (P,M) | -0.0147 | 0.0017 | -0.0123 | 0.0016 |
| f6 | (Q,J) | -0.0044 | 0.0022 | -0.0062 | 0.0023 |

*Full original per-partition and 12-cell frozen-head replay records are in `results/t1/results_main.json` and `results/t1/head_results.json`.*

