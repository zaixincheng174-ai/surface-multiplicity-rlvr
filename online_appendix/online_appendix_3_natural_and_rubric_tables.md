# Online Appendix 3: Natural RLVR Screen, All-Arm Diagnostics & Annotation Data

Generated directly from `results/t3_t4/`, `results/audits/`, and `results/annotation/` via `scripts/reproduce_tables.py`.

## Table OA3.1: Qwen 18-Configuration Development Screen (`t3a_screen.json`)

| # | Method | Config | Updates | pass@1 (%) | pass@8 (%) | Firing (%) | Training KL |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | vanilla | {"method": "vanilla", "lr": 1e-05} | 12 | 22.46 | 66.41 | 45.21 | 0.0008 |
| 1 | vanilla | {"method": "vanilla", "lr": 2e-05} | 12 | 38.77 | 78.12 | 26.17 | 0.0117 |
| 2 | vanilla | {"method": "vanilla", "lr": 4e-05} | 12 | 7.42 | 27.34 | 22.75 | 0.1008 |
| 3 | grpo_std | {"method": "grpo_std", "lr": 1e-05} | 12 | 24.41 | 65.62 | 43.85 | 0.0009 |
| 4 | grpo_std | {"method": "grpo_std", "lr": 2e-05} | 12 | 39.65 | 77.34 | 33.4 | 0.0105 |
| 5 | grpo_std | {"method": "grpo_std", "lr": 4e-05} | 11 | 57.91 | 89.84 | 29.2 | 0.0343 |
| 6 | kl | {"method": "kl", "lr": 2e-05, "coef": 0.01} | 12 | 43.07 | 79.69 | 32.32 | 0.0132 |
| 7 | kl | {"method": "kl", "lr": 2e-05, "coef": 0.04} | 12 | 36.23 | 75.78 | 31.74 | 0.0078 |
| 8 | kl | {"method": "kl", "lr": 2e-05, "coef": 0.1} | 12 | 32.71 | 73.44 | 39.84 | 0.0054 |
| 9 | entropy | {"method": "entropy", "lr": 2e-05, "coef": 0.005} | 12 | 33.79 | 76.56 | 46.19 | 0.0055 |
| 10 | entropy | {"method": "entropy", "lr": 2e-05, "coef": 0.02} | 12 | 32.81 | 78.12 | 81.74 | 0.017 |
| 11 | entropy | {"method": "entropy", "lr": 2e-05, "coef": 0.05} | 12 | 18.85 | 61.72 | 99.32 | 0.0259 |
| 12 | ucpo | {"method": "ucpo", "lr": 2e-05, "coef": 0.1} | 12 | 34.47 | 73.44 | 36.04 | 0.0071 |
| 13 | ucpo | {"method": "ucpo", "lr": 2e-05, "coef": 0.5} | 12 | 32.71 | 75.78 | 46.88 | 0.0052 |
| 14 | ucpo | {"method": "ucpo", "lr": 2e-05, "coef": 0.9} | 12 | 30.37 | 75.0 | 46.78 | 0.0038 |
| 15 | reft | {"method": "reft", "lr": 2e-05, "k": 2, "n": 8} | 13 | 40.53 | 82.81 | 43.65 | 0.0095 |
| 16 | reft | {"method": "reft", "lr": 2e-05, "k": 4, "n": 8} | 14 | 38.09 | 79.69 | 39.36 | 0.0114 |
| 17 | reft | {"method": "reft", "lr": 2e-05, "k": 4, "n": 16} | 14 | 35.35 | 75.0 | 32.91 | 0.0062 |

## Table OA3.2: Held-Out Diagnostics Across All Arms (3,600 responses/cell)

| Model | Task | Arm | Parseable (%) | 256-cap (%) | Cond. Acc. (%) | Firing (%) | pass@1 (%) |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen | GSM8K | Base | 20.69 | 53.81 | 68.99 | 57.06 | 14.28 |
| Qwen | GSM8K | vanilla | 95.5 | 4.72 | 67.48 | 8.06 | 64.44 |
| Qwen | GSM8K | invpi_mean | 94.78 | 4.36 | 65.74 | 8.61 | 62.31 |
| Qwen | GSM8K | grpo_std | 94.72 | 5.36 | 69.35 | 6.67 | 65.69 |
| Qwen | SVAMP | Base | 35.94 | 11.81 | 79.52 | 50.92 | 28.58 |
| Qwen | SVAMP | vanilla | 98.56 | 0.5 | 78.89 | 6.69 | 77.75 |
| Qwen | SVAMP | invpi_mean | 97.11 | 0.31 | 78.75 | 5.61 | 76.47 |
| Qwen | SVAMP | grpo_std | 98.33 | 0.67 | 79.07 | 5.03 | 77.75 |
| Llama | GSM8K | Base | 63.08 | 26.89 | 82.87 | 25.72 | 52.28 |
| Llama | GSM8K | vanilla | 95.72 | 4.36 | 79.02 | 2.67 | 75.64 |
| Llama | GSM8K | invpi_mean | 95.42 | 4.36 | 77.32 | 3.03 | 73.78 |
| Llama | GSM8K | grpo_std | 94.97 | 5.69 | 81.54 | 2.03 | 77.44 |
| Llama | SVAMP | Base | 74.03 | 9.03 | 89.08 | 30.67 | 65.94 |
| Llama | SVAMP | vanilla | 96.5 | 2.67 | 86.87 | 8.11 | 83.83 |
| Llama | SVAMP | invpi_mean | 97.19 | 2.22 | 85.85 | 6.92 | 83.44 |
| Llama | SVAMP | grpo_std | 96.47 | 3.36 | 86.84 | 5.58 | 83.78 |

## Table OA3.3: Training-Batch Firing Trajectories (`invpi_mean`)

| Model | Seed | Updates | Step 1 (%) | All-Update Mean (%) | Last-10 Mean (%) | Final Update (%) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 201 | 74 | 46.88 | 17.37 | 4.14 | 0.0 |
| Qwen | 202 | 74 | 42.97 | 20.29 | 3.28 | 0.0 |
| Qwen | 203 | 74 | 45.31 | 20.01 | 2.97 | 0.0 |
| Llama | 201 | 81 | 21.09 | 8.8 | 1.56 | 0.0 |
| Llama | 202 | 80 | 9.38 | 8.02 | 1.64 | 0.0 |
| Llama | 203 | 81 | 4.69 | 9.76 | 0.94 | 0.0 |

*Full coverage@8 sensitivity analyses and frozen rubric artifacts are stored in `results/annotation/coverage_summary.json`, `results/annotation/agreement_stats.json`, `configs/gsm8k_rubric.md`, and `configs/rubric_freeze.json`.*

