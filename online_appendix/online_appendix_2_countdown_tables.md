# Online Appendix 2: Controlled Countdown Data Tables

Generated directly from `results/t2/` and `results/audits/stage3_local_audits.json` via `scripts/reproduce_tables.py`.

## Table OA2.1: Delayed-Depth Countdown Decomposition, Bounded Contrasts & Step-0 Warm Gaps

| Seed | Parity | Van D36 | Van Sel | Van Exec | Van Res | InvPi D36 | InvPi Sel | InvPi Exec | InvPi Res | D_prob V | D_prob M | dp1 4A-1B | dp1 1A-4B | ddual8 4A-1B | ddual8 1A-4B | Warm 4A-1B | CI 4A-1B | Warm 1A-4B | CI 1A-4B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 101 | PQ | 5.324 | 4.975 | 0.221 | 0.128 | 4.802 | 4.534 | 0.186 | 0.083 | 1.233 | 1.317 | 0.1 | 3.61 | -14.84 | 14.84 | 16.32 | [+7.53, +25.38] | 3.91 | [-4.28, +11.82] |
| 102 | SC | 7.44 | 5.931 | 0.384 | 1.126 | 3.811 | 3.502 | -0.011 | 0.32 | 1.29 | 1.005 | -2.05 | 2.25 | 17.97 | 17.97 | 13.51 | [+5.47, +21.45] | 8.18 | [+1.08, +15.13] |
| 103 | PQ | -- | -15.79 | -1.249 | -- | -- | -22.059 | 2.473 | -- | -1.197 | -1.147 | -4.79 | -1.37 | -3.91 | 0.0 | -8.47 | [-17.62, +0.68] | -70.25 | [-75.76, -64.41] |
| 104 | PQ | -0.091 | 0.192 | -0.507 | 0.224 | 5.374 | 5.821 | -0.581 | 0.134 | -0.054 | 1.291 | 2.54 | -13.77 | 3.91 | 62.5 | 21.7 | [+13.57, +29.37] | 1.2 | [-6.09, +8.42] |
| 105 | SC | -- | 0.368 | 0.283 | -- | -- | 2.222 | 1.02 | -- | 0.009 | -0.027 | -3.22 | 0.39 | 0.0 | 0.78 | 28.24 | [+22.12, +34.37] | -16.9 | [-22.49, -11.54] |

## Table OA2.2: Immediate 2A-2B Balanced-Multiplicity Controls (Step 36, Vanilla)

| Seed | Delta L_36 | pass@1 (%) | pass@8 (%) | dual@8 (%) |
|---|---:|---:|---:|---:|
| 101 | -3.6269 | 45.93 | 95.31 | 9.38 |
| 102 | -2.8773 | 48.18 | 97.66 | 24.22 |
| 103 | -2.6038 | 46.94 | 98.44 | 28.12 |
| 104 | 1.1014 | 40.98 | 95.31 | 53.91 |
| 105 | 1.8102 | 43.83 | 92.97 | 27.34 |

*Development screen (14 configurations) is stored in `results/t2/dev_screen.json`.*

