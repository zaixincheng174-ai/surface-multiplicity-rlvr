# Prospective Geometry of Surface Multiplicity in Verifiable Policy Optimization

This repository accompanies the manuscript **"Prospective Geometry of Surface Multiplicity in Verifiable Policy Optimization"** (Zaixin Cheng, 2026).

In reinforcement learning with verifiable rewards (RLVR), a language model can realize the same underlying solution strategy through many different surface forms (opening tokens, templates, or letter tags)—a property called **surface multiplicity**. This codebase provides:

- **Experimental code** for all three empirical testbeds:
  1. **Single-decision LoRA assay & independent BF16 replication** (`src/single_decision/`): predicts 48-step drift and sign reversals across unseen alias assignments from a pre-update 32-bit SGD kernel tangent.
  2. **Controlled multi-token Countdown** (`src/countdown/`): decomposes drift into opening-token selection vs. execution channels and evaluates exact fixed-history projected variance ratios for label-free inverse-probability estimators.
  3. **Natural untemplated math RLVR & blinded semantic audit** (`src/natural_rlvr/`): matched-budget RLVR training and evaluation on GSM8K-150 and zero-shot OOD SVAMP-150 for Qwen2.5-1.5B-Instruct and Llama-3.2-3B-Instruct, plus a frozen blinded two-annotator semantic-coverage rubric (`gsm8k-rubric-v1`).
- **One-command reproduction scripts** (`scripts/`) that recompute all main tables (Tables 1–4), generate all four publication figures (Figures 1–4), run numerical theory checks, and export JMLR **Online Appendices 1–3** (CSV + Markdown data files).

---

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/zaixincheng174-ai/surface-multiplicity-rlvr.git
cd surface-multiplicity-rlvr
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The default dependencies (`numpy`, `matplotlib`, `scipy`) reproduce all tables, figures, online data appendices, and numerical theory checks on CPU in seconds.

To re-run full GPU fine-tuning and evaluation from scratch (optional; requires a CUDA GPU with >=24 GB VRAM and Hugging Face weights for `Qwen/Qwen2.5-1.5B-Instruct` and `unsloth/Llama-3.2-3B-Instruct`):

```bash
pip install ".[train]"
```

---

## Reproducing Paper Results

All commands below are run from the repository root.

### 1. Reproduce Main Tables 1–4 and Online Appendices 1–3

```bash
python3 scripts/reproduce_tables.py
```

**Expected output:**
- Prints verified summaries for **Table 1(C)** (BF16 replication correlations & step-1 MAEs + Fisher-$z$ CIs), **Table 2** (immediate 5-seed Countdown decomposition, warm-start gaps, and `invpi_mean` vs. `vanilla`), **Table 3** (exact projected variance ratios: `0.64x` `invpi_mean`, `12.11x` `raw_branch_loo`, `13.60x`/`17.76x` `invpi_snis`), and **Table 4** (GSM8K-150 and SVAMP-150 accuracy, paired-$t$ bounds for `M - G` and `M - V`, and blinded 9-class $\kappa = 0.6225$).
- Exports machine-readable CSV and Markdown tables to `online_appendix/` (alongside the compiled 13-page `online_appendix/online_appendices.pdf` containing formatted Online Appendices 1–3):
  - `online_appendix/online_appendices.pdf` (typeset Online Appendices 1–3, Tables OA1.1–OA3.7)
  - `online_appendix/online_appendix_1_t1_tables.md` (+ `csv/oa1_*.csv`)
  - `online_appendix/online_appendix_2_countdown_tables.md` (+ `csv/oa2_*.csv`)
  - `online_appendix/online_appendix_3_natural_and_rubric_tables.md` (+ `csv/oa3_*.csv`)

### 2. Reproduce Figures 1–4

```bash
python3 scripts/make_fig1.py
python3 scripts/make_fig2.py
python3 scripts/make_fig3.py
python3 scripts/make_fig4.py
```

**Expected output:** Publication-ready vector PDFs and PNG previews written to `figures/`:
- `figures/fig1_mechanism_overview.{pdf,svg,png}` — conceptual overview of single-decision geometry, multi-token branching/gating, and natural static-gate crossing
- `figures/fig2_prospective_geometry.{pdf,png}` — BF16 step-48 prospective tangent ranking, comparator Pearson $r$, and step-1 log-MAE
- `figures/fig3_countdown_multitoken.{pdf,png}` — 5-seed Countdown selection/execution decomposition, both-mirror $\Delta\text{dual@8}$, and exact variance ratios
- `figures/fig4_natural_gsm8k_svamp.{pdf,png}` — natural GSM8K/SVAMP accuracy, $\theta_H^{\mathrm{nat}}$ firing collapse, and parseability decomposition

### 3. Verify Numerical Theory Checks

```bash
python3 src/theory_checks/verify_theory_numbers.py
```

**Expected output:** Verifies the Example 1 tabular Herfindahl instantaneous rate (`-0.07875`) and RK4 flow to matched accuracy gains (`-0.073593` at `+5 pp`, `-0.162259` at `+10 pp`), Remark 34 count-normalized drifts at $G \in \{2, 3, 4\}$, and Remark 53 (`-3/50`), printing `All numerical theory checks passed.`

### 4. Re-Running GPU Training & Regenerating Omitted Large Artifacts (>50 MB)

Model checkpoints (`.pt` / LoRA adapters) and raw token-level rollout archives exceeding GitHub's 50 MB file limit are omitted from this repository; compact summary records sufficient to reproduce every table and figure are included under `results/`. To regenerate full raw rollouts and checkpoints from scratch on GPU:

- **Single-decision assay & BF16 replication (Section 7):**
  ```bash
  python3 src/single_decision/t1_main.py --output runs/t1_main
  python3 src/single_decision/t1_permuted9.py --output runs/t1_permuted9
  python3 src/single_decision/t1_head_replay.py --output runs/t1_head
  python3 src/single_decision/t1_rep.py --output runs/t1_rep
  ```
- **Controlled Countdown (Section 8):**
  ```bash
  python3 src/countdown/t2_dev_screen.py --output runs/t2_dev
  python3 src/countdown/t2_main_5seed.py --output runs/t2_main
  ```
- **Natural RLVR & blinded annotation (Section 9):**
  ```bash
  python3 src/natural_rlvr/t3_baseline_screen.py --output runs/t3a
  python3 src/natural_rlvr/t3_main_3seed.py --output runs/t3b
  python3 src/natural_rlvr/t4_llama_3seed.py --output runs/t4
  ```
  Blinded semantic annotation (`src/natural_rlvr/rubric_annotate.py` and `rubric_adjudicate.py`) uses environment variables (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`) that are never stored in this repository.

---

## Main Results Summary

All numbers below match Tables 1–4 of the paper and are reproduced directly by `python3 scripts/reproduce_tables.py`.

### Single-Decision BF16 Replication (Table 1C, 6 fresh assignments $f_1$–$f_6$, 3 seeds)

| Pre-training Forecast | SGD Step-48 $r$ ($\rho$) | AdamW Step-48 $r$ ($\rho$) | SGD Step-1 MAE | AdamW Step-1 MAE |
|---|---:|---:|---:|---:|
| **FP32 SGD tangent** | **0.936** (**0.943**) | **0.951** (**0.886**) | 0.03711 | 0.03316 |
| FP32 AdamW forecast | 0.844 (0.771) | 0.906 (0.829) | 0.10776 | 0.10102 |
| BF16 one-step forecast | 0.650 (0.657) | 0.633 (0.829) | 0.01056 | **0.01047** |
| Token prior (raw gap) | 0.328 (0.200) | 0.139 (-0.086) | -- | -- |
| Token prior (calibrated) | -0.328 (-0.200) | 0.139 (-0.086) | 0.01047 | 0.02050 |
| Probe-norm sum | -0.108 (-0.143) | -0.402 (-0.314) | -- | -- |
| Tabular self-flow | -- | -- | 0.01693 | 0.02298 |
| Zero drift | -- | -- | 0.01059 | 0.02005 |

### Controlled Multi-Token Countdown (Tables 2–3, 5 rotated seeds, 128 test puzzles)

| Metric / Estimator | Summary |
|---|---|
| Immediate vanilla $D_{36}$ (Seeds 101–105) | `+7.788`, `+2.957`, `-7.452`, `+9.092`, `+5.261` (positive in 4/5 seeds; 3/3 parity-qualified) |
| Selection vs. execution channel | Opening-token selection carries the sign of $D_{36}$ in 5/5 immediate seeds |
| `invpi_mean` vs. `vanilla` ($\Delta|D_{36}|$) | Reduces $|D_{36}|$ by `29.7%`–`86.7%` in 4/5 immediate seeds (`+46.8%` in Seed 103); lower `pass@1` in 8/10 cells |
| Exact projected variance ratio (Imm. / Del., $\tau=0.03$) | `invpi_mean`: `0.64x / 0.63x`; `raw_branch_loo` (zero bias): `12.11x / 12.10x`; `invpi_snis`: `13.60x / 13.53x` (7/8 scale), `17.76x / 17.67x` (trained) |

### Natural Math RLVR: GSM8K-150 & Zero-Shot OOD SVAMP-150 (Table 4, 3 paired seeds)

| Model | Task | Base pass@1 | `vanilla` pass@1 | `invpi_mean` pass@1 | `grpo_std` pass@1 | `M - G` pass@1 Mean (95% LB) | `M - V` pass@1 Mean (95% LB) | `invpi_mean` $\theta_H^{\mathrm{nat}}$ Firing (Base $\to$ Trained) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | GSM8K-150 | 14.28% | 64.44% | 62.31% | **65.69%** | -3.39 (-12.46) | -2.14 (-8.41) | 57.06% $\to$ 8.61% |
| Qwen2.5-1.5B | SVAMP-150 | 28.58% | **77.75%** | 76.47% | **77.75%** | -1.28 (-11.10) | -1.28 (-7.81) | 50.92% $\to$ 5.61% |
| Llama-3.2-3B | GSM8K-150 | 52.28% | 75.64% | 73.78% | **77.44%** | -3.67 (-5.05) | -1.86 (-4.15) | 25.72% $\to$ 3.03% |
| Llama-3.2-3B | SVAMP-150 | 65.94% | **83.83%** | 83.44% | 83.78% | -0.33 (-4.48) | -0.39 (-4.97) | 30.67% $\to$ 6.92% |

*Blinded 15,095-trace semantic audit (`gsm8k-rubric-v1`): 9-class $\kappa = 0.6225$ (95% problem-level bootstrap CI `[0.4692, 0.7405]`, $p_o = 0.8956$). Because the lower bound fell below the pre-registered `0.60` threshold, `coverage@8` comparisons are descriptive only (`invpi_mean - grpo_std`: `-1.56 pp [LB -8.14]` Qwen, `+0.67 pp [LB -2.71]` Llama).*

---

## Repository Layout

```text
.
├── CITATION.cff                         # Citation metadata
├── LICENSE                              # MIT License
├── README.md                            # Documentation and reproduction guide
├── pyproject.toml                       # Python package metadata
├── requirements.txt                     # Python dependencies
├── configs/                             # Frozen splits, problem sets, annotation rubric & freeze record
├── src/
│   ├── single_decision/                 # Section 7 assay & BF16 replication training/forecast modules
│   ├── countdown/                       # Section 8 multi-token Countdown estimators, screen & 5-seed runner
│   ├── natural_rlvr/                    # Section 9 GSM8K/SVAMP RLVR training, inference & rubric scripts
│   └── theory_checks/                   # Numerical verification of theoretical examples and remarks
├── results/                             # Compact (<50 MB) verified JSON summaries read by reproduction scripts
├── scripts/                             # Table, Online Appendix, and Figure 1-4 reproduction scripts
├── online_appendix/                     # Generated JMLR Online Appendices 1-3 (Markdown + CSV)
└── figures/                             # Generated Figures 1-4 (PDF, PNG, SVG)
```

---

## Citation

If you use this code, data, or online appendices, please cite:

```bibtex
@article{cheng2026surface,
  title   = {Prospective Geometry of Surface Multiplicity in Verifiable Policy Optimization},
  author  = {Cheng, Zaixin},
  journal = {Journal of Machine Learning Research},
  year    = {2026},
  note    = {Submitted manuscript; code available at \url{https://github.com/zaixincheng174-ai/surface-multiplicity-rlvr}}
}
```

## License

Released under the [MIT License](LICENSE).
