#!/usr/bin/env python3
"""Fig 2: Prospective Geometry & Independent BF16 Replication (JMLR 6.0in 1:1 print scale, >=9pt text)."""

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_plot_style import apply_style, save_fig, BLUE, VERMILION, GRAY

apply_style(font_size=9.5)

REPO_ROOT = Path(__file__).resolve().parent.parent
REP_JSON = REPO_ROOT / "results/t1/results_t1_rep.json"
rep = json.loads(REP_JSON.read_text())

parts_f = list(rep["fresh_partitions"].keys())
seeds = [str(s) for s in rep["eval_seeds"]]

rep_sgd_x = np.array([rep["pretrain"]["fp32_forecasts"]["lora_sgd"][p]["D"] for p in parts_f])
rep_sgd_seeds = np.array([[rep["scores"]["lora_sgd"]["by_seed"][s]["obs_step48"][p] for p in parts_f] for s in seeds])
rep_ad_seeds = np.array([[rep["scores"]["lora_adamw"]["by_seed"][s]["obs_step48"][p] for p in parts_f] for s in seeds])

fig = plt.figure(figsize=(6.0, 5.25))
gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], hspace=0.40, wspace=0.34)

# --- Panel (a): Full-width top — FP32 SGD tangent vs Realized BF16 Step-48 Drift ---
ax = fig.add_subplot(gs[0, :])
ax.axhline(0, color=GRAY, lw=0.8, ls=":")
ax.axvline(0, color=GRAY, lw=0.8, ls=":")

for si in range(len(seeds)):
    ax.scatter(rep_sgd_x, rep_sgd_seeds[si], s=26, facecolors="none", edgecolors=BLUE, alpha=0.6, linewidths=1.0, zorder=3)
    ax.scatter(rep_sgd_x, rep_ad_seeds[si], s=28, marker="s", facecolors="none", edgecolors=VERMILION, alpha=0.6, linewidths=1.0, zorder=3)

sgd_mean = rep_sgd_seeds.mean(axis=0)
ad_mean = rep_ad_seeds.mean(axis=0)
r_sgd = rep["scores"]["lora_sgd"]["seed_mean_step48_ordering"]["fp32_own"]["pearson"]
r_ad = rep["scores"]["lora_adamw"]["seed_mean_step48_ordering"]["fp32_cross"]["pearson"]

ax.scatter(rep_sgd_x, sgd_mean, s=54, color=BLUE, edgecolor="white", linewidth=0.7,
           label=f"BF16 SGD ($r={r_sgd:.3f}$)", zorder=5)
ax.scatter(rep_sgd_x, ad_mean, s=54, marker="s", color=VERMILION, edgecolor="white", linewidth=0.7,
           label=f"BF16 AdamW ($r={r_ad:.3f}$)", zorder=5)

xs = np.linspace(rep_sgd_x.min() - 0.008, rep_sgd_x.max() + 0.008, 60)
m_s, b_s = np.polyfit(rep_sgd_x, sgd_mean, 1)
m_a, b_a = np.polyfit(rep_sgd_x, ad_mean, 1)
ax.plot(xs, m_s * xs + b_s, color=BLUE, lw=1.3, ls="--", alpha=0.8)
ax.plot(xs, m_a * xs + b_a, color=VERMILION, lw=1.3, ls="-.", alpha=0.8)

offsets = {"f1": (9, -8), "f2": (8, -11), "f3": (-20, 7), "f4": (-18, 6), "f5": (8, -6), "f6": (8, -10)}
for p, x, y in zip(parts_f, rep_sgd_x, ad_mean):
    dx, dy = offsets[p]
    ax.annotate(f"${p[0]}_{p[1]}$", (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=9.2, fontweight="bold", color="#222222")

ax.set_xlabel(r"Pre-training FP32 SGD tangent forecast $\widehat{D}_0^{\mathrm{prosp}}$ (nats)")
ax.set_ylabel(r"BF16 step-48 $D_{48}$ (nats)")
ax.set_ylim(-3.4, 4.35)
ax.legend(frameon=False, loc="upper left", fontsize=9.0, handletextpad=0.35)
ax.text(-0.11, 1.04, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=10.0)

# --- Panel (b): Bottom-left — Step-48 Pearson r across forecasts and controls ---
ax = fig.add_subplot(gs[1, 0])
methods_b = [
    ("FP32\nSGD", "fp32_own", "fp32_cross"),
    ("FP32\nAdamW", "fp32_cross", "fp32_own"),
    ("BF16\n1-step", "bf16_own", "bf16_own"),
    ("Prior\n(raw)", "prior_raw", "prior_raw"),
    ("Norm\nsum", "probe_norm_ctrl", "probe_norm_ctrl"),
]
x_pos = np.arange(len(methods_b))
w = 0.36
sgd_r = [rep["scores"]["lora_sgd"]["seed_mean_step48_ordering"][k_s]["pearson"] for _, k_s, _ in methods_b]
ad_r = [rep["scores"]["lora_adamw"]["seed_mean_step48_ordering"][k_a]["pearson"] for _, _, k_a in methods_b]
sgd_min = [min(rep["scores"]["lora_sgd"]["by_seed"][s]["step48_ordering"][k_s]["pearson"] for s in seeds) for _, k_s, _ in methods_b]
sgd_max = [max(rep["scores"]["lora_sgd"]["by_seed"][s]["step48_ordering"][k_s]["pearson"] for s in seeds) for _, k_s, _ in methods_b]
ad_min = [min(rep["scores"]["lora_adamw"]["by_seed"][s]["step48_ordering"][k_a]["pearson"] for s in seeds) for _, _, k_a in methods_b]
ad_max = [max(rep["scores"]["lora_adamw"]["by_seed"][s]["step48_ordering"][k_a]["pearson"] for s in seeds) for _, _, k_a in methods_b]

ax.axhline(0, color=GRAY, lw=0.8)
ax.bar(x_pos - w/2, sgd_r, width=w, color=BLUE, alpha=0.90, label="SGD")
ax.bar(x_pos + w/2, ad_r, width=w, color=VERMILION, alpha=0.90, hatch="///", edgecolor="white", lw=0.3, label="AdamW")
ax.errorbar(x_pos - w/2, sgd_r, yerr=[np.maximum(0, np.array(sgd_r)-np.array(sgd_min)), np.maximum(0, np.array(sgd_max)-np.array(sgd_r))],
            fmt="none", ecolor="black", elinewidth=1.0, capsize=2.4)
ax.errorbar(x_pos + w/2, ad_r, yerr=[np.maximum(0, np.array(ad_r)-np.array(ad_min)), np.maximum(0, np.array(ad_max)-np.array(ad_r))],
            fmt="none", ecolor="black", elinewidth=1.0, capsize=2.4)

ax.set_xticks(x_pos)
ax.set_xticklabels([m[0] for m in methods_b], fontsize=8.3)
ax.set_ylim(-0.62, 1.18)
ax.set_ylabel("Step-48 Pearson $r$")
ax.legend(frameon=False, loc="lower left", fontsize=8.8, handlelength=1.4, handletextpad=0.35)
ax.text(-0.24, 1.05, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=10.0)

# --- Panel (c): Bottom-right — BF16 Step-1 Pooled MAE (log scale, explicit predictors) ---
ax = fig.add_subplot(gs[1, 1])
methods_c = [
    ("BF16\n1-step", "bf16_own", "bf16_own"),
    ("Zero\ndrift", "zero", "zero"),
    ("Prior\n(cal.)", "prior", "prior"),
    ("Tab.\nflow", "ode", "ode"),
    ("FP32\nSGD", "fp32_own", "fp32_cross"),
    ("FP32\nAdamW", "fp32_cross", "fp32_own"),
]
xc = np.arange(len(methods_c))
wc = 0.36
sgd_mae = [rep["scores"]["lora_sgd"]["pooled_step1_mae"][ks] for _, ks, _ in methods_c]
ad_mae = [rep["scores"]["lora_adamw"]["pooled_step1_mae"][ka] for _, _, ka in methods_c]

ax.bar(xc - wc/2, sgd_mae, width=wc, color=BLUE, alpha=0.90, label="SGD")
ax.bar(xc + wc/2, ad_mae, width=wc, color=VERMILION, alpha=0.90, hatch="///", edgecolor="white", lw=0.3, label="AdamW")
ax.set_yscale("log")
ax.set_ylim(0.005, 0.28)
ax.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
ax.set_yticklabels(["0.005", "0.01", "0.02", "0.05", "0.1", "0.2"], fontsize=8.5)
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks(xc)
ax.set_xticklabels([lbl for lbl, _, _ in methods_c], fontsize=7.9)
ax.set_ylabel("BF16 step-1 MAE (log)")
ax.legend(frameon=False, loc="upper left", fontsize=8.8, handlelength=1.4, handletextpad=0.35)
ax.text(-0.28, 1.05, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=10.0)

save_fig(fig, "fig2_prospective_geometry")
