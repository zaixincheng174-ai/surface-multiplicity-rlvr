#!/usr/bin/env python3
"""Fig 3: Controlled Multi-Token Countdown (JMLR 6.0in 1:1 print scale, >=9pt text, grayscale-safe)."""

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_plot_style import apply_style, save_fig, BLUE, VERMILION, TEAL, ORANGE, PURPLE, GRAY, NAVY, SKY

apply_style(font_size=9.5)

REPO_ROOT = Path(__file__).resolve().parent.parent
T2_MAIN = REPO_ROOT / "results/t2/main_5seed_results.json"
AUDITS = REPO_ROOT / "results/audits/stage3_local_audits.json"

t2 = json.loads(T2_MAIN.read_text())
aud = json.loads(AUDITS.read_text())

seeds = [101, 102, 103, 104, 105]
seed_labels = ["101\n(T1*)", "102\n(T2)", "103\n(T3)", "104\n(T4*)", "105\n(T5*)"]

van_free = [t2["comparisons"][f"{s}/immediate/vanilla"]["final"] for s in seeds]
van_sel = [t2["comparisons"][f"{s}/immediate/vanilla"]["forced_marker_swap_components"]["selection"] for s in seeds]
van_exe = [t2["comparisons"][f"{s}/immediate/vanilla"]["forced_marker_swap_components"]["execution"] for s in seeds]
our_free = [t2["comparisons"][f"{s}/immediate/selected"]["final"] for s in seeds]

w5_imm = aud["weakness5_verifier_sensitivity_and_both_mirrors"]["bounded_contrasts_and_both_mirrors"]["immediate"]
d_dual_4a = [w5_imm[str(s)]["selected_minus_vanilla"]["4A1B_ddual8_pp"] for s in seeds]
d_dual_1a = [w5_imm[str(s)]["selected_minus_vanilla"]["1A4B_ddual8_pp"] for s in seeds]

w4_imm = aud["weakness4_snis_scale_audit"]["immediate"]
w4_del = aud["weakness4_snis_scale_audit"]["delayed"]

fig = plt.figure(figsize=(6.0, 5.45))
gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.05], hspace=0.44, wspace=0.34)
x = np.arange(len(seeds))

# --- Panel (a): Full-width top — Immediate contrast decomposition (grayscale-distinct) ---
ax = fig.add_subplot(gs[0, :])
w = 0.24
ax.axhline(0, color=GRAY, lw=0.8)
ax.bar(x - w, van_free, width=w, color=NAVY, alpha=0.95, label=r"Vanilla free $D_{36}$")
ax.bar(x, van_sel, width=w, color=SKY, edgecolor=NAVY, lw=0.7, hatch="///", label="5-marker selection")
ax.bar(x + w, van_exe, width=w, color=ORANGE, edgecolor="#664400", lw=0.6, label="5-marker execution")
ax.scatter(x - w, our_free, s=48, marker="D", color=TEAL, edgecolor="black", lw=0.8, zorder=6, label=r"invpi_mean $D_{36}$")

ax.set_xticks(x)
ax.set_xticklabels(seed_labels, fontsize=9.2)
ax.set_ylim(-12.8, 11.2)
ax.set_ylabel("Immediate contrast (log-odds)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02),
          fontsize=9.2, ncol=2, columnspacing=1.2, handletextpad=0.35)
ax.text(-0.11, 1.18, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=10.0)

# --- Panel (b): Bottom-left — Both-mirror immediate dual@8 change ---
ax = fig.add_subplot(gs[1, 0])
ax.axhline(0, color=GRAY, lw=0.8)
w2b = 0.36
ax.bar(x - w2b/2, d_dual_4a, width=w2b, color=PURPLE, edgecolor="#442233", lw=0.5, label="4A–1B")
ax.bar(x + w2b/2, d_dual_1a, width=w2b, color=TEAL, edgecolor="#004433", lw=0.5, hatch="///", label="1A–4B")
for xi, v4, v1 in zip(x, d_dual_4a, d_dual_1a):
    ax.text(xi - w2b/2, v4 + (2.5 if v4 >= 0 else -4.0), f"{v4:+.0f}",
            ha="center", va="bottom" if v4 >= 0 else "top", fontsize=8.8, color="#222")
    ax.text(xi + w2b/2, v1 + (2.5 if v1 >= 0 else -4.0), f"{v1:+.0f}",
            ha="center", va="bottom" if v1 >= 0 else "top", fontsize=8.8, color="#222")

ax.set_xticks(x)
ax.set_xticklabels(["101*", "102", "103", "104*", "105*"], fontsize=9.0)
ax.set_ylim(-64, 80)
ax.set_ylabel(r"$\Delta$ dual@8 (pp)")
ax.legend(frameon=False, loc="upper left", fontsize=9.0, handlelength=1.4, handletextpad=0.35)
ax.text(-0.24, 1.05, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=10.0)

# --- Panel (c): Bottom-right — Exact projected variance ratios (both depths labeled) ---
ax = fig.add_subplot(gs[1, 1])
est_labels = ["invpi_\nmean", "Van.", "Raw\nLOO", "SNIS\n7/8", "SNIS\ntrain"]
imm_ratios = [
    w4_imm["invpi_mean"]["ratio_vs_vanilla"],
    1.0,
    w4_imm["raw_branch_loo"]["ratio_vs_vanilla"],
    w4_imm["invpi_snis_matched_7_over_8"]["ratio_vs_vanilla"],
    w4_imm["invpi_snis_trained_unscaled"]["ratio_vs_vanilla"],
]
del_ratios = [
    w4_del["invpi_mean"]["ratio_vs_vanilla"],
    1.0,
    w4_del["raw_branch_loo"]["ratio_vs_vanilla"],
    w4_del["invpi_snis_matched_7_over_8"]["ratio_vs_vanilla"],
    w4_del["invpi_snis_trained_unscaled"]["ratio_vs_vanilla"],
]
xc = np.arange(len(est_labels))
ax.axhline(1.0, color=GRAY, lw=0.8, ls="--")
ax.bar(xc - w2b/2, imm_ratios, width=w2b, color=BLUE, alpha=0.90, label=r"Imm. ($P=\varnothing$)")
ax.bar(xc + w2b/2, del_ratios, width=w2b, color=VERMILION, alpha=0.90, hatch="///", edgecolor="white", lw=0.3, label=r"Del. ($P$)")
for xi, vi, vd in zip(xc, imm_ratios, del_ratios):
    if abs(vi - 1.0) < 1e-6:
        ax.text(xi, 1.14, "1.0", ha="center", va="bottom", fontsize=8.2, color="#222")
    elif vi < 1.0:
        ax.text(xi + 0.05, 0.69, f"{vi:.2f}/{vd:.2f}", ha="center", va="bottom", fontsize=7.3, color="#222")
    else:
        lbl = f"{vi:.1f}\n/{vd:.1f}"
        ax.text(xi, max(vi, vd) * 1.15, lbl, ha="center", va="bottom", fontsize=8.0, linespacing=0.90, color="#222")

ax.set_yscale("log")
ax.set_xlim(-0.62, 4.62)
ax.set_ylim(0.30, 72)
ax.set_xticks(xc)
ax.set_xticklabels(est_labels, fontsize=8.5)
ax.set_ylabel("Variance ratio (log)")
ax.legend(frameon=False, loc="upper left", fontsize=8.6, handlelength=1.2, handletextpad=0.35)
ax.text(-0.26, 1.05, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=10.0)

save_fig(fig, "fig3_countdown_multitoken")
