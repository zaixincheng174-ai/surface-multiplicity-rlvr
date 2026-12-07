#!/usr/bin/env python3
"""Fig 4: Natural Untemplated GSM8K & SVAMP (JMLR 6.0in 1:1 print scale, >=9.2pt text, grayscale-distinct pass@8, 0-100% panel c)."""

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_plot_style import apply_style, save_fig, BLUE, VERMILION, TEAL, ORANGE, GRAY, NAVY

apply_style(font_size=9.5)

REPO_ROOT = Path(__file__).resolve().parent.parent
T3B = json.loads((REPO_ROOT / "results/t3_t4/t3b_results.json").read_text())
T4 = json.loads((REPO_ROOT / "results/t3_t4/t4_results.json").read_text())
AUD = json.loads((REPO_ROOT / "results/audits/stage3_local_audits.json").read_text())


def arm_seed_vals(res, task, metric, arm):
    return [f["eval"][task][metric] * 100 for f in res["fits"] if f["arm"] == arm]


def get_fire(res, task, kind):
    if kind == "base":
        return float(np.mean([res["base"][s][task]["firing_rate"] * 100 for s in res["base"]]))
    return float(np.mean([f["eval"][task]["firing_rate"] * 100 for f in res["fits"] if f["arm"] == "our_method"]))


groups = [
    ("Qwen\nGSM8K", T3B, "gsm8k_150"),
    ("Qwen\nSVAMP", T3B, "svamp_150"),
    ("Llama\nGSM8K", T4, "gsm8k_150"),
    ("Llama\nSVAMP", T4, "svamp_150"),
]

fig = plt.figure(figsize=(6.0, 5.75))
gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.56, wspace=0.34)
x = np.arange(len(groups))

# --- Panel (a): Full-width top — Dot-and-range plot with shape-matched pass@1 (filled) & pass@8 (hollow) ---
ax = fig.add_subplot(gs[0, :])
arm_specs = [
    ("vanilla", "vanilla", BLUE, "o"),
    ("our_method", "invpi_mean", TEAL, "D"),
    ("best_baseline", "grpo_std", VERMILION, "s"),
]
offsets = [-0.22, 0.0, 0.22]

for (arm, lbl, col, mk), off in zip(arm_specs, offsets):
    p1_means = [np.mean(arm_seed_vals(res, task, "pass1", arm)) for _, res, task in groups]
    p8_means = [np.mean(arm_seed_vals(res, task, "pass8", arm)) for _, res, task in groups]
    for gi, (_, res, task) in enumerate(groups):
        sv1 = arm_seed_vals(res, task, "pass1", arm)
        sv8 = arm_seed_vals(res, task, "pass8", arm)
        ax.plot([gi + off, gi + off], [min(sv1), max(sv1)], color=col, lw=1.4, alpha=0.65, zorder=3)
        ax.scatter([gi + off] * len(sv1), sv1, s=16, color=col, alpha=0.55, zorder=4)
        ax.plot([gi + off, gi + off], [min(sv8), max(sv8)], color=col, lw=1.1, alpha=0.5, ls=":", zorder=3)
    # pass@1 = solid filled method shape; pass@8 = hollow thick-edge matching method shape
    ax.scatter(x + off, p1_means, s=52, marker=mk, color=col, edgecolor="black", lw=0.7, label=lbl, zorder=6)
    ax.scatter(x + off, p8_means, s=58, marker=mk, facecolors="white", edgecolors=col, lw=1.8, zorder=6)

ax.scatter([], [], s=48, marker="o", facecolors="#333", edgecolors="black", lw=0.7, label="pass@1 (filled)")
ax.scatter([], [], s=52, marker="o", facecolors="white", edgecolors="#333", lw=1.8, label="pass@8 (open)")

for gi in range(len(groups) - 1):
    ax.axvline(gi + 0.5, color="#e0e4e8", lw=0.8)

ax.set_xticks(x)
ax.set_xticklabels([g[0].replace("\n", " ") for g in groups], fontsize=9.2)
ax.set_ylim(54, 102)
ax.set_ylabel("Exact verifier accuracy (%)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02),
          fontsize=9.2, ncol=3, columnspacing=0.9, handletextpad=0.35)
ax.text(-0.10, 1.18, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=10.0)

# --- Panel (b): Bottom-left — Static entropy threshold firing collapse ---
ax = fig.add_subplot(gs[1, 0])
fire_base = [get_fire(res, task, "base") for _, res, task in groups]
fire_our = [get_fire(res, task, "our") for _, res, task in groups]
w2 = 0.36
ax.bar(x - w2/2, fire_base, width=w2, color=NAVY, alpha=0.90, label="Base")
ax.bar(x + w2/2, fire_our, width=w2, color=TEAL, alpha=0.92, hatch="///", edgecolor="white", lw=0.3, label="invpi_mean")
for xi, vb, vo in zip(x, fire_base, fire_our):
    ax.text(xi - w2/2, vb + 1.3, f"{vb:.1f}", ha="center", va="bottom", fontsize=9.0)
    ax.text(xi + w2/2, vo + 1.3, f"{vo:.1f}", ha="center", va="bottom", fontsize=9.0)

ax.set_xticks(x)
ax.set_xticklabels(["Qwen\nGSM8K", "Qwen\nSVAMP", "Llama\nGSM8K", "Llama\nSVAMP"], fontsize=8.5)
ax.set_ylim(0, 68)
ax.set_ylabel(r"$\theta_H^{\mathrm{nat}}$ firing (%)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02),
          fontsize=9.2, ncol=2, columnspacing=0.8, handlelength=1.2, handletextpad=0.35)
ax.text(-0.24, 1.16, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=10.0)

# --- Panel (c): Bottom-right — GSM8K Parseability (0-100% scale, legend above) ---
ax = fig.add_subplot(gs[1, 1])
npd = AUD["weakness6_parseability_and_delayed_transfer"]["natural_parseability_decomposition"]
bars_c = [
    ("Qwen\nBase", npd["qwen_t3b"]["gsm8k_150"]["shared_base"]),
    ("Qwen\ninvpi", npd["qwen_t3b"]["gsm8k_150"]["our_method"]),
    ("Llama\nBase", npd["llama_t4"]["gsm8k_150"]["shared_base"]),
    ("Llama\ninvpi", npd["llama_t4"]["gsm8k_150"]["our_method"]),
]
xc = np.arange(len(bars_c))
p_parse = [b[1]["parseable_pct"] for b in bars_c]
p_cond = [b[1]["cond_correct_given_parseable_pct"] for b in bars_c]
p_cap = [b[1]["cap256_pct"] for b in bars_c]

w3 = 0.26
ax.bar(xc - w3, p_parse, width=w3, color=BLUE, alpha=0.90, label="Parseable")
ax.bar(xc, p_cond, width=w3, color=ORANGE, alpha=0.92, hatch="///", edgecolor="#664400", lw=0.4, label="Acc|parse")
ax.bar(xc + w3, p_cap, width=w3, color=GRAY, alpha=0.88, label="256-cap")

ax.set_xticks(xc)
ax.set_xticklabels([b[0] for b in bars_c], fontsize=9.2)
ax.set_ylim(0, 104)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("GSM8K traces (%)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02),
          fontsize=9.0, ncol=3, columnspacing=0.45, handlelength=0.95, handletextpad=0.25)
ax.text(-0.26, 1.16, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=10.0)

save_fig(fig, "fig4_natural_gsm8k_svamp")
