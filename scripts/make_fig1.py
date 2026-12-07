#!/usr/bin/env python3
"""Build crisp 1:1 JMLR print-scale (6.0 x 5.2 in) vector Figure 1 with >=9.5pt printed labels."""

import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.0,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

fig = plt.figure(figsize=(6.0, 5.25), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 600)
ax.set_ylim(0, 525)
ax.axis("off")

def box(x, y, w, h, fc="#ffffff", ec="#b8c4d4", lw=0.9, r=6, zorder=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(p)
    return p

def arrow(x1, y1, x2, y2, color="#3b4859", lw=1.05, ls="-", ms=8, zorder=4):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.32}",
                        color=color, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(a)

# ===================== PANEL (a): Top-Left (x=4..296, y=200..521) =====================
box(4, 200, 292, 321, fc="#fbfcfe", ec="#b8c4d4", lw=1.0, r=7)
box(10, 488, 280, 27, fc="#eef3f9", ec="#c5d2e3", lw=0.7, r=4, zorder=2)
ax.text(150, 501.5, "(a) Single-Decision Geometry", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color="#0e2240", zorder=3)

ax.text(150, 474, r"Matched mass $q_A = q_B$, equal reward", ha="center", va="center", fontsize=9.8, color="#1c2430")

# Strategy A box
box(12, 392, 162, 70, fc="#e5f5ee", ec="#007a5a", lw=0.9, r=5, zorder=2)
ax.text(93, 450, "Strategy A (4 aliases)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#004d38", zorder=3)
for i, lx in enumerate([20, 58, 96, 134], 1):
    box(lx, 416, 30, 22, fc="#c0e8d7", ec="#007a5a", lw=0.7, r=3, zorder=3)
    ax.text(lx + 15, 427, rf"$a_{i}$", ha="center", va="center", fontsize=10.0, zorder=4)
ax.text(93, 403, r"$C_A = 1/4$", ha="center", va="center", fontsize=9.8, zorder=3)

# Strategy B box
box(182, 392, 106, 70, fc="#e4effa", ec="#0066a4", lw=0.9, r=5, zorder=2)
ax.text(235, 450, "Strategy B", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#003f66", zorder=3)
box(206, 416, 58, 22, fc="#bfd9f2", ec="#0066a4", lw=0.7, r=3, zorder=3)
ax.text(235, 427, r"$b_1$", ha="center", va="center", fontsize=10.0, zorder=4)
ax.text(235, 403, r"$C_B = 1$", ha="center", va="center", fontsize=9.8, zorder=3)

arrow(80, 392, 80, 370)
arrow(220, 392, 220, 370)

# Subbox left: Tabular softmax flow
box(12, 208, 134, 159, fc="#ffffff", ec="#c5d2e3", lw=0.8, r=5, zorder=2)
ax.text(79, 354, "Tabular flow (Sec. 3)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1c2430", zorder=3)
arrow(30, 260, 136, 260, color="#333", lw=0.9, ms=7)
arrow(30, 260, 30, 336, color="#333", lw=0.9, ms=7)
ax.text(20, 300, r"$-\Delta L$", ha="center", va="center", fontsize=8.8, color="#333", rotation=90, zorder=4)
xs = np.linspace(31, 126, 40)
ys = 262 + 56 * (1 - np.exp(-(xs - 31) / 38.0))
ax.plot(xs, ys, color="#0072B2", lw=1.8, zorder=4)
ax.scatter([xs[-1]], [ys[-1]], s=18, color="#0072B2", zorder=5)
ax.text(84, 330, r"$-\Delta L > 0$", ha="center", va="center", fontsize=9.3, color="#004d7a", zorder=4)
ax.text(86, 274, "B gains", ha="center", va="center", fontsize=9.2, color="#333", zorder=4)
ax.text(83, 245, r"Update step $t$", ha="center", va="center", fontsize=8.8, color="#333", zorder=3)
ax.text(79, 222, r"($C_A < C_B$)", ha="center", va="center", fontsize=9.2, zorder=3)

# Subbox right: Shared parameters tangent
box(152, 208, 136, 159, fc="#ffffff", ec="#c5d2e3", lw=0.8, r=5, zorder=2)
ax.text(220, 354, "Shared params (Thm. 15)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1c2430", zorder=3)
arrow(168, 260, 278, 260, color="#333", lw=0.9, ms=7)
arrow(168, 260, 168, 336, color="#333", lw=0.9, ms=7)
ax.text(159, 300, r"$-\Delta L$", ha="center", va="center", fontsize=8.8, color="#333", rotation=90, zorder=4)
xs2 = np.linspace(169, 268, 40)
ax.plot([169, 270], [297, 297], color="#888", lw=0.7, ls=":", zorder=3)
ax.plot(xs2, 297 + 23 * (1 - np.exp(-(xs2 - 169) / 45.0)), color="#0072B2", lw=1.7, zorder=4)
ax.plot(xs2, 297 - 22 * (1 - np.exp(-(xs2 - 169) / 45.0)), color="#D55E00", lw=1.7, ls="--", zorder=4)
ax.text(225, 330, "B gains (+)", ha="center", va="center", fontsize=9.0, color="#0072B2", zorder=4)
ax.text(225, 270, "A gains (rev.)", ha="center", va="center", fontsize=9.0, color="#D55E00", zorder=4)
ax.text(222, 245, r"Update step $t$", ha="center", va="center", fontsize=8.8, color="#333", zorder=3)
ax.text(220, 222, r"$\langle \nabla_\theta L, \mathbb{E}[U_t(g^{(m)})] \rangle$", ha="center", va="center", fontsize=8.7, zorder=3)

# ===================== PANEL (b): Top-Right (x=304..596, y=200..521) =====================
box(304, 200, 292, 321, fc="#fbfcfe", ec="#b8c4d4", lw=1.0, r=7)
box(310, 488, 280, 27, fc="#eef3f9", ec="#c5d2e3", lw=0.7, r=4, zorder=2)
ax.text(450, 501.5, "(b) Multi-Token Branching & Gate", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color="#0e2240", zorder=3)

# Prefix box
box(312, 418, 84, 58, fc="#f3f0fa", ec="#6a4c93", lw=0.9, r=5, zorder=2)
ax.text(354, 458, "Prefix", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#442c66", zorder=3)
ax.text(354, 435, r"$h_1 \cdots h_d$", ha="center", va="center", fontsize=9.8, zorder=3)

# Predictable gate box
arrow(396, 447, 414, 447)
box(416, 414, 172, 66, fc="#fff4e5", ec="#c96a00", lw=0.9, r=5, zorder=2)
ax.text(502, 466, "Predictable gate", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#7a3e00", zorder=3)
ax.text(502, 447, r"$\{\tau_H = t\} \in \mathcal{F}_{t-1}$", ha="center", va="center", fontsize=9.8, zorder=3)
ax.text(502, 427, "Known vs. detected pos.", ha="center", va="center", fontsize=9.3, color="#333", zorder=3)

# Decomposition box (left), linked cleanly to branch node and leaves
box(312, 314, 102, 82, fc="#ffffff", ec="#c5d2e3", lw=0.8, r=5, zorder=2)
ax.text(363, 381, "Channels", ha="center", va="center", fontsize=9.6, fontweight="bold", zorder=3)
ax.text(363, 358, "1. Selection", ha="center", va="center", fontsize=9.4, zorder=3)
ax.text(363, 332, r"2. Execution $\rho_m$", ha="center", va="center", fontsize=9.2, zorder=3)

# Branch node t (position)
arrow(450, 414, 450, 376)
arrow(414, 358, 431, 358, color="#6a4c93", lw=0.9, ls="--", ms=7)
c = Circle((450, 358), 17, facecolor="#ffe4c4", edgecolor="#c96a00", linewidth=1.1, zorder=3)
ax.add_patch(c)
ax.text(450, 358, r"$t$", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#7a3e00", zorder=4)

# Execution channel connector to leaves
ax.plot([414, 474, 474], [332, 332, 332], color="#6a4c93", lw=0.9, ls=":", zorder=2)
arrow(474, 332, 493, 332, color="#6a4c93", lw=0.9, ls="--", ms=7)

# Branch arrows to Strategy A & B
arrow(467, 365, 493, 376)
arrow(467, 350, 493, 339)
box(495, 358, 93, 40, fc="#e5f5ee", ec="#007a5a", lw=0.9, r=4, zorder=2)
ax.text(541.5, 386, "A aliases", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#004d38", zorder=3)
ax.text(541.5, 369, r"$a_1\!\cdots a_k\!\to\!\rho_A$", ha="center", va="center", fontsize=9.4, zorder=3)

box(495, 314, 93, 38, fc="#e4effa", ec="#0066a4", lw=0.9, r=4, zorder=2)
ax.text(541.5, 333, r"$b_1 \to \rho_B$", ha="center", va="center", fontsize=9.6, zorder=3)

# Bottom summary inside Panel (b)
box(312, 208, 276, 94, fc="#ffffff", ec="#c5d2e3", lw=0.8, r=5, zorder=2)
ax.text(450, 287, "Fixed-History Branch Regimes (Sec. 8)", ha="center", va="center", fontsize=9.6, fontweight="bold", zorder=3)
ax.text(320, 265, r"• Raw LOO: zero tabular bias ($12.1{\times}$ var.)", ha="left", va="center", fontsize=9.2, zorder=3)
ax.text(320, 243, r"• Mean-IS ($\tau\!=\!0.03$): $0.64/0.63{\times}$ var.", ha="left", va="center", fontsize=9.2, zorder=3)
ax.text(320, 221, "• Delayed gate: rare hits at known branch", ha="left", va="center", fontsize=9.2, zorder=3)

# ===================== PANEL (c): Bottom Full-Width (x=4..596, y=4..192) =====================
box(4, 4, 592, 188, fc="#fbfcfe", ec="#b8c4d4", lw=1.0, r=7)
box(10, 159, 580, 27, fc="#eef3f9", ec="#c5d2e3", lw=0.7, r=4, zorder=2)
ax.text(300, 172.5, "(c) Natural RLVR Static-Gate Crossing (GSM8K & SVAMP, Sec. 9)",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0e2240", zorder=3)

# Left curve: Base response-level max entropy schematic
ax.text(104, 142, "Base checkpoint (schematic)", ha="center", va="center", fontsize=9.6, fontweight="bold")
x0, y0, pw, ph = 24, 46, 160, 78
ax.plot([x0, x0 + pw], [y0, y0], color="#333", lw=0.9)
ax.plot([x0, x0], [y0, y0 + ph], color="#333", lw=0.9)
xg = np.linspace(0, 4, 200)
yg = np.exp(-0.5 * ((xg - 2.15) / 0.72) ** 2)
xp = x0 + (xg / 4.0) * pw
yp = y0 + yg * (ph - 8)
ax.fill_between(xp, y0, yp, color="#d8d4ec", alpha=0.72, zorder=2)
ax.plot(xp, yp, color="#6a4c93", lw=1.3, zorder=3)
mask = xg >= 2.2235
ax.fill_between(xp[mask], y0, yp[mask], color="#009E73", alpha=0.40, zorder=3)
xt = x0 + (2.2235 / 4.0) * pw
ax.plot([xt, xt], [y0, y0 + ph], color="#D55E00", lw=1.4, ls="--", zorder=4)
ax.text(xt + 37, y0 + 56, "Higher\nfiring", ha="center", va="center", fontsize=9.4, color="#00664b", linespacing=0.95)
ax.text(104, 24, "Max entropy (first 128 pos.)", ha="center", va="center", fontsize=9.3)

# Middle arrow
arrow(190, 84, 232, 84, lw=1.2, ms=9)
ax.text(211, 100, "RLVR", ha="center", va="center", fontsize=9.6, fontweight="bold")

# Middle curve: Trained checkpoint response-level max entropy
ax.text(312, 142, "Trained checkpoint (schematic)", ha="center", va="center", fontsize=9.5, fontweight="bold")
x1 = 240
ax.plot([x1, x1 + pw], [y0, y0], color="#333", lw=0.9)
ax.plot([x1, x1], [y0, y0 + ph], color="#333", lw=0.9)
yg2 = np.exp(-0.5 * ((xg - 1.25) / 0.42) ** 2)
xp2 = x1 + (xg / 4.0) * pw
yp2 = y0 + yg2 * (ph - 4)
ax.fill_between(xp2, y0, yp2, color="#d8d4ec", alpha=0.72, zorder=2)
ax.plot(xp2, yp2, color="#6a4c93", lw=1.3, zorder=3)
xt2 = x1 + (2.2235 / 4.0) * pw
ax.plot([xt2, xt2], [y0, y0 + ph], color="#D55E00", lw=1.4, ls="--", zorder=4)
ax.text(xt2 + 34, y0 + 62, "Low\nfiring", ha="center", va="center", fontsize=9.4, color="#b34700", linespacing=0.95)
ax.text(xt2 + 34, y0 + 26, r"$\theta_H^{\mathrm{nat}}\!=\!2.22$", ha="center", va="center", fontsize=8.8, color="#b34700")
ax.text(320, 24, "Max entropy (first 128 pos.)", ha="center", va="center", fontsize=9.3)

# Right summary box inside Panel (c)
box(410, 16, 178, 134, fc="#ffffff", ec="#c5d2e3", lw=0.8, r=5, zorder=2)
ax.text(499, 134, "Observed Measurements", ha="center", va="center", fontsize=9.6, fontweight="bold", zorder=3)
ax.text(417, 108, "• GSM8K: Qwen 8.6%,", ha="left", va="center", fontsize=9.1, zorder=3)
ax.text(426, 92, "Llama 3.0% firing", ha="left", va="center", fontsize=9.1, zorder=3)
ax.text(417, 68, "• Parseability drives", ha="left", va="center", fontsize=9.1, zorder=3)
ax.text(426, 52, "pass@1 rise (Fig. 4c)", ha="left", va="center", fontsize=9.1, color="#444", zorder=3)
ax.text(417, 29, r"• Blinded $\kappa$ LB $< 0.60$", ha="left", va="center", fontsize=9.1, zorder=3)

repo_root = Path(__file__).resolve().parent.parent
fig_dir = repo_root / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
svg_path = fig_dir / "fig1_mechanism_overview.svg"
pdf_path = fig_dir / "fig1_mechanism_overview.pdf"
png_path = fig_dir / "fig1_mechanism_overview.png"

fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.03)
fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print(f"Saved: {pdf_path.relative_to(repo_root)}, {svg_path.relative_to(repo_root)}, {png_path.relative_to(repo_root)}")
