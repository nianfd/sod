"""Schematic of the final shared-code cross-scale dictionary parameterization."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures/architecture.png"
plt.rcParams.update({"font.size": 12, "mathtext.fontset": "dejavusans"})


def box(ax, x, y, w, h, text, fc, ec, fs=12):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                       linewidth=1.5, facecolor=fc, edgecolor=ec, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, zorder=3, linespacing=1.35)


def arrow(ax, a, b, color="#34495e", rad=0.0, lw=1.8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16,
                                 linewidth=lw, color=color, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))


fig, ax = plt.subplots(figsize=(14.5, 7.2))
ax.set_xlim(0, 14.5); ax.set_ylim(0, 7.2); ax.axis("off")
fig.patch.set_facecolor("white")

ax.text(7.25, 6.86, "Cross-scale dictionary parameterization with a shared sparse code",
        ha="center", va="center", fontsize=19, weight="bold")
ax.text(7.25, 6.46, "SOD: fixed bilinear scale operator   |   LSOD: bilinear + learnable residual filter",
        ha="center", va="center", fontsize=11.5, color="#4b5563")

box(ax, 0.35, 2.85, 2.55, 1.55,
    "Base dictionary $D_0$\n$K=50$ atoms\n$10\\times10$, unit norm", "#e8f1ff", "#3776ab", 13)
box(ax, 3.55, 5.12, 3.05, 0.95,
    "Shared sparse code $z\\in\\mathbb{R}^{K}$\n50 code maps, one per atom", "#fff4d6", "#c98b00", 12)
box(ax, 3.25, 3.78, 3.3, 0.9,
    "Fine scale:  $\\mathrm{U}_{0,k}(d_{0,k})$\n(identity + normalization)", "#e6f6ee", "#218c5a", 12)
box(ax, 3.25, 1.78, 3.3, 1.0,
    "Coarse scale:  $\\mathrm{U}_{1,k}(d)=G_{1,k}(d)/q_{1,k}$\nbilinear $\\rightarrow$ residual $3\\times3$ filter", "#e6f6ee", "#218c5a", 11.5)
arrow(ax, (2.9, 3.65), (3.25, 4.15))
arrow(ax, (2.9, 3.45), (3.25, 2.35), rad=-0.08)
arrow(ax, (4.65, 5.12), (4.65, 4.68))
arrow(ax, (6.55, 5.35), (6.55, 2.28), rad=0.30, lw=1.4)

box(ax, 7.15, 2.75, 3.0, 1.55,
    "Effective atoms\n$\\tilde d_{s,k}$\nshared $z_k$ couples scales", "#f2edff", "#6f42c1", 12)
arrow(ax, (6.55, 4.2), (7.15, 3.75))
arrow(ax, (6.55, 2.3), (7.15, 3.2))

box(ax, 10.75, 2.75, 3.35, 1.55,
    "Shared-code synthesis\n$x=\\sum_{s,k} z_k * \\tilde d_{s,k}$\n$x\\in\\mathbb{R}^{256\\times256}$",
    "#fdecec", "#c0392b", 12.5)
arrow(ax, (10.15, 3.5), (10.75, 3.5))

box(ax, 10.45, 0.7, 3.85, 1.25,
    "Observation: $y=A x$ (full convolution)\n$A$: known $10\\times10$ Gaussian blur\nloss: $\\frac{1}{2}\\|Ax-y\\|_2^2+\\lambda\\|z\\|_1$",
    "#f5f5f5", "#555555", 11.5)
arrow(ax, (12.4, 2.75), (12.4, 1.95))

ax.text(0.35, 1.22,
        "5,000 base parameters\n+ 450 residual filter parameters\n(3×3 residual per atom per coarse scale)",
        ha="left", va="center", fontsize=11.5, color="#374151",
        bbox=dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#cbd5e1"))
ax.text(0.35, 0.28,
        "The normalization is nonlinear; the local Jacobian analysis explicitly includes its derivative.",
        ha="left", va="center", fontsize=9.5, color="#6b7280")

fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
print("saved", OUT)
