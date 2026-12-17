"""Repository-only diagnostic: why no texture-adaptive claim is made."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/figures"
img_rows = list(csv.DictReader(open(ROOT / "results/tables/texture_energy_images.csv", encoding="utf-8")))
patch_summary = list(csv.DictReader(open(ROOT / "results/tables/texture_energy_image_summary.csv", encoding="utf-8")))

plt.rcParams.update({"font.size": 8.0, "axes.labelsize": 8.0, "axes.titlesize": 9.0,
                     "xtick.labelsize": 7.0, "ytick.labelsize": 7.0})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
for dataset, marker, color, label in [("gray_ref", "o", "tab:blue", "four reference images"),
                                       ("set5", "^", "tab:orange", "Set5")]:
    rr = [r for r in img_rows if r["dataset"] == dataset]
    axes[0].scatter([float(r["high_frequency_fraction"]) for r in rr],
                    [float(r["delta_psnr_lsod_minus_tv"]) for r in rr],
                    marker=marker, s=55, color=color, label=label, zorder=3)
    for r in rr:
        axes[0].annotate(r["image"].replace("set5_", ""),
                         (float(r["high_frequency_fraction"]), float(r["delta_psnr_lsod_minus_tv"])),
                         xytext=(4, 4), textcoords="offset points", fontsize=6.5)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_xlabel("high-frequency energy fraction ($r\\geq 0.5$)")
axes[0].set_ylabel("$\\Delta$PSNR = LSOD $-$ TV (dB)")
axes[0].set_title("Image-level gain vs. high-frequency energy")
axes[0].grid(alpha=0.25)
axes[0].legend(fontsize=7, loc="lower right")

names = [r["image"].replace("set5_", "") for r in patch_summary]
rho = [float(r["spearman_rho"]) for r in patch_summary]
colors = ["tab:blue"] * 4 + ["tab:orange"] * 5
axes[1].bar(np.arange(len(names)), rho, color=colors)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_xticks(np.arange(len(names))); axes[1].set_xticklabels(names, rotation=45, ha="right")
axes[1].set_ylabel("per-image Spearman $\\rho$")
axes[1].set_title("Patch-level HF-energy correlation (inconclusive)")
axes[1].grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "texture_energy_diagnostic.png", bbox_inches="tight")
print("saved", FIG / "texture_energy_diagnostic.png")
