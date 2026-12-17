"""Bottom band panels (e)-(g) used in the restored combined Figure 1."""
from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/figures"
COLORS = {"TV": "black", "CDL": "#1f77b4", "SOD": "#2ca02c", "LSOD": "#d62728"}
ORDER = ["TV", "CDL", "SOD", "LSOD"]
plt.rcParams.update({
    "font.size": 8.4, "axes.titlesize": 8.8, "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "legend.fontsize": 7.2,
    "lines.linewidth": 1.1, "lines.markersize": 2.4,
})
rows = list(csv.DictReader(open(ROOT / "results/tables/band_errors_summary.csv", encoding="utf-8")))
centers = (np.arange(10) + 0.5) / 10
fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.85), dpi=300, constrained_layout=True)
specs = [("gray_ref", "(e) Gray reference"), ("set5", "(f) Set5"), ("color", "(g) Color reference")]
for j, (dataset, title) in enumerate(specs):
    ax = axes[j]
    ax.axvspan(0.4, 0.6, color="0.88", alpha=0.7, lw=0, zorder=0)
    for name in ORDER:
        rr = sorted([x for x in rows if x["dataset"] == dataset and x["method"].lower() == name.lower()],
                    key=lambda x: int(x["band"]))
        ax.semilogy(centers, [float(x["mean_E_b"]) for x in rr], "-o", ms=2.1,
                    color=COLORS[name], label=name)
    ax.set_xlim(0, 1); ax.set_ylim(1e-5, 3)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("normalized radial frequency")
    # Match panels (a)-(d): subfigure captions sit below the x-axis label.
    ax.text(0.5, -0.38, title, transform=ax.transAxes,
            ha="center", va="top", fontsize=8.4, clip_on=False)
    ax.grid(alpha=0.22, which="both")
    if j == 0:
        ax.set_ylabel("mean band error $E_b$")
        ax.legend(loc="lower right", frameon=False, ncol=2, columnspacing=0.4,
                  handlelength=1.1, handletextpad=0.3)
    else:
        ax.tick_params(labelleft=False)
out = FIG / "band_error_panels.png"
fig.savefig(out, bbox_inches="tight")
print("saved", out)

# Compose the restored four-panel scale-operator summary (top) with the new
# band panels (e)-(g) to form the paper's Figure 1.
from PIL import Image
top_path = FIG / "summary_parameters_time.png"
if top_path.exists():
    top = Image.open(top_path).convert("RGB")
    bottom = Image.open(out).convert("RGB")
    width = top.width
    bottom = bottom.resize((width, round(bottom.height * width / bottom.width)),
                           Image.Resampling.LANCZOS)
    gap = 10
    canvas = Image.new("RGB", (width, top.height + gap + bottom.height), "white")
    canvas.paste(top, (0, 0))
    canvas.paste(bottom, (0, top.height + gap))
    canvas.save(FIG / "scale_operator_and_band_summary.png", dpi=(300, 300))
    print("saved", FIG / "scale_operator_and_band_summary.png")
else:
    print("warning: run make_summary_parameters_time.py first to compose the paper figure")
