"""Figure 1 of the revised manuscript: one filter panel + three band panels."""
from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/figures"
COLORS = {"TV": "black", "CDL": "#1f77b4", "SOD": "#2ca02c", "LSOD": "#d62728"}
FIG_ORDER = ["TV", "CDL", "SOD", "LSOD"]

plt.rcParams.update({
    "font.size": 6.2, "axes.titlesize": 6.6, "axes.labelsize": 6.0,
    "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.3,
    "lines.linewidth": 1.0, "lines.markersize": 2.4,
    "figure.dpi": 300, "savefig.dpi": 300,
})

# Load summary: rows dataset, method, band, mean_E_b.
rows = list(csv.DictReader(open(ROOT / "results/tables/band_errors_summary.csv", encoding="utf-8")))
centers = (np.arange(10) + 0.5) / 10

# Filter response: relative learned residual modulation and fixed bilinear reference.
f = np.load(ROOT / "results/checkpoints/flowers/lsod_scale_filters.npy")[0]
N = 64
F = np.fft.fftshift(np.fft.fft2(f[:, 0], s=(N, N)), axes=(-2, -1))
mag = np.abs(1.0 + F)
fx = np.fft.fftshift(np.fft.fftfreq(N))
r = np.sqrt(fx[None, :] ** 2 + fx[:, None] ** 2) / 0.5
bins = np.linspace(0, 1, 21)
rc = 0.5 * (bins[:-1] + bins[1:])
rad = np.array([mag[:, (r >= bins[i]) & (r < bins[i + 1])].mean()
                for i in range(len(bins) - 1)])

fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), dpi=300,
                         constrained_layout=True)
ax = axes[0]
ax.plot(rc, rad, "-o", ms=2.0, color=COLORS["LSOD"], label="learned (LSOD)")
ax.axhline(1.0, color=COLORS["SOD"], ls="--", lw=0.8, label="fixed bilinear (SOD)")
ax.set_xlabel("normalized frequency")
ax.set_ylabel("magnitude")
ax.set_ylim(0, 1.35)
ax.grid(alpha=0.25)
ax.legend(loc="lower right", frameon=False, handlelength=1.2)
ax.set_title("(a) Residual response", loc="left", pad=2)

panel_specs = [
    ("gray_ref", axes[1], "(b) Gray reference"),
    ("set5", axes[2], "(c) Set5"),
    ("color", axes[3], "(d) Color reference"),
]
for dataset, ax, title in panel_specs:
    ax.axvspan(0.4, 0.6, color="0.88", alpha=0.7, lw=0, zorder=0)
    for name in FIG_ORDER:
        rr = [x for x in rows if x["dataset"] == dataset and x["method"].lower() == name.lower()]
        rr = sorted(rr, key=lambda x: int(x["band"]))
        vals = np.array([float(x["mean_E_b"]) for x in rr])
        ax.semilogy(centers, vals, "-o", ms=2.1, color=COLORS[name], label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(1e-5, 3)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(alpha=0.22, which="both")
    ax.set_title(title, loc="left", pad=2)
    if ax in (axes[1], axes[2], axes[3]):
        ax.set_xlabel("normalized radial frequency")
    if ax is axes[1]:
        ax.set_ylabel("mean band error $E_b$")
    if ax in (axes[2], axes[3]):
        ax.tick_params(labelleft=False)
    if dataset == "gray_ref":
        ax.legend(loc="lower right", frameon=False, ncol=2, columnspacing=0.4,
                  handlelength=1.1, handletextpad=0.3)

out = FIG / "band_error_summary.png"
fig.savefig(out, bbox_inches="tight")
print("saved", out)
