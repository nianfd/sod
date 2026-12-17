"""Recreate the paper's single-column Figure 1 with one consistent palette.

Palette used throughout the paper and this repository:
    TV = black, CDL = blue, SOD = green, LSOD = red, DIP = orange.
In panel (a), the fixed bilinear reference is the SOD setting (green dashed),
and the learned residual response belongs to LSOD (red).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "TV": "black",
    "CDL": "#1f77b4",
    "SOD": "#2ca02c",
    "LSOD": "#d62728",
    "DIP": "#ff7f0e",
}

# --- learned residual filter frequency response ---
f = np.load(ROOT / "results/checkpoints/flowers/lsod_scale_filters.npy")[0]
N = 64
F = np.fft.fftshift(np.fft.fft2(f[:, 0], s=(N, N)), axes=(-2, -1))
mag = np.abs(1.0 + F)
fx = np.fft.fftshift(np.fft.fftfreq(N))
r = np.sqrt(fx[None, :] ** 2 + fx[:, None] ** 2) / 0.5
bins = np.linspace(0, 1, 21)
rc = 0.5 * (bins[:-1] + bins[1:])
rad = np.array([
    mag[:, (r >= bins[i]) & (r < bins[i + 1])].mean()
    for i in range(len(bins) - 1)
])

# --- blur sweep on grayscale flowers ---
sigmas = np.array([0.1, 0.3, 0.5, 0.7])
blur = {
    "TV": [44.028368, 29.782625, 25.745471, 24.786480],
    "CDL": [38.796935, 27.858639, 24.733781, 23.869723],
    "SOD": [40.270609, 29.371860, 25.563881, 24.609889],
    "LSOD": [38.118095, 29.824455, 25.731055, 25.023099],
}

# --- parameter counts and runtime/PSNR ---
params = {"CDL": 20000, "SOD": 5000, "LSOD": 5450}
runtime = {"TV": 5, "DIP": 60, "CDL": 606.5, "SOD": 181.5, "LSOD": 1900}
avg_psnr = {"TV": 27.325, "DIP": 24.679, "CDL": 26.284, "SOD": 27.187, "LSOD": 27.609}

plt.rcParams.update({
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "lines.linewidth": 1.1,
    "lines.markersize": 3,
})
fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.72), dpi=300)

# (a) filter response: learned residual is LSOD; fixed bilinear is SOD.
ax = axes[0]
ax.plot(rc, rad, "-o", ms=2, color=COLORS["LSOD"], label="learned (LSOD)")
ax.axhline(1.0, color=COLORS["SOD"], ls="--", lw=0.8, label="fixed bilinear (SOD)")
ax.set_xlabel("normalized frequency")
ax.set_ylabel("magnitude")
ax.set_ylim(0, 1.35)
ax.grid(alpha=0.25)
ax.legend(loc="lower right", frameon=False)

# (b) blur sweep
ax = axes[1]
for name, vals in blur.items():
    ax.plot(sigmas, vals, "-o", color=COLORS[name], label=name)
ax.set_xlabel(r"blur $\sigma$")
ax.set_ylabel("PSNR (dB)")
ax.set_xticks(sigmas)
ax.grid(alpha=0.25)
ax.legend(ncol=2, loc="upper right", frameon=False, columnspacing=0.6, handlelength=1.0)

# (c) learned parameters
ax = axes[2]
names = list(params.keys())
vals = [params[n] / 1000.0 for n in names]
bars = ax.bar(names, vals, color=[COLORS[n] for n in names], width=0.6)
ax.set_ylabel("parameters (k)")
ax.set_ylim(0, 23)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:g}k", ha="center", va="bottom", fontsize=6)
ax.grid(axis="y", alpha=0.25)

# (d) runtime scatter with the same method colors as (b) and (c).
ax = axes[3]
offsets = {
    "TV": (4, 5),
    "DIP": (4, 7),
    "CDL": (4, -9),
    "SOD": (0, 7),
    "LSOD": (-2, -11),
}
alignments = {"TV": "left", "DIP": "left", "CDL": "left", "SOD": "center", "LSOD": "right"}
for name in ["TV", "DIP", "CDL", "SOD", "LSOD"]:
    ax.scatter(runtime[name], avg_psnr[name], s=18, label=name,
               color=COLORS[name], zorder=3)
    ax.annotate(name, (runtime[name], avg_psnr[name]), xytext=offsets[name],
                textcoords="offset points", fontsize=5.5, ha=alignments[name])
ax.set_xscale("log")
ax.set_xlabel("per-image time (s, log)")
ax.set_ylabel("mean grayscale PSNR (dB)")
ax.set_xlim(3, 3000)
ax.set_ylim(24.1, 28.35)
ax.grid(alpha=0.25, which="both")

# Place the subfigure captions below the panels, not above them.
fig.subplots_adjust(left=0.055, right=0.995, top=0.96, bottom=0.33, wspace=0.38)
subcaptions = ["(a) Filter response", "(b) PSNR vs. blur", "(c) Learned parameters", "(d) PSNR vs. time"]
for ax, cap in zip(axes, subcaptions):
    pos = ax.get_position()
    fig.text(pos.x0 + pos.width / 2, 0.025, cap, ha="center", va="bottom", fontsize=6.2)

out = ROOT / "results/figures/summary_parameters_time.png"
fig.savefig(out, bbox_inches="tight")
print("saved", out)
