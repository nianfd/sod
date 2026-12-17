import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

COLORS = {"TV": "black", "CDL": "#1f77b4", "SOD": "#2ca02c", "LSOD": "#d62728", "DIP": "#ff7f0e", "Wavelets": "#9467bd"}
from pathlib import Path

SIZE = 256
root = Path(".")
pil = root / "results"
img = Image.open(root / "data/gray/flowers.png").convert("L").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
ref = np.asarray(img, dtype=np.float64) / 255.0
Fimg = np.fft.fft2(ref)
fx = np.fft.fftfreq(SIZE)[None, :]
fy = np.fft.fftfreq(SIZE)[:, None]
r = np.sqrt(fx ** 2 + fy ** 2) / 0.5
bands = np.linspace(0, 1, 11)
masks = [(r >= bands[i]) & (r < bands[i + 1]) for i in range(len(bands) - 1)]

recs = {
    "SOD": "flowers__sod.npy",
    "LSOD": "flowers__lsod.npy",
    "TV": "flowers__tv.npy",
    "DIP": "flowers__dip.npy",
}
# band error plot
fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=220)
xc = 0.5 * (bands[:-1] + bands[1:])
for name, fn in recs.items():
    rec = np.load(pil / "arrays" / "gray" / fn)
    F = np.fft.fft2(rec)
    err = np.abs(F - Fimg) ** 2
    refe = np.abs(Fimg) ** 2
    be = [err[m].sum() / (refe[m].sum() + 1e-30) for m in masks]
    ax.plot(xc, be, "-o", ms=3, label=name, color=COLORS[name])
ax.set_yscale("log")
ax.set_xlabel("normalized frequency band")
ax.set_ylabel("relative band error")
ax.set_ylim(1e-5, 3)
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(root / "results/figures" / "band_errors_from_script.png", bbox_inches="tight")
plt.close(fig)

# blur sweep; values from the pilot runs on flowers
sigma = np.array([0.1, 0.3, 0.5, 0.7])
psnr = {
    "CDL tuned": [38.797, 27.859, 24.734, 23.870],
    "SOD": [40.271, 29.372, 25.564, 24.610],
    "LSOD": [38.118, 29.824, 25.731, 25.023],
    "TV": [44.028, 29.783, 25.745, 24.786],
    "DIP": [33.181, 26.873, 24.186, 23.592],
    "Wavelets": [32.706, 26.389, 23.654, 22.973],
}
fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=220)
for name, vals in psnr.items():
    ax.plot(sigma, vals, "-o", ms=4, label=name, color=COLORS.get(name, None))
ax.set_xlabel(r"blur $\sigma$")
ax.set_ylabel("PSNR (dB)")
ax.set_xticks(sigma)
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(root / "results/figures" / "blur_sweep_from_script.png", bbox_inches="tight")
print("saved figures")
