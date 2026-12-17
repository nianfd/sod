import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

fp = Path("results/checkpoints/flowers/lsod_scale_filters.npy")
f = np.load(fp)[0]
K = f.shape[0]
M = f[:, 0].reshape(K, -1)
s = np.linalg.svd(M, compute_uv=False)
energy = s ** 2 / np.sum(s ** 2)
N = 64
F = np.fft.fftshift(np.fft.fft2(f[:, 0], s=(N, N)), axes=(-2, -1))
mag = np.abs(1.0 + F)
fx = np.fft.fftshift(np.fft.fftfreq(N))
r = np.sqrt(fx[None, :] ** 2 + fx[:, None] ** 2) / 0.5
bins = np.linspace(0, 1, 21)
rc = 0.5 * (bins[:-1] + bins[1:])
rad = []
for i in range(len(bins) - 1):
    m = (r >= bins[i]) & (r < bins[i + 1])
    rad.append(mag[:, m].mean() if m.any() else np.nan)
rad = np.array(rad)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7})
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), dpi=300)
im = axes[0].imshow(f.mean(axis=0)[0], cmap="coolwarm", vmin=-0.3, vmax=0.3)
axes[0].set_title("Mean residual filter")
axes[0].set_xticks([]); axes[0].set_yticks([])
fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

axes[1].plot(rc, rad, "-o", ms=2.5, label=r"learned $|1+\hat f(\omega)|$")
axes[1].axhline(1.0, color="k", ls="--", lw=0.8, label="fixed bilinear")
axes[1].set_xlabel("normalized frequency")
axes[1].set_ylabel("magnitude")
axes[1].set_title("Residual frequency response")
axes[1].set_ylim(0, 1.35)
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=6.5)

axes[2].plot(np.arange(1, 10), energy[:9], "-o", ms=2.5)
axes[2].set_xlabel("singular value index")
axes[2].set_ylabel("energy fraction")
axes[2].set_title("Per-atom filter spectrum")
axes[2].grid(alpha=0.3)

fig.tight_layout(pad=0.5)
out = Path("results/figures")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "learned_scale_filter_analysis_paper.png", bbox_inches="tight")
print("saved", out / "learned_scale_filter_analysis_paper.png")
