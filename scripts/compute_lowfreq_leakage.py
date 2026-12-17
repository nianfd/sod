"""Low-frequency leakage of learned base dictionaries at the half-max blur cutoff."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
from pathlib import Path

BASE = Path("results/checkpoints/leakage")
imgs = ["flowers", "forest", "animal", "mushroom"]
# half-maximum radius from the normalized 10x10 Gaussian kernel (sigma=0.3)
t = np.linspace(-1, 1, 10)
g = np.exp(-0.5 * (t / 0.3) ** 2)
k = g[None, :] * g[:, None]
k /= k.sum()
F = np.fft.fftshift(np.fft.fft2(k, s=(512, 512)))
mag = np.abs(F)
fy = np.fft.fftshift(np.fft.fftfreq(512))
R = np.sqrt(fy[None, :] ** 2 + fy[:, None] ** 2)
bins = np.linspace(0, 0.5, 201)
centers = 0.5 * (bins[:-1] + bins[1:])
prof = np.array([
    mag[(R >= bins[i]) & (R < bins[i + 1])].mean()
    for i in range(len(bins) - 1)
])
fc = centers[np.where(prof < mag[256, 256] / 2)[0][0]]
out = {"fc_cycles_per_pixel": float(fc), "models": {}}
atom_ratios = {}
for kind, pat in [
    ("SOD", "{img}__sod_base_dict.npy"),
    ("LSOD", "{img}__lsod_base_dict.npy"),
]:
    vals = []
    per_image = {}
    for img in imgs:
        D = np.load(BASE / pat.format(img=img))
        D = D[:, 0] if D.ndim == 4 else D
        ratios = []
        for atom in D:
            Fb = np.fft.fftshift(np.fft.fft2(atom, s=(512, 512)))
            P = np.abs(Fb) ** 2
            ratios.append(float(P[R <= fc].sum() / P.sum()))
        ratios = np.array(ratios)
        vals.append(ratios)
        per_image[img] = {
            "mean": float(ratios.mean()),
            "median": float(np.median(ratios)),
            "min": float(ratios.min()),
            "max": float(ratios.max()),
            "frac_gt_0.2": float((ratios > 0.2).mean()),
        }
    allv = np.concatenate(vals)
    atom_ratios[kind] = allv
    out["models"][kind] = {
        "per_image": per_image,
        "mean": float(allv.mean()),
        "median": float(np.median(allv)),
        "min": float(allv.min()),
        "max": float(allv.max()),
        "frac_gt_0.2": float((allv > 0.2).mean()),
    }
Path("results/lowfreq_leakage.json").write_text(
    json.dumps(out, indent=2)
)
np.savez_compressed("results/lowfreq_leakage_atoms.npz", **atom_ratios)
print(json.dumps(out, indent=2))
