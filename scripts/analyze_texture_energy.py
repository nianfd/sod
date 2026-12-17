"""Exploratory high-frequency-energy analysis for the LSOD-minus-TV PSNR gain.

No texture-adaptive claim is made: the 64x64 patch analysis is not monotone
within each image, and the image-level trend across all nine images is driven
by the reference-vs-Set5 split.  This script records the diagnostic in the
repository without promoting it into a manuscript claim.
"""
from pathlib import Path
import csv

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SIZE = 256
PATCH = 64
STRIDE = 16


def read_gray(folder, name):
    return np.asarray(
        Image.open(ROOT / "data" / folder / f"{name}.png").convert("L")
        .resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.float64
    ) / 255.0


def hf_fraction(img):
    P = np.abs(np.fft.fft2(img)) ** 2
    fx = np.fft.fftfreq(img.shape[1])[None, :]
    fy = np.fft.fftfreq(img.shape[0])[:, None]
    r = np.sqrt(fx ** 2 + fy ** 2) / 0.5
    return float(P[r >= 0.5].sum() / P.sum())


def psnr(rec, clean):
    return float(10 * np.log10(1.0 / np.mean((rec - clean) ** 2)))


def main():
    sets = [
        ("gray_ref", "gray", ["flowers", "forest", "animal", "mushroom"]),
        ("set5", "set5", ["set5_baby", "set5_bird", "set5_butterfly", "set5_head", "set5_woman"]),
    ]
    image_rows, patch_rows, summary = [], [], []
    for dataset, folder, images in sets:
        for name in images:
            clean = read_gray(folder, name)
            tv = np.load(RES / "arrays" / folder / f"{name}__tv.npy")
            lsod = np.load(RES / "arrays" / folder / f"{name}__lsod.npy")
            p_tv, p_lsod = psnr(tv, clean), psnr(lsod, clean)
            image_rows.append({
                "dataset": dataset, "image": name,
                "high_frequency_fraction": hf_fraction(clean),
                "psnr_tv": p_tv, "psnr_lsod": p_lsod,
                "delta_psnr_lsod_minus_tv": p_lsod - p_tv,
            })
            rho_rows = []
            for y in range(0, SIZE - PATCH + 1, STRIDE):
                for x in range(0, SIZE - PATCH + 1, STRIDE):
                    c = clean[y:y + PATCH, x:x + PATCH]
                    t = tv[y:y + PATCH, x:x + PATCH]
                    l = lsod[y:y + PATCH, x:x + PATCH]
                    delta = psnr(l, c) - psnr(t, c)
                    row = {"dataset": dataset, "image": name, "y": y, "x": x,
                           "high_frequency_fraction": hf_fraction(c),
                           "delta_psnr_lsod_minus_tv": delta}
                    patch_rows.append(row)
                    rho_rows.append((row["high_frequency_fraction"], delta))
            a = np.array([q[0] for q in rho_rows]); b = np.array([q[1] for q in rho_rows])
            test = spearmanr(a, b)
            summary.append({"dataset": dataset, "image": name,
                            "n_patches": len(rho_rows), "spearman_rho": float(test.statistic),
                            "p_value": float(test.pvalue),
                            "mean_delta_psnr": float(b.mean())})

    for path, rows in [
        ("texture_energy_images.csv", image_rows),
        ("texture_energy_patches.csv", patch_rows),
        ("texture_energy_image_summary.csv", summary),
    ]:
        with open(RES / "tables" / path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # Image-level correlation across all nine images (descriptive only).
    a = np.array([r["high_frequency_fraction"] for r in image_rows])
    b = np.array([r["delta_psnr_lsod_minus_tv"] for r in image_rows])
    print("image-level Pearson", np.corrcoef(a, b)[0, 1])
    print("patch per-image Spearman range", min(r["spearman_rho"] for r in summary),
          max(r["spearman_rho"] for r in summary))
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
