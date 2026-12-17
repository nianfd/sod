"""Fourier-band errors for TV, CDL, SOD and LSOD on every benchmark image.

The paper's ten radial bands use r = |omega| / 0.5 (r in [0, 1]) on a
256x256 image.  Grayscale images are evaluated directly.  Color errors are
computed on luminance Y = 0.2989 R + 0.5870 G + 0.1140 B, consistent with the
paper's luminance SSIM.  The script is CPU-only and uses only released arrays.
"""
from pathlib import Path
import csv

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
METHODS = ["tv", "cdl", "sod", "lsod"]
SIZE = 256
fx = np.fft.fftfreq(SIZE)[None, :]
fy = np.fft.fftfreq(SIZE)[:, None]
R = np.sqrt(fx ** 2 + fy ** 2) / 0.5
EDGES = np.linspace(0, 1, 11)
MASKS = [(R >= EDGES[i]) & (R < EDGES[i + 1]) for i in range(10)]


def load_gray(folder, name):
    return np.asarray(
        Image.open(ROOT / "data" / folder / f"{name}.png").convert("L")
        .resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.float64
    ) / 255.0


def load_rgb(folder, name):
    return np.asarray(
        Image.open(ROOT / "data" / folder / f"{name}.png").convert("RGB")
        .resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.float64
    ) / 255.0


def luminance(x):
    return x[..., 0] * 0.2989 + x[..., 1] * 0.5870 + x[..., 2] * 0.1140


def band_error(rec, clean):
    F = np.fft.fft2(clean)
    err = np.abs(np.fft.fft2(rec) - F) ** 2
    ref = np.abs(F) ** 2
    return np.array([err[m].sum() / (ref[m].sum() + 1e-30) for m in MASKS])


def load_color_record(name, method):
    if method == "tv":
        return np.asarray(
            Image.open(RES / "reference_color" / f"{name}__tv.png").convert("RGB")
            .resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.float64
        ) / 255.0
    if method in {"cdl", "lsod"}:
        return np.stack([np.load(RES / "arrays/color" / f"{name}__{method}__ch{c}.npy")
                         for c in range(3)], axis=-1)
    if method == "sod":
        return np.load(RES / "arrays/color" / f"{name}__sod.npy")
    raise ValueError(method)


def main():
    sets = [
        ("gray_ref", "gray", ["flowers", "forest", "animal", "mushroom"], False),
        ("set5", "set5", ["set5_baby", "set5_bird", "set5_butterfly", "set5_head", "set5_woman"], False),
        ("color", "gray", ["flowers", "forest", "animal", "mushroom"], True),
    ]
    long_rows = []
    all_e = {}
    for dataset, folder, images, is_color in sets:
        for name in images:
            clean = load_rgb(folder, name) if is_color else load_gray(folder, name)
            if is_color:
                clean = luminance(clean)
            for method in METHODS:
                if is_color:
                    rec = luminance(load_color_record(name, method))
                else:
                    rec = np.load(RES / "arrays" / folder / f"{name}__{method}.npy")
                e = band_error(rec, clean)
                all_e[(dataset, name, method)] = e
                for i, value in enumerate(e):
                    long_rows.append({"dataset": dataset, "image": name, "method": method,
                                      "band": i, "low_r": EDGES[i], "high_r": EDGES[i + 1],
                                      "E_b": float(value)})

    with open(RES / "tables/band_errors_all.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0].keys()))
        w.writeheader(); w.writerows(long_rows)

    with open(RES / "tables/band_errors_summary.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["dataset", "method", "band", "low_r", "high_r", "mean_E_b", "win_vs_tv"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for dataset, _, images, _ in sets:
            for method in METHODS:
                for i in range(10):
                    vals = np.array([all_e[(dataset, name, method)][i] for name in images])
                    tv = np.array([all_e[(dataset, name, "tv")][i] for name in images])
                    w.writerow({"dataset": dataset, "method": method, "band": i,
                                "low_r": EDGES[i], "high_r": EDGES[i + 1],
                                "mean_E_b": float(vals.mean()),
                                "win_vs_tv": int((vals < tv).sum())})

    # Target-band summary (paper bands 0.4-0.5 and 0.5-0.6).
    with open(RES / "tables/band_errors_favorable_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "band", "method", "mean_E_b", "win_vs_tv", "n_images"])
        for dataset, _, images, _ in sets:
            for i in [4, 5]:
                for method in METHODS:
                    vals = np.array([all_e[(dataset, name, method)][i] for name in images])
                    tv = np.array([all_e[(dataset, name, "tv")][i] for name in images])
                    w.writerow([dataset, f"{EDGES[i]:.1f}-{EDGES[i+1]:.1f}", method,
                                float(vals.mean()), int((vals < tv).sum()), len(images)])

    print("Target-band means (E_b), all released images:")
    for dataset, _, images, _ in sets:
        print(f"\n{dataset} (n={len(images)})")
        for i in [4, 5]:
            print(f"  {EDGES[i]:.1f}-{EDGES[i+1]:.1f}: " + ", ".join(
                f"{m}={all_e[(dataset, images[0], m)][i]*0+np.mean([all_e[(dataset,n,m)][i] for n in images]):.4g}"
                for m in METHODS))


if __name__ == "__main__":
    main()
