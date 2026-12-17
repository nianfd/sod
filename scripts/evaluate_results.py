"""Recompute per-image PSNR/SSIM from the released reconstruction arrays.

This script is CPU-only.  It reproduces the per-image numbers behind the
paper's Table I (the paper reports the averages) and writes tidy CSV tables.
Color PSNR is on the RGB float image; color SSIM is on the luminance channel.
"""
from pathlib import Path
import csv

import numpy as np
from PIL import Image

from ssim import ssim

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SIZE = 256
GRAY_IMAGES = ["flowers", "forest", "animal", "mushroom"]
SET5 = ["set5_baby", "set5_bird", "set5_butterfly", "set5_head", "set5_woman"]
GRAY_METHODS = ["tv", "dip", "wavelets", "cdl", "sod", "lsod", "aseqdip"]
COLOR_METHODS = ["tv", "dip", "wavelets", "cdl", "sod", "lsod", "aseqdip"]


def load_luma(img):
    return np.asarray(
        Image.open(img).convert("L").resize((SIZE, SIZE), Image.Resampling.LANCZOS),
        dtype=np.float64,
    ) / 255.0


def load_rgb(img):
    return np.asarray(
        Image.open(img).convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS),
        dtype=np.float64,
    ) / 255.0


def rgb2y(img):
    return img[..., 0] * 0.2989 + img[..., 1] * 0.5870 + img[..., 2] * 0.1140


def metric(rec, clean):
    rec = np.clip(rec, 0.0, 1.0)
    mse = np.mean((rec - clean) ** 2)
    p = 10.0 * np.log10(1.0 / max(mse, 1e-30))
    return p, ssim(rec, clean)


def load_color(name, method):
    if method in {"cdl", "lsod"}:
        return np.stack([
            np.load(RES / "arrays/color" / f"{name}__{method}__ch{c}.npy")
            for c in range(3)
        ], axis=-1)
    if method == "aseqdip":
        return np.load(RES / "arrays/color" / f"{name}__aseqdip.npy")
    if method == "sod":
        return np.load(RES / "arrays/color" / f"{name}__sod.npy")
    # TV/DIP/wavelet color results were copied from the reference implementation.
    return load_rgb(RES / "reference_color" / f"{name}__{method}.png")


def main():
    tables = RES / "tables"
    tables.mkdir(exist_ok=True)
    rows = []
    for folder, images in [("gray", GRAY_IMAGES), ("set5", SET5)]:
        for name in images:
            clean = load_luma(ROOT / "data" / folder / f"{name}.png")
            for method in GRAY_METHODS:
                rec = np.load(RES / "arrays" / folder / f"{name}__{method}.npy")
                p, s = metric(rec, clean)
                rows.append({"dataset": "gray" if folder == "gray" else "set5",
                             "image": name, "method": method,
                             "psnr": p, "ssim": s})
    for name in GRAY_IMAGES:
        clean = load_rgb(ROOT / "data/gray" / f"{name}.png")
        for method in COLOR_METHODS:
            rec = load_color(name, method)
            rec_c = np.clip(rec, 0.0, 1.0)
            mse = np.mean((rec_c - clean) ** 2)
            p = 10.0 * np.log10(1.0 / max(mse, 1e-30))
            # Color SSIM is evaluated on luminance, as stated in the paper.
            s = ssim(rgb2y(rec_c), rgb2y(clean))
            rows.append({"dataset": "color", "image": name, "method": method,
                         "psnr": p, "ssim": s})

    with open(tables / "per_image_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "image", "method", "psnr", "ssim"])
        w.writeheader(); w.writerows(rows)

    print("Averages computed from released arrays")
    for dataset in ["gray", "set5", "color"]:
        print("\n", dataset)
        for method in (GRAY_METHODS if dataset != "color" else COLOR_METHODS):
            rr = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            print(f"{method:9s} PSNR={np.mean([r['psnr'] for r in rr]):.3f} "
                  f"SSIM={np.mean([r['ssim'] for r in rr]):.4f}")


if __name__ == "__main__":
    main()
