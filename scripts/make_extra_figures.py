"""Create the curated qualitative and diagnostic figures used in the README.

Requires only numpy, Pillow, and matplotlib.  All inputs are released in this
repository, so this script can run on CPU without retraining.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(exist_ok=True)
SIZE = 256
COLORS = {
    "TV": "black",
    "CDL": "#1f77b4",
    "SOD": "#2ca02c",
    "LSOD": "#d62728",
    "DIP": "#ff7f0e",
    "single": "#7f7f7f",
}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 120, "savefig.dpi": 220,
})


def clean_gray(folder, name):
    return np.asarray(Image.open(ROOT / "data" / folder / f"{name}.png")
                      .convert("L").resize((SIZE, SIZE), Image.Resampling.LANCZOS),
                      dtype=np.float64) / 255.0


def clean_rgb(folder, name):
    return np.asarray(Image.open(ROOT / "data" / folder / f"{name}.png")
                      .convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS),
                      dtype=np.float64) / 255.0


def psnr(rec, clean):
    rec = np.clip(rec, 0, 1)
    mse = np.mean((rec - clean) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(1 / mse))


def grid_gray(folder, images, filename, title, methods):
    fig, axes = plt.subplots(len(images), len(methods),
                             figsize=(1.85 * len(methods), 1.95 * len(images) + 0.5))
    for i, name in enumerate(images):
        clean = clean_gray(folder, name)
        for j, (label, method) in enumerate(methods):
            ax = axes[i, j]
            if method is None:
                rec = clean
                label_txt = "Input"
            else:
                rec = np.load(RES / "arrays" / folder / f"{name}__{method}.npy")
                label_txt = "PSNR %.2f" % psnr(rec, clean)
            ax.imshow(np.clip(rec, 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(label, fontsize=9, pad=3)
            if j == 0:
                ax.set_ylabel(name.replace("set5_", ""), fontsize=8)
            ax.text(0.04, 0.05, label_txt, transform=ax.transAxes, color="white",
                    fontsize=6.5, bbox=dict(facecolor="black", alpha=0.72,
                                             edgecolor="none", pad=1.2))
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.subplots_adjust(left=0.045, right=0.995, top=0.93, bottom=0.01,
                        wspace=0.025, hspace=0.035)
    fig.savefig(FIG / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grid_color():
    images = ["flowers", "forest", "animal", "mushroom"]
    methods = [("Original", None), ("TV", "tv"), ("DIP", "dip"),
               ("Wavelets", "wavelets"), ("CDL", "cdl"),
               ("SOD", "sod"), ("aSeqDIP", "aseqdip"), ("LSOD", "lsod")]
    fig, axes = plt.subplots(len(images), len(methods),
                             figsize=(1.85 * len(methods), 1.95 * len(images) + 0.5))
    for i, name in enumerate(images):
        clean = clean_rgb("gray", name)
        for j, (label, method) in enumerate(methods):
            ax = axes[i, j]
            if method is None:
                rec = clean
            elif method in {"cdl", "lsod"}:
                rec = np.stack([np.load(RES / "arrays/color" /
                                        f"{name}__{method}__ch{c}.npy")
                                for c in range(3)], axis=-1)
            elif method == "aseqdip":
                rec = np.load(RES / "arrays/color" / f"{name}__aseqdip.npy")
            elif method == "sod":
                rec = np.load(RES / "arrays/color" / f"{name}__sod.npy")
            else:
                rec = np.asarray(Image.open(RES / "reference_color" /
                                             f"{name}__{method}.png")
                                 .convert("RGB").resize((SIZE, SIZE),
                                                         Image.Resampling.LANCZOS),
                                 dtype=np.float64) / 255.0
            ax.imshow(np.clip(rec, 0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(label, fontsize=9, pad=3)
            if j == 0:
                ax.set_ylabel(name, fontsize=8)
            label_txt = "Input" if method is None else "PSNR %.2f" % psnr(rec, clean)
            ax.text(0.04, 0.05, label_txt,
                    transform=ax.transAxes, color="white", fontsize=6.5,
                    bbox=dict(facecolor="black", alpha=0.72, edgecolor="none", pad=1.2))
    fig.suptitle("Color results on the four reference images (sigma=0.3)", fontsize=13, y=0.995)
    fig.subplots_adjust(left=0.045, right=0.995, top=0.93, bottom=0.01,
                        wspace=0.025, hspace=0.035)
    fig.savefig(FIG / "qualitative_color_all4.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def error_maps():
    images = ["flowers", "forest", "animal", "mushroom"]
    fig, axes = plt.subplots(4, 3, figsize=(6.8, 9.0))
    for i, name in enumerate(images):
        clean = clean_gray("gray", name)
        cdl = np.clip(np.load(RES / "arrays/gray" / f"{name}__cdl.npy"), 0, 1)
        lsod = np.clip(np.load(RES / "arrays/gray" / f"{name}__lsod.npy"), 0, 1)
        show = [clean, np.abs(cdl - clean), np.abs(lsod - clean)]
        labels = [f"{name}: input", "CDL |error|", "LSOD |error|"]
        for j, arr in enumerate(show):
            ax = axes[i, j]
            if j == 0:
                ax.imshow(arr, cmap="gray", vmin=0, vmax=1)
            else:
                im = ax.imshow(arr, cmap="magma", vmin=0, vmax=0.30)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(labels[j], fontsize=9)
    fig.subplots_adjust(left=0.02, right=0.93, top=0.96, bottom=0.01, wspace=0.04, hspace=0.04)
    cax = fig.add_axes([0.95, 0.2, 0.018, 0.6])
    fig.colorbar(im, cax=cax)
    fig.suptitle("Absolute error maps for grayscale CDL vs LSOD (same display scale)", fontsize=12, y=0.995)
    fig.savefig(FIG / "qualitative_error_maps.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def band_errors():
    import csv
    rows = list(csv.DictReader(open(RES / "tables/band_errors_flowers.csv", encoding="utf-8")))
    centers = (np.arange(10) + 0.5) / 10
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for meth, color in [("sod", COLORS["SOD"]), ("lsod", COLORS["LSOD"])]:
        row = next(r for r in rows if r["method"] == meth)
        vals = [float(row[f"band_{i}"]) for i in range(10)]
        ax.semilogy(centers, vals, marker="o", ms=3.5, lw=1.4,
                    label=("SOD" if meth == "sod" else "LSOD"), color=color)
    ax.axvspan(0.4, 0.6, color="0.86", alpha=0.55, zorder=0)
    ax.set_xlabel("normalized radial frequency $r=|\\omega|/0.5$")
    ax.set_ylabel("band error $E_b$ (log scale)")
    ax.set_title("Full ten-band Fourier error on grayscale flowers")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(FIG / "band_errors_10bands.png", bbox_inches="tight")
    plt.close(fig)


def leakage():
    z = np.load(RES / "lowfreq_leakage_atoms.npz")
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    bins = np.linspace(0, 0.55, 110)
    for key, color in [("SOD", COLORS["SOD"]), ("LSOD", COLORS["LSOD"])]:
        v = z[key]
        ax.hist(v, bins=bins, histtype="step", lw=1.8, label=f"{key} (mean {v.mean()*100:.2f}%)",
                color=color)
        ax.axvline(v.mean(), color=color, ls="--", lw=1)
    ax.set_xlabel("fraction of atom energy below half-maximum blur cutoff")
    ax.set_ylabel("number of atoms")
    ax.set_title("Low-frequency leakage: 4 images × 50 learned base atoms")
    ax.set_xlim(0, 0.55)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "lowfreq_leakage_hist.png", bbox_inches="tight")
    plt.close(fig)


def jacobian():
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for key, label, color in [
        ("single", "Single-scale 10×10 (127 / 426)", COLORS["single"]),
        ("sod", "SOD (122 / 584)", COLORS["SOD"]),
        ("lsod", "LSOD (215 / 829)", COLORS["LSOD"]),
    ]:
        sv = np.load(RES / "checkpoints/flowers" / f"{key}_jacobian_sv.npy")
        ratio = sv / sv[0]
        ax.semilogy(np.arange(1, 1201), ratio[:1200], lw=1.1, label=label, color=color)
    for y, s in [(1e-2, "10$^{-2}$"), (1e-3, "10$^{-3}$")]:
        ax.axhline(y, color="k", ls=":", lw=0.8)
        ax.text(6, y * 1.25, s, fontsize=9)
    ax.set_xlim(1, 1200); ax.set_ylim(1e-6, 1.2)
    ax.set_xlabel("singular-value index")
    ax.set_ylabel("$\\sigma_i(J)/\\sigma_1(J)$")
    ax.set_title("Local tangent-space Jacobian spectra (grayscale flowers)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "jacobian_spectra.png", bbox_inches="tight")
    plt.close(fig)


def controls():
    labels = ["Flowers", "Other 3 (mean)", "Set5"]
    sod_adam = [28.317, 25.667, 30.605]
    lsod = [29.824, 26.870, 32.048]
    sod = [29.372, 26.459, 32.448]
    x = np.arange(3); w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    ax.bar(x - w, sod_adam, w, label="SOD, Adam 500", color="#98df8a", hatch="//")
    ax.bar(x, lsod, w, label="LSOD, Adam 500", color=COLORS["LSOD"])
    ax.bar(x + w, sod, w, label="SOD, alternating", color=COLORS["SOD"])
    for i in range(3):
        for j, vals in enumerate([sod_adam, lsod, sod]):
            ax.text(i + (j - 1) * w, vals[i] + 0.12, f"{vals[i]:.2f}",
                    ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(23, 34); ax.set_ylabel("PSNR (dB)")
    ax.set_title("Matched-optimizer controls and the alternating-SOD baseline")
    ax.legend(ncol=2, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "optimizer_controls.png", bbox_inches="tight")
    plt.close(fig)


def filter_figure():
    f = np.load(RES / "checkpoints/flowers/lsod_scale_filters.npy")[0]
    # f: [K, 1, 3, 3]; full filter h = delta + residual.
    h = f.copy(); h[:, 0, 1, 1] += 1.0
    hbar = h.reshape(h.shape[0], -1)
    hbar = hbar / np.linalg.norm(hbar, axis=1, keepdims=True)
    s = np.linalg.svd(hbar, compute_uv=False)
    energy = s ** 2 / np.sum(s ** 2)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.1))
    axes[0].plot(np.arange(1, len(energy) + 1), energy, "o-", ms=3, lw=1.1,
                 label="normalized full filters $\\bar h$")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("singular-value index")
    axes[0].set_ylabel("energy fraction")
    axes[0].set_title(f"Filter subspace: first mode = {energy[0]*100:.1f}%")
    axes[0].grid(alpha=0.25, which="both")
    N = 64
    F = np.fft.fftshift(np.fft.fft2(f[:, 0], s=(N, N)), axes=(-2, -1))
    mag = np.abs(1.0 + F)
    fx = np.fft.fftshift(np.fft.fftfreq(N))
    r = np.sqrt(fx[None, :] ** 2 + fx[:, None] ** 2) / 0.5
    bins = np.linspace(0, 1, 21)
    rc = 0.5 * (bins[:-1] + bins[1:])
    rad = np.array([mag[:, (r >= bins[i]) & (r < bins[i + 1])].mean()
                    for i in range(20)])
    axes[1].plot(rc, rad, "o-", ms=3, lw=1.1, color=COLORS["LSOD"],
                 label="learned residual (LSOD)")
    axes[1].axhline(1.0, color=COLORS["SOD"], ls="--", lw=0.8, label="fixed bilinear (SOD)")
    axes[1].set_xlabel("normalized radial frequency")
    axes[1].set_ylabel("mean $|1+\\hat f|$")
    axes[1].set_title("Relative residual-filter response")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "filter_subspace_response.png", bbox_inches="tight")
    plt.close(fig)
    print("filter first singular energy", energy[0])


def main():
    methods = [("Original", None), ("TV", "tv"), ("DIP", "dip"),
               ("Wavelets", "wavelets"), ("CDL", "cdl"), ("aSeqDIP", "aseqdip"),
               ("SOD", "sod"), ("LSOD", "lsod")]
    grid_gray("gray", ["flowers", "forest", "animal", "mushroom"],
              "qualitative_gray_all4.png",
              "Grayscale results on the four reference images (sigma=0.3)", methods)
    grid_gray("set5", ["set5_baby", "set5_bird", "set5_butterfly", "set5_head", "set5_woman"],
              "qualitative_set5_all5.png",
              "Grayscale results on Set5 (sigma=0.3)", methods)
    grid_color()
    error_maps(); band_errors(); leakage(); jacobian(); controls(); filter_figure()
    print("wrote extra figures to", FIG)


if __name__ == "__main__":
    main()
