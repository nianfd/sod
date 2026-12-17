# Cross-Scale Dictionary Parameterization for Unsupervised Image Deblurring

**Code and result release for the IEEE Signal Processing Letters manuscript**

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/spl_manuscript.pdf)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-ee4c2c)](requirements.txt)
[![License](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

> **Paper title:** *Cross-Scale Dictionary Parameterization for Unsupervised Image Deblurring*  
> **Authors:** First A. Author and Second B. Author (author/affiliation placeholders in the manuscript title block must be filled before submission).

This repository contains the complete implementation of the fixed-scale
scale-operator dictionary (**SOD**) and its learnable extension (**LSOD**), the
baseline and analysis code, the final reconstruction arrays behind the paper's
tables, and **additional qualitative and diagnostic visualizations that could
not fit in the four-page SPL letter**. All headline claims are recorded with
their qualifiers: the stability theorem is conditional and local-rank
diagnostics are not global recovery guarantees.

---

## At a glance

| Question | Answer |
|---|---|
| What is new? | A cross-scale dictionary in which **all scales share one sparse code**. The coarse atoms are generated from the same base dictionary and can have learned residual scale filters. |
| Why is it cheap? | The base SOD has **5,000 dictionary parameters**; LSOD adds only **450** residual-filter parameters (50 atoms × 9 filter entries for one coarse scale). |
| Main benchmark result | LSOD obtains **27.609 dB / 0.865** on the four grayscale images, **27.379 dB / 0.864** in color, and **32.048 dB / 0.926** on Set5 at σ=0.3. |
| Improvement over reference CDL | **+1.325 dB** grayscale, **+0.906 dB** color, **+1.275 dB** Set5 PSNR. |
| What explains it? | The shared code couples poorly observed high-frequency components with lower frequencies. A conditional single-atom bound relates extended-band error to low-frequency leakage and noise; learned residual filters have a frequency-selective high-pass tendency. |
| Is LSOD uniformly better? | **No.** Total variation (TV) is a strong fixed prior and is stronger on Set5; LSOD's advantage over TV is concentrated in the 0.4–0.6 bands on the four reference images. The alternating SOD is also stronger than LSOD on Set5. See [Scope and limitations](#scope-and-limitations). |
| What is released? | All training/evaluation code, MIT-licensed reference baseline code, data, final arrays, model checkpoints for the flowers diagnostics, and the scripts that generate every figure below. |

<p align="center">
  <img src="results/figures/architecture.png" width="100%" alt="Architecture of the proposed shared-code cross-scale dictionary">
</p>

*Schematic created for this repository. A base atom is mapped to fine and coarse
units; the same code map `z` multiplies both. The coarse operator is bilinear
sampling followed by a learned 3×3 residual filter and normalization. The
paper's theorem uses an idealized single-atom model; the implemented operator is
nonlinear because of normalization.*

---

## Reviewer quick tour

If you have five minutes, look at these four items:

1. **[Architecture and parameterization](#method-in-one-page)** — shared code,
   cross-scale effective atoms, and learnable normalization.
2. **[Grayscale qualitative results on all four images](results/figures/qualitative_gray_all4.png)** —
   original, TV, DIP, wavelets, CDL, aSeqDIP, SOD, and LSOD under the same blur
   and initialization protocol.
3. **[Restored Figure 1: scale-operator summary + frequency-band comparison](results/figures/scale_operator_and_band_summary.png)** — panels (a)–(d) show the original filter response, blur robustness, parameter count and accuracy–time trade-off; new panels (e)–(g) add TV, CDL, SOD and LSOD on all nine grayscale images and four color images. LSOD lowers the 0.4–0.6 band error relative to TV on the four reference images, while TV is stronger on Set5 and outside those bands.
4. **[Local Jacobian spectra](results/figures/jacobian_spectra.png)** — the
   effective rank above 10⁻³ is 426 (single-scale), 584 (SOD), and 829 (LSOD) at
   the learned point. This is a local count, not a global identifiability claim.

The four-page letter omits some figures for length. The repository restores the
separate color comparison and provides further diagnostics with the same protocol.

### Color convention

All method comparisons use one fixed palette: **TV black, CDL blue, SOD green,
LSOD red, DIP orange**. In Figure 1(a), the learned residual response is the
LSOD setting (red) and the fixed bilinear reference is the SOD setting (green
dashed). This palette is shared by the paper and all extra comparison plots.

---

## Repository map

```text
.
├── README.md
├── requirements.txt
├── LICENSE
├── CITATION.cff
├── THIRD_PARTY_NOTICES.md
├── dl_inv_prob/               # reference MIT package + our scale_tied_dl.py
│   ├── scale_tied_dl.py       # SOD / LSOD implementation (main code)
│   └── ...
├── utils/                     # reference TV and wavelet solvers
├── scripts/
│   ├── train_sod_lsod.py             # train SOD / LSOD, grayscale
│   ├── train_cdl.py                  # reference CDL baseline
│   ├── train_tv_dip_wavelets.py      # TV, DIP and wavelet baselines
│   ├── train_sod_lsod_color.py       # per-channel color SOD / LSOD
│   ├── train_cdl_color.py            # per-channel tuned CDL
│   ├── run_aseqdip.py                # controlled aSeqDIP baseline (external official U-Net)
│   ├── evaluate_results.py           # recompute PSNR/SSIM from released arrays
│   ├── export_tables.py              # write the paper tables as CSV
│   ├── compute_lowfreq_leakage.py    # per-atom low-frequency leakage
│   ├── compute_band_errors.py        # TV/CDL/SOD/LSOD band errors, all images
│   ├── compute_codes.py              # recompute codes for the flowers checkpoints
│   ├── compute_jacobian_svd.py       # local tangent-space Jacobian spectra
│   ├── validate_jacobian.py          # finite-difference column check
│   ├── make_extra_figures.py         # qualitative grids and diagnostic figures
│   ├── make_band_error_figure.py     # standalone four-panel band summary
│   ├── make_band_panels.py           # band panels (e)-(g) + combined paper Figure 1
│   ├── make_summary_parameters_time.py # original four-panel scale-operator summary
│   ├── analyze_texture_energy.py     # exploratory texture diagnostic
│   ├── make_texture_figure.py        # texture diagnostic figure
│   ├── make_architecture.py          # schematic
│   ├── analyze_filters.py            # frequency response / filter spectrum
│   └── plot_summary.py               # blur-sweep summary plots
├── data/
│   ├── gray/                  # four natural reference images (RGB originals)
│   ├── set5/                  # five Set5 images
│   └── README.md
├── results/
│   ├── arrays/                # final reconstruction arrays (.npy)
│   ├── checkpoints/           # flowers models/codes + leakage base dictionaries
│   ├── tables/                # main, ablation, controls, bands, ranks
│   ├── figures/               # paper summary + all extra figures
│   └── README.md
└── third_party/Aseq_DIP/README.md   # external baseline instructions (not vendored)
```

---

## Installation

The released numbers were produced with **Python 3.11.7, PyTorch 2.4.1,
CUDA 11.8, NumPy 1.26.4, SciPy 1.17.1, Pillow 10.2.0** on one NVIDIA RTX 4090.
CPU-only users can run the evaluation and figure scripts; training requires a
CUDA GPU.

```bash
git clone <your-repository-url> cross-scale-dictionary-deblurring
cd cross-scale-dictionary-deblurring

# Install the CUDA wheel matching your system first (example: CUDA 11.8).
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

All commands below are run from the repository root. The training scripts add
the repository root to `sys.path` themselves. The MIT-licensed reference
package is vendored under `dl_inv_prob/`; no separate install is required.

---

## Data and exact measurement protocol

- Four reference images: `flowers`, `forest`, `animal`, `mushroom`.
- Five Set5 images: `set5_baby`, `set5_bird`, `set5_butterfly`, `set5_head`,
  `set5_woman`.
- Images are loaded at 256×256.
- Blur: normalized `10×10` Gaussian kernel with `σ=0.3`.
- Measurement: `torch.nn.functional.conv_transpose2d` with the symmetric blur
  kernel. This is **full convolution**: a 256×256 image produces a **265×265**
  observation (`70225` pixels), not a valid convolution.
- Main experiments: no additive noise.
- Seed: `2022` for the proposed models and reference baselines as implemented;
  all methods use the same blur, image size, and evaluation protocol.
- Grayscale: luminance image; color: three independent channels.
- Color PSNR is on the float RGB image; color SSIM is on luminance with the
  Gaussian-window implementation used in the paper.
- LSOD is initialized from the fixed bilinear dictionary: residual kernels start
  at zero. The main models use 50 atoms, atom sizes 10 and 20, and
  `λ=5×10⁻⁵` across all benchmarks (gray reference, color, and Set5); the value
  was selected on grayscale flowers. FISTA uses 100 iterations.
- All reported methods use their **final iterate**; clean images are not used
  for early stopping. They are used for evaluation and, only for flowers, for
  choosing the shared λ and reporting diagnostics.

See [`data/README.md`](data/README.md) for image sources and citations.

---

## Method in one page

### Parameterization

The base dictionary contains `K=50` atoms at the fine scale. For scale `s`:

\[
d_{s,k}=\mathcal U_{s,k}(d_{0,k}),\qquad
x=\sum_{s=0}^{S} C_s\!\left(\sum_{k=1}^{K} z_k*d_{s,k}\right),
\]

where the **same code map** `z` is shared by every scale. With consistent
embedding/boundary alignment this can be written as an ordinary convolution
dictionary with effective atoms

\[
\tilde d_k=\sum_s P_s d_{s,k},\qquad
x=\sum_{k=1}^{K} z_k*\tilde d_k .
\]

The difference from CDL is that the effective atoms are constrained to a
cross-scale family generated from one base dictionary. Sharing the code makes
the relation a structured prior; it does not add a free atom for every code.

### Normalization and learnable scale operators

\[
\mathcal U_{s,k}(d)=\frac{\mathcal G_{s,k}(d)}
{\max(\|\mathcal G_{s,k}(d)\|_2,10^{-8})}.
\]

The base atoms are normalized after each dictionary update. In the analysis the
clamp is assumed inactive and atoms are nonzero. For `s=0` the operator is the
identity. For `s=1`:

\[
\mathcal G_{1,k}(d)=\mathcal B_1(d)+\mathcal R_{1,k}(\mathcal B_1(d)),
\qquad
\mathcal R_{1,k}(u)=u*f_{1,k},
\]

where `B₁` is bilinear upsampling and `f₁,ₖ` is a learned 3×3 kernel
initialized to zero. SOD uses fixed bilinear operators (`f=0`); LSOD learns the
residual filters. The additional parameter count is `50×9=450`, beside the
`50×10×10=5,000` base parameters. The `q=||G||` denominator is included in the
model and in the Jacobian derivative; the absolute residual-filter gain is not
identifiable because of this normalization, which is why filter shapes are
reported using unit-norm full filters.

The optimization is

\[
\min_{D_0,\{f_{s,k}\},z}\;
\frac12\|A x(D_0,\{f_{s,k}\},z)-y\|_2^2+\lambda\|z\|_1
\quad\text{s.t.}\quad\|d_{s,k}\|_2=1 .
\]

SOD alternates base-dictionary updates with the FISTA sparse-code solve. LSOD
starts from the fixed bilinear dictionary and trains the base dictionary and
residual filters jointly with Adam (500 outer iterations, learning rate 0.01).
FISTA's step size is `1/L`, where `L` is an FFT-based Lipschitz bound computed
from the blur and the **effective dictionary** spectra (including cross-scale
terms). The implementation is in
[`dl_inv_prob/scale_tied_dl.py`](dl_inv_prob/scale_tied_dl.py).

### What the theorem does and does not say

Theorem 1 is a **conditional stability bound** for one finite-support base atom
under an idealized single-atom model with a fixed code map and a known normalized
scale response. If the passband response has lower bounds `m>0` and `β>0`, the
extended-band error is bounded by low-frequency leakage plus noise. The
leakage statistics of the learned dictionaries support the interpretation but do
**not** verify `m` and `β`; the implementation is nonlinear and multi-atom. The
frequency-domain analysis is continuous-frequency idealization, with the
discrete Nyquist condition stated in the letter. The theorem is not a global
recovery guarantee.

The local Jacobian is evaluated with fixed codes and residual filters at the
learned dictionary. It includes the normalization derivative and is restricted
to the product of 99-dimensional unit-sphere tangent spaces (hence 4,950
columns for 50 atoms). Effective rank counts singular values above a relative
threshold; it does not prove recoverability, and the minimum singular value is
zero for the reported models.

---

## Reproducing the paper's results

### 1. Grayscale SOD and LSOD

Run from the repository root. The exact final configuration is:

```bash
# SOD: alternating solver, fixed bilinear scale operators, shared code
python scripts/train_sod_lsod.py --image flowers --shared \
  --lambd 5e-5 --atom_sizes 10,20 --n_atoms 50 --max_iter 100 \
  --outdir results/checkpoints

# LSOD: fixed bilinear initialization + 3x3 learnable residuals, Adam 500
python scripts/train_sod_lsod.py --image flowers --shared --adam \
  --learn_scale --lambd 5e-5 --atom_sizes 10,20 --n_atoms 50 --max_iter 100 \
  --n_outer 500 --lr 0.01 --outdir results/checkpoints
```

Repeat with `--image forest`, `--image animal`, `--image mushroom`, and the
Set5 stems with `--data-root data/set5`. The fully trained flowers models are
also released under `results/checkpoints/flowers/` for analysis.

### 2. Baselines

```bash
# Reference CDL (20x20 atoms); paper setting adopted here: lambda=5e-5
python scripts/train_cdl.py --image flowers --lambd 5e-5 --atom_size 20

# TV, wavelet and DIP baselines
python scripts/train_tv_dip_wavelets.py --image flowers --methods tv,wavelets,dip
```

The color results train the tuned CDL with `--lambd 5e-5` and LSOD per channel:

```bash
for ch in 0 1 2; do
  python scripts/train_cdl_color.py --image flowers --channel $ch --lambd 5e-5
  python scripts/train_sod_lsod_color.py --image flowers --channel $ch \
    --shared --adam --learn_scale --n_outer 500 --lr 0.01
done
```

aSeqDIP is an external official baseline; see
[`third_party/Aseq_DIP/README.md`](third_party/Aseq_DIP/README.md). The wrapper
uses the same full-convolution operator and reports the final iterate.

### 3. Recompute all numbers and figures from the released arrays

The repository ships the final arrays under `results/arrays/`. These commands
are CPU-only and reproduce the CSV tables and every extra figure:

```bash
python scripts/evaluate_results.py       # per-image PSNR/SSIM -> results/tables/per_image_results.csv
python scripts/export_tables.py          # main, ablation, controls, ranks -> results/tables/
python scripts/compute_band_errors.py    # TV/CDL/SOD/LSOD band errors, all images
python scripts/compute_lowfreq_leakage.py
python scripts/make_extra_figures.py
python scripts/make_summary_parameters_time.py  # original four-panel summary
python scripts/make_band_error_figure.py  # standalone four-panel band summary
python scripts/make_band_panels.py  # compose the paper's combined Figure 1
python scripts/analyze_texture_energy.py  # exploratory texture diagnostic
python scripts/make_texture_figure.py
python scripts/make_architecture.py
```

`evaluate_results.py` computes:

- grayscale mean **27.325 / 0.849** (TV), **26.284 / 0.815** (CDL),
  **27.187 / 0.854** (SOD), **27.609 / 0.865** (LSOD);
- color mean **27.341 / 0.849** (TV), **26.473 / 0.822** (tuned CDL),
  **27.379 / 0.864** (LSOD);
- Set5 mean **33.685 / 0.942** (TV), **30.773 / 0.900** (CDL),
  **32.448 / 0.930** (SOD), **32.048 / 0.926** (LSOD).

These agree with the paper's Table I (the small third-decimal difference for
aSeqDIP in our recomputation is ordinary rounding). The recovered final SOD
color arrays are included in `results/arrays/color/`, so the recomputed
per-image table now includes SOD as well.

---

## Results reported in the paper

Average PSNR (dB) / SSIM at `σ=0.3` (from Table I). Gray and Set5 are grayscale;
Color uses RGB processing with SSIM on luminance.

| Method | Gray | Color | Set5 |
|---|---:|---:|---:|
| TV | 27.325 / 0.849 | 27.341 / 0.849 | **33.685 / 0.942** |
| DIP | 24.679 / 0.683 | 23.056 / 0.683 | 29.492 / 0.814 |
| aSeqDIP | 24.279 / 0.692 | 23.498 / 0.655 | 29.181 / 0.850 |
| CDL (reference) | 26.284 / 0.815 | 26.473 / 0.822 | 30.773 / 0.900 |
| Wavelets | 24.781 / 0.716 | 24.805 / 0.721 | 29.014 / 0.850 |
| SOD | 27.187 / 0.854 | 27.280 / 0.856 | 32.448 / 0.930 |
| **LSOD (ours)** | **27.609 / 0.865** | **27.379 / 0.864** | 32.048 / 0.926 |

Key reading: LSOD gives the best average on the four reference images in both
grayscale and color and improves over reference CDL by **+1.325 / +0.906 dB**.
On Set5 the alternating SOD is stronger than LSOD (32.448 vs 32.048 dB), and TV
is stronger than both; this dataset-dependent behavior is part of the reported
result, not hidden by a favorable comparison.

### Ablation and matched-optimizer control

On grayscale flowers (`σ=0.3`):

| Variant | PSNR | SSIM |
|---|---:|---:|
| Single-scale 10×10 | 28.757 | 0.892 |
| Independent multi-scale | 29.176 | 0.904 |
| SOD | 29.372 | 0.906 |
| SOD, Adam 500 | 28.317 | 0.878 |
| **LSOD** | **29.824** | **0.920** |

LSOD beats the matched-Adam SOD control by **+1.507 dB** on flowers, **+1.203 dB**
on the other three images on average, and **+1.443 dB** on Set5. When the
alternating optimizer is used for SOD, the gap is smaller and changes sign on
Set5 (SOD 32.448 vs LSOD 32.048); see
[`results/figures/optimizer_controls.png`](results/figures/optimizer_controls.png).

---

## Additional visual results (beyond the 4-page letter)

The paper's Figure 1 is again the original **[Scale-operator analysis and
comparison](results/figures/scale_operator_and_band_summary.png)**: the restored
four-panel summary (filter response, blur robustness, parameter count and
accuracy–time trade-off) appears on top, with three new frequency-band panels
(e)–(g) underneath. It is generated from `compute_band_errors.py`,
`make_summary_parameters_time.py` and `make_band_panels.py`. The standalone
four-panel band figure [`band_error_summary.png`](results/figures/band_error_summary.png)
and the old top row [`summary_parameters_time.png`](results/figures/summary_parameters_time.png)
are repository extras. The other images below are produced from the released
final arrays by [`scripts/make_extra_figures.py`](scripts/make_extra_figures.py).
Panel (b) keeps all method hyperparameters fixed across blur levels, as stated
in the figure caption.

### 1. Grayscale: all four reference images and all baselines

![Grayscale results on four reference images](results/figures/qualitative_gray_all4.png)

The omitted full-resolution grid shows original, TV, DIP, Wavelets, CDL,
aSeqDIP, SOD and LSOD. Visual gains of LSOD are not limited to one image:
the mean rises from 26.284/0.815 (CDL) to 27.609/0.865 (LSOD); all seven
methods are evaluated at their final iterate under the same blur. The three
other images, per-image PSNR labels included, are in the same PNG.

### 2. Color: all four reference images and all baselines

![Color results on four reference images](results/figures/qualitative_color_all4.png)

This restores the color comparison omitted from the final paper's 4-page body
and expands it to all four images, now including SOD. In the table, LSOD is
best on average in color (27.379/0.864) versus TV (27.341/0.849), SOD
(27.280/0.856), tuned CDL (26.473/0.822), and aSeqDIP (23.498/0.655). Residual
colors and fine structures are visually clearer in the LSOD column; the effect
is image-dependent, as with any one-shot method.

### 3. Absolute error maps: CDL versus LSOD

![Absolute error maps](results/figures/qualitative_error_maps.png)

The maps use the same display scale (0–0.30 absolute intensity error). The
LSOD column is visibly darker overall, confirming that the average PSNR gain
corresponds to a broad reduction of reconstruction error rather than a single
lucky image or an isolated high-contrast region. Per-image PSNR is in the
previous grid.

### 4. Frequency-band comparison with TV — all images

![Frequency-band comparison](results/figures/band_error_summary.png)

This is the bottom row (e)–(g) of the revised paper's Figure 1; the standalone
four-panel version is also kept here for convenience. It is generated from the
released arrays by `scripts/compute_band_errors.py`, `scripts/make_band_panels.py`
and (for the standalone version) `scripts/make_band_error_figure.py`. It adds TV
and CDL to the earlier SOD/LSOD diagnostic and covers **every existing test
image**: four grayscale reference images, five Set5 images, and four color
images (evaluated on luminance).

| Dataset | Band | TV | CDL | SOD | LSOD |
|---|---:|---:|---:|---:|---:|
| gray reference (n=4) | 0.4–0.5 | 0.0391 | 0.1450 | 0.0291 | **0.0119** |
| | 0.5–0.6 | 0.4232 | 0.7697 | 0.4505 | **0.1866** |
| color (n=4) | 0.4–0.5 | 0.0394 | 0.1225 | 0.0259 | **0.0238** |
| | 0.5–0.6 | 0.4210 | 0.7006 | 0.4378 | **0.2629** |
| Set5 (n=5) | 0.4–0.5 | **0.0339** | 0.2305 | 0.1013 | 0.0768 |
| | 0.5–0.6 | **0.3226** | 0.7939 | 0.5320 | 0.5674 |

LSOD improves the mean band error relative to TV by 69.7% and 55.9% in the two
favorable intermediate-frequency bands on the four grayscale reference images, beating TV on 4/4 images
in both bands. It is lower on 3/4 color images in each band. On **Set5**, TV is
better in both bands; LSOD wins on only 1/5 image in the lower band and 0/5 in
the upper band. TV is also better below 0.4 and above 0.6 on the grayscale
reference images. Thus LSOD's benefit is **complementary and specific to
favorable intermediate-frequency bands**, not a universal replacement for TV.
Every per-image value and win
count is in `results/tables/band_errors_all.csv` and
`band_errors_favorable_summary.csv`.

### 4b. Texture-energy diagnostic — inconclusive

![Texture-energy diagnostic](results/figures/texture_energy_diagnostic.png)

A 64×64 patch-level analysis was run on all nine grayscale images (169 patches
per image, 16-pixel stride). The image-level high-frequency fraction correlates
with the LSOD−TV gain across the nine images (Spearman 0.85), but this is driven
by the reference-vs-Set5 split; within the four reference images the relation
disappears. The per-image patch rank correlations range from −0.69 to 0.37 and
are inconsistent. We therefore make **no texture-adaptive claim**. The data are
in `results/tables/texture_energy_*.csv`, with the script at
`scripts/analyze_texture_energy.py`.

### 5. Low-frequency energy fraction of the learned base dictionaries

![Low-frequency leakage histograms](results/figures/lowfreq_leakage_hist.png)

Across four images ×50 atoms, at the Gaussian half-maximum cutoff
(0.141 cycles/pixel), the mean low-frequency energy fraction (squared Fourier
energy in \(B\) divided by total energy) is **7.85%** for SOD and **6.04%** for
LSOD; medians are 6.30% and 1.69%, and maxima are 29.9% and 51.5%. The
distribution is **generally low but heterogeneous**: LSOD's lower mean comes
with a heavier tail. These statistics support the leakage term but do **not**
verify the passband lower bounds `m` and `β`; the theorem remains conditional.
See [`results/tables/leakage_summary.csv`](results/tables/leakage_summary.csv).

### 6. Local Jacobian spectra and effective rank

![Jacobian singular-value spectra](results/figures/jacobian_spectra.png)

At the learned grayscale flowers point, with the same `265×265` observation
pixels and `4,950` tangent-space directions:

| Model | r₁₀⁻² | r₁₀⁻³ |
|---|---:|---:|
| Single-scale 10×10 | 127 | 426 |
| SOD | 122 | 584 |
| LSOD | **215** | **829** |

LSOD increases the local effective rank at both relative thresholds. Fixed SOD
is slightly below single-scale at 10⁻² but above it at 10⁻³. The minimum
singular value is **zero** in all three cases, so this is a local diagnostic and
not a global identifiability or recovery guarantee. See
[`results/tables/jacobian_ranks.csv`](results/tables/jacobian_ranks.csv) and
[`scripts/compute_jacobian_svd.py`](scripts/compute_jacobian_svd.py).

### 7. Matched-optimizer controls and the alternating-SOD nuance

![Matched-optimizer controls](results/figures/optimizer_controls.png)

For a fair optimizer comparison, SOD and LSOD both use Adam (500 outer
iterations). LSOD improves PSNR by 1.507 dB on flowers, 1.203 dB over the
other three images, and 1.443 dB on Set5. Including the alternating SOD solver
is also shown: it is better than LSOD on flowers and much closer on the other
three, and it wins Set5. This is why the abstract says “alternating fixed-scale
model” on Set5 and why the paper does not claim universal dominance.

### 8. Filter subspace and residual frequency response

![Filter subspace and response](results/figures/filter_subspace_response.png)

The 50 unit-norm full filters (`h = δ + f`) are highly redundant: the leading
singular component accounts for **96.4%** of the total squared singular values.
Their learned residual
modulation is nevertheless frequency-selective, with a relative high-pass
tendency; absolute gain is not identifiable under normalization. The residual
filter is center-surround on average. This analysis is descriptive and is not
used as a proof of the observed gains. The original frequency-response script
is [`scripts/analyze_filters.py`](scripts/analyze_filters.py); the released
two-panel figure is generated by
[`scripts/make_extra_figures.py`](scripts/make_extra_figures.py).

### 9. Set5 qualitative grid

The full Set5 grid is available at
[`results/figures/qualitative_set5_all5.png`](results/figures/qualitative_set5_all5.png).
It shows why the paper reports the Set5 exception rather than claiming a clean
sweep: TV is strongest on average on Set5, and alternating SOD is stronger
than LSOD.

---

## Reproducing the analyses and diagnostics

All diagnostic arrays are released; no retraining is needed to redraw the
figures. The scripts are CPU-only except `compute_codes.py` and
`compute_jacobian_svd.py`, which require CUDA because the saved models are
operated in PyTorch.

```bash
# Low-frequency leakage (recomputes JSON, per-atom NPZ and the histogram)
python scripts/compute_lowfreq_leakage.py

# TV/CDL/SOD/LSOD band errors on all images -> results/tables/band_errors_*.csv
python scripts/compute_band_errors.py

# Redraw the paper's restored combined Figure 1 and all extra figures
python scripts/make_summary_parameters_time.py
python scripts/make_band_panels.py  # requires the previous summary image
python scripts/make_band_error_figure.py  # standalone four-panel band plot
python scripts/make_extra_figures.py
python scripts/make_architecture.py
python scripts/analyze_texture_energy.py
python scripts/make_texture_figure.py

# Optional: recompute the sparse codes for the released flowers checkpoints
python scripts/compute_codes.py

# Optional: recompute tangent-space Jacobian singular values
python scripts/compute_jacobian_svd.py

# Optional: finite-difference check of one Jacobian column
python scripts/validate_jacobian.py
```

`compute_jacobian_svd.py` assembles the 4,950-column Jacobian explicitly. The
base atoms are unit-norm, so their tangent space has 99 dimensions per atom;
normalization derivatives are included. The model checkpoints, codes and saved
singular values for flowers are in `results/checkpoints/flowers/`.

### Released arrays

`results/arrays/gray/` contains final 256×256 arrays for the four reference
images (methods: TV, DIP, Wavelets, CDL, SOD, LSOD, aSeqDIP), plus the flowers
ablation arrays and the matched-Adam SOD control. `results/arrays/set5/` has the
same per-image outputs for Set5. `results/arrays/color/` contains per-channel
CDL and LSOD arrays, final full-RGB SOD and aSeqDIP arrays. The file names are
`{image}__{method}.npy` and `{image}__{method}__ch{c}.npy`; all arrays are
float reconstruction values in `[0, 1]`.

`results/reference_color/` contains the reference TV/DIP/wavelet color outputs
used in the color table. `results/tables/per_image_results.csv` is recomputed
from the released arrays and agrees with the paper averages (apart from ordinary
rounding); `main_results.csv` is the paper's Table I transposed to tidy CSV.

---

## Scope and limitations

The following are deliberate limits, not caveats to be hidden:

- **The theorem is conditional and idealized.** It uses one fixed code map,
  a single finite-support atom, an idealized upsampling model, and known
  normalized response bounds. The measured leakage supports but does not verify
  `m` and `β`. The implemented multi-atom model is nonlinear. This is not a
  global recovery theorem.
- **Jacobian rank is local and relative.** It counts singular values above a
  relative threshold at one learned flowers solution. It does not show that
  those directions are recoverable in absolute terms; the smallest singular
  value is zero and no full-rank claim is made.
- **TV is a strong fixed prior; LSOD is complementary, not universally better.**
  TV is stronger on Set5 and, on the reference images, outside the 0.4–0.6 bands.
  LSOD's overall mean edge over TV is only 0.28 dB grayscale and 0.04 dB color;
  its clearer benefit is the reduced favorable intermediate-frequency band error on the four reference
  images. The alternating-SOD baseline remains stronger than LSOD on Set5.
  The matched-Adam control and the alternating-SOD baseline answer different
  questions, and both are reported.
- **The texture-energy hypothesis was not confirmed.** The exploratory patch
  analysis had inconsistent within-image rank correlations (−0.69 to 0.37); no
  texture-adaptive claim is made.
- **Color SSIM is luminance SSIM; color PSNR is RGB.** This follows the paper.
- **The four-page SPL letter still omits the separate color qualitative grid,
  some parameter/runtime panels and several diagnostics.** The revised Figure 1,
  however, now includes the TV/CDL/SOD/LSOD band comparison on all images. The
  additional material is restored here without changing the protocol or adding
  new training experiments.
- **The manuscript's author/affiliation, received-date, funding and running
  header fields are submission-time metadata.** The PDF/source in `paper/` use
  placeholders for author/affiliation and the header; update them before
  submission or public release. The repository `CITATION.cff` likewise has
  placeholder author names and URL.

---

## Citation

If you use this code or the additional visual analyses, please cite the
manuscript and the reference `dl_inv_prob` paper:

```bibtex
@article{yourkey2026crossscale,
  author  = {Author, First A. and Author, Second B.},
  title   = {Cross-Scale Dictionary Parameterization for Unsupervised Image Deblurring},
  journal = {IEEE Signal Processing Letters},
  year    = {2026}
}

@article{malezieux2026,
  author  = {Mal{\'e}zieux, B. and Michel, F. and Moreau, T. and Kowalski, M.},
  title   = {Where prior learning can and can't work in unsupervised inverse problems},
  journal = {IEEE Transactions on Signal Processing},
  volume  = {74},
  pages   = {1805--1817},
  year    = {2026}
}
```

The manuscript's bibliography is in [`paper/references.bib`](paper/references.bib);
the author/URL fields in `CITATION.cff` should be replaced before the public
GitHub tag.

## License

Our code, documentation and generated figures are released under the MIT
License (see [`LICENSE`](LICENSE)).  The vendored `dl_inv_prob` code remains under
its original MIT license at [`dl_inv_prob/LICENSE`](dl_inv_prob/LICENSE); the
external aSeqDIP code is not redistributed.  See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for attribution.
