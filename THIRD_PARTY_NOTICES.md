# Third-party code and data

## `dl_inv_prob`

The folder `dl_inv_prob/` contains the MIT-licensed research code of
Malézieux, Michel, Moreau, and Kowalski accompanying

> B. Malézieux, F. Michel, T. Moreau, and M. Kowalski,
> “Where prior learning can and can’t work in unsupervised inverse problems,”
> *IEEE Trans. Signal Process.*, vol. 74, pp. 1805–1817, 2026.

The original MIT license is retained at `dl_inv_prob/LICENSE`
(`Copyright (c) 2022 bmalezieux`).  We use this package for the fixed-scale
CDL baseline, TV and wavelet baselines, the DIP baseline, and common Fourier,
blur, and PSNR utilities.

Our scientific extension is `dl_inv_prob/scale_tied_dl.py`, which adds the
cross-scale shared-code parameterization and the learnable normalized scale
operators.  The `utils/` folder contains the reference TV and wavelet
solvers used by the baselines, also covered by the same MIT license.

## aSeqDIP

The official aSeqDIP implementation is **not redistributed** here.  The
provided wrapper `scripts/run_aseqdip.py` reproduces our controlled benchmark
when the official repository is cloned separately:

> I. R. Alkhouri, S. Liang, E. Bell, Q. Qu, R. Wang, and S. Ravishankar,
> “Image reconstruction via autoencoding sequential deep image prior,”
> *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 37,
> pp. 18988–19012, 2024.
>
> Official code: <https://github.com/sjames40/Aseq_DIP>

## Benchmark images

The four natural images and Set5 are included for research reproducibility.
They originate from the datasets/results distributed with the reference
`dl_inv_prob` project and the Set5 benchmark.  Please retain the citations in
`data/README.md` when reusing them.
