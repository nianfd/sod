# Data

All experiments use the same RGB PNG images, resized to `256 x 256` at load
time.  The grayscale benchmarks use the luminance conversion in
`dl_inv_prob.utils.determinist_blurr`; color experiments process the three RGB
channels independently.  The measurement is full convolution with the same
normalized `10 x 10` Gaussian kernel (`sigma=0.3`).  For a `256 x 256` image the
observation has size `265 x 265`.  No additive noise is used in the main
experiments.

## Layout

- `gray/`: the four reference images `flowers.png`, `forest.png`, `animal.png`,
  `mushroom.png`.
- `set5/`: the five Set5 images `set5_baby.png`, `set5_bird.png`,
  `set5_butterfly.png`, `set5_head.png`, `set5_woman.png`.

The color experiments of the paper use the same RGB files in `gray/`; the
reference package stores the RGB originals there and applies `.convert("L")`
only for grayscale runs.

## Sources and citations

The four-image benchmark follows the reference prior-learning paper and its
released `dl_inv_prob` implementation:

> B. Malézieux, F. Michel, T. Moreau, and M. Kowalski,
> “Where prior learning can and can’t work in unsupervised inverse problems,”
> *IEEE Trans. Signal Process.*, vol. 74, pp. 1805–1817, 2026.

Set5 is described in:

> M. Bevilacqua, A. Roumy, C. Guillemot, and M.-L. Alberi-Morel,
> “Low-complexity single-image super-resolution based on nonnegative neighbor
> embedding,” in *Proc. BMVC*, 2012.

The images are included solely to make the released reconstructions and
figures reproducible.  They remain subject to the terms and attribution of
their original sources.
