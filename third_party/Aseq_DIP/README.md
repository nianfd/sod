# External aSeqDIP baseline

This repository does not redistribute the official aSeqDIP code.  Clone the
official repository from

<https://github.com/sjames40/Aseq_DIP>

and either place it here (the default used by `scripts/run_aseqdip.py`) or pass
its location explicitly:

```bash
git clone https://github.com/sjames40/Aseq_DIP.git third_party/Aseq_DIP
python scripts/run_aseqdip.py \
  --image flowers --out results/arrays/gray/flowers__aseqdip.npy \
  --aseqdip-dir third_party/Aseq_DIP --device cuda:0
```

For color add `--color`; the input is read from `--data-root` (default
`data/gray`).  The wrapper uses the paper's `10 x 10` Gaussian full convolution
and reports the **final iterate**.  A best-iterate array is written only as a
diagnostic and is not used for the reported numbers.
