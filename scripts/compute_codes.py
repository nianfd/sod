"""Recompute shared/fine sparse codes for saved flowers models."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

from dl_inv_prob.utils import determinist_blurr
from dl_inv_prob.common_utils import torch_to_np
from dl_inv_prob.scale_tied_dl import ScaleTiedDeconvolution, ScaleSharedDeconvolution

BASE = Path("results/checkpoints/flowers")
DATA = "data/gray/flowers.png"


def load_common():
    img, img_corr, blurr = determinist_blurr(
        DATA, 0.3, 10, 0.0, size=256
    )
    img = torch_to_np(img).squeeze()
    img_corr = torch_to_np(img_corr).squeeze()
    A = blurr.numpy()
    return img, img_corr, A


def make_model(kind, D, A, img_corr, filters=None):
    if kind == "single":
        algo = ScaleTiedDeconvolution(
            50, atom_sizes=[10], init_D=D, lambd=5e-5, max_iter=100,
            device="cuda:0", threshold="signed", interp_mode="bilinear",
            base_fine=True, learn_scale=False,
        )
    else:
        algo = ScaleSharedDeconvolution(
            50, atom_sizes=[10, 20], init_D=D, lambd=5e-5, max_iter=100,
            device="cuda:0", threshold="signed", interp_mode="bilinear",
            base_fine=True, learn_scale=(kind == "lsod"),
        )
        if filters is not None:
            algo.scale_filters[0].data.copy_(
                torch.from_numpy(filters).float().to(algo.device)
            )
    import torch.nn as nn
    algo.D = nn.Parameter(torch.from_numpy(D).float().to("cuda:0"))
    algo.rescale()
    k = torch.from_numpy(A).float().to("cuda:0")
    if k.ndim == 2:
        k = k[None, None]
    elif k.ndim == 3:
        k = k[None]
    algo.kernel = k
    algo.Y_tensor = torch.from_numpy(img_corr)[None].float().unsqueeze(1).to("cuda:0")
    algo.compute_lipschitz()
    return algo


def main():
    img, img_corr, A = load_common()
    files = {
        "single": BASE / "single_base_dict.npy",
        "sod": BASE / "sod_base_dict.npy",
        "lsod": BASE / "lsod_base_dict.npy",
    }
    filt = np.load(BASE / "lsod_scale_filters.npy")
    for kind, path in files.items():
        D = np.load(path)
        algo = make_model(kind, D, A, img_corr, filt[0] if kind == "lsod" else None)
        with torch.no_grad():
            if kind == "single":
                outs = algo.forward(algo.Y_tensor)
                z = outs[0].detach().cpu().numpy()
            else:
                z = algo.forward(algo.Y_tensor).detach().cpu().numpy()
            rec = algo.rec().squeeze() if False else None
        np.save(BASE / f"{kind}_code.npy", z)
        print(kind, "z", z.shape, "mean", np.abs(z).mean(), "max", np.abs(z).max(), flush=True)
        # save scaled dictionaries for inspection
        with torch.no_grad():
            dicts = algo._scaled_dictionaries()
            for si, d in enumerate(dicts):
                np.save(
                    BASE / f"{kind}_dict_s{si}.npy",
                    d.detach().cpu().numpy(),
                )
        print(kind, "done", flush=True)


if __name__ == "__main__":
    main()
