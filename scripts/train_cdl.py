"""Pilot baseline: authors' convolutional dictionary learning on one grayscale image."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import os
import time
import numpy as np
import torch

from dl_inv_prob.dl import Deconvolution
from dl_inv_prob.utils import determinist_blurr, psnr, split_psnr
from dl_inv_prob.common_utils import torch_to_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="flowers")
    parser.add_argument("--data-root", default="data/gray")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--sigma_blur", type=float, default=0.3)
    parser.add_argument("--kernel_size", type=int, default=10)
    parser.add_argument("--sigma_noise", type=float, default=0.0)
    parser.add_argument("--n_atoms", type=int, default=50)
    parser.add_argument("--atom_size", type=int, default=20)
    parser.add_argument("--lambd", type=float, default=5e-5)
    parser.add_argument("--max_iter", type=int, default=100)
    parser.add_argument("--outdir", default="results/checkpoints")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.makedirs(args.outdir, exist_ok=True)
    data = args.data_root
    img_path = os.path.join(data, args.image + ".png")

    img, img_corr, blurr = determinist_blurr(
        img_path, args.sigma_blur, args.kernel_size, args.sigma_noise, size=args.size
    )
    img = torch_to_np(img).squeeze()
    img_corr = torch_to_np(img_corr).squeeze()
    A = blurr.numpy()
    print("shapes", img.shape, img_corr.shape, A.shape, flush=True)

    rng = np.random.default_rng(2022)
    algo = Deconvolution(
        args.n_atoms,
        init_D=None,
        device=args.device,
        rng=rng,
        atom_height=args.atom_size,
        atom_width=args.atom_size,
        lambd=args.lambd,
        max_iter=args.max_iter,
    )
    t = time.time()
    algo.fit(img_corr[None, :, :], A[None, :, :])
    rec = np.clip(algo.rec().squeeze(), 0, 1)
    elapsed = time.time() - t
    psnr_rec = psnr(rec, img)
    psnr_ran, psnr_ker = split_psnr(rec, img, A[0], args.sigma_blur)
    print(f"lambda={args.lambd} psnr={psnr_rec:.3f} range={psnr_ran:.3f} kernel={psnr_ker:.3f} time={elapsed:.1f}s", flush=True)

    tag = f"baseline_{args.image}_l{args.lambd}_s{args.sigma_blur}"
    if args.sigma_noise > 0:
        tag += f"_n{args.sigma_noise}"
    np.save(os.path.join(args.outdir, tag + "_rec.npy"), rec)
    with open(os.path.join(args.outdir, tag + ".txt"), "w") as f:
        f.write(f"psnr={psnr_rec}\nrange={psnr_ran}\nkernel={psnr_ker}\ntime={elapsed}\n")


if __name__ == "__main__":
    main()
