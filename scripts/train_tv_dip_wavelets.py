"""Run the authors' existing deblurring baselines (TV, wavelets, DIP)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import os
import time
import numpy as np
import torch

from dl_inv_prob.utils import determinist_blurr, psnr, split_psnr
from dl_inv_prob.common_utils import torch_to_np
from dl_inv_prob.dip import DIPDeblurring
from utils.tv import ProxTVDeblurring
from utils.wavelets import SparseWaveletsDeblurring


def evaluate(rec, img, A, sigma_blur, name, t, outdir):
    rec = np.clip(rec, 0, 1)
    p = psnr(rec, img)
    pr, pk = split_psnr(rec, img, A[0], sigma_blur)
    print(f"{name} psnr={p:.3f} range={pr:.3f} kernel={pk:.3f} time={t:.1f}s", flush=True)
    np.save(os.path.join(outdir, name + "_rec.npy"), rec)
    with open(os.path.join(outdir, name + ".txt"), "w") as f:
        f.write(f"psnr={p}\nrange={pr}\nkernel={pk}\ntime={t}\n")
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="flowers")
    parser.add_argument("--data-root", default="data/gray")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--sigma_blur", type=float, default=0.3)
    parser.add_argument("--kernel_size", type=int, default=10)
    parser.add_argument("--sigma_noise", type=float, default=0.0)
    parser.add_argument("--outdir", default="results/checkpoints")
    parser.add_argument("--methods", default="tv,wavelets,dip")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(2022)
    np.random.seed(2022)
    torch.cuda.manual_seed_all(2022)
    img, img_corr, blurr = determinist_blurr(
        os.path.join(args.data_root, args.image + ".png"),
        args.sigma_blur, args.kernel_size, args.sigma_noise, size=args.size,
    )
    img = torch_to_np(img).squeeze()
    y = torch_to_np(img_corr).squeeze()
    A = blurr.numpy()

    methods = args.methods.split(",")
    if "tv" in methods:
        for lambd in [0.01, 0.05, 0.1]:
            t = time.time()
            tv = ProxTVDeblurring(lambd=lambd, n_iter=1000)
            tv.fit(y[None, :, :], A[None, :, :])
            rec = tv.rec().squeeze()
            name = f"tv_{args.image}_l{lambd}_s{args.sigma_blur}"
            if args.sigma_noise > 0:
                name += f"_n{args.sigma_noise}"
            evaluate(rec, img, A, args.sigma_blur, name, time.time() - t, args.outdir)
    if "wavelets" in methods:
        for lambd in [0.01, 0.05, 0.1]:
            t = time.time()
            w = SparseWaveletsDeblurring(lambd=lambd, wavelet="db3", n_iter=1000, step=1.0)
            w.fit(y[None, :, :], A[None, :, :])
            rec = w.rec().squeeze()
            name = f"wavelets_{args.image}_l{lambd}_s{args.sigma_blur}"
            if args.sigma_noise > 0:
                name += f"_n{args.sigma_noise}"
            evaluate(rec, img, A, args.sigma_blur, name, time.time() - t, args.outdir)
    if "dip" in methods:
        t = time.time()
        dip = DIPDeblurring(
            model="SkipNet", n_iter=1000, lr=0.01,
            sigma_input_noise=1.0, sigma_reg_noise=0.03,
            input_depth=32, device=args.device,
        )
        dip.fit(y[None, :, :], A[None, :, :])
        rec = dip.rec().squeeze()
        name = f"dip_{args.image}_s{args.sigma_blur}"
        if args.sigma_noise > 0:
            name += f"_n{args.sigma_noise}"
        evaluate(rec, img, A, args.sigma_blur, name, time.time() - t, args.outdir)


if __name__ == "__main__":
    main()
