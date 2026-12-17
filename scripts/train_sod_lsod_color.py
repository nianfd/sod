"""Single-channel color experiment for LSE/SE-CDL."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dl_inv_prob.utils import gaussian_kernel
from dl_inv_prob.scale_tied_dl import (
    ScaleTiedDeconvolution,
    ScaleSharedDeconvolution,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="flowers")
    parser.add_argument("--data-root", default="data/gray")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--sigma_blur", type=float, default=0.3)
    parser.add_argument("--kernel_size", type=int, default=10)
    parser.add_argument("--n_atoms", type=int, default=50)
    parser.add_argument("--atom_sizes", default="10,20")
    parser.add_argument("--lambd", type=float, default=0.00005)
    parser.add_argument("--max_iter", type=int, default=100)
    parser.add_argument("--threshold", default="signed")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--adam", action="store_true")
    parser.add_argument("--n_outer", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--learn_scale", action="store_true")
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--outdir", default="results/checkpoints/color_sod_lsod")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    data = args.data_root
    path = os.path.join(data, args.image + ".png")
    img_pil = Image.open(path).convert("RGB").resize((args.size, args.size), Image.Resampling.LANCZOS)
    img = np.asarray(img_pil, dtype=np.float64) / 255.0
    img_t = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
    kernel = gaussian_kernel(args.kernel_size, args.sigma_blur)
    kernel_t = torch.tensor(kernel, dtype=torch.float32)
    y = F.conv_transpose2d(img_t[:, None], kernel_t[None, None]).cpu().numpy()
    Y = y[args.channel, 0]

    atom_sizes = [int(x) for x in args.atom_sizes.split(",")]
    cls = ScaleSharedDeconvolution if args.shared else ScaleTiedDeconvolution
    rng = np.random.default_rng(args.seed)
    algo = cls(
        args.n_atoms,
        atom_sizes=atom_sizes,
        lambd=args.lambd,
        max_iter=args.max_iter,
        device=args.device,
        rng=rng,
        threshold=args.threshold,
        base_fine=True,
        learn_scale=args.learn_scale,
    )
    t0 = time.time()
    if args.adam:
        algo.fit_adam(
            Y[None, :, :], kernel[None, None, :, :],
            n_outer=args.n_outer, lr=args.lr, verbose=True,
        )
    else:
        algo.fit(Y[None, :, :], kernel[None, None, :, :])
    rec = np.clip(algo.rec().squeeze(), 0, 1)
    elapsed = time.time() - t0
    tag = (
        f"{args.image}_ch{args.channel}_a{args.atom_sizes.replace(',', '-')}_l{args.lambd}_"
        f"{args.threshold}_k{args.n_atoms}"
        + ("_shared" if args.shared else "")
        + (f"_adam_n{args.n_outer}_lr{args.lr}" if args.adam else "")
        + ("_learnscale" if args.learn_scale else "")
        + f"_s{args.sigma_blur}"
    )
    np.save(os.path.join(args.outdir, tag + "_rec.npy"), rec)
    print(f"saved {tag} psnr_channel={10*np.log10(1/np.mean((rec-img[:,:,args.channel])**2)):.3f} time={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
