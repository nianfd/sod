"""Tuned reference CDL on a single color channel."""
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

from dl_inv_prob.dl import Deconvolution
from dl_inv_prob.utils import gaussian_kernel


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
    parser.add_argument("--atom_size", type=int, default=20)
    parser.add_argument("--lambd", type=float, default=0.00005)
    parser.add_argument("--max_iter", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--outdir", default="results/checkpoints/color_cdl")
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

    rng = np.random.default_rng(args.seed)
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
    t0 = time.time()
    algo.fit(Y[None, :, :], kernel[None, None, :, :])
    rec = np.clip(algo.rec().squeeze(), 0, 1)
    elapsed = time.time() - t0
    tag = f"{args.image}_ch{args.channel}_a{args.atom_size}_l{args.lambd}_s{args.sigma_blur}"
    np.save(os.path.join(args.outdir, tag + "_rec.npy"), rec)
    print(f"saved {tag} psnr_channel={10*np.log10(1/np.mean((rec-img[:,:,args.channel])**2)):.3f} time={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
