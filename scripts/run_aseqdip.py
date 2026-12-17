"""Evaluate the aSeqDIP baseline on the manuscript benchmark.

The official aSeqDIP repository (https://github.com/sjames40/Aseq_DIP) provides
the U-Net and weight initialization.  This wrapper instantiates the sequential
DIP objective used for the paper: two inner passes per outer iteration, 5,000
outer iterations, Adam with lr=1e-4, and lambda_reg=5.  The forward operator is
the same full convolution with the normalized 10x10 Gaussian kernel used by
all other methods (256x256 image -> 265x265 observation).

The reported and released aSeqDIP result is the final iterate.  A best-iterate
array is also written for diagnostic comparison, but it is not filtered from
the final result using the clean image.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

UNet = None


def load_gray(path):
    im = Image.open(path).convert("L").resize((256, 256), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def load_rgb(path):
    im = Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def make_kernel():
    t = torch.linspace(-1, 1, 10)
    g = torch.exp(-0.5 * (t / 0.3) ** 2)
    k = g[None, :] * g[:, None]
    return k / k.sum()


def init_weights(net, init_gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and (
            classname.find("Conv") != -1 or classname.find("Linear") != -1
        ):
            torch.nn.init.normal_(m.weight.data, 0.0, init_gain)
            if getattr(m, "bias", None) is not None:
                m.bias.data.zero_()
        elif classname.find("BatchNorm2d") != -1:
            torch.nn.init.normal_(m.weight.data, 1.0, init_gain)
            torch.nn.init.constant_(m.bias.data, 0.0)

    net.apply(init_func)


def psnr(a, b):
    mse = np.mean(np.abs(a - b) ** 2)
    return 100.0 if mse == 0 else 10.0 * np.log10(1.0 / mse)


def run(clean, is_color, device, k_iter, n_iter, lr, lam):
    if clean.ndim == 2:
        clean_t = torch.from_numpy(clean[None, None]).float().to(device)
    else:
        clean_t = torch.from_numpy(clean.transpose(2, 0, 1)[None]).float().to(device)

    channels = 3 if is_color else 1
    kernel = make_kernel().to(device).repeat(channels, 1, 1, 1)

    def forward(x):
        return F.conv_transpose2d(x, kernel, groups=channels)

    obs = forward(clean_t)
    h, w = obs.shape[-2], obs.shape[-1]
    crop = (h - 256) // 2
    net_input = obs[..., crop:crop + 256, crop:crop + 256].clone()

    net = UNet(num_input_channels=channels, num_output_channels=channels,
               need_sigmoid=True).to(device)
    init_weights(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    mse = nn.MSELoss().to(device)
    clean_np = clean
    best = -1.0
    best_rec = None
    final_rec = None
    t0 = time.time()
    for epoch in range(k_iter):
        for _ in range(n_iter):
            opt.zero_grad()
            out = net(net_input)
            loss_dc = mse(forward(out), obs)
            loss_reg = mse(out, net_input)
            loss = loss_dc + lam * loss_reg
            loss.backward()
            opt.step()
        net_input = out.detach().clone()
        final_rec = out.detach().cpu().numpy()[0]
        final_np = final_rec.transpose(1, 2, 0) if is_color else final_rec[0]
        p = psnr(np.clip(final_np, 0, 1), clean_np)
        if p > best:
            best = p
            best_rec = final_np.copy()
        if epoch % 500 == 0 or epoch == k_iter - 1:
            print(f"  epoch {epoch}: psnr {p:.3f} (best {best:.3f})", flush=True)
    elapsed = time.time() - t0
    print(f"done final {p:.3f} best {best:.3f} time {elapsed:.1f}s", flush=True)
    return best_rec, final_np, elapsed


def main():
    global UNet
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--color", action="store_true")
    ap.add_argument("--data-root", default="data/gray")
    ap.add_argument("--aseqdip-dir", default="third_party/Aseq_DIP")
    ap.add_argument("--k_iter", type=int, default=5000)
    ap.add_argument("--n_iter", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.aseqdip_dir).resolve()))
    from models.unet import UNet as _UNet  # noqa: E402
    UNet = _UNet

    clean_path = Path(args.data_root) / f"{args.image}.png"
    clean = load_rgb(clean_path) if args.color else load_gray(clean_path)
    print(f"{args.image} color={args.color} clean={clean.shape}", flush=True)
    best, final, elapsed = run(
        clean, args.color, args.device, args.k_iter, args.n_iter,
        args.lr, args.lam,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # The paper reports the final iterate.  Save best separately for diagnostics.
    np.save(out.with_suffix(".npy"), np.clip(final, 0, 1))
    np.save(out.with_name(out.stem + "_best.npy"), np.clip(best, 0, 1))
    print(f"saved final {out}; best diagnostic {out.with_name(out.stem + '_best.npy')}", flush=True)


if __name__ == "__main__":
    main()
