"""Pilot: scale-tied convolutional dictionary learning vs the authors' CDL."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from dl_inv_prob.utils import determinist_blurr, psnr, split_psnr
from dl_inv_prob.common_utils import torch_to_np
from dl_inv_prob.scale_tied_dl import (
    ScaleTiedDeconvolution,
    ScaleSharedDeconvolution,
)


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
    parser.add_argument("--atom_sizes", default="10,20")
    parser.add_argument("--lambd", type=float, default=5e-5)
    parser.add_argument("--max_iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--threshold", default="signed")
    parser.add_argument("--interp_mode", default="bilinear")
    parser.add_argument("--untied", action="store_true")
    parser.add_argument("--base_coarse", action="store_true")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--adam", action="store_true")
    parser.add_argument("--n_outer", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--learn_scale", action="store_true")
    parser.add_argument("--init_D", default=None)
    parser.add_argument("--freeze_dict", action="store_true")
    parser.add_argument("--filter_lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lr_schedule", default="constant")
    parser.add_argument("--min_lr_ratio", type=float, default=0.05)
    parser.add_argument("--best_checkpoint", action="store_true")
    parser.add_argument("--filter_reg", type=float, default=0.0)
    parser.add_argument("--filter_shared", action="store_true")
    parser.add_argument("--filter_rank", type=int, default=0)
    parser.add_argument("--grad_clip", type=float, default=0.0)
    parser.add_argument("--tag_suffix", default="")
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--outdir", default="results/checkpoints")
    args = parser.parse_args()
    if args.learn_scale and not args.adam:
        parser.error("--learn_scale requires --adam")
    if args.learn_scale and args.untied:
        parser.error("--learn_scale is only supported for tied dictionaries")
    if args.filter_shared and args.filter_rank > 0:
        parser.error("use either --filter_shared or --filter_rank")

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    data = args.data_root
    img_path = os.path.join(data, args.image + ".png")

    atom_sizes = [int(x) for x in args.atom_sizes.split(",")]
    img, img_corr, blurr = determinist_blurr(
        img_path, args.sigma_blur, args.kernel_size, args.sigma_noise, size=args.size
    )
    img = torch_to_np(img).squeeze()
    img_corr = torch_to_np(img_corr).squeeze()
    A = blurr.numpy()
    print(
        "shapes",
        img.shape,
        img_corr.shape,
        A.shape,
        "atom_sizes",
        atom_sizes,
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    cls = ScaleSharedDeconvolution if args.shared else ScaleTiedDeconvolution
    init_D = np.load(args.init_D) if args.init_D is not None else None
    algo = cls(
        args.n_atoms,
        atom_sizes=atom_sizes,
        init_D=init_D,
        lambd=args.lambd,
        max_iter=args.max_iter,
        tol=args.tol,
        device=args.device,
        rng=rng,
        threshold=args.threshold,
        interp_mode=args.interp_mode,
        untied=args.untied,
        base_fine=not args.base_coarse,
        learn_scale=args.learn_scale,
        filter_shared=args.filter_shared,
        filter_rank=args.filter_rank,
    )
    t = time.time()
    if args.adam:
        algo.fit_adam(
            img_corr[None, :, :], A[None, :, :],
            n_outer=args.n_outer, lr=args.lr, verbose=True,
            train_dict=not args.freeze_dict, filter_lr=args.filter_lr,
            weight_decay=args.weight_decay,
            lr_schedule=args.lr_schedule, min_lr_ratio=args.min_lr_ratio,
            best_checkpoint=args.best_checkpoint,
            filter_reg=args.filter_reg,
            grad_clip=args.grad_clip,
        )
    else:
        algo.fit(img_corr[None, :, :], A[None, :, :])
    rec = np.clip(algo.rec().squeeze(), 0, 1)
    elapsed = time.time() - t
    psnr_rec = psnr(rec, img)
    psnr_ran, psnr_ker = split_psnr(rec, img, A[0], args.sigma_blur)
    tag = (
        f"tied_{args.image}_a{args.atom_sizes.replace(',', '-')}_l{args.lambd}_"
        f"{args.threshold}_{args.interp_mode}_k{args.n_atoms}"
        + ("_untied" if args.untied else "")
        + ("_bc" if args.base_coarse else "_bf")
        + ("_shared" if args.shared else "")
        + f"_s{args.sigma_blur}"
        + (f"_n{args.sigma_noise}" if args.sigma_noise > 0 else "")
        + ("_adam" if args.adam else "")
        + (f"_n{args.n_outer}_lr{args.lr}" if args.adam else "")
        + ("_learnscale" if args.learn_scale else "")
        + ("_frozen" if args.freeze_dict else "")
        + ("_cos" if args.lr_schedule == "cosine" else "")
        + ("_best" if args.best_checkpoint else "")
        + (f"_freg{args.filter_reg}" if args.filter_reg > 0 else "")
        + ("_fshared" if args.filter_shared else "")
        + (f"_frank{args.filter_rank}" if args.filter_rank > 0 else "")
        + (f"_flr{args.filter_lr}" if args.filter_lr is not None else "")
        + (f"_wd{args.weight_decay}" if args.weight_decay > 0 else "")
        + (f"_gc{args.grad_clip}" if args.grad_clip > 0 else "")
        + (f"_seed{args.seed}" if args.seed != 2022 else "")
        + args.tag_suffix
    )
    with torch.no_grad():
        if args.shared:
            z = algo.forward(algo.Y_tensor)
            print(
                f"shared code mean|z|={z.abs().mean().item():.5g} "
                f"l1={z.abs().sum().item():.5g}",
                flush=True,
            )
        else:
            outs = algo.forward(algo.Y_tensor)
            for si, (o, (h, w)) in enumerate(zip(outs, algo.atom_sizes)):
                print(
                    f"scale {si} ({h}x{w}) mean|codes|={o.abs().mean().item():.5g} "
                    f"l1={o.abs().sum().item():.5g}",
                    flush=True,
                )
            dicts = algo._scaled_dictionaries()
            for name, idxs in [("all_scales", list(range(len(outs)))), ("base_only", [0])]:
                x = 0
                for i in idxs:
                    x = x + F.conv_transpose2d(outs[i], dicts[i])
                rec_sub = np.clip(x.detach().cpu().numpy().squeeze(), 0, 1)
                p_sub = psnr(rec_sub, img)
                pr_sub, pk_sub = split_psnr(rec_sub, img, A[0], args.sigma_blur)
                print(
                    f"{tag}_{name} psnr={p_sub:.3f} range={pr_sub:.3f} kernel={pk_sub:.3f}",
                    flush=True,
                )
    print(
        f"{tag} psnr={psnr_rec:.3f} range={psnr_ran:.3f} "
        f"kernel={psnr_ker:.3f} time={elapsed:.1f}s",
        flush=True,
    )
    np.save(os.path.join(args.outdir, tag + "_rec.npy"), rec)
    np.save(os.path.join(args.outdir, tag + "_base_dict.npy"), algo.D.detach().cpu().numpy())
    eff_filters = algo.effective_scale_filters()
    if eff_filters is not None:
        for fi, filt in enumerate(eff_filters):
            print(
                f"scale_filter {fi} fro={filt.detach().norm().item():.6g} "
                f"maxabs={filt.detach().abs().max().item():.6g}",
                flush=True,
            )
        np.save(
            os.path.join(args.outdir, tag + "_scale_filters.npy"),
            np.stack([f.detach().cpu().numpy() for f in eff_filters]),
        )
    with open(os.path.join(args.outdir, tag + ".txt"), "w") as f:
        f.write(
            f"psnr={psnr_rec}\nrange={psnr_ran}\nkernel={psnr_ker}\n"
            f"time={elapsed}\natom_sizes={atom_sizes}\n"
        )


if __name__ == "__main__":
    main()
