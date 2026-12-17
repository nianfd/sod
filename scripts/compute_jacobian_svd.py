"""Local tangent-space Jacobian singular values for the flowers models.

The base atoms are constrained to the unit sphere, so each atom has a
99-dimensional tangent space.  Sparse codes, residual filters, and scale
normalization coefficients are frozen at the learned values; the normalization
derivative is included through the (I-uu^T)/q term.  The observation operator
is the same full blur convolution used in the experiments.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from dl_inv_prob.utils import determinist_blurr

BASE = Path("results/checkpoints/flowers")
DATA = "data/gray/flowers.png"
DEV = "cuda:0"


def get_kernel():
    _, _, blurr = determinist_blurr(DATA, 0.3, 10, 0.0, size=256)
    k = blurr.numpy()
    k = torch.from_numpy(k).float()
    if k.ndim == 2:
        k = k[None, None]
    elif k.ndim == 3:
        k = k[None]
    return k.to(DEV)


def tangent_basis(d, seed):
    """Return 99 orthonormal tangent directions at unit vector d."""
    flat = d.reshape(-1).float().cpu()
    flat = flat / flat.norm().clamp_min(1e-12)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    M = torch.randn(100, 100, generator=gen)
    M = M - flat[:, None] * (flat @ M)[None, :]
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    # The first 99 singular directions span d^\perp for the generic random M.
    # Drop any direction with negligible overlap error by re-orthogonalizing.
    E = U[:, :99]
    E = E - flat[:, None] * (flat @ E)[None, :]
    Q, _ = torch.linalg.qr(E)
    return Q.T.reshape(99, 10, 10).to(DEV)


def coarse_operator_dirs(E, Dk, fk, q1, a1):
    """Derivative of the normalized coarse atom wrt base atom directions."""
    # E: (99,1,10,10)
    BE = F.interpolate(E, size=(20, 20), mode="bilinear", align_corners=False)
    if fk is not None:
        GE = BE + F.conv2d(BE, fk, padding=1)
    else:
        GE = BE
    # a1 is unit; project and divide by q1.
    dot = (GE * a1).sum(dim=(1, 2, 3), keepdim=True)
    return (GE - a1 * dot) / q1


def build_jacobian(kind, E, code, H=256, W=256, kernel=None):
    """Build observation Jacobian for one model using 99 directions per atom."""
    n_atoms = E.shape[0]
    n_dir = E.shape[1]
    n_pix = 265 * 265
    J = torch.empty((n_pix, n_atoms * n_dir), device=DEV, dtype=torch.float32)
    # Observation kernel repeated for 99 grouped channels.
    k99 = kernel.expand(n_dir, 1, 10, 10).contiguous()
    for k in range(n_atoms):
        z = torch.from_numpy(code[0, k]).float().to(DEV)
        zrep = z[None, None].expand(1, n_dir, z.shape[0], z.shape[1]).contiguous()
        # Fine-scale directions.
        out = F.conv_transpose2d(zrep, E[k], groups=n_dir)
        # coarse contribution if provided by E shape (K,2,...) etc.
        if E.shape[1]:
            pass
        J[:, k * n_dir:(k + 1) * n_dir] = out.reshape(n_dir, -1).T
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["single", "sod", "lsod"])
    args = ap.parse_args()
    kind = args.kind
    D = np.load(BASE / f"{kind}_base_dict.npy")
    code = np.load(BASE / f"{kind}_code.npy")
    filters = None
    if kind == "lsod":
        filters = np.load(BASE / "lsod_scale_filters.npy")[0]
    kernel = get_kernel()
    Dt = torch.from_numpy(D).float().to(DEV)
    n_atoms = Dt.shape[0]
    all_dirs = []
    for k in range(n_atoms):
        d = Dt[k, 0]
        d = d / d.norm().clamp_min(1e-12)
        all_dirs.append(tangent_basis(d, 1000 + k))
    # Build effective fine and coarse blocks by atom.
    n_pix = 265 * 265
    J = torch.empty((n_pix, n_atoms * 99), device=DEV, dtype=torch.float32)
    k99 = kernel.expand(99, 1, 10, 10).contiguous()
    for k in range(n_atoms):
        E = all_dirs[k]  # 99,10,10
        z = torch.from_numpy(code[0, k]).float().to(DEV)
        zrep = z[None, None].expand(1, 99, z.shape[0], z.shape[1]).contiguous()
        fine = F.conv_transpose2d(zrep, E[:, None], groups=99)
        if kind == "single":
            x = fine
        else:
            d = Dt[k, 0]
            d = d / d.norm().clamp_min(1e-12)
            if filters is not None:
                # coarse g = B(d) + B(d) * f_k
                Bd = F.interpolate(d[None, None], size=(20, 20), mode="bilinear", align_corners=False)
                fk = torch.from_numpy(filters[k:k+1]).float().to(DEV)  # (1,1,3,3)
                gD = Bd + F.conv2d(Bd, fk, padding=1)
            else:
                fk = None
                gD = F.interpolate(d[None, None], size=(20, 20), mode="bilinear", align_corners=False)
            q1 = gD.norm().clamp_min(1e-12)
            a1 = gD / q1
            Gdirs = coarse_operator_dirs(E[:, None], d, fk, q1, a1)
            coarse = F.conv_transpose2d(zrep, Gdirs, groups=99)
            # center crop 266 -> 256
            coarse = coarse[..., 5:261, 5:261]
            x = fine + coarse
        # apply measurement blur
        y = F.conv_transpose2d(x, k99, groups=99)
        J[:, k * 99:(k + 1) * 99] = y.reshape(99, -1).T
        if k % 5 == 0:
            print(kind, "atom", k, flush=True)
    torch.cuda.empty_cache()
    print(kind, "J", J.shape, flush=True)
    G = J.T @ J
    torch.cuda.empty_cache()
    eig = torch.linalg.eigvalsh(G).clamp_min(0)
    sv = torch.sqrt(eig).sort(descending=True).values.cpu().numpy()
    base = f"results/{kind}_jacobian"
    np.save(base + "_sv.npy", sv.astype(np.float64))
    stats = {
        "kind": kind,
        "n_cols": int(J.shape[1]),
        "n_rows": int(J.shape[0]),
        "sigma_max": float(sv[0]),
        "sigma_min": float(sv[-1]),
        "rank_tol": {},
    }
    for tau in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4]:
        stats["rank_tol"][str(tau)] = int(np.sum(sv >= tau * sv[0]))
    stats["effective_rank_1e-3"] = stats["rank_tol"]["0.001"]
    with open(base + "_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(kind, stats, flush=True)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
