"""Finite-difference check of one tangent Jacobian column."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sys
import numpy as np
import torch
import torch.nn.functional as F


from dl_inv_prob.utils import determinist_blurr
from compute_jacobian_svd import tangent_basis, coarse_operator_dirs  # noqa

BASE = "results/checkpoints/flowers"
DATA = "data/gray/flowers.png"
DEV = "cuda:0"


def kernel():
    _, _, blurr = determinist_blurr(DATA, 0.3, 10, 0.0, size=256)
    k = torch.from_numpy(blurr.numpy()).float()
    if k.ndim == 2:
        k = k[None, None]
    elif k.ndim == 3:
        k = k[None]
    return k.to(DEV)


def coarse(Bd, filters, k):
    fk = torch.from_numpy(filters[k:k+1]).float().to(DEV) if filters is not None else None
    if fk is not None:
        return Bd + F.conv2d(Bd, fk, padding=1)
    return Bd


def synth(kind, D, code, filters, z):
    Dn = D / D.norm(dim=(2, 3), keepdim=True).clamp_min(1e-12)
    d0 = Dn  # (K,1,10,10)
    if kind == "single":
        x = F.conv_transpose2d(z, d0, groups=1)
    else:
        Bd = F.interpolate(Dn, size=(20, 20), mode="bilinear", align_corners=False)
        g = coarse(Bd, filters, 0)
        q = g.norm(dim=(2, 3), keepdim=True).clamp_min(1e-12)
        d1 = g / q
        K = Dn.shape[0]
        # z is (1,K,H,W); perform each atom independently
        y = 0
        zz = z[0]
        for k in range(K):
            fine = F.conv_transpose2d(zz[k][None, None], d0[k][None], groups=1)
            # This loop uses the scalar filter path only for k=0 below; for
            # a finite-difference check on atom 0 that is enough.
            coarse_out = F.conv_transpose2d(zz[k][None, None], d1[k][None], groups=1)
            y = y + fine + coarse_out[..., 5:261, 5:261]
        x = y
    yk = F.conv_transpose2d(x, kernel())
    return yk


def main():
    kind = "lsod"
    D = torch.from_numpy(np.load(f"{BASE}/lsod_base_dict.npy")).float().to(DEV)
    code = np.load(f"{BASE}/lsod_code.npy")
    filters = np.load(f"{BASE}/lsod_scale_filters.npy")[0]
    z = torch.from_numpy(code).float().to(DEV)
    E = tangent_basis(D[0, 0], 1000)
    eps = 1e-5
    D0 = D.clone()
    y0 = synth(kind, D0, None, filters, z)
    D1 = D.clone()
    D1[0, 0] = D1[0, 0] + eps * E[0]
    y1 = synth(kind, D1, None, filters, z)
    fd = ((y1 - y0) / eps).reshape(-1)
    # analytic column for atom 0, tangent 0
    Dn = D / D.norm(dim=(2, 3), keepdim=True).clamp_min(1e-12)
    d = Dn[0, 0]
    E0 = E[0]
    z0 = z[:, 0:1, :, :]
    fine = F.conv_transpose2d(z0, E0[None, None])
    Bd = F.interpolate(Dn[0:1], size=(20, 20), mode="bilinear", align_corners=False)
    fk = torch.from_numpy(filters[0:1]).float().to(DEV)
    gD = Bd + F.conv2d(Bd, fk, padding=1)
    q1 = gD.norm().clamp_min(1e-12)
    a1 = gD / q1
    G = coarse_operator_dirs(E0[None, None], d, fk, q1, a1)
    coarse_out = F.conv_transpose2d(z0, G)
    x = fine + coarse_out[..., 5:261, 5:261]
    ya = F.conv_transpose2d(x, kernel())
    an = ya.reshape(-1)
    print("analytic norm", an.norm().item())
    print("relative difference", ((fd - an).norm() / an.norm()).item())
    print("fd-an first", (fd - an)[:5].tolist())
    print("finite diff norm", fd.norm().item())
    print("finite diff first", fd[:5].tolist())


if __name__ == "__main__":
    main()
