"""Scale-tied convolutional dictionary learning.

A base convolutional dictionary is learned at the coarsest scale.  Finer
atoms are obtained by downsampling the base atoms; this ties the Fourier
content of the fine atoms to the low-frequency content observed at coarser
scales.  The class reuses the alternating-minimisation / backtracking
machinery of ``Deconvolution`` from the authors' implementation.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dl_inv_prob.dl import Deconvolution


class ScaleTiedDeconvolution(Deconvolution):
    def __init__(
        self,
        n_components,
        atom_sizes,
        lambd=0.1,
        max_iter=100,
        init_D=None,
        step=1.0,
        algo="fista",
        keep_dico=False,
        tol=1e-6,
        rng=None,
        device=None,
        threshold="abs",
        interp_mode="bilinear",
        max_outer=None,
        untied=False,
        base_fine=True,
        learn_scale=False,
        filter_shared=False,
        filter_rank=0,
    ):
        # atom_sizes: iterable of ints or (h, w), largest first.
        atom_sizes = [
            (a, a) if isinstance(a, (int, np.integer)) else (int(a[0]), int(a[1]))
            for a in atom_sizes
        ]
        self.base_fine = base_fine
        atom_sizes = sorted(
            atom_sizes, key=lambda a: a[0] * a[1], reverse=not base_fine
        )
        self.atom_sizes = atom_sizes
        self.threshold = threshold
        self.interp_mode = interp_mode
        self.max_outer = max_outer
        self.untied = untied
        self.learn_scale = learn_scale and not untied
        self.filter_shared = filter_shared
        self.filter_rank = int(filter_rank)
        if untied:
            param_h = max(a[0] for a in atom_sizes)
            param_w = max(a[1] for a in atom_sizes)
        else:
            param_h, param_w = atom_sizes[0]
        super().__init__(
            n_components=n_components,
            atom_height=param_h,
            atom_width=param_w,
            lambd=lambd,
            max_iter=max_iter,
            init_D=init_D,
            step=step,
            algo=algo,
            alpha=None,
            keep_dico=keep_dico,
            tol=tol,
            rng=rng,
            device=device,
        )
        if self.learn_scale and len(self.atom_sizes) > 1:
            if self.filter_rank > 0:
                self.scale_filters = None
                r = self.filter_rank
                self.scale_filter_basis = nn.ParameterList(
                    [
                        nn.Parameter(
                            torch.randn(
                                r, 1, 3, 3, device=self.device,
                                dtype=torch.float,
                            ) * 0.05
                        )
                        for _ in range(len(self.atom_sizes) - 1)
                    ]
                )
                self.scale_filter_coeff = nn.ParameterList(
                    [
                        nn.Parameter(
                            torch.zeros(
                                self.n_components, r,
                                device=self.device, dtype=torch.float,
                            )
                        )
                        for _ in range(len(self.atom_sizes) - 1)
                    ]
                )
            else:
                fshape = (1, 1, 3, 3) if filter_shared else (
                    self.n_components, 1, 3, 3
                )
                self.scale_filters = nn.ParameterList(
                    [
                        nn.Parameter(
                            torch.zeros(fshape, device=self.device, dtype=torch.float)
                        )
                        for _ in range(len(self.atom_sizes) - 1)
                    ]
                )
                self.scale_filter_basis = None
                self.scale_filter_coeff = None
        else:
            self.scale_filters = None
            self.scale_filter_basis = None
            self.scale_filter_coeff = None

    def _filter_parameters(self):
        params = []
        if getattr(self, "scale_filters", None) is not None:
            params += list(self.scale_filters.parameters())
        if getattr(self, "scale_filter_basis", None) is not None:
            params += list(self.scale_filter_basis.parameters())
        if getattr(self, "scale_filter_coeff", None) is not None:
            params += list(self.scale_filter_coeff.parameters())
        return params

    def effective_scale_filters(self):
        if not self.learn_scale or len(self.atom_sizes) <= 1:
            return None
        out = []
        for si in range(1, len(self.atom_sizes)):
            if self.filter_rank > 0:
                basis = self.scale_filter_basis[si - 1]
                coeff = self.scale_filter_coeff[si - 1]
                f = torch.einsum("kr,rcxy->kcxy", coeff, basis)
            else:
                f = self.scale_filters[si - 1]
                if self.filter_shared:
                    f = f.repeat(self.n_components, 1, 1, 1)
            out.append(f.detach())
        return out

    def _scaled_dictionaries(self):
        """Return the list of dictionaries, one per scale, tied to self.D."""
        dicts = []
        for si, (h, w) in enumerate(self.atom_sizes):
            if self.untied:
                d = self.D[si * self.n_components:(si + 1) * self.n_components, :, :h, :w]
            elif (h, w) == (self.D.shape[2], self.D.shape[3]):
                d = self.D
            else:
                mode = self.interp_mode
                if h > self.D.shape[2] or w > self.D.shape[3]:
                    mode = "bilinear"
                if mode == "bilinear":
                    d = F.interpolate(
                        self.D, size=(h, w), mode="bilinear", align_corners=False
                    )
                else:
                    d = F.interpolate(self.D, size=(h, w), mode=mode)
            if self.learn_scale and si > 0:
                if self.filter_rank > 0:
                    basis = self.scale_filter_basis[si - 1]
                    coeff = self.scale_filter_coeff[si - 1]
                    f = torch.einsum("kr,rcxy->kcxy", coeff, basis)
                else:
                    f = self.scale_filters[si - 1]
                    if self.filter_shared:
                        f = f.repeat(self.n_components, 1, 1, 1)
                d_t = d.permute(1, 0, 2, 3)  # (1, K, h, w)
                d_t = F.conv2d(d_t, f, padding=1, groups=self.n_components)
                d = d + d_t.permute(1, 0, 2, 3)
            norm = torch.sqrt(
                torch.sum(d.detach() ** 2, dim=(2, 3), keepdim=True)
            ).clamp_min(1e-8)
            d = d / norm
            dicts.append(d)
        return dicts

    def _threshold(self, x, step):
        thresh = torch.abs(x) - step * self.lambd
        if self.threshold == "abs":
            return F.relu(thresh)
        if self.threshold == "signed":
            return torch.sign(x) * F.relu(thresh)
        if self.threshold == "nonneg":
            return F.relu(x - step * self.lambd)
        raise ValueError(self.threshold)

    def compute_lipschitz(self):
        with torch.no_grad():
            kh, kw = self.kernel.shape[2], self.kernel.shape[3]
            H = self.Y_tensor.shape[2] - kh + 1
            W = self.Y_tensor.shape[3] - kw + 1
            kpad = torch.zeros((1, 1, H, W), device=self.device, dtype=torch.float)
            kpad[..., :kh, :kw] = self.kernel
            fk = torch.fft.fft2(kpad)
            lip_k = torch.max(torch.real(fk * torch.conj(fk))).item()

            dict_sum = torch.zeros((H, W), device=self.device, dtype=torch.float)
            for d in self._scaled_dictionaries():
                h, w = d.shape[2], d.shape[3]
                if h > H or w > W:
                    continue
                dpad = torch.zeros(
                    (d.shape[0], 1, H, W), device=self.device, dtype=torch.float
                )
                dpad[..., :h, :w] = d
                fd = torch.fft.fft2(dpad)
                dict_sum = dict_sum + torch.sum(
                    torch.real(fd * torch.conj(fd)), dim=(0, 1)
                )
            lip_d = torch.max(dict_sum).item()
            self.lipschitz = max(lip_k * lip_d, 1e-8)

    def forward(self, y):
        B, _, Hk, Wk = y.shape
        kh, kw = self.kernel.shape[2], self.kernel.shape[3]
        H = Hk - kh + 1
        W = Wk - kw + 1
        dicts = self._scaled_dictionaries()
        outs = [
            torch.zeros(
                (B, self.n_components, H - h + 1, W - w + 1),
                dtype=torch.float,
                device=self.device,
            )
            for (h, w) in self.atom_sizes
        ]
        iterate = [o.clone() for o in outs]
        step = 1.0 / self.lipschitz
        t = 1.0

        for _ in range(self.max_iter):
            old_iterate = [it.clone() for it in iterate]
            x = 0
            for o, d in zip(outs, dicts):
                x = x + F.conv_transpose2d(o, d)
            y_hat = F.conv_transpose2d(x, self.kernel)
            diff = F.conv2d(y_hat - y, self.kernel)

            new_outs = []
            new_iterate = []
            for o, d, old_it in zip(outs, dicts, old_iterate):
                grad = F.conv2d(diff, d)
                z = self._threshold(o - step * grad, step)
                new_iterate.append(z)
                if self.algo == "fista":
                    t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
                    z_extrap = z + ((t - 1.0) / t_new) * (z - old_it)
                else:
                    z_extrap = z
                new_outs.append(z_extrap)
            if self.algo == "fista":
                t = t_new
            iterate = new_iterate
            outs = new_outs

        return outs

    def cost(self, y, x):
        dicts = self._scaled_dictionaries()
        rec = 0
        for o, d in zip(x, dicts):
            rec = rec + F.conv_transpose2d(o, d)
        rec = F.conv_transpose2d(rec, self.kernel)
        diff = rec - y
        l2 = diff.ravel() @ diff.ravel()
        l1 = sum(torch.sum(torch.abs(o)) for o in x)
        return 0.5 * l2 + self.lambd * l1

    def rec(self, Y=None, kernel=None):
        with torch.no_grad():
            if Y is None:
                Y_tensor = self.Y_tensor
            else:
                Y_tensor = torch.from_numpy(Y).float().to(self.device)
                if Y_tensor.ndim == 3:
                    Y_tensor = Y_tensor[None, :, :]
            if kernel is not None:
                self.kernel = torch.from_numpy(kernel).float().to(self.device)
            outs = self.forward(Y_tensor)
            x = 0
            for o, d in zip(outs, self._scaled_dictionaries()):
                x = x + F.conv_transpose2d(o, d)
            return x.detach().to("cpu").numpy()

    def rescale(self):
        with torch.no_grad():
            norm = torch.linalg.norm(self.D, dim=(2, 3), keepdim=True)
            norm[torch.nonzero(norm == 0, as_tuple=False)] = 1.0
            self.D /= norm
        return norm

    def unscale(self, norm_atoms):
        with torch.no_grad():
            self.D *= norm_atoms

    def fit(self, Y, kernel):
        """Fit the tied dictionary.  Same as Deconvolution.fit, but the
        observation tensor has to be available before compute_lipschitz()."""
        self.kernel = torch.from_numpy(kernel).float().to(self.device)
        if self.init_D is None:
            if self.rng is None:
                self.rng = np.random.default_rng()
            n_rows = self.n_components * (len(self.atom_sizes) if self.untied else 1)
            dico = self.rng.normal(
                size=(n_rows, 1, self.atom_height, self.atom_width)
            )
            self.D = nn.Parameter(
                torch.tensor(dico, device=self.device, dtype=torch.float)
            )
        else:
            dico_tensor = torch.from_numpy(self.init_D).float().to(self.device)
            self.D = nn.Parameter(dico_tensor)
        self.rescale()
        Y_tensor = torch.from_numpy(Y).float().to(self.device)
        if Y_tensor.ndim == 3:
            Y_tensor = Y_tensor[None, :, :]
        self.Y_tensor = Y_tensor
        self.compute_lipschitz()
        return self.training_process()

    def fit_adam(
        self, Y, kernel, n_outer=200, lr=1e-2, verbose=False,
        train_dict=True, filter_lr=None, weight_decay=0.0,
        lr_schedule="constant", min_lr_ratio=0.05,
        best_checkpoint=False,
        filter_reg=0.0,
        grad_clip=0.0,
    ):
        """Alternating minimisation with Adam on the dictionary (and, when
        enabled, on the learnable scale operators).  This is used for the
        learnable-scale experiments; the original line-search path remains
        available through ``fit``."""
        self.kernel = torch.from_numpy(kernel).float().to(self.device)
        if self.init_D is None:
            if self.rng is None:
                self.rng = np.random.default_rng()
            n_rows = self.n_components * (len(self.atom_sizes) if self.untied else 1)
            dico = self.rng.normal(
                size=(n_rows, 1, self.atom_height, self.atom_width)
            )
            self.D = nn.Parameter(
                torch.tensor(dico, device=self.device, dtype=torch.float)
            )
        else:
            dico_tensor = torch.from_numpy(self.init_D).float().to(self.device)
            self.D = nn.Parameter(dico_tensor)
        self.rescale()
        Y_tensor = torch.from_numpy(Y).float().to(self.device)
        if Y_tensor.ndim == 3:
            Y_tensor = Y_tensor[None, :, :]
        self.Y_tensor = Y_tensor
        self.compute_lipschitz()

        param_groups = []
        if train_dict:
            self.D.requires_grad_(True)
            param_groups.append(
                {"params": [self.D], "lr": lr, "weight_decay": weight_decay}
            )
        else:
            self.D.requires_grad_(False)
        fparams = self._filter_parameters()
        if len(fparams) > 0:
            param_groups.append(
                {
                    "params": fparams,
                    "lr": lr if filter_lr is None else filter_lr,
                    "weight_decay": weight_decay,
                }
            )
        if not param_groups:
            raise ValueError("no trainable parameters")
        optimizer = torch.optim.Adam(param_groups)
        base_lrs = [g["lr"] for g in optimizer.param_groups]
        best_loss = float("inf")
        best_state = None
        loss_val = None
        for it in range(n_outer):
            with torch.no_grad():
                z = self.forward(self.Y_tensor)
            loss = self.cost(self.Y_tensor, z)
            if filter_reg > 0 and len(fparams) > 0:
                reg = sum(torch.sum(f * f) for f in fparams)
                loss = loss + 0.5 * filter_reg * reg
            if lr_schedule == "cosine":
                factor = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
                    1.0 + np.cos(np.pi * it / max(n_outer, 1))
                )
                for g, base_lr in zip(optimizer.param_groups, base_lrs):
                    g["lr"] = base_lr * factor
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in optimizer.param_groups for p in g["params"]],
                    grad_clip,
                )
            if best_checkpoint:
                loss_now = loss.item()
                if loss_now < best_loss - 1e-8:
                    best_loss = loss_now
                    best_state = {"D": self.D.detach().clone()}
                    if len(fparams) > 0:
                        best_state["filters"] = [
                            f.detach().clone() for f in fparams
                        ]
            optimizer.step()
            with torch.no_grad():
                if train_dict:
                    self.rescale()
            self.compute_lipschitz()
            loss_val = loss.item()
            if verbose and (it + 1) % 50 == 0:
                print(f"adam outer {it + 1}/{n_outer} loss={loss_val:.6f}", flush=True)
        if best_checkpoint and best_state is not None:
            with torch.no_grad():
                self.D.copy_(best_state["D"])
                if "filters" in best_state:
                    for f, fv in zip(fparams, best_state["filters"]):
                        f.copy_(fv)
            loss_val = best_loss
            self.compute_lipschitz()
        if not train_dict:
            self.D.requires_grad_(True)
        return loss_val


class ScaleSharedDeconvolution(ScaleTiedDeconvolution):
    """Multi-scale convolutional dictionary learning with a *shared* sparse
    code map across scales.  The image is

        x = sum_s crop_s(convT(z, D_s)),

    where D_s is obtained by scaling a single base dictionary.  Sharing z
    forces the low-frequency observation of a coarse atom to constrain the
    high-frequency part of the fine atom that is used by the very same code.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fine_h = min(h for h, w in self.atom_sizes)
        self.fine_w = min(w for h, w in self.atom_sizes)
        self.max_h = max(h for h, w in self.atom_sizes)
        self.max_w = max(w for h, w in self.atom_sizes)

    def _synthesize(self, z, dicts, H, W):
        x = 0
        for d, (h, w) in zip(dicts, self.atom_sizes):
            dh = h - self.fine_h
            dw = w - self.fine_w
            out = F.conv_transpose2d(z, d)
            oh, ow = dh // 2, dw // 2
            x = x + out[:, :, oh:oh + H, ow:ow + W]
        return x

    def _synthesize_adjoint(self, res, dicts):
        g = 0
        for d, (h, w) in zip(dicts, self.atom_sizes):
            dh = h - self.fine_h
            dw = w - self.fine_w
            oh, ow = dh // 2, dw // 2
            padded = F.pad(res, (ow, dw - ow, oh, dh - oh))
            g = g + F.conv2d(padded, d)
        return g

    def compute_lipschitz(self):
        with torch.no_grad():
            kh, kw = self.kernel.shape[2], self.kernel.shape[3]
            H = self.Y_tensor.shape[2] - kh + 1
            W = self.Y_tensor.shape[3] - kw + 1
            dicts = self._scaled_dictionaries()
            n_atoms = dicts[0].shape[0]
            eff = torch.zeros(
                (n_atoms, 1, self.max_h, self.max_w),
                device=self.device,
                dtype=torch.float,
            )
            for d, (h, w) in zip(dicts, self.atom_sizes):
                oh = (self.max_h - h) // 2
                ow = (self.max_w - w) // 2
                eff[:, :, oh:oh + h, ow:ow + w] += d
            kpad = torch.zeros((1, 1, H, W), device=self.device, dtype=torch.float)
            kpad[..., :kh, :kw] = self.kernel
            fk = torch.fft.fft2(kpad)
            lip_k = torch.max(torch.real(fk * torch.conj(fk))).item()
            epad = torch.zeros(
                (n_atoms, 1, H, W), device=self.device, dtype=torch.float
            )
            eh, ew = min(self.max_h, H), min(self.max_w, W)
            epad[..., :eh, :ew] = eff[..., :eh, :ew]
            fe = torch.fft.fft2(epad)
            lip_d = torch.max(
                torch.sum(torch.real(fe * torch.conj(fe)), dim=(0, 1))
            ).item()
            self.lipschitz = max(lip_k * lip_d, 1e-8)

    def forward(self, y):
        B, _, Hk, Wk = y.shape
        kh, kw = self.kernel.shape[2], self.kernel.shape[3]
        H = Hk - kh + 1
        W = Wk - kw + 1
        Hz = H - self.fine_h + 1
        Wz = W - self.fine_w + 1
        dicts = self._scaled_dictionaries()
        out = torch.zeros(
            (B, self.n_components, Hz, Wz),
            dtype=torch.float,
            device=self.device,
        )
        iterate = torch.zeros_like(out)
        step = 1.0 / self.lipschitz
        t = 1.0
        for _ in range(self.max_iter):
            iterate_old = iterate.clone()
            x = self._synthesize(out, dicts, H, W)
            y_hat = F.conv_transpose2d(x, self.kernel)
            res_x = F.conv2d(y_hat - y, self.kernel)
            grad = self._synthesize_adjoint(res_x, dicts)
            z = self._threshold(out - step * grad, step)
            iterate = z
            if self.algo == "fista":
                t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
                out = z + ((t - 1.0) / t_new) * (z - iterate_old)
                t = t_new
            else:
                out = z
        return out

    def cost(self, y, z):
        dicts = self._scaled_dictionaries()
        kh, kw = self.kernel.shape[2], self.kernel.shape[3]
        H = y.shape[2] - kh + 1
        W = y.shape[3] - kw + 1
        x = self._synthesize(z, dicts, H, W)
        y_hat = F.conv_transpose2d(x, self.kernel)
        diff = y_hat - y
        l2 = diff.ravel() @ diff.ravel()
        l1 = torch.sum(torch.abs(z))
        return 0.5 * l2 + self.lambd * l1

    def rec(self, Y=None, kernel=None):
        with torch.no_grad():
            if Y is None:
                Y_tensor = self.Y_tensor
            else:
                Y_tensor = torch.from_numpy(Y).float().to(self.device)
                if Y_tensor.ndim == 3:
                    Y_tensor = Y_tensor[None, :, :]
            if kernel is not None:
                self.kernel = torch.from_numpy(kernel).float().to(self.device)
            z = self.forward(Y_tensor)
            kh, kw = self.kernel.shape[2], self.kernel.shape[3]
            H = Y_tensor.shape[2] - kh + 1
            W = Y_tensor.shape[3] - kw + 1
            x = self._synthesize(z, self._scaled_dictionaries(), H, W)
            return x.detach().to("cpu").numpy()
