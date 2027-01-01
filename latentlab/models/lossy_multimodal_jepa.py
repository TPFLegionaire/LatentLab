"""Minimal Intersection-Complement Multimodal JEPA & Closed-Loop Collinearity Deconfounding.

Addresses three failure modes in multimodal action-conditioned JEPA world models:
  1. Symmetric cross-modal alignment erases unshared sensor-private factors (Balestriero & LeCun, 2026),
     while linear Cov=0 splits leak curved shared transformations (`cos(q)`, `q^2 - 1`) into private axes.
  2. Closed-loop demonstration policies (`u_t = -K_p p_t`) invert naive level world-model action Jacobians
     (`z_{t+1} = A z_t + B u_t` yields `B < 0` under encoder noise + L2 shrinkage), while constant gripper
     channels (`u_6 = 1.0`) induce nonzero drift at zero translational command.
  3. Latent bottleneck compression introduces baseline resting-force bias on healthy high-rate sensors,
     resolved by LOOCV Kalman precision-gated residual anchoring with exact 0.0 dead-bus NaN leakage.

Reference: Boissiere (2027), doi:10.5281/zenodo.25870856 (`TPFLegionaire/jepa-lossy-multimodal` v0.5.1).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _off_diag(mat: torch.Tensor) -> torch.Tensor:
    d = mat.size(0)
    return mat.flatten()[:-1].view(d - 1, d + 1)[:, 1:].flatten()


def _weighted_vcreg(
    z: torch.Tensor,
    gate: torch.Tensor,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    n_eff = gate.sum().clamp_min(2.0)
    mean = (gate * z).sum(dim=0, keepdim=True) / n_eff
    zc = gate.sqrt() * (z - mean)
    var = zc.square().sum(dim=0) / (n_eff - 1.0).clamp_min(1.0)
    std_loss = F.relu(1.0 - (var + eps).sqrt()).mean() * 0.5
    cov = (zc.T @ zc) / (n_eff - 1.0).clamp_min(1.0)
    cov_loss = _off_diag(cov).square().sum() / z.size(1)
    return std_coeff * std_loss + cov_coeff * cov_loss


def lossy_multimodal_jepa_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    shared_dim: int,
    *,
    gate_a: torch.Tensor | None = None,
    gate_b: torch.Tensor | None = None,
    calib_mask_a: torch.Tensor | None = None,
    calib_mask_b: torch.Tensor | None = None,
    ridge_lambda: float = 0.05,
    align_coeff: float = 10.0,
    orth_coeff: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute intersection-complement multimodal JEPA loss and return `(loss, z_shared, z_priv_a, z_priv_b)`."""
    if z_a.ndim != 2 or z_b.ndim != 2 or z_a.size(0) != z_b.size(0) or z_a.size(0) < 2:
        raise ValueError("z_a and z_b must be paired 2D tensors with batch size >= 2.")
    if shared_dim < 1 or z_a.size(1) <= shared_dim or z_b.size(1) <= shared_dim:
        raise ValueError("shared_dim must be >= 1 and strictly less than both view widths.")

    b = z_a.size(0)
    ga0 = torch.ones((b, 1), device=z_a.device) if gate_a is None else gate_a.reshape(b, 1).float().clamp(0.0, 1.0)
    gb0 = torch.ones((b, 1), device=z_b.device) if gate_b is None else gate_b.reshape(b, 1).float().clamp(0.0, 1.0)
    va = (ga0 > 0.0) & torch.isfinite(z_a).all(dim=-1, keepdim=True)
    vb = (gb0 > 0.0) & torch.isfinite(z_b).all(dim=-1, keepdim=True)
    ga = torch.where(va, ga0, torch.zeros_like(ga0))
    gb = torch.where(vb, gb0, torch.zeros_like(gb0))
    za = torch.where(va, z_a.float(), torch.zeros((b, z_a.size(1)), device=z_a.device))
    zb = torch.where(vb, z_b.float(), torch.zeros((b, z_b.size(1)), device=z_b.device))

    sh_a, raw_pa = za[:, :shared_dim], za[:, shared_dim:]
    sh_b, raw_pb = zb[:, :shared_dim], zb[:, shared_dim:]
    g_sum = ga + gb
    z_sh = torch.where(g_sum > 0.0, (ga * sh_a + gb * sh_b) / g_sum.clamp_min(1e-6), torch.zeros_like(sh_a))

    w_pair = ga * gb
    align_loss = (w_pair * (sh_a - sh_b).square()).sum() / (w_pair.sum() * shared_dim).clamp_min(1.0)

    zb_det = 3.0 * torch.tanh(z_sh.detach() / 3.0)
    hp = 0.5 * math.pi
    m = min(zb_det.size(1), 8)
    ii, jj = torch.triu_indices(m, m, offset=1, device=zb_det.device)
    pairs = zb_det[:, ii] * zb_det[:, jj]
    phi = torch.cat(
        (torch.ones_like(ga), zb_det, zb_det.square() - 1.0, pairs, torch.cos(hp * zb_det), torch.sin(hp * zb_det)),
        dim=-1,
    )

    def _project_out(raw_p: torch.Tensor, gate: torch.Tensor, cm_opt: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        cm = torch.ones_like(gate) if cm_opt is None else cm_opt.reshape(b, 1).float().clamp(0.0, 1.0)
        wc = gate * cm
        use_c = (wc.sum() >= 2.0).to(torch.float32)
        wf = use_c * wc + (1.0 - use_c) * gate
        sw = wf.sqrt().double()
        xw, yw = phi.double() * sw, raw_p.double() * sw
        ne = wf.sum().double().clamp_min(1.0)
        reg = torch.eye(xw.size(1), device=xw.device, dtype=torch.float64) * (ridge_lambda * ne)
        reg[0, 0] = 1e-8
        w_star = torch.linalg.solve(xw.T @ xw + reg, xw.T @ yw).float()
        zp = gate * (raw_p - phi @ w_star)
        nf = wf.sum().clamp_min(1.0)
        fc = wf * (phi[:, 1:] - (wf * phi[:, 1:]).sum(0, keepdim=True) / nf)
        fn = fc / ((fc.square().sum(0, keepdim=True) / nf) + 1e-4).sqrt()
        zc = wf * (zp - (wf * zp).sum(0, keepdim=True) / nf)
        orth = ((fn.T @ zc) / nf).square().sum() / zp.size(1)
        return zp, orth

    z_pa, orth_a = _project_out(raw_pa, ga, calib_mask_a)
    z_pb, orth_b = _project_out(raw_pb, gb, calib_mask_b)
    reg_loss = _weighted_vcreg(z_sh, torch.maximum(ga, gb)) + _weighted_vcreg(z_pa, ga) + _weighted_vcreg(z_pb, gb)
    loss = align_coeff * align_loss + reg_loss + orth_coeff * (orth_a + orth_b)
    return loss, z_sh, z_pa, z_pb


@torch.no_grad()
def fit_deconfounded_translational_increment(
    z_sh_t: torch.Tensor,
    z_sh_next: torch.Tensor,
    action_t: torch.Tensor,
    *,
    translational_dims: int = 3,
    lam_action: float = 2e-3,
) -> torch.Tensor:
    """Fit equilibrium-preserving homogeneous causal increment `Delta z_sh = u_{[:k]} B_u` (`Delta z_sh(0) == 0`)."""
    k = min(int(translational_dims), action_t.size(1))
    u_tr = action_t[:, :k].double()
    dz = (z_sh_next - z_sh_t).double()
    reg = torch.eye(k, device=u_tr.device, dtype=torch.float64) * (float(lam_action) * max(1, u_tr.size(0)))
    w_tr = torch.linalg.solve(u_tr.T @ u_tr + reg, u_tr.T @ dz).float()
    w_full = torch.zeros((action_t.size(1), z_sh_t.size(1)), device=action_t.device, dtype=torch.float32)
    w_full[:k] = w_tr
    return w_full


class PrecisionGatedResidualForecaster(nn.Module):
    """LOOCV Kalman precision-gated 1-step peak-force forecaster with exact 0.0 dead-bus NaN leakage."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 64, ridge_lambda: float = 2.5) -> None:
        super().__init__()
        self.in_dim = int(latent_dim + action_dim)
        self.ridge_lambda = float(ridge_lambda)
        self.boundary_head = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )
        self.register_buffer("_w_delta", torch.zeros((self.in_dim + 1, 1), dtype=torch.float64))
        self.register_buffer("_alpha_bus", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("_fitted", torch.zeros((), dtype=torch.bool))

    def fit(
        self,
        z_next_pred: torch.Tensor,
        action: torch.Tensor,
        f_obs_t: torch.Tensor,
        f_peak_next: torch.Tensor,
        *,
        epochs: int = 160,
        lr: float = 4e-3,
        seed: int = 42,
    ) -> dict[str, float]:
        n = z_next_pred.size(0)
        if n < 8:
            raise ValueError("Require at least 8 transitions.")
        dev = z_next_pred.device
        xin = torch.cat((z_next_pred.float(), action.float()), dim=-1)
        fc = f_obs_t.reshape(n, 1).float()
        yn = f_peak_next.reshape(n, 1).float()

        torch.manual_seed(seed)
        perm = torch.randperm(n, device=dev)
        nv = max(4, n // 5) if n >= 20 else max(2, min(n // 5, n - 6))
        val_head = nn.Sequential(
            nn.Linear(self.in_dim, self.boundary_head[0].out_features),
            nn.SiLU(),
            nn.Linear(self.boundary_head[0].out_features, 1),
            nn.Softplus(),
        ).to(dev)
        opt_v = torch.optim.AdamW(val_head.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(epochs):
            opt_v.zero_grad()
            pv = val_head(xin[perm[nv:]])
            (F.smooth_l1_loss(pv, yn[perm[nv:]], beta=0.5) + 0.25 * F.mse_loss(pv, yn[perm[nv:]])).backward()
            opt_v.step()
        with torch.no_grad():
            mse_jepa = float((val_head(xin[perm[:nv]]) - yn[perm[:nv]]).square().mean().item()) + 1e-6

        torch.manual_seed(seed)
        for layer in self.boundary_head:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        opt_f = torch.optim.AdamW(self.boundary_head.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(epochs):
            opt_f.zero_grad()
            pf = self.boundary_head(xin)
            (F.smooth_l1_loss(pf, yn, beta=0.5) + 0.25 * F.mse_loss(pf, yn)).backward()
            opt_f.step()
        self.eval()

        with torch.no_grad():
            dy = (yn - fc).double()
            xa = torch.cat((xin.double(), torch.ones((n, 1), device=dev, dtype=torch.float64)), dim=-1)
            reg = torch.eye(xa.size(1), device=dev, dtype=torch.float64) * (self.ridge_lambda * n)
            reg[-1, -1] = 1e-8
            amat = xa.T @ xa + reg
            w_d = torch.linalg.solve(amat, xa.T @ dy)
            h_diag = (xa * torch.linalg.solve(amat, xa.T).T).sum(-1, keepdim=True).clamp(0.0, 1.0 - 1e-4)
            d_hat = xa @ w_d
            d_loo = (dy - (dy - d_hat) / (1.0 - h_diag)).float()
            mse_live = float(((fc + d_loo).clamp_min(0.0) - yn).square().mean().item()) + 1e-6
            alpha = max(0.05, min(0.95, (1.0 / mse_live) / ((1.0 / mse_live) + (1.0 / mse_jepa))))
            self._w_delta.copy_(w_d)
            self._alpha_bus.fill_(alpha)
            self._fitted.fill_(True)
        return {"alpha_bus": alpha, "mse_live_loocv": mse_live, "mse_jepa_oof": mse_jepa}

    def forward(
        self,
        z_next_pred: torch.Tensor,
        action: torch.Tensor,
        f_obs_t: torch.Tensor | None = None,
        gate_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = z_next_pred.size(0)
        if b == 0:
            return z_next_pred.new_zeros((0, 1))
        xin = torch.cat((z_next_pred.float(), action.float()), dim=-1)
        f_jepa = self.boundary_head(xin)
        if f_obs_t is None or not bool(self._fitted):
            return f_jepa.to(z_next_pred.dtype)
        gb = torch.ones((b, 1), device=xin.device) if gate_b is None else gate_b.reshape(b, 1).float().clamp(0.0, 1.0)
        fr = f_obs_t.reshape(b, 1).to(xin.device)
        ok = (gb > 0.0) & torch.isfinite(fr)
        gbe = torch.where(ok, gb, torch.zeros_like(gb))
        fs = torch.where(ok, fr.float(), torch.zeros_like(gb))
        xa = torch.cat((xin.double(), torch.ones((b, 1), device=xin.device, dtype=torch.float64)), dim=-1)
        f_live = (fs + (xa @ self._w_delta).float()).clamp_min(0.0)
        fh = self._alpha_bus * f_live + (1.0 - self._alpha_bus) * f_jepa
        return torch.where(gbe > 0.0, gbe * fh + (1.0 - gbe) * f_jepa, f_jepa).to(z_next_pred.dtype)
