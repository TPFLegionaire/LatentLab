"""CPU unit tests for Lossy Multimodal JEPA, Collinearity Deconfounding, and Residual Spike Forecasting."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from latentlab.models import (
    CollapseGuard,
    PrecisionGatedResidualForecaster,
    fit_deconfounded_translational_increment,
    lossy_multimodal_jepa_loss,
)


def _probe_r2(x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor) -> float:
    xa = torch.cat((x_tr.double(), torch.ones((x_tr.size(0), 1), dtype=torch.float64)), dim=-1)
    reg = 1e-3 * torch.eye(xa.size(1), dtype=torch.float64)
    reg[-1, -1] = 1e-8
    w = torch.linalg.solve(xa.T @ xa + reg, xa.T @ y_tr.double())
    pred = torch.cat((x_te.double(), torch.ones((x_te.size(0), 1), dtype=torch.float64)), dim=-1) @ w
    ss_res = (y_te.double() - pred).square().sum()
    ss_tot = (y_te.double() - y_te.double().mean(0, keepdim=True)).square().sum().clamp_min(1e-8)
    return float((1.0 - ss_res / ss_tot).item())


def test_lossy_multimodal_jepa_zero_nan_leak_and_private_force_recovery() -> None:
    torch.manual_seed(11)
    z_a1 = torch.randn(20, 8, requires_grad=True)
    z_b = torch.randn(20, 8, requires_grad=True)
    gate_a = (torch.arange(20) >= 5).float()

    loss1, sh1, pa1, pb1 = lossy_multimodal_jepa_loss(z_a1, z_b, shared_dim=3, gate_a=gate_a)
    loss1.backward()
    assert z_a1.grad is not None and float(z_a1.grad[:5].abs().max().item()) == 0.0
    assert float(pa1[:5].abs().max().item()) == 0.0

    z_a2_raw = z_a1.detach().clone()
    z_a2_raw[:5] = float("nan")
    z_a2 = z_a2_raw.requires_grad_(True)
    loss2, sh2, _, pb2 = lossy_multimodal_jepa_loss(z_a2, z_b.detach(), shared_dim=3, gate_a=gate_a)
    loss2.backward()
    assert torch.allclose(loss1.detach(), loss2.detach(), atol=1e-6)
    assert torch.allclose(sh1.detach(), sh2.detach(), atol=1e-6)
    assert torch.allclose(pb1.detach(), pb2.detach(), atol=1e-6)
    assert z_a2.grad is not None and torch.isfinite(z_a2.grad).all()

    # Verify curved gravity removal + boundary-coupled contact preservation + CollapseGuard health.
    n = 480
    q = torch.empty(n, 6).uniform_(-1.5, 1.5)
    in_c = q[:, 0] < -0.35
    air = (~in_c).float()
    c_raw = torch.randn(n, 6)
    f_ext = torch.where(
        in_c.unsqueeze(-1),
        (-0.35 - q[:, :1]) * 1.4 + 1.8 * c_raw,
        0.35 * c_raw,
    )
    grav = torch.cos(0.5 * math.pi * q) + 0.6 * (q.square() - 1.0)
    enc_a = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 12))
    enc_b = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 12))
    dec_b = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 12))
    xa = torch.cat((q, torch.randn(n, 6)), dim=-1)
    xb = torch.cat((q, grav + f_ext), dim=-1)
    opt = torch.optim.AdamW([*enc_a.parameters(), *enc_b.parameters(), *dec_b.parameters()], lr=4e-3)
    for _ in range(180):
        opt.zero_grad()
        l_mm, sh, _, pb = lossy_multimodal_jepa_loss(
            enc_a(xa[:320]), enc_b(xb[:320]), shared_dim=6, calib_mask_b=air[:320], orth_coeff=8.0
        )
        rec = F.mse_loss(dec_b(torch.cat((sh.detach(), pb), dim=-1)), xb[:320])
        (l_mm + 12.0 * rec).backward()
        opt.step()

    with torch.no_grad():
        _, sh_all, _, pb_all = lossy_multimodal_jepa_loss(enc_a(xa), enc_b(xb), shared_dim=6, calib_mask_b=air)
    rep = CollapseGuard().inspect(torch.cat((sh_all, pb_all), dim=-1))
    assert rep.healthy, f"Expected healthy CollapseGuard report, got {rep}"
    assert _probe_r2(pb_all[:320], f_ext[:320], pb_all[320:], f_ext[320:]) > 0.88
    air_tr, air_te = ~in_c[:320], ~in_c[320:]
    assert _probe_r2(pb_all[:320][air_tr], grav[:320][air_tr], pb_all[320:][air_te], grav[320:][air_te]) < 0.08


def test_closed_loop_collinearity_breaker_and_residual_forecaster() -> None:
    torch.manual_seed(505)
    n = 360
    p_t = torch.randn(n, 3) * 0.12
    u_trans = (-10.0 * p_t + 0.03 * torch.randn(n, 3)).clamp(-1.0, 1.0)
    u_7d = torch.cat((u_trans, torch.zeros(n, 3), torch.ones(n, 1)), dim=-1)
    p_next = p_t + 0.015 * u_trans
    z_t = p_t + 0.045 * torch.randn(n, 3)
    z_next = p_next + 0.045 * torch.randn(n, 3)

    # Naive ridge level predictor z_{t+1} ~ [u_7d, z_t] suffers collinearity sign inversion (B_diag < 0).
    feat = torch.cat((u_7d, z_t), dim=-1).double()
    w_naive = torch.linalg.solve(feat.T @ feat + (0.05 * n) * torch.eye(10, dtype=torch.float64), feat.T @ z_next.double())
    assert bool((torch.diag(w_naive[:3, :3]) < 0.0).all().item())

    # Deconfounded translational increment recovers B_diag > 0 and exact zero-command stationary equilibrium.
    w_inc = fit_deconfounded_translational_increment(z_t, z_next, u_7d, translational_dims=3, lam_action=0.02)
    assert bool((torch.diag(w_inc[:3, :3]) > 0.008).all().item())
    u_idle = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    assert float((u_idle @ w_inc).abs().max().item()) == 0.0

    # Residual spike forecaster beats reactive hold + pure bottleneck and is 0.0-immune to NaN dead-bus packets.
    z_all = torch.randn(180, 12)
    act = torch.randn(180, 4)
    f_base = torch.rand(180) * 4.0
    spike = F.relu(1.6 * act[:, 0] + 1.2 * z_all[:, 0])
    f_next = f_base + spike + 0.08 * torch.randn(180)
    fore = PrecisionGatedResidualForecaster(latent_dim=12, action_dim=4)
    cal = fore.fit(z_all[:120], act[:120], f_base[:120], f_next[:120], epochs=120, seed=19)
    assert 0.05 <= cal["alpha_bus"] <= 0.95

    with torch.no_grad():
        p_ok = fore(z_all[120:], act[120:], f_base[120:], torch.ones(60)).squeeze(-1)
        p_pure = fore(z_all[120:], act[120:], None).squeeze(-1)
        f_nan = torch.full((60,), float("nan"))
        p_drop = fore(z_all[120:], act[120:], f_nan, torch.zeros(60)).squeeze(-1)
    assert float((p_drop - p_pure).abs().max().item()) == 0.0
    rmse_ok = float((p_ok - f_next[120:]).square().mean().sqrt().item())
    rmse_react = float((f_base[120:] - f_next[120:]).square().mean().sqrt().item())
    rmse_pure = float((p_pure - f_next[120:]).square().mean().sqrt().item())
    assert rmse_ok < rmse_react and rmse_ok < rmse_pure
