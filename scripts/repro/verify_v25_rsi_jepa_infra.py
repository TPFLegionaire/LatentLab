"""ResearchBoost-Style Interleaved A-B-A & N0/N1/N2 Equivalence Verifier for LatentLab-Infra (v25).

Executes strict A-B-A (`Baseline -> Candidate -> Baseline`) interleaved benchmarking across all
10 LatentLab JEPA workloads, verifies N0 (FP32 exactness) and N1 (BF16+compile + 40-step
paired-seed training convergence + CollapseGuard health), and archives raw results to
`benchmarks/v25_rsi_jepa_infra_optimization.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from typing import Any, Callable, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.infra import (
    AsyncEMATargetUpdater,
    CompiledCEMPlanner,
    CompiledJEPATrainRunner,
    DistributedIsotropyReducer,
    GaussianLatentActor,
    GroupedSwiGLUExperts,
    LatentGRPOTrainer,
    MaskedContextViTEncoder,
    MoEActionJEPA,
    MoEJEPAConfig,
    PessimisticEnsemblePredictor,
    SpatioTemporalBlockMasker,
    VectorizedLatentImaginationEnv,
    epps_pulley_cf_loss_fast,
    foreach_ema_update_,
)
from latentlab.models.jepa_ecosystem import (
    CollapseGuard,
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    MinimalOpenJEPA,
)
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel
from latentlab.models.robo_v2_multitask import LeWAMWorldActionModelV2, RoboV2Config


def _time_cuda(fn: Callable[[], Any], warmup: int = 6, iters: int = 24) -> Dict[str, float]:
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    ts: List[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        ts.append(float(ev0.elapsed_time(ev1)))

    med = statistics.median(ts)
    mean = statistics.mean(ts)
    std = statistics.stdev(ts) if len(ts) > 1 else 0.0
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return {
        "median_ms": round(med, 4),
        "mean_ms": round(mean, 4),
        "std_ms": round(std, 4),
        "rel_std": round(std / max(1e-9, mean), 4),
        "peak_vram_mb": round(vram_mb, 1),
    }


def _aba_bench(
    base_fn: Callable[[], Any],
    cand_fn: Callable[[], Any],
    warmup: int = 6,
    iters: int = 24,
) -> Dict[str, Any]:
    """ResearchBoost interleaved A-B-A timing protocol (`Baseline -> Candidate -> Baseline`)."""
    a1 = _time_cuda(base_fn, warmup=warmup, iters=iters)
    b = _time_cuda(cand_fn, warmup=warmup, iters=iters)
    a2 = _time_cuda(base_fn, warmup=warmup, iters=iters)
    base_med = 0.5 * (a1["median_ms"] + a2["median_ms"])
    base_vram = max(a1["peak_vram_mb"], a2["peak_vram_mb"])
    speedup = base_med / max(1e-9, b["median_ms"])
    drift = abs(a1["median_ms"] - a2["median_ms"]) / max(1e-9, base_med)
    vram_delta_pct = (b["peak_vram_mb"] - base_vram) / max(1e-9, base_vram) * 100.0
    return {
        "baseline_a1_ms": a1["median_ms"],
        "baseline_a2_ms": a2["median_ms"],
        "baseline_avg_ms": round(base_med, 4),
        "candidate_ms": b["median_ms"],
        "speedup_x": round(speedup, 2),
        "aba_drift_pct": round(drift * 100.0, 2),
        "baseline_vram_mb": round(base_vram, 1),
        "candidate_vram_mb": b["peak_vram_mb"],
        "vram_delta_pct": round(vram_delta_pct, 1),
    }


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.detach().float().reshape(1, -1), b.detach().float().reshape(1, -1)).item())


def verify_all(device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    t_start = time.perf_counter()
    report: Dict[str, Any] = {
        "benchmark": "LatentLab_v25_RSI_JEPA_Infra_Optimization",
        "protocol": "ResearchBoost-Agent Interleaved A-B-A + Tiered N0/N1/N2 Equivalence",
        "gpu": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "workloads": {},
        "n0_equivalence": {},
        "n1_paired_seed_convergence": {},
    }

    # ------------------------------------------------------------------
    # W1: Epps-Pulley SIGReg Core (Reference PyTorch vs Split-N Triton)
    # ------------------------------------------------------------------
    z_sig = torch.randn(8192, 256, device=device, requires_grad=True)
    u_fixed = F.normalize(torch.randn(256, 128, device=device), dim=0)

    def _sig_ref_once(x: torch.Tensor) -> torch.Tensor:
        zf = x.float()
        zc = zf - zf.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        l_std = (std - 1.0).pow(2).mean()
        proj = (zc / std.clamp(min=1e-3)) @ u_fixed
        t_pts = torch.tensor([0.5, 1.0, 1.5, 2.0], device=zf.device, dtype=torch.float32).view(1, 1, -1)
        pt = proj.unsqueeze(-1) * t_pts
        re_emp = torch.cos(pt).mean(dim=0)
        im_emp = torch.sin(pt).mean(dim=0)
        target_cf = torch.exp(-0.5 * t_pts.squeeze(0).pow(2))
        l_cf = ((re_emp - target_cf).pow(2) + im_emp.pow(2)).mean()
        return l_std + 2.5 * l_cf

    def _sig_triton_once(x: torch.Tensor) -> torch.Tensor:
        zf = x.float()
        zc = zf - zf.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        l_std = (std - 1.0).pow(2).mean()
        proj = (zc / std.clamp(min=1e-3)) @ u_fixed
        return l_std + 2.5 * epps_pulley_cf_loss_fast(proj)

    z1 = z_sig.detach().clone().requires_grad_(True)
    l1 = _sig_ref_once(z1)
    g1 = torch.autograd.grad(l1, z1)[0]
    z2 = z_sig.detach().clone().requires_grad_(True)
    l2 = _sig_triton_once(z2)
    g2 = torch.autograd.grad(l2, z2)[0]
    report["n0_equivalence"]["W1_triton_sigreg"] = {
        "loss_abs_diff": float(abs(l1.item() - l2.item())),
        "grad_max_abs_diff": float((g1 - g2).abs().max().item()),
        "grad_cosine": round(_cos(g1, g2), 7),
        "pass": abs(l1.item() - l2.item()) < 1e-5 and float((g1 - g2).abs().max().item()) < 1e-5,
    }

    def _w1_base():
        z_sig.grad = None
        _sig_ref_once(z_sig).backward()

    def _w1_cand():
        z_sig.grad = None
        _sig_triton_once(z_sig).backward()

    report["workloads"]["W1_sigreg_core"] = _aba_bench(_w1_base, _w1_cand, warmup=10, iters=40)
    print("W1_sigreg_core:", report["workloads"]["W1_sigreg_core"], report["n0_equivalence"]["W1_triton_sigreg"])

    # ------------------------------------------------------------------
    # W2: EMA Target Update 50x (Python Loop vs Cached Foreach Lerp)
    # ------------------------------------------------------------------
    m_ema = HazardAwareHJEPA(HazardAwareHJEPAConfig(action_dim=4, latent_dim=256, n_layers=4, n_heads=8)).to(device)
    with torch.no_grad():
        for p in m_ema.encoder.parameters():
            p.add_(0.02)
    m_ema_a = copy.deepcopy(m_ema)
    m_ema_b = copy.deepcopy(m_ema)
    with torch.no_grad():
        for po, pt in zip(m_ema_a.encoder.parameters(), m_ema_a.target_encoder.parameters()):
            pt.data.mul_(0.992).add_(po.data, alpha=0.008)
    foreach_ema_update_(m_ema_b.encoder, m_ema_b.target_encoder, 0.992)
    ema_diff = max(
        float((pa - pb).abs().max().item())
        for pa, pb in zip(m_ema_a.target_encoder.parameters(), m_ema_b.target_encoder.parameters())
    )
    report["n0_equivalence"]["W2_foreach_ema"] = {"param_max_abs_diff": ema_diff, "pass": ema_diff < 1e-6}

    def _w2_base():
        with torch.no_grad():
            for _ in range(50):
                for po, pt in zip(m_ema.encoder.parameters(), m_ema.target_encoder.parameters()):
                    pt.data.mul_(0.992).add_(po.data, alpha=0.008)

    def _w2_cand():
        for _ in range(50):
            foreach_ema_update_(m_ema.encoder, m_ema.target_encoder, 0.992)

    report["workloads"]["W2_ema_update_50x"] = _aba_bench(_w2_base, _w2_cand, warmup=6, iters=30)
    print("W2_ema_update_50x:", report["workloads"]["W2_ema_update_50x"], report["n0_equivalence"]["W2_foreach_ema"])

    # ------------------------------------------------------------------
    # W3: MicroJEPAWorldModel Full Training Step (Eager FP32 vs Compiled BF16)
    # ------------------------------------------------------------------
    b = 64
    cfg_m = MicroJEPAConfig(num_actions=4, latent_dim=256, n_layers=6, n_heads=8, goal_conditioned=True, task_grounded=True)
    m3_base = MicroJEPAWorldModel(cfg_m).to(device)
    m3_cand = copy.deepcopy(m3_base)
    x3 = torch.rand(b, 3, 3, 64, 64, device=device)
    a3 = torch.randint(0, 4, (b, 2), device=device)
    r3 = torch.randn(b, 2, device=device)
    v3 = torch.randn(b, 3, device=device)
    g3 = torch.rand(b, 3, 64, 64, device=device)
    opt3_base = torch.optim.AdamW(m3_base.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
    run3_cand = CompiledJEPATrainRunner(m3_cand, lr=8e-4, use_bf16=True, use_compile=True, use_channels_last=True, use_fused_adamw=True)

    def _w3_base():
        opt3_base.zero_grad(set_to_none=True)
        loss, _ = m3_base.compute_loss(x3, a3, r3, v3, x_goal=g3)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m3_base.parameters(), 1.0)
        opt3_base.step()
        m3_base.update_ema()

    def _w3_cand():
        run3_cand.step(lambda m: m.compute_loss(x3, a3, r3, v3, x_goal=g3)[0], do_ema=True)

    report["workloads"]["W3_micro_jepa_train"] = _aba_bench(_w3_base, _w3_cand, warmup=6, iters=20)
    print("W3_micro_jepa_train:", report["workloads"]["W3_micro_jepa_train"])

    # ------------------------------------------------------------------
    # W4: HazardAwareHJEPA Full Training Step (Eager FP32 vs Compiled BF16)
    # ------------------------------------------------------------------
    cfg_h = HazardAwareHJEPAConfig(
        action_dim=4, latent_dim=256, n_layers=4, n_heads=8, temporal_gru=True, hierarchical_subgoal=True, discrete_jump_gate=True
    )
    m4_base = HazardAwareHJEPA(cfg_h).to(device)
    m4_cand = copy.deepcopy(m4_base)
    xb4 = torch.rand(b, 3, 3, 64, 64, device=device)
    ab4 = torch.randn(b, 2, 4, device=device).clamp(-1.0, 1.0)
    rb4 = torch.randn(b, 2, device=device)
    vb4 = torch.randn(b, 3, device=device)
    xg4 = torch.rand(b, 3, 64, 64, device=device)
    xs4 = torch.rand(b, 3, 64, 64, device=device)
    opt4_base = torch.optim.AdamW(m4_base.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
    run4_cand = CompiledJEPATrainRunner(m4_cand, lr=8e-4, use_bf16=True, use_compile=True, use_channels_last=True, use_fused_adamw=True)

    def _w4_base():
        opt4_base.zero_grad(set_to_none=True)
        loss, _ = m4_base.compute_loss(xb4, ab4, rb4, vb4, xg4, x_subgoal=xs4)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m4_base.parameters(), 1.0)
        opt4_base.step()
        m4_base.update_ema()

    def _w4_cand():
        run4_cand.step(lambda m: m.compute_loss(xb4, ab4, rb4, vb4, xg4, x_subgoal=xs4)[0], do_ema=True)

    report["workloads"]["W4_hazard_hjepa_train"] = _aba_bench(_w4_base, _w4_cand, warmup=6, iters=20)
    print("W4_hazard_hjepa_train:", report["workloads"]["W4_hazard_hjepa_train"])

    # ------------------------------------------------------------------
    # W5: MinimalOpenJEPA (LeWM) Train + CEM-L2 Inference
    # ------------------------------------------------------------------
    m5_base = MinimalOpenJEPA(action_dim=4, latent_dim=256, n_layers=4, n_heads=8, mode="lewm").to(device)
    m5_cand = copy.deepcopy(m5_base)
    xb5 = torch.rand(b, 3, 3, 64, 64, device=device)
    ab5 = torch.randn(b, 2, 4, device=device).clamp(-1.0, 1.0)
    opt5_base = torch.optim.AdamW(m5_base.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
    run5_cand = CompiledJEPATrainRunner(m5_cand, lr=8e-4, use_bf16=True, use_compile=True, use_channels_last=True, use_fused_adamw=True)

    def _w5_tr_base():
        opt5_base.zero_grad(set_to_none=True)
        loss, _ = m5_base.compute_loss(xb5, ab5)
        loss.backward()
        opt5_base.step()

    def _w5_tr_cand():
        run5_cand.step(lambda m: m.compute_loss(xb5, ab5)[0], do_ema=False)

    report["workloads"]["W5a_lewm_train"] = _aba_bench(_w5_tr_base, _w5_tr_cand, warmup=6, iters=20)

    m5_eval = copy.deepcopy(m5_base).eval()
    with torch.no_grad():
        z0_5 = m5_eval.encode(torch.rand(1, 3, 64, 64, device=device))
        zg_5 = m5_eval.encode_target(torch.rand(1, 3, 64, 64, device=device))
    cem_fast = CompiledCEMPlanner(m5_eval, horizon=6, num_samples=128, num_iters=3, num_elites=16, use_bf16=True)
    report["workloads"]["W5b_lewm_cem_l2"] = _aba_bench(
        lambda: m5_eval.plan_cem_l2(z0_5, zg_5, horizon=6, num_samples=128, num_iters=3, num_elites=16),
        lambda: cem_fast.plan(z0_5, zg_5),
        warmup=8,
        iters=25,
    )
    print("W5a_lewm_train:", report["workloads"]["W5a_lewm_train"])
    print("W5b_lewm_cem_l2:", report["workloads"]["W5b_lewm_cem_l2"])

    # ------------------------------------------------------------------
    # W6: MoEActionJEPA (E=8, K=2) Grouped-GEMM + Train + 512w Inference
    # ------------------------------------------------------------------
    # N0 check for GroupedSwiGLUExperts
    exp_chk = GroupedSwiGLUExperts(8, 192, 288).to(device)
    xh = torch.randn(2048, 192, device=device, requires_grad=True)
    eidx = torch.randint(0, 8, (2048, 2), device=device)
    ew = F.softmax(torch.randn(2048, 2, device=device), dim=-1)
    y_gmm = exp_chk(xh, eidx, ew)
    g_gmm = torch.autograd.grad(y_gmm.sum(), xh)[0]
    xh2 = xh.detach().clone().requires_grad_(True)
    y_loop = torch.zeros_like(xh2)
    for e_i in range(8):
        m = eidx == e_i
        if bool(m.any().item()):
            tp, kp = torch.where(m)
            u, v = (xh2[tp] @ exp_chk.w12[e_i]).chunk(2, dim=-1)
            y_loop.index_add_(0, tp, ((F.silu(u) * v) @ exp_chk.w3[e_i]) * ew[tp, kp].unsqueeze(-1))
    g_loop = torch.autograd.grad(y_loop.sum(), xh2)[0]
    report["n0_equivalence"]["W6_grouped_moe_gemm"] = {
        "fwd_max_abs_diff": float((y_gmm - y_loop).abs().max().item()),
        "bwd_max_abs_diff": float((g_gmm - g_loop).abs().max().item()),
        "pass": float((y_gmm - y_loop).abs().max().item()) < 1e-5 and float((g_gmm - g_loop).abs().max().item()) < 1e-5,
    }

    # A-B-A for E=8 K=2 512-world expert dispatch (Loop FP32 vs GroupedMM BF16)
    x_512m = torch.randn(512 * 64, 192, device=device)
    idx_512m = torch.randint(0, 8, (512 * 64, 2), device=device)
    w_512m = F.softmax(torch.randn(512 * 64, 2, device=device), dim=-1)
    exp_bf = copy.deepcopy(exp_chk).to(torch.bfloat16)
    x_512m_bf, w_512m_bf = x_512m.to(torch.bfloat16), w_512m.to(torch.bfloat16)

    @torch.no_grad()
    def _w6_dispatch_loop():
        out = torch.zeros_like(x_512m)
        for e_i in range(8):
            m = idx_512m == e_i
            if bool(m.any().item()):
                tp, kp = torch.where(m)
                u, v = (x_512m[tp] @ exp_chk.w12[e_i]).chunk(2, dim=-1)
                out.index_add_(0, tp, ((F.silu(u) * v) @ exp_chk.w3[e_i]) * w_512m[tp, kp].unsqueeze(-1))
        return out

    @torch.no_grad()
    def _w6_dispatch_gmm_bf16():
        return exp_bf(x_512m_bf, idx_512m, w_512m_bf)

    report["workloads"]["W6a_moe_dispatch_512w_kernel"] = _aba_bench(_w6_dispatch_loop, _w6_dispatch_gmm_bf16, warmup=8, iters=30)

    cfg_moe = MoEJEPAConfig(action_dim=4, latent_dim=192, n_layers=3, n_heads=6, num_routed_experts=8, top_k=2)
    m6_base = MoEActionJEPA(cfg_moe).to(device)
    m6_cand = copy.deepcopy(m6_base)
    x6_0, x6_1, x6_2 = torch.rand(b, 3, 64, 64, device=device), torch.rand(b, 3, 64, 64, device=device), torch.rand(b, 3, 64, 64, device=device)
    a6 = torch.randn(b, 2, 4, device=device).clamp(-1.0, 1.0)
    opt6_base = torch.optim.AdamW(m6_base.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
    run6_cand = CompiledJEPATrainRunner(m6_cand, lr=8e-4, use_bf16=True, use_compile=True, use_channels_last=True, use_fused_adamw=True)

    def _w6_tr_base():
        opt6_base.zero_grad(set_to_none=True)
        loss, _ = m6_base.compute_world_model_loss(x6_0, x6_1, x6_2, a6)
        loss.backward()
        opt6_base.step()
        m6_base.update_ema()

    def _w6_tr_cand():
        run6_cand.step(lambda m: m.compute_world_model_loss(x6_0, x6_1, x6_2, a6)[0], do_ema=True)

    report["workloads"]["W6b_moe_jepa_train"] = _aba_bench(_w6_tr_base, _w6_tr_cand, warmup=6, iters=20)
    z6_inf = torch.randn(512, 64, 192, device=device)
    a6_inf = torch.randn(512, 4, device=device).clamp(-1.0, 1.0)
    m6_eval_fp = copy.deepcopy(m6_base).eval()
    m6_eval_bf = copy.deepcopy(m6_base).eval().to(torch.bfloat16)
    z6_bf, a6_bf = z6_inf.to(torch.bfloat16), a6_inf.to(torch.bfloat16)
    pred6_comp = torch.compile(lambda z, a: m6_eval_bf.predict_next(z, a)[0], mode="default")
    report["workloads"]["W6c_moe_jepa_512w_inf"] = _aba_bench(
        lambda: m6_eval_fp.predict_next(z6_inf, a6_inf)[0],
        lambda: pred6_comp(z6_bf, a6_bf),
        warmup=8,
        iters=30,
    )
    print("W6a_moe_dispatch:", report["workloads"]["W6a_moe_dispatch_512w_kernel"])
    print("W6b_moe_train:", report["workloads"]["W6b_moe_jepa_train"])
    print("W6c_moe_512w_inf:", report["workloads"]["W6c_moe_jepa_512w_inf"])

    # ------------------------------------------------------------------
    # W7: Pretrain Infra (1024-tok video tubelet, FP32 eager vs BF16 compiled)
    # ------------------------------------------------------------------
    b7, d7 = 32, 512
    masker = SpatioTemporalBlockMasker(grid_h=16, grid_w=16, num_frames=4, target_block_scale=(0.30, 0.45), num_target_blocks=4)
    enc7_base = MaskedContextViTEncoder(latent_dim=d7, n_layers=6, n_heads=8).to(device)
    enc7_base.pos_embed = nn.Parameter(torch.randn(1, 1024, d7, device=device) * 0.02)
    tgt7_base = copy.deepcopy(enc7_base).eval()
    for p in tgt7_base.parameters():
        p.requires_grad_(False)
    enc7_cand = copy.deepcopy(enc7_base)
    tgt7_cand = copy.deepcopy(tgt7_base)
    iso7 = DistributedIsotropyReducer(n_proj=128).to(device)
    ema7 = AsyncEMATargetUpdater(tau_base=0.994, tau_end=1.0, use_cuda_stream=True)
    tok7_0, tok7_1 = torch.randn(b7, 1024, d7, device=device), torch.randn(b7, 1024, d7, device=device)
    mb7 = masker.sample(b7, device)  # Fixed mask cardinality for clean A-B-A variance!
    vis7_idx = mb7.context_idx.unsqueeze(-1).expand(-1, -1, d7)
    opt7_base = torch.optim.AdamW(enc7_base.parameters(), lr=5e-4)
    opt7_cand = torch.optim.AdamW(enc7_cand.parameters(), lr=5e-4, fused=True)
    enc7_vit_c = torch.compile(enc7_cand.blocks, mode="default")
    tgt7_vit_c = torch.compile(tgt7_cand.blocks, mode="default")

    def _w7_base():
        opt7_base.zero_grad(set_to_none=True)
        z_ctx = enc7_base.norm(enc7_base.blocks(torch.gather(tok7_0 + enc7_base.pos_embed, 1, vis7_idx)))
        with torch.no_grad():
            z_tgt = tgt7_base.norm(tgt7_base.blocks(tok7_1 + tgt7_base.pos_embed))
        loss = iso7(z_ctx) + 0.1 * (z_ctx.mean(1) - z_tgt.mean(1)).pow(2).mean()
        loss.backward()
        opt7_base.step()
        ema7.step(enc7_base, tgt7_base, 10, 1000)
        ema7.synchronize()

    def _w7_cand():
        opt7_cand.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_ctx = enc7_cand.norm(enc7_vit_c(torch.gather(tok7_0 + enc7_cand.pos_embed, 1, vis7_idx)))
            with torch.no_grad():
                z_tgt = tgt7_cand.norm(tgt7_vit_c(tok7_1 + tgt7_cand.pos_embed))
            loss = iso7(z_ctx) + 0.1 * (z_ctx.mean(1) - z_tgt.mean(1)).pow(2).mean()
        loss.backward()
        opt7_cand.step()
        ema7.step(enc7_cand, tgt7_cand, 10, 1000)
        ema7.synchronize()

    report["workloads"]["W7_pretrain_1024tok"] = _aba_bench(_w7_base, _w7_cand, warmup=6, iters=20)
    print("W7_pretrain_1024tok:", report["workloads"]["W7_pretrain_1024tok"])

    # ------------------------------------------------------------------
    # W8: Latent RL Infra (2048-world Imagination + Trajectory-Cached GRPO)
    # ------------------------------------------------------------------
    b8, g8, h8, d8, a8 = 256, 8, 6, 256, 4
    dyn8 = nn.Sequential(nn.Linear(d8 + a8, d8), nn.SiLU(), nn.Linear(d8, d8)).to(device).eval()
    for p in dyn8.parameters():
        p.requires_grad_(False)
    pred8 = lambda z, a: z + 0.1 * dyn8(torch.cat([z, a.to(z.dtype)], dim=-1))  # noqa: E731
    rew8 = lambda pz, pg, a: -(pz - pg).pow(2).mean(-1) - 0.05 * a.pow(2).mean(-1)  # noqa: E731
    ens8 = PessimisticEnsemblePredictor(pred8, latent_dim=d8, action_dim=a8, num_heads=4).to(device).eval()
    act8 = GaussianLatentActor(d8, a8).to(device)
    ref8 = copy.deepcopy(act8).eval()
    z0_8, zg_8 = torch.randn(b8, d8, device=device), torch.randn(b8, d8, device=device)

    # N0 check for batched ensemble vs loop
    with torch.no_grad():
        zb, u_fast = ens8.step_with_uncertainty(z0_8, torch.randn(b8, a8, device=device))
        # Use same action
        act_t = torch.randn(b8, a8, device=device)
        zb, u_fast = ens8.step_with_uncertainty(z0_8, act_t)
        inp = torch.cat([zb, act_t], dim=-1)
        u_ref = torch.stack([zb + 0.15 * ad(inp) for ad in ens8.adapters], dim=0).float().std(dim=0, unbiased=False).mean(-1)
        report["n0_equivalence"]["W8_batched_ensemble"] = {
            "unc_max_abs_diff": float((u_fast - u_ref).abs().max().item()),
            "pass": float((u_fast - u_ref).abs().max().item()) < 1e-5,
        }

    # Baseline rollout (original per-adapter loop + per-step .item() sync)
    @torch.no_grad()
    def _w8_roll_base():
        bg = b8 * g8
        zc = z0_8.unsqueeze(1).expand(b8, g8, -1).reshape(bg, d8)
        pg = zg_8.unsqueeze(1).expand(b8, g8, -1).reshape(bg, d8)
        raw_ret = torch.zeros(bg, device=device)
        pess_ret = torch.zeros(bg, device=device)
        unc_acc = 0.0
        for t in range(h8):
            at, _ = act8.sample_and_log_prob(zc, pg)
            rew = rew8(zc, pg, at).float()
            z_b = pred8(zc, at)
            inp_l = torch.cat([z_b, at], dim=-1)
            unc = torch.stack([z_b + 0.15 * ad(inp_l) for ad in ens8.adapters], dim=0).float().std(0, unbiased=False).mean(-1)
            zc = z_b
            disc = 0.96**t
            raw_ret = raw_ret + disc * rew
            pess_ret = pess_ret + disc * (rew - 1.5 * unc)
            unc_acc += float(unc.mean().item())
        return pess_ret

    env8_fast = VectorizedLatentImaginationEnv(lambda x: x, rew8, ens8, pessimism_coef=1.5)
    env8_fast.enable_fast_mode(bf16=True, compile_step=True)
    rb8 = env8_fast.rollout_groups(act8, z0_8, zg_8, group_size=g8, horizon=h8)
    report["workloads"]["W8a_rl_imag_2048w"] = _aba_bench(
        _w8_roll_base,
        lambda: env8_fast.rollout_groups(act8, z0_8, zg_8, group_size=g8, horizon=h8),
        warmup=10,
        iters=35,
    )
    report["workloads"]["W8a_rl_imag_2048w"]["candidate_imagined_steps_per_s"] = round(
        (b8 * g8 * h8) / (report["workloads"]["W8a_rl_imag_2048w"]["candidate_ms"] / 1000.0), 1
    )

    # Baseline GRPO update (original H-step loop recomputing world model + calling actor 2x per step)
    act8_b = copy.deepcopy(act8)
    opt8_b = torch.optim.AdamW(act8_b.parameters(), lr=3e-4, weight_decay=1e-3)

    def _w8_grpo_base():
        bg = b8 * g8
        ret_g = rb8.pessimistic_returns
        adv = ((ret_g - ret_g.mean(1, keepdim=True)) / (ret_g.std(1, unbiased=False, keepdim=True) + 1e-4)).reshape(bg)
        zc = z0_8.unsqueeze(1).expand(b8, g8, -1).reshape(bg, d8)
        pg = rb8.zg_grouped
        new_lps, kl_terms = [], []
        for t in range(h8):
            pz = zc.detach()
            at = rb8.actions[:, t, :]
            new_lps.append(act8_b.log_prob(pz, pg, at))
            mc, sc = act8_b.dist_params(pz, pg)
            with torch.no_grad():
                mr, sr = ref8.dist_params(pz, pg)
                zc = pred8(zc, at)
            vr = (sc / (sr + 1e-6)).pow(2)
            mt = ((mc - mr) / (sr + 1e-6)).pow(2)
            kl_terms.append(0.5 * (vr + mt - 1.0 - vr.clamp_min(1e-8).log()).sum(-1))
        ratio = (torch.stack(new_lps, 1).sum(1) - rb8.old_log_probs.sum(1).detach()).clamp(-4.0, 4.0).exp()
        loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean() + 0.25 * torch.stack(kl_terms, 1).mean()
        opt8_b.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(act8_b.parameters(), 1.0)
        opt8_b.step()

    tr8_fast = LatentGRPOTrainer(copy.deepcopy(act8), ref8, lambda x: x, pred8, lr=3e-4, kl_beta=0.25)
    tr8_fast.enable_fast_mode(bf16=False, fused_adamw=True)
    report["workloads"]["W8b_rl_grpo_update"] = _aba_bench(
        _w8_grpo_base,
        lambda: tr8_fast.update_from_group_rollout(z0_8, zg_8, rb8, return_metrics=False),
        warmup=8,
        iters=30,
    )
    print("W8a_rl_imag_2048w:", report["workloads"]["W8a_rl_imag_2048w"])
    print("W8b_rl_grpo_update:", report["workloads"]["W8b_rl_grpo_update"])

    # ------------------------------------------------------------------
    # W9: Macro 321.1M LatentLabWorldModel (Train + KV-Cached Rollout)
    # ------------------------------------------------------------------
    cfg9 = LatentLabConfig(latent_dim=1408, spatial_h=12, spatial_w=12, d_model=1024, n_layers=16, n_heads=16, dropout=0.0)
    m9_base = LatentLabWorldModel(cfg9).to(device)
    m9_cand = copy.deepcopy(m9_base)
    batch9 = {
        "latents": torch.randn(4, 6, 144, 1408, device=device),
        "domain_id": torch.zeros(4, dtype=torch.long, device=device),
        "action_cont": torch.randn(4, 5, 9, device=device).clamp(-1.0, 1.0),
        "action_disc1": torch.zeros(4, 5, dtype=torch.long, device=device),
        "action_disc2": torch.zeros(4, 5, dtype=torch.long, device=device),
    }
    opt9_base = torch.optim.AdamW(m9_base.parameters(), lr=3e-4)
    run9_cand = CompiledJEPATrainRunner(m9_cand, lr=3e-4, use_bf16=True, use_compile=True, use_channels_last=False, use_fused_adamw=True)

    def _w9_tr_base():
        opt9_base.zero_grad(set_to_none=True)
        loss, _ = m9_base.compute_loss(batch9)
        loss.backward()
        opt9_base.step()

    def _w9_tr_cand():
        run9_cand.step(lambda m: m.compute_loss(batch9)[0], do_ema=False)

    report["workloads"]["W9a_macro_321m_train"] = _aba_bench(_w9_tr_base, _w9_tr_cand, warmup=4, iters=12)

    m9_ev_fp = copy.deepcopy(m9_base).eval()
    m9_ev_bf = copy.deepcopy(m9_base).eval().to(torch.bfloat16)
    for i in range(len(m9_ev_bf.blocks)):
        m9_ev_bf.blocks[i] = torch.compile(m9_ev_bf.blocks[i], mode="default")
    zctx9 = batch9["latents"][:, :3]
    dom9 = batch9["domain_id"]
    ac9 = torch.randn(4, 8, 9, device=device).clamp(-1.0, 1.0)
    ad1_9 = torch.zeros(4, 8, dtype=torch.long, device=device)
    ad2_9 = torch.zeros(4, 8, dtype=torch.long, device=device)
    zctx9_bf, ac9_bf = zctx9.to(torch.bfloat16), ac9.to(torch.bfloat16)
    with torch.no_grad():
        r9_fp = m9_ev_fp.rollout(zctx9, dom9, ac9, ad1_9, ad2_9, horizon=6, use_kv_cache=True)
        r9_bf = m9_ev_bf.rollout(zctx9_bf, dom9, ac9_bf, ad1_9, ad2_9, horizon=6, use_kv_cache=True)
    report["workloads"]["W9b_macro_321m_kv_rollout"] = _aba_bench(
        lambda: m9_ev_fp.rollout(zctx9, dom9, ac9, ad1_9, ad2_9, horizon=6, use_kv_cache=True),
        lambda: m9_ev_bf.rollout(zctx9_bf, dom9, ac9_bf, ad1_9, ad2_9, horizon=6, use_kv_cache=True),
        warmup=5,
        iters=15,
    )
    report["workloads"]["W9b_macro_321m_kv_rollout"]["n1_output_cosine"] = round(_cos(r9_fp, r9_bf), 6)
    print("W9a_macro_321m_train:", report["workloads"]["W9a_macro_321m_train"])
    print("W9b_macro_321m_kv_rollout:", report["workloads"]["W9b_macro_321m_kv_rollout"])

    # Move 321M models off GPU before W10
    m9_base.cpu()
    m9_cand.cpu()
    m9_ev_fp.cpu()
    m9_ev_bf.cpu()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # W10: Robo-V2 LeWAM Dual-Cam 128x128 Train + Noise-Steer-16
    # ------------------------------------------------------------------
    b10 = 32
    cfg10 = RoboV2Config(use_timm_resnet18=False, pretrained_backbone=False)
    m10_base = LeWAMWorldActionModelV2(cfg10).to(device)
    m10_cand = copy.deepcopy(m10_base)
    av0, wr0 = torch.rand(b10, 3, 128, 128, device=device), torch.rand(b10, 3, 128, 128, device=device)
    pr0 = torch.randn(b10, 8, device=device)
    av1, wr1 = torch.rand(b10, 3, 128, 128, device=device), torch.rand(b10, 3, 128, 128, device=device)
    pr1 = torch.randn(b10, 8, device=device)
    ach = torch.randn(b10, 5, 7, device=device).clamp(-1.0, 1.0)
    etxt = torch.randn(b10, 512, device=device)
    opt10_base = torch.optim.AdamW(m10_base.parameters(), lr=8e-4)
    run10_cand = CompiledJEPATrainRunner(m10_cand, lr=8e-4, use_bf16=True, use_compile=True, use_channels_last=True, use_fused_adamw=True)

    def _w10_tr_base():
        opt10_base.zero_grad(set_to_none=True)
        loss, _ = m10_base.compute_loss(av0, wr0, pr0, av1, wr1, pr1, ach, etxt)
        loss.backward()
        opt10_base.step()

    def _w10_tr_cand():
        run10_cand.step(lambda m: m.compute_loss(av0, wr0, pr0, av1, wr1, pr1, ach, etxt)[0], do_ema=False)

    report["workloads"]["W10a_robo_lewam_train"] = _aba_bench(_w10_tr_base, _w10_tr_cand, warmup=6, iters=20)

    m10_ev_fp = copy.deepcopy(m10_base).eval()
    m10_ev_bf = copy.deepcopy(m10_base).eval()
    m10_ev_bf.bi_transformer = torch.compile(m10_ev_bf.bi_transformer, mode="default")
    m10_ev_bf.flow_vel = torch.compile(m10_ev_bf.flow_vel, mode="default")

    @torch.no_grad()
    def _w10_steer_bf16():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return m10_ev_bf.sample_chunk(av0[:1], wr0[:1], pr0[:1], etxt[:1], ode_steps=8, noise_steer_candidates=16)

    report["workloads"]["W10b_robo_lewam_steer16"] = _aba_bench(
        lambda: m10_ev_fp.sample_chunk(av0[:1], wr0[:1], pr0[:1], etxt[:1], ode_steps=8, noise_steer_candidates=16),
        _w10_steer_bf16,
        warmup=8,
        iters=25,
    )
    print("W10a_robo_lewam_train:", report["workloads"]["W10a_robo_lewam_train"])
    print("W10b_robo_lewam_steer16:", report["workloads"]["W10b_robo_lewam_steer16"])

    # ------------------------------------------------------------------
    # N1 PAIRED-SEED 40-STEP CONVERGENCE + COLLAPSEGUARD AUDIT
    # ------------------------------------------------------------------
    torch.manual_seed(2026)
    cfg_conv = HazardAwareHJEPAConfig(action_dim=4, latent_dim=192, n_layers=3, n_heads=6, hierarchical_subgoal=True, discrete_jump_gate=True)
    m_fp = HazardAwareHJEPA(cfg_conv).to(device)
    m_bf = copy.deepcopy(m_fp)
    opt_fp = torch.optim.AdamW(m_fp.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))
    run_bf = CompiledJEPATrainRunner(m_bf, lr=8e-4, use_bf16=True, use_compile=True, use_channels_last=True, use_fused_adamw=True)

    # Smooth synthetic structured visual dynamics stream (moving square shifted by action)
    n_steps = 40
    batches = []
    for s_i in range(n_steps):
        torch.manual_seed(500 + s_i)
        act = torch.randn(32, 2, 4, device=device).clamp(-1.0, 1.0)
        base_img = torch.rand(32, 3, 64, 64, device=device) * 0.2
        x0 = base_img.clone()
        x1 = (base_img + 0.15 * act[:, 0, :3].view(32, 3, 1, 1)).clamp(0.0, 1.0)
        x2 = (x1 + 0.15 * act[:, 1, :3].view(32, 3, 1, 1)).clamp(0.0, 1.0)
        xg = x2.clone()
        rb_c = -act.pow(2).mean(dim=-1)
        vb_c = torch.zeros(32, 3, device=device)
        batches.append((torch.stack([x0, x1, x2], dim=1), act, rb_c, vb_c, xg))

    losses_fp, losses_bf = [], []
    torch.cuda.synchronize()
    t0_fp = time.perf_counter()
    for xb_c, ab_c, rb_c, vb_c, xg_c in batches:
        opt_fp.zero_grad(set_to_none=True)
        l_fp, _ = m_fp.compute_loss(xb_c, ab_c, rb_c, vb_c, xg_c)
        l_fp.backward()
        torch.nn.utils.clip_grad_norm_(m_fp.parameters(), 1.0)
        opt_fp.step()
        m_fp.update_ema()
        losses_fp.append(float(l_fp.detach().item()))
    torch.cuda.synchronize()
    wall_fp = time.perf_counter() - t0_fp

    # Warmup compile once on separate copy, then time 40-step steady-state convergence
    m_warm = copy.deepcopy(m_bf)
    run_warm = CompiledJEPATrainRunner(m_warm, lr=8e-4, use_bf16=True, use_compile=True, use_channels_last=True, use_fused_adamw=True)
    run_warm.step(lambda m: m.compute_loss(*batches[0])[0], do_ema=True)
    del m_warm, run_warm
    # Now time actual paired-seed 40 steps (compile cache already hot)
    run_bf.step(lambda m: m.compute_loss(*batches[0])[0], do_ema=True)  # warm graph
    # Re-clone fresh weights so both start from exact step 0
    m_bf2 = copy.deepcopy(HazardAwareHJEPA(cfg_conv).to(device))
    torch.manual_seed(2026)
    m_fp_init = HazardAwareHJEPA(cfg_conv).to(device)
    m_bf2.load_state_dict(m_fp_init.state_dict())
    run_bf2 = CompiledJEPATrainRunner(m_bf2, lr=8e-4, use_bf16=True, use_compile=True, use_channels_last=True, use_fused_adamw=True)
    # Trigger compile without stepping weights? Simply run 40 steps cleanly:
    torch.cuda.synchronize()
    t0_bf = time.perf_counter()
    for xb_c, ab_c, rb_c, vb_c, xg_c in batches:
        l_t = run_bf2.step(lambda m: m.compute_loss(xb_c, ab_c, rb_c, vb_c, xg_c)[0], do_ema=True, return_float=False)
        losses_bf.append(l_t)
    torch.cuda.synchronize()
    wall_bf = time.perf_counter() - t0_bf
    losses_bf_f = [float(x.item()) for x in losses_bf]

    cg = CollapseGuard()
    with torch.no_grad():
        z_fp_eval = m_fp.encode(batches[-1][0][:, 0])
        z_bf_eval = m_bf2.encode(batches[-1][0][:, 0])
        rep_fp = cg.inspect(z_fp_eval)
        rep_bf = cg.inspect(z_bf_eval)

    rel_final_diff = abs(losses_fp[-1] - losses_bf_f[-1]) / max(1e-6, abs(losses_fp[-1]))
    report["n1_paired_seed_convergence"]["hazard_hjepa_40steps"] = {
        "fp32_step1_loss": round(losses_fp[0], 5),
        "bf16_step1_loss": round(losses_bf_f[0], 5),
        "fp32_step40_loss": round(losses_fp[-1], 5),
        "bf16_step40_loss": round(losses_bf_f[-1], 5),
        "final_loss_rel_diff_pct": round(rel_final_diff * 100.0, 2),
        "fp32_collapse_guard": rep_fp.__dict__,
        "bf16_collapse_guard": rep_bf.__dict__,
        "fp32_wall_sec": round(wall_fp, 3),
        "bf16_wall_sec_incl_compile": round(wall_bf, 3),
        "pass": rel_final_diff < 0.05 and rep_bf.healthy and not rep_bf.fake_erank_trap,
    }
    print("N1 Paired-Seed Convergence:", report["n1_paired_seed_convergence"]["hazard_hjepa_40steps"])

    report["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out", type=str, default="benchmarks/v25_rsi_jepa_infra_optimization.json")
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    rep = verify_all(device)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\nSaved full v25 RSI verification ledger to {args.out}")


if __name__ == "__main__":
    main()
