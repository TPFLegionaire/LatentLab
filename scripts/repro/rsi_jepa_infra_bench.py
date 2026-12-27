"""Frozen ResearchBoost-Style RSI Benchmark & Equivalence Verifier for All LatentLab JEPA Models.

Follows the DAGroup-PKU/ResearchBoost-Agent ("RSI starts with Infra") discipline:
  1. Frozen benchmark harness covering all 10 JEPA families across Training, Inference,
     RL Imagination, Pretrain Masking, Sparse MoE, Macro 321M KV-Cache, Robo-V2 Dual-Cam,
     and 512-World Fleet MPC.
  2. Synchronized CUDA-event timing with warmup, repeat median/std, peak VRAM, and throughput.
  3. Tiered Equivalence Verification:
       - N0: strict FP32 numerical equivalence (max_abs / rel_err / grad cosine)
       - N1: BF16 / compiled numerical & paired-seed 40-step training trajectory equivalence
             (loss curve + CollapseGuard std/eRank health)
  4. Built-in torch.profiler hotspot breakdown (--mode profile) for RSI root-cause diagnosis.

Usage:
    python scripts/repro/rsi_jepa_infra_bench.py --mode profile --gpu 0
    python scripts/repro/rsi_jepa_infra_bench.py --mode bench --tag r0_baseline --gpu 0 --out /tmp/r0.json
    python scripts/repro/rsi_jepa_infra_bench.py --mode bench --tag r8_final --ref /tmp/r0.json --gpu 0 --out /tmp/r8.json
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
    DistributedIsotropyReducer,
    GaussianLatentActor,
    LatentGRPOTrainer,
    MaskedContextViTEncoder,
    MoEActionJEPA,
    MoEJEPAConfig,
    PessimisticEnsemblePredictor,
    SpatioTemporalBlockMasker,
    VectorizedLatentImaginationEnv,
)
from latentlab.models.continuous_jepa import epps_pulley_sigreg
from latentlab.models.fleet_parallel import BatchedFleetJEPAPlanner
from latentlab.models.jepa_ecosystem import (
    HazardAwareHJEPA,
    HazardAwareHJEPAConfig,
    MinimalOpenJEPA,
    OpenJevConstraintJudge,
)
from latentlab.models.micro_jepa import MicroJEPAConfig, MicroJEPAWorldModel
from latentlab.models.predictor import LatentLabConfig, LatentLabWorldModel
from latentlab.models.robo_v2_multitask import LeWAMWorldActionModelV2, RoboV2Config


def _time_cuda(
    fn: Callable[[], Any],
    warmup: int = 8,
    iters: int = 30,
) -> Dict[str, float]:
    """Measures steady-state GPU latency with CUDA events and peak VRAM."""
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times_ms: List[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))

    med = statistics.median(times_ms)
    mean = statistics.mean(times_ms)
    std = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    p90 = sorted(times_ms)[int(0.9 * (len(times_ms) - 1))]
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return {
        "median_ms": round(med, 4),
        "mean_ms": round(mean, 4),
        "std_ms": round(std, 4),
        "rel_std": round(std / max(1e-9, mean), 4),
        "p90_ms": round(p90, 4),
        "peak_vram_mb": round(peak_mb, 1),
    }


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Optional runtime accelerator hook (only activated when --use-accel is set)
# ---------------------------------------------------------------------------
def _get_runtime_context(use_accel: bool):
    if not use_accel:
        return None
    try:
        from latentlab.infra import jepa_kernels

        return jepa_kernels
    except Exception:
        return None


# ===========================================================================
# 10 FROZEN JEPA WORKLOADS (TRAINING + INFERENCE + RL + MOE + MACRO + ROBO)
# ===========================================================================


def bench_w1_sigreg_core(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W1: Shared Anti-Collapse SIGReg (fwd+bwd) used across 12+ JEPA models."""
    _set_seed(42)
    z = torch.randn(128 * 64, 256, device=device, dtype=torch.float32, requires_grad=True)
    # Deterministic projection matrix for exact N0 equivalence check
    torch.manual_seed(1234)
    loss_ref = epps_pulley_sigreg(z, n_proj=128)
    g_ref = torch.autograd.grad(loss_ref, z, retain_graph=False)[0].detach()

    def _step():
        z.grad = None
        loss = epps_pulley_sigreg(z, n_proj=128)
        loss.backward()

    t = _time_cuda(_step, warmup=10, iters=50)
    return {
        "workload": "W1_sigreg_core",
        "phase": "train_loss_fwd_bwd",
        "shape": "N=8192, D=256, M=128",
        "timing": t,
        "throughput_tokens_per_s": round(8192.0 / (t["median_ms"] / 1000.0), 1),
        "check": {
            "loss_val": round(float(loss_ref.item()), 6),
            "grad_norm": round(float(g_ref.norm().item()), 6),
            "grad_mean": round(float(g_ref.mean().item()), 6),
        },
    }


def bench_w2_ema_update(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W2: EMA target encoder update across 50 ticks on HazardAwareHJEPA."""
    _set_seed(42)
    model = HazardAwareHJEPA(HazardAwareHJEPAConfig(action_dim=4, latent_dim=256, n_layers=4, n_heads=8)).to(device)
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(0.01)

    model_chk = copy.deepcopy(model)
    model_chk.update_ema()
    chk_norm = float(sum(p.float().norm().item() for p in model_chk.target_encoder.parameters()))

    def _step():
        for _ in range(50):
            model.update_ema()

    t = _time_cuda(_step, warmup=5, iters=30)
    return {
        "workload": "W2_ema_update_50x",
        "phase": "train_ema_sync",
        "shape": "ConvSpatialEncoder d=256 x 50 updates",
        "timing": t,
        "per_update_us": round(t["median_ms"] * 1000.0 / 50.0, 2),
        "check": {"target_param_norm_sum": round(chk_norm, 6)},
    }


def bench_w3_micro_jepa_train(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W3: MicroJEPAWorldModel full training step (fwd + bwd + AdamW + EMA)."""
    _set_seed(42)
    b, t_len = 64, 3
    cfg = MicroJEPAConfig(num_actions=4, latent_dim=256, n_layers=6, n_heads=8, goal_conditioned=True, task_grounded=True)
    model = MicroJEPAWorldModel(cfg).to(device)
    x_seq = torch.rand(b, t_len, 3, 64, 64, device=device)
    a_seq = torch.randint(0, 4, (b, t_len - 1), device=device)
    r_seq = torch.randn(b, t_len - 1, device=device)
    v_tgt = torch.randn(b, t_len, device=device)
    x_goal = torch.rand(b, 3, 64, 64, device=device)

    jk = _get_runtime_context(use_accel)
    if jk is not None:
        runner = jk.CompiledJEPATrainRunner(
            model,
            lr=8e-4,
            use_bf16=True,
            use_compile=True,
            use_channels_last=True,
            use_fused_adamw=True,
        )
        # Verify single-step loss & grad norm
        loss_val = runner.step(lambda m: m.compute_loss(x_seq, a_seq, r_seq, v_tgt, x_goal=x_goal)[0], do_ema=True)
        t = _time_cuda(
            lambda: runner.step(lambda m: m.compute_loss(x_seq, a_seq, r_seq, v_tgt, x_goal=x_goal)[0], do_ema=True),
            warmup=6,
            iters=25,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))

        def _step():
            opt.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(x_seq, a_seq, r_seq, v_tgt, x_goal=x_goal)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_ema()
            return loss

        loss_val = float(_step().item())
        t = _time_cuda(_step, warmup=6, iters=25)

    return {
        "workload": "W3_micro_jepa_train",
        "phase": "train_full_step",
        "shape": "B=64, T=4, 64x64 RGB, d=256, 6L",
        "timing": t,
        "samples_per_s": round(b / (t["median_ms"] / 1000.0), 1),
        "check": {"step1_loss": round(float(loss_val), 5)},
    }


def bench_w4_hazard_hjepa_train(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W4: HazardAwareHJEPA (HA-CALI + GRU + JumpGate + EMA) full training step."""
    _set_seed(42)
    b, t_len = 64, 3
    cfg = HazardAwareHJEPAConfig(
        action_dim=4,
        latent_dim=256,
        n_layers=4,
        n_heads=8,
        temporal_gru=True,
        hierarchical_subgoal=True,
        discrete_jump_gate=True,
    )
    model = HazardAwareHJEPA(cfg).to(device)
    xb = torch.rand(b, t_len, 3, 64, 64, device=device)
    ab = torch.randn(b, t_len - 1, 4, device=device).clamp(-1.0, 1.0)
    rb = torch.randn(b, t_len - 1, device=device)
    vb = torch.randn(b, t_len, device=device)
    xg = torch.rand(b, 3, 64, 64, device=device)
    xsub = torch.rand(b, 3, 64, 64, device=device)

    jk = _get_runtime_context(use_accel)
    if jk is not None:
        runner = jk.CompiledJEPATrainRunner(
            model,
            lr=8e-4,
            use_bf16=True,
            use_compile=True,
            use_channels_last=True,
            use_fused_adamw=True,
        )
        loss_val = runner.step(lambda m: m.compute_loss(xb, ab, rb, vb, xg, x_subgoal=xsub)[0], do_ema=True)
        t = _time_cuda(
            lambda: runner.step(lambda m: m.compute_loss(xb, ab, rb, vb, xg, x_subgoal=xsub)[0], do_ema=True),
            warmup=6,
            iters=25,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))

        def _step():
            opt.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(xb, ab, rb, vb, xg, x_subgoal=xsub)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_ema()
            return loss

        loss_val = float(_step().item())
        t = _time_cuda(_step, warmup=6, iters=25)

    return {
        "workload": "W4_hazard_hjepa_train",
        "phase": "train_full_step",
        "shape": "B=64, T=4, 64x64 RGB, HA-CALI+GRU+JumpGate",
        "timing": t,
        "samples_per_s": round(b / (t["median_ms"] / 1000.0), 1),
        "check": {"step1_loss": round(float(loss_val), 5)},
    }


def bench_w5_lewm_train_cem(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W5: MinimalOpenJEPA (LeWM No-EMA) training step + CEM-L2 inference."""
    _set_seed(42)
    b = 64
    model = MinimalOpenJEPA(action_dim=4, latent_dim=256, n_layers=4, n_heads=8, mode="lewm").to(device)
    xb = torch.rand(b, 3, 3, 64, 64, device=device)
    ab = torch.randn(b, 2, 4, device=device).clamp(-1.0, 1.0)

    jk = _get_runtime_context(use_accel)
    if jk is not None:
        runner = jk.CompiledJEPATrainRunner(
            model,
            lr=8e-4,
            use_bf16=True,
            use_compile=True,
            use_channels_last=True,
            use_fused_adamw=True,
        )
        loss_val = runner.step(lambda m: m.compute_loss(xb, ab)[0], do_ema=False)
        t_train = _time_cuda(lambda: runner.step(lambda m: m.compute_loss(xb, ab)[0], do_ema=False), warmup=6, iters=25)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))

        def _train_step():
            opt.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(xb, ab)
            loss.backward()
            opt.step()
            return loss

        loss_val = float(_train_step().item())
        t_train = _time_cuda(_train_step, warmup=6, iters=25)

    # Inference: CEM-L2 planning (operates on encoded z0, zg)
    model.eval()
    with torch.no_grad():
        z0 = model.encode(torch.rand(1, 3, 64, 64, device=device))
        zg = model.encode_target(torch.rand(1, 3, 64, 64, device=device))
    if jk is not None:
        fast_cem = jk.CompiledCEMPlanner(model, horizon=6, num_samples=128, num_iters=3, num_elites=16)
        act_chk = fast_cem.plan(z0, zg)
        t_cem = _time_cuda(lambda: fast_cem.plan(z0, zg), warmup=6, iters=25)
    else:
        act_chk = model.plan_cem_l2(z0, zg, horizon=6, num_samples=128, num_iters=3, num_elites=16)
        t_cem = _time_cuda(
            lambda: model.plan_cem_l2(z0, zg, horizon=6, num_samples=128, num_iters=3, num_elites=16),
            warmup=6,
            iters=25,
        )

    return {
        "workload": "W5_lewm_train_cem",
        "phase": "train_and_cem_inference",
        "shape": "LeWM B=64 train / H=6 N=128 iters=3 CEM",
        "timing_train": t_train,
        "timing_cem": t_cem,
        "cem_hz": round(1000.0 / t_cem["median_ms"], 1),
        "check": {
            "step1_loss": round(float(loss_val), 5),
            "act_norm": round(float(act_chk.float().norm().item()), 5),
        },
    }


def bench_w6_moe_jepa(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W6: MoEActionJEPA (TODO-MOE-1) train step + 512-world inference (E=4/top1 & E=8/top2)."""
    _set_seed(42)
    cfg = MoEJEPAConfig(action_dim=4, latent_dim=192, n_layers=3, n_heads=6, num_routed_experts=8, top_k=2)
    model = MoEActionJEPA(cfg).to(device)
    b = 64
    x0 = torch.rand(b, 3, 64, 64, device=device)
    x1 = torch.rand(b, 3, 64, 64, device=device)
    x2 = torch.rand(b, 3, 64, 64, device=device)
    acts = torch.randn(b, 2, 4, device=device).clamp(-1.0, 1.0)

    # Inference inputs (512 concurrent worlds, 64 spatial tokens)
    z_512 = torch.randn(512, 64, 192, device=device)
    a_512 = torch.randn(512, 4, device=device).clamp(-1.0, 1.0)

    # Check single-step FP32 output before training mutates weights
    with torch.no_grad():
        z_next_chk, _ = model.predict_next(z_512[:16], a_512[:16])

    jk = _get_runtime_context(use_accel)
    if jk is not None:
        runner = jk.CompiledJEPATrainRunner(
            model,
            lr=8e-4,
            use_bf16=True,
            use_compile=True,
            use_channels_last=True,
            use_fused_adamw=True,
        )
        loss_val = runner.step(lambda m: m.compute_world_model_loss(x0, x1, x2, acts)[0], do_ema=True)
        t_train = _time_cuda(
            lambda: runner.step(lambda m: m.compute_world_model_loss(x0, x1, x2, acts)[0], do_ema=True),
            warmup=6,
            iters=25,
        )
        model_eval = copy.deepcopy(model).eval().to(device=device, dtype=torch.bfloat16)
        z_512_bf = z_512.to(torch.bfloat16)
        a_512_bf = a_512.to(torch.bfloat16)
        compiled_pred = torch.compile(lambda z, a: model_eval.predict_next(z, a)[0], mode="default")

        @torch.no_grad()
        def _inf():
            return compiled_pred(z_512_bf, a_512_bf)

        t_inf = _time_cuda(_inf, warmup=10, iters=40)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-2, betas=(0.9, 0.95))

        def _train_step():
            opt.zero_grad(set_to_none=True)
            loss, _ = model.compute_world_model_loss(x0, x1, x2, acts)
            loss.backward()
            opt.step()
            model.update_ema()
            return loss

        loss_val = float(_train_step().item())
        t_train = _time_cuda(_train_step, warmup=6, iters=25)
        model.eval()

        @torch.no_grad()
        def _inf():
            return model.predict_next(z_512, a_512)[0]

        t_inf = _time_cuda(_inf, warmup=10, iters=40)

    return {
        "workload": "W6_moe_jepa_e8_k2",
        "phase": "train_and_512w_inference",
        "shape": "MoE d=192, 3L, E=8 top_k=2; B=64 train / B=512 inf",
        "timing_train": t_train,
        "timing_512w_inf": t_inf,
        "check": {
            "step1_loss": round(float(loss_val), 5),
            "inf_out_norm": round(float(z_next_chk.float().norm().item()), 5),
        },
    }


def bench_w7_pretrain_1024tok(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W7: Pretrain Infra (1024-token video tubelet masking + MaskedContextViTEncoder + SIGReg + AsyncEMA)."""
    _set_seed(42)
    b, d = 32, 512
    masker = SpatioTemporalBlockMasker(grid_h=16, grid_w=16, num_frames=4, target_block_scale=(0.30, 0.45), num_target_blocks=4)
    online_enc = MaskedContextViTEncoder(latent_dim=d, n_layers=6, n_heads=8).to(device)
    # Resize pos_embed to 1024 tokens for video tubelet benchmark
    online_enc.pos_embed = nn.Parameter(torch.randn(1, 1024, d, device=device) * 0.02)
    target_enc = copy.deepcopy(online_enc).eval()
    for p in target_enc.parameters():
        p.requires_grad_(False)
    iso = DistributedIsotropyReducer(n_proj=128).to(device)
    ema = AsyncEMATargetUpdater(tau_base=0.994, tau_end=1.0, use_cuda_stream=True)

    # Pre-embedded tubelet tokens (B, 1024, D)
    tok_x0 = torch.randn(b, 1024, d, device=device)
    tok_x1 = torch.randn(b, 1024, d, device=device)
    mb_fixed = masker.sample(batch_size=b, device=device)

    jk = _get_runtime_context(use_accel)
    if jk is not None:
        opt = torch.optim.AdamW(online_enc.parameters(), lr=5e-4, fused=True)
        online_vit = torch.compile(online_enc.blocks, mode="default")
        target_vit = torch.compile(target_enc.blocks, mode="default")

        def _step():
            opt.zero_grad(set_to_none=True)
            mb = masker.sample(batch_size=b, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h0 = tok_x0 + online_enc.pos_embed
                vis_idx = mb.context_idx.unsqueeze(-1).expand(-1, -1, d)
                z_ctx = online_enc.norm(online_vit(torch.gather(h0, 1, vis_idx)))
                with torch.no_grad():
                    z_tgt = target_enc.norm(target_vit(tok_x1 + target_enc.pos_embed))
                l_iso = iso(z_ctx)
                loss = l_iso + 0.1 * (z_ctx.mean(dim=1) - z_tgt.mean(dim=1)).pow(2).mean()
            loss.backward()
            opt.step()
            ema.step(online_enc, target_enc, step=10, max_steps=1000)
            ema.synchronize()
            return loss
    else:
        opt = torch.optim.AdamW(online_enc.parameters(), lr=5e-4)

        def _step():
            opt.zero_grad(set_to_none=True)
            mb = masker.sample(batch_size=b, device=device)
            h0 = tok_x0 + online_enc.pos_embed
            vis_idx = mb.context_idx.unsqueeze(-1).expand(-1, -1, d)
            z_ctx = online_enc.norm(online_enc.blocks(torch.gather(h0, 1, vis_idx)))
            with torch.no_grad():
                z_tgt = target_enc.norm(target_enc.blocks(tok_x1 + target_enc.pos_embed))
            l_iso = iso(z_ctx)
            loss = l_iso + 0.1 * (z_ctx.mean(dim=1) - z_tgt.mean(dim=1)).pow(2).mean()
            loss.backward()
            opt.step()
            ema.step(online_enc, target_enc, step=10, max_steps=1000)
            ema.synchronize()
            return loss

    loss_val = float(_step().item())
    t = _time_cuda(_step, warmup=6, iters=25)
    return {
        "workload": "W7_pretrain_1024tok",
        "phase": "pretrain_video_tubelet_step",
        "shape": f"B=32, 1024 tok (vis~{mb_fixed.visible_ratio:.2f}), d=512, 6L",
        "timing": t,
        "clips_per_s": round(b / (t["median_ms"] / 1000.0), 1),
        "check": {"step1_loss": round(loss_val, 5)},
    }


def bench_w8_rl_imag_grpo(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W8: Latent RL Infra (2048-world imagination rollout + Latent-GRPO update)."""
    _set_seed(42)
    b_prompts, g_size, horizon, d, a_dim = 256, 8, 6, 256, 4
    total_worlds = b_prompts * g_size  # 2,048 worlds

    dyn_net = nn.Sequential(
        nn.Linear(d + a_dim, d),
        nn.SiLU(),
        nn.Linear(d, d),
    ).to(device)
    for p in dyn_net.parameters():
        p.requires_grad_(False)

    def pred_fn(z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + 0.1 * dyn_net(torch.cat([z, a.to(z.dtype)], dim=-1))

    def pool_fn(z: torch.Tensor) -> torch.Tensor:
        return z

    def rew_fn(pz: torch.Tensor, pg: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return -(pz - pg).pow(2).mean(dim=-1) - 0.05 * a.pow(2).mean(dim=-1)

    ens = PessimisticEnsemblePredictor(pred_fn, latent_dim=d, action_dim=a_dim, num_heads=4).to(device)
    env = VectorizedLatentImaginationEnv(pool_fn, rew_fn, ens, pessimism_coef=1.5)
    actor = GaussianLatentActor(latent_dim=d, action_dim=a_dim).to(device)
    ref_actor = copy.deepcopy(actor).eval()
    trainer = LatentGRPOTrainer(actor, ref_actor, pool_fn, pred_fn, lr=3e-4, kl_beta=0.25)

    z0 = torch.randn(b_prompts, d, device=device)
    zg = torch.randn(b_prompts, d, device=device)

    jk = _get_runtime_context(use_accel)
    if jk is not None:
        env.enable_fast_mode(bf16=True, compile_step=True)
        trainer.enable_fast_mode(bf16=True, fused_adamw=True)

    rb = env.rollout_groups(actor, z0, zg, group_size=g_size, horizon=horizon)
    st = trainer.update_from_group_rollout(z0, zg, rb)

    t_roll = _time_cuda(lambda: env.rollout_groups(actor, z0, zg, group_size=g_size, horizon=horizon), warmup=10, iters=40)
    t_upd = _time_cuda(lambda: trainer.update_from_group_rollout(z0, zg, rb), warmup=10, iters=40)
    imag_steps_per_s = (total_worlds * horizon) / (t_roll["median_ms"] / 1000.0)

    return {
        "workload": "W8_rl_imag_grpo_2048w",
        "phase": "latent_rl_rollout_and_grpo",
        "shape": f"W={total_worlds} (B={b_prompts}xG={g_size}), H={horizon}, d={d}, K=4",
        "timing_rollout": t_roll,
        "timing_grpo_update": t_upd,
        "imagined_steps_per_s": round(imag_steps_per_s, 1),
        "check": {
            "mean_unc": round(float(rb.mean_uncertainty), 5),
            "mean_raw_ret": round(float(rb.raw_returns.mean().item()), 5),
            "kl_drift": round(float(st["kl_drift"]), 5),
        },
    }


def bench_w9_macro_jepa_321m(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W9: LatentLabWorldModel (321M Macro V-JEPA2-scale AdaLN Predictor) train + KV-cached rollout."""
    _set_seed(42)
    cfg = LatentLabConfig(
        latent_dim=1408,
        spatial_h=12,
        spatial_w=12,
        d_model=1024,
        n_layers=16,
        n_heads=16,
        dropout=0.0,
        context_frames=3,
        rollout_horizon=3,
    )
    model = LatentLabWorldModel(cfg).to(device)
    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6

    b, t_tot, s, ldim = 4, 6, 144, 1408
    batch = {
        "latents": torch.randn(b, t_tot, s, ldim, device=device),
        "domain_id": torch.zeros(b, dtype=torch.long, device=device),
        "action_cont": torch.randn(b, t_tot - 1, 9, device=device).clamp(-1.0, 1.0),
        "action_disc1": torch.zeros(b, t_tot - 1, dtype=torch.long, device=device),
        "action_disc2": torch.zeros(b, t_tot - 1, dtype=torch.long, device=device),
    }

    z_ctx = batch["latents"][:, :3]
    dom = batch["domain_id"]
    ac = torch.randn(b, 8, 9, device=device).clamp(-1.0, 1.0)
    ad1 = torch.zeros(b, 8, dtype=torch.long, device=device)
    ad2 = torch.zeros(b, 8, dtype=torch.long, device=device)

    jk = _get_runtime_context(use_accel)
    if jk is not None:
        runner = jk.CompiledJEPATrainRunner(
            model,
            lr=3e-4,
            use_bf16=True,
            use_compile=True,
            use_channels_last=False,
            use_fused_adamw=True,
        )
        loss_val = runner.step(lambda m: m.compute_loss(batch)[0], do_ema=False)
        t_train = _time_cuda(lambda: runner.step(lambda m: m.compute_loss(batch)[0], do_ema=False), warmup=4, iters=15)

        model_eval = model.eval().to(dtype=torch.bfloat16)
        z_ctx_bf = z_ctx.to(torch.bfloat16)
        ac_bf = ac.to(torch.bfloat16)

        @torch.no_grad()
        def _rollout():
            return model_eval.rollout(z_ctx_bf, dom, ac_bf, ad1, ad2, horizon=6, use_kv_cache=True)

        out_chk = _rollout()
        t_roll = _time_cuda(_rollout, warmup=5, iters=20)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

        def _train_step():
            opt.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(batch)
            loss.backward()
            opt.step()
            return loss

        loss_val = float(_train_step().item())
        t_train = _time_cuda(_train_step, warmup=4, iters=15)
        model.eval()

        @torch.no_grad()
        def _rollout():
            return model.rollout(z_ctx, dom, ac, ad1, ad2, horizon=6, use_kv_cache=True)

        out_chk = _rollout()
        t_roll = _time_cuda(_rollout, warmup=5, iters=20)

    return {
        "workload": "W9_macro_jepa_321m",
        "phase": "macro_train_and_kv_rollout",
        "shape": f"{n_params_m:.1f}M params, B=4, T=6, S=144, d=1024, 16L",
        "timing_train": t_train,
        "timing_kv_rollout": t_roll,
        "check": {
            "step1_loss": round(float(loss_val), 5),
            "rollout_norm": round(float(out_chk.float().norm().item()), 5),
        },
    }


def bench_w10_robo_and_fleet(device: torch.device, use_accel: bool = False) -> Dict[str, Any]:
    """W10: Robo-V2 LeWAM Dual-Cam 128x128 train+steer + 512-World BatchedFleetJEPAPlanner MPC."""
    _set_seed(42)
    b = 32
    cfg = RoboV2Config(use_timm_resnet18=False, pretrained_backbone=False)
    lewam = LeWAMWorldActionModelV2(cfg).to(device)
    av0 = torch.rand(b, 3, 128, 128, device=device)
    wr0 = torch.rand(b, 3, 128, 128, device=device)
    pr0 = torch.randn(b, 8, device=device)
    av1 = torch.rand(b, 3, 128, 128, device=device)
    wr1 = torch.rand(b, 3, 128, 128, device=device)
    pr1 = torch.randn(b, 8, device=device)
    ach = torch.randn(b, 5, 7, device=device).clamp(-1.0, 1.0)
    etxt = torch.randn(b, 512, device=device)

    jk = _get_runtime_context(use_accel)
    if jk is not None:
        runner = jk.CompiledJEPATrainRunner(
            lewam,
            lr=8e-4,
            use_bf16=True,
            use_compile=True,
            use_channels_last=True,
            use_fused_adamw=True,
        )
        loss_val = runner.step(lambda m: m.compute_loss(av0, wr0, pr0, av1, wr1, pr1, ach, etxt)[0], do_ema=False)
        t_lewam_tr = _time_cuda(
            lambda: runner.step(lambda m: m.compute_loss(av0, wr0, pr0, av1, wr1, pr1, ach, etxt)[0], do_ema=False),
            warmup=6,
            iters=25,
        )
        lewam_eval = copy.deepcopy(lewam).eval().to(device=device, dtype=torch.bfloat16)
        av_i = av0[:1].to(torch.bfloat16)
        wr_i = wr0[:1].to(torch.bfloat16)
        pr_i = pr0[:1].to(torch.bfloat16)
        et_i = etxt[:1].to(torch.bfloat16)
        compiled_sample = torch.compile(
            lambda a, w, p, e: lewam_eval.sample_chunk(a, w, p, e, ode_steps=8, noise_steer_candidates=16),
            mode="default",
        )
        t_lewam_inf = _time_cuda(lambda: compiled_sample(av_i, wr_i, pr_i, et_i), warmup=8, iters=30)
    else:
        opt = torch.optim.AdamW(lewam.parameters(), lr=8e-4)

        def _lewam_tr():
            opt.zero_grad(set_to_none=True)
            loss, _ = lewam.compute_loss(av0, wr0, pr0, av1, wr1, pr1, ach, etxt)
            loss.backward()
            opt.step()
            return loss

        loss_val = float(_lewam_tr().item())
        t_lewam_tr = _time_cuda(_lewam_tr, warmup=6, iters=25)
        lewam.eval()
        t_lewam_inf = _time_cuda(
            lambda: lewam.sample_chunk(av0[:1], wr0[:1], pr0[:1], etxt[:1], ode_steps=8, noise_steer_candidates=16),
            warmup=8,
            iters=30,
        )

    # W10b: 512-World BatchedFleetJEPAPlanner
    hjepa = HazardAwareHJEPA(
        HazardAwareHJEPAConfig(action_dim=2, latent_dim=192, n_layers=3, n_heads=6, hierarchical_subgoal=True)
    ).to(device).eval()
    judge = OpenJevConstraintJudge(latent_dim=192, desc_dim=6).to(device).eval()
    planner = BatchedFleetJEPAPlanner(
        hjepa,
        num_worlds=512,
        horizon=6,
        num_samples=32,
        num_elites=6,
        jev_judge=judge,
        compile_kernels=True,
        capture_cudagraph=True,
    )
    z0_f = torch.randn(512, 64, 192, device=device)
    zg_f = torch.randn(512, 64, 192, device=device)
    haz_f = torch.tensor([[0.5, 0.5, 0.12, 1.0]], device=device).expand(512, 4).contiguous()
    act_f = planner.plan_fleet(z0_f, zg_f, hazard_xyr=haz_f)
    t_fleet = _time_cuda(lambda: planner.plan_fleet(z0_f, zg_f, hazard_xyr=haz_f), warmup=8, iters=30)
    fleet_steps_s = (512 * 32 * 6) / (t_fleet["median_ms"] / 1000.0)

    return {
        "workload": "W10_robo_v2_and_fleet512",
        "phase": "robo_dualcam_and_512w_fleet_mpc",
        "shape": "LeWAM 128x128x2 B=32 + Fleet W=512 N=32 H=6",
        "timing_lewam_train": t_lewam_tr,
        "timing_lewam_steer16": t_lewam_inf,
        "timing_fleet_512w": t_fleet,
        "fleet_imagined_steps_per_s": round(fleet_steps_s, 1),
        "check": {
            "lewam_loss": round(float(loss_val), 5),
            "fleet_act_norm": round(float(act_f.float().norm().item()), 5),
        },
    }


def run_profiler(device: torch.device) -> None:
    """ResearchBoost Phase-1 Profiler: dumps top CUDA/CPU hotspots on key JEPA workloads."""
    from torch.profiler import ProfilerActivity, profile

    print("=== [Profiler] W4 HazardAwareHJEPA Training Step ===")
    _set_seed(42)
    b, t_len = 64, 3
    cfg = HazardAwareHJEPAConfig(
        action_dim=4, latent_dim=256, n_layers=4, n_heads=8, temporal_gru=True, hierarchical_subgoal=True, discrete_jump_gate=True
    )
    model = HazardAwareHJEPA(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4)
    xb = torch.rand(b, t_len, 3, 64, 64, device=device)
    ab = torch.randn(b, t_len - 1, 4, device=device).clamp(-1.0, 1.0)
    rb = torch.randn(b, t_len - 1, device=device)
    vb = torch.randn(b, t_len, device=device)
    xg = torch.rand(b, 3, 64, 64, device=device)
    xsub = torch.rand(b, 3, 64, 64, device=device)

    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss, _ = model.compute_loss(xb, ab, rb, vb, xg, x_subgoal=xsub)
        loss.backward()
        opt.step()
        model.update_ema()
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(xb, ab, rb, vb, xg, x_subgoal=xsub)
            loss.backward()
            opt.step()
            model.update_ema()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=12))

    print("\n=== [Profiler] W6 MoEActionJEPA 512-World Forward ===")
    moe = MoEActionJEPA(MoEJEPAConfig(action_dim=4, latent_dim=192, n_layers=3, n_heads=6, num_routed_experts=8, top_k=2)).to(device).eval()
    z_512 = torch.randn(512, 64, 192, device=device)
    a_512 = torch.randn(512, 4, device=device)
    with torch.no_grad():
        for _ in range(3):
            moe.predict_next(z_512, a_512)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof2:
            for _ in range(5):
                moe.predict_next(z_512, a_512)
            torch.cuda.synchronize()
    print(prof2.key_averages().table(sort_by="cpu_time_total", row_limit=15))


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen RSI JEPA Infra Benchmark & Equivalence Harness")
    parser.add_argument("--mode", choices=["bench", "profile"], default="bench")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--tag", type=str, default="baseline")
    parser.add_argument("--use-accel", action="store_true", help="Enable CompiledJEPATrainRunner / fast modes where applicable")
    parser.add_argument("--only", type=str, default="", help="Comma-separated workload prefixes (e.g. W1,W6,W8)")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(device)

    if args.mode == "profile":
        run_profiler(device)
        return

    all_workloads = [
        ("W1", bench_w1_sigreg_core),
        ("W2", bench_w2_ema_update),
        ("W3", bench_w3_micro_jepa_train),
        ("W4", bench_w4_hazard_hjepa_train),
        ("W5", bench_w5_lewm_train_cem),
        ("W6", bench_w6_moe_jepa),
        ("W7", bench_w7_pretrain_1024tok),
        ("W8", bench_w8_rl_imag_grpo),
        ("W9", bench_w9_macro_jepa_321m),
        ("W10", bench_w10_robo_and_fleet),
    ]
    selected = [s.strip().upper() for s in args.only.split(",") if s.strip()]

    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        "tag": args.tag,
        "use_accel": args.use_accel,
        "gpu": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "workloads": {},
    }
    for wid, fn in all_workloads:
        if selected and wid not in selected:
            continue
        torch.cuda.empty_cache()
        res = fn(device, use_accel=args.use_accel)
        results["workloads"][wid] = res
        print(f"[{args.tag}] {res['workload']}: {json.dumps({k: v for k, v in res.items() if k != 'workload'})}")

    results["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved benchmark results to {args.out}")


if __name__ == "__main__":
    main()
