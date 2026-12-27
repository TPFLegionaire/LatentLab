"""JEPA-Native Reinforcement Learning Infrastructure (`latentlab/infra/rl_infra.py`).

Why JEPA + RL Needs Dedicated Infra:
1. Unlike pixel/VLM RL (`verl` / `OpenRLHF`), a compiled JEPA world model can fork `2,048+` real
   states from replay memory into GPU SRAM and step parallel counterfactual rollouts at `>50,000`
   imagined transitions/sec with zero CPU simulator bottleneck (`VectorizedLatentImaginationEnv`).
2. However, as demonstrated in our Stage-3 ablation (`48.9` unanchored vs `67.3` KL-anchored),
   naive latent policy gradients rapidly exploit world-model approximation errors within 3 steps.

This module provides three coupled RL-infra components tailored for JEPA post-training:
  - `PessimisticEnsemblePredictor`: `K`-head lightweight predictor adapter estimating epistemic
    rollout uncertainty `sigma_epistemic(z_t, a_t)` to penalize out-of-distribution hallucinations
    (`MOPO` / `COMBO` style latent pessimism).
  - `VectorizedLatentImaginationEnv`: High-throughput GPU-resident batched imagination environment
    supporting grouped parallel rollouts `(B_prompts, G_group, H_horizon)`.
  - `LatentGRPOTrainer`: Critic-free Group-Relative Policy Optimization (`GRPO`) in latent space
    with clipped importance ratios, SFT reference policy KL anchoring, and epistemic pessimism.
  - `HallucinationCalibrationBuffer`: Prioritized real-vs-imagined residual queue for online
    world-model recalibration (`[TODO-RL-ONLINE]` hook for async real-env data collection).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PessimisticEnsemblePredictor(nn.Module):
    """Wraps a base JEPA predictor with `K` lightweight disagreement heads to block reward hacking.

    Instead of duplicating an entire `1B` predictor `K` times, shares the heavy spatial trunk and
    attaches `K` orthogonally-initialized residual projection adapters (`<3%` parameter overhead)
    to measure epistemic rollout disagreement `Std_k(z_{t+1}^{(k)})`.

    Uses version-tracked batched `torch.bmm` across all `K` adapters simultaneously (zero Python
    per-head launch loop, 100% compatible with `ens.adapters` training/recalibration).

    Caveat (shared-trunk common-mode bias): because all adapters branch off the shared `base_predict_fn`
    output `p_base`, common-mode OOD errors in the shared trunk can still yield `disagreement ≈ 0`
    unless paired with independent predictor trunks or online `HallucinationCalibrationBuffer` updates.
    """

    def __init__(
        self,
        base_predict_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        latent_dim: int = 256,
        action_dim: int = 4,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.base_predict_fn = base_predict_fn
        self.num_heads = num_heads
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(latent_dim + action_dim),
                    nn.Linear(latent_dim + action_dim, latent_dim // 2),
                    nn.SiLU(),
                    nn.Linear(latent_dim // 2, latent_dim),
                )
                for _ in range(num_heads)
            ]
        )
        for k, ad in enumerate(self.adapters):
            torch.manual_seed(1000 + k * 37)
            nn.init.orthogonal_(ad[1].weight, gain=0.8 + 0.15 * k)
            nn.init.normal_(ad[3].weight, std=0.04)
        self._batched_cache: Optional[Tuple[Tuple[int, ...], torch.device, torch.dtype, Tuple[torch.Tensor, ...]]] = None

    def _get_batched_weights(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
        if not torch.compiler.is_compiling():
            versions = tuple(p._version for p in self.adapters.parameters())
            c = self._batched_cache
            if c is not None and c[0] == versions and c[1] == device and c[2] == dtype:
                return c[3]
        ln_w = torch.stack([ad[0].weight for ad in self.adapters], dim=0).to(device=device, dtype=dtype).unsqueeze(1)
        ln_b = torch.stack([ad[0].bias for ad in self.adapters], dim=0).to(device=device, dtype=dtype).unsqueeze(1)
        w1_t = torch.stack([ad[1].weight.t() for ad in self.adapters], dim=0).to(device=device, dtype=dtype).contiguous()
        b1 = torch.stack([ad[1].bias for ad in self.adapters], dim=0).to(device=device, dtype=dtype).unsqueeze(1)
        w2_t = torch.stack([ad[3].weight.t() for ad in self.adapters], dim=0).to(device=device, dtype=dtype).contiguous()
        b2 = torch.stack([ad[3].bias for ad in self.adapters], dim=0).to(device=device, dtype=dtype).unsqueeze(1)
        packed = (ln_w, ln_b, w1_t, b1, w2_t, b2)
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            self._batched_cache = (versions, device, dtype, packed)
        return packed

    def step_with_uncertainty(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(z_next_mean, epistemic_disagreement_per_sample)` via fused batched K-head GEMM."""
        z_base = self.base_predict_fn(z, action)
        p_base = z_base.mean(dim=1) if z_base.ndim == 3 else z_base
        inp = torch.cat([p_base, action.to(p_base.dtype)], dim=-1)
        ln_w, ln_b, w1_t, b1, w2_t, b2 = self._get_batched_weights(inp.device, inp.dtype)
        # Single LayerNorm + batched (K, B, Din) @ (K, Din, H) -> SiLU -> @ (K, H, D)
        x_norm = F.layer_norm(inp, (inp.shape[-1],))
        x_k = x_norm.unsqueeze(0) * ln_w + ln_b
        h1 = F.silu(torch.bmm(x_k, w1_t) + b1)
        deltas = torch.bmm(h1, w2_t) + b2  # (K, B, D)
        # std(p_base + 0.15 * delta) == 0.15 * std(delta) (eliminates (K, B, D) add!)
        disagreement = 0.15 * deltas.float().std(dim=0, unbiased=False).mean(dim=-1)  # (B,)
        return z_base, disagreement


@dataclass
class LatentRolloutBatch:
    z0_grouped: torch.Tensor       # (B * G, ...)
    zg_grouped: torch.Tensor       # (B * G, D)
    actions: torch.Tensor          # (B * G, H, A)
    old_log_probs: torch.Tensor    # (B * G, H)
    pessimistic_returns: torch.Tensor  # (B, G)
    raw_returns: torch.Tensor      # (B, G)
    mean_uncertainty: float
    pz_traj: Optional[torch.Tensor] = None  # Cached (B * G, H, D) pooled states (avoids recomputing world model in GRPO!)


class GaussianLatentActor(nn.Module):
    """`tanh`-squashed stochastic Gaussian policy `pi_theta(a | pool(z), pool(z_goal))` for Latent-GRPO."""

    def __init__(self, latent_dim: int = 256, action_dim: int = 4, init_log_std: float = -1.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(latent_dim * 3),
            nn.Linear(latent_dim * 3, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, action_dim),
        )
        self.log_std = nn.Parameter(torch.full((1, action_dim), init_log_std))

    def dist_params(self, pz: torch.Tensor, pg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns unbounded pre-tanh Gaussian `(mean, std)`."""
        mean = self.net(torch.cat([pz, pg, pg - pz], dim=-1))
        std = self.log_std.clamp(-2.8, -0.3).exp().expand_as(mean)
        return mean, std

    def deterministic_action(self, pz: torch.Tensor, pg: torch.Tensor) -> torch.Tensor:
        """Returns bounded deterministic action `tanh(mean)` in `(-1, 1)`."""
        mean, _ = self.dist_params(pz, pg)
        return torch.tanh(mean)

    def sample_and_log_prob(self, pz: torch.Tensor, pg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.dist_params(pz, pg)
        raw_a = mean + std * torch.randn_like(mean)
        act = torch.tanh(raw_a)
        gauss_lp = -0.5 * (((raw_a - mean) / (std + 1e-6)).pow(2) + 2.0 * std.log() + 1.837877)
        log_p = (gauss_lp - torch.log((1.0 - act.pow(2)).clamp_min(1e-6))).sum(dim=-1)
        return act, log_p

    def log_prob(self, pz: torch.Tensor, pg: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        mean, std = self.dist_params(pz, pg)
        act = actions.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        raw_a = torch.atanh(act)
        gauss_lp = -0.5 * (((raw_a - mean) / (std + 1e-6)).pow(2) + 2.0 * std.log() + 1.837877)
        return (gauss_lp - torch.log((1.0 - act.pow(2)).clamp_min(1e-6))).sum(dim=-1)


class VectorizedLatentImaginationEnv:
    """GPU-resident vectorized imagination environment stepping `B * G` worlds in lockstep."""

    def __init__(
        self,
        pool_fn: Callable[[torch.Tensor], torch.Tensor],
        reward_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        ensemble_predictor: PessimisticEnsemblePredictor,
        gamma: float = 0.96,
        pessimism_coef: float = 1.5,
    ) -> None:
        self.pool_fn = pool_fn
        self.reward_fn = reward_fn
        self.ensemble_predictor = ensemble_predictor
        self.gamma = gamma
        self.pessimism_coef = pessimism_coef
        self._use_bf16 = False
        self._compiled_rollout: Optional[Callable[..., Any]] = None

    def enable_fast_mode(self, bf16: bool = True, compile_step: bool = True) -> None:
        """Enables BF16 autocast and full-graph CUDA-Graph (`reduce-overhead`) compiled rollout on CUDA."""
        self._use_bf16 = bool(bf16 and torch.cuda.is_available())
        self._compiled_rollout = None
        if compile_step and torch.cuda.is_available():
            self._compiled_rollout = torch.compile(self._rollout_inner, mode="reduce-overhead")

    def _rollout_inner(
        self,
        actor: GaussianLatentActor,
        zc: torch.Tensor,
        pg: torch.Tensor,
        horizon: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bg = zc.shape[0]
        acts_list = []
        logp_list = []
        pz_list = []
        raw_ret = torch.zeros(bg, device=zc.device, dtype=torch.float32)
        pess_ret = torch.zeros(bg, device=zc.device, dtype=torch.float32)
        unc_acc = torch.zeros((), device=zc.device, dtype=torch.float32)
        disc = 1.0

        for _ in range(horizon):
            pz = self.pool_fn(zc) if zc.ndim == 3 else zc
            pz_list.append(pz)
            at, lp = actor.sample_and_log_prob(pz, pg)
            rew = self.reward_fn(pz, pg, at).float()
            zc, unc = self.ensemble_predictor.step_with_uncertainty(zc, at)
            raw_ret = raw_ret + disc * rew
            pess_ret = pess_ret + disc * (rew - self.pessimism_coef * unc)
            unc_acc = unc_acc + unc.mean()
            acts_list.append(at)
            logp_list.append(lp)
            disc *= self.gamma

        return (
            zc,
            torch.stack(acts_list, dim=1),
            torch.stack(logp_list, dim=1),
            pess_ret,
            raw_ret,
            unc_acc / float(max(1, horizon)),
            torch.stack(pz_list, dim=1),
        )

    @torch.no_grad()
    def rollout_groups(
        self,
        actor: GaussianLatentActor,
        z0_states: torch.Tensor,
        zg_pooled: torch.Tensor,
        group_size: int = 8,
        horizon: int = 5,
    ) -> LatentRolloutBatch:
        b_sz = z0_states.shape[0]
        bg = b_sz * group_size
        if z0_states.ndim == 3:
            zc = z0_states.unsqueeze(1).expand(b_sz, group_size, -1, -1).reshape(bg, z0_states.shape[1], z0_states.shape[2])
        else:
            zc = z0_states.unsqueeze(1).expand(b_sz, group_size, -1).reshape(bg, z0_states.shape[-1])
        pg = zg_pooled.unsqueeze(1).expand(b_sz, group_size, -1).reshape(bg, zg_pooled.shape[-1])

        runner = self._compiled_rollout if self._compiled_rollout is not None else self._rollout_inner
        if self._compiled_rollout is not None and z0_states.is_cuda:
            torch.compiler.cudagraph_mark_step_begin()
        if self._use_bf16 and z0_states.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zc_end, acts, logps, pess_ret, raw_ret, mean_unc, pz_traj = runner(actor, zc, pg, horizon)
        else:
            zc_end, acts, logps, pess_ret, raw_ret, mean_unc, pz_traj = runner(actor, zc, pg, horizon)

        if self._compiled_rollout is not None:
            # Detach outputs from static CUDAGraph memory pool so callers can safely retain `rb`
            zc_end = zc_end.clone()
            acts = acts.clone()
            logps = logps.clone()
            pess_ret = pess_ret.clone()
            raw_ret = raw_ret.clone()
            pz_traj = pz_traj.clone()

        return LatentRolloutBatch(
            z0_grouped=zc_end,
            zg_grouped=pg,
            actions=acts,
            old_log_probs=logps,
            pessimistic_returns=pess_ret.view(b_sz, group_size),
            raw_returns=raw_ret.view(b_sz, group_size),
            mean_uncertainty=round(float(mean_unc.item()), 5),
            pz_traj=pz_traj,
        )


class LatentGRPOTrainer:
    """Critic-free Group-Relative Policy Optimization (`GRPO`) with SFT KL anchor & epistemic pessimism."""

    def __init__(
        self,
        actor: GaussianLatentActor,
        ref_actor: GaussianLatentActor,
        pool_fn: Callable[[torch.Tensor], torch.Tensor],
        predict_next_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        lr: float = 3e-4,
        kl_beta: float = 0.35,
        clip_eps: float = 0.20,
    ) -> None:
        self.actor = actor
        self.ref_actor = ref_actor
        for p in self.actor.parameters():
            p.requires_grad_(True)
        for p in self.ref_actor.parameters():
            p.requires_grad_(False)
        self.pool_fn = pool_fn
        self.predict_next_fn = predict_next_fn
        self.lr = lr
        self.kl_beta = kl_beta
        self.clip_eps = clip_eps
        self._use_bf16 = False
        self.opt = torch.optim.AdamW(self.actor.parameters(), lr=lr, weight_decay=1e-3)

    def enable_fast_mode(self, bf16: bool = True, fused_adamw: bool = True) -> None:
        """Enables BF16 autocast and fused CUDA AdamW for Latent-GRPO policy updates."""
        self._use_bf16 = bool(bf16 and torch.cuda.is_available())
        if fused_adamw and torch.cuda.is_available() and next(self.actor.parameters()).is_cuda:
            self.opt = torch.optim.AdamW(self.actor.parameters(), lr=self.lr, weight_decay=1e-3, fused=True)

    def update_from_group_rollout(
        self,
        z0_states: torch.Tensor,
        zg_pooled: torch.Tensor,
        batch: LatentRolloutBatch,
        return_metrics: bool = True,
    ) -> Dict[str, float]:
        b_sz, g_sz = batch.pessimistic_returns.shape
        bg, horizon, a_dim = batch.actions.shape

        # Group-relative normalized advantage A_{i, g} = (R_{i, g} - mean_g) / (std_g + eps)
        ret_g = batch.pessimistic_returns
        adv = ((ret_g - ret_g.mean(dim=1, keepdim=True)) / (ret_g.std(dim=1, unbiased=False, keepdim=True) + 1e-4)).reshape(
            bg
        )
        pg = batch.zg_grouped

        # Build or reuse cached pooled trajectory (B*G, H, D) — eliminates H redundant world-model steps!
        if batch.pz_traj is not None:
            pz_all = batch.pz_traj.detach()
        else:
            if z0_states.ndim == 3:
                zc = z0_states.unsqueeze(1).expand(b_sz, g_sz, -1, -1).reshape(bg, z0_states.shape[1], z0_states.shape[2])
            else:
                zc = z0_states.unsqueeze(1).expand(b_sz, g_sz, -1).reshape(bg, z0_states.shape[-1])
            pz_steps = []
            with torch.no_grad():
                for t in range(horizon):
                    pz_steps.append(self.pool_fn(zc) if zc.ndim == 3 else zc)
                    zc = self.predict_next_fn(zc, batch.actions[:, t, :])
            pz_all = torch.stack(pz_steps, dim=1)

        # Fuse all H steps into 1 single batched pass over (B*G*H, D) AND reuse (mean_cur, std_cur)
        # for BOTH tanh-squashed log_prob and exact diagonal Gaussian KL (2*H -> 1 actor forward!)
        bgh = bg * horizon
        pz_flat = pz_all.reshape(bgh, -1)
        pg_flat = pg.unsqueeze(1).expand(bg, horizon, pg.shape[-1]).reshape(bgh, -1)
        act_flat = batch.actions.reshape(bgh, a_dim).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        raw_a_flat = torch.atanh(act_flat.float())

        ctx_mgr = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if (self._use_bf16 and pz_flat.is_cuda)
            else torch.amp.autocast("cpu", enabled=False)
        )
        with ctx_mgr:
            mean_cur, std_cur = self.actor.dist_params(pz_flat, pg_flat)
            with torch.no_grad():
                mean_ref, std_ref = self.ref_actor.dist_params(pz_flat, pg_flat)

            mc, sc = mean_cur.float(), std_cur.float()
            mr, sr = mean_ref.float(), std_ref.float()
            gauss_lp = -0.5 * (((raw_a_flat - mc) / (sc + 1e-6)).pow(2) + 2.0 * sc.log() + 1.837877)
            lp_flat = (gauss_lp - torch.log((1.0 - act_flat.float().pow(2)).clamp_min(1e-6))).sum(dim=-1)
            new_lp_sum = lp_flat.view(bg, horizon).sum(dim=1)

            # Exact closed-form diagonal Gaussian KL (invariant under the tanh bijection)
            var_ratio = (sc / (sr + 1e-6)).pow(2)
            mean_term = ((mc - mr) / (sr + 1e-6)).pow(2)
            kl_flat = 0.5 * (var_ratio + mean_term - 1.0 - var_ratio.clamp_min(1e-8).log()).sum(dim=-1)
            kl_pen = kl_flat.view(bg, horizon).mean(dim=1)

            old_lp_sum = batch.old_log_probs.float().sum(dim=1).detach()
            ratio = (new_lp_sum - old_lp_sum).clamp(-4.0, 4.0).exp()
            surr1 = ratio * adv.float().detach()
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv.float().detach()
            loss = -torch.minimum(surr1, surr2).mean() + self.kl_beta * kl_pen.mean()

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0, foreach=True)
        self.opt.step()

        if not return_metrics:
            return {}
        # Coalesce 4 separate `.item()` GPU-CPU stalls into 1 single 4-element D2H transfer!
        stats_vec = torch.stack(
            [loss.detach(), batch.pessimistic_returns.mean(), batch.raw_returns.mean(), kl_pen.mean().detach()]
        ).tolist()
        return {
            "loss": round(float(stats_vec[0]), 5),
            "pessimistic_return": round(float(stats_vec[1]), 4),
            "raw_return": round(float(stats_vec[2]), 4),
            "kl_drift": round(float(stats_vec[3]), 5),
            "epistemic_unc": batch.mean_uncertainty,
        }


class HallucinationCalibrationBuffer:
    """Prioritized real-vs-imagined latent discrepancy buffer (`[TODO-RL-ONLINE]` calibration hook).

    Stores real environment transitions `(z_t, a_t, z_{t+1}_real)` prioritized by world-model prediction
    surprise `||z_{t+1}_real - f_theta(z_t, a_t)||_2`, enabling targeted online repair of latent holes.
    """

    def __init__(self, capacity: int = 8192, latent_dim: int = 256, action_dim: int = 4, device: str = "cpu") -> None:
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.z_t = torch.zeros(capacity, latent_dim, device=device)
        self.a_t = torch.zeros(capacity, action_dim, device=device)
        self.z_next = torch.zeros(capacity, latent_dim, device=device)
        self.priority = torch.zeros(capacity, device=device)

    @torch.no_grad()
    def push_with_surprise(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        z_next_real: torch.Tensor,
        z_next_pred: torch.Tensor,
    ) -> float:
        pt = z_t.mean(dim=1) if z_t.ndim == 3 else z_t
        pn_r = z_next_real.mean(dim=1) if z_next_real.ndim == 3 else z_next_real
        pn_p = z_next_pred.mean(dim=1) if z_next_pred.ndim == 3 else z_next_pred
        err = (pn_r.float() - pn_p.float()).norm(dim=-1) + 1e-4
        b = pt.shape[0]
        for i in range(b):
            idx = (self.ptr + i) % self.capacity
            self.z_t[idx] = pt[i].to(self.z_t.device)
            self.a_t[idx] = a_t[i].to(self.a_t.device)
            self.z_next[idx] = pn_r[i].to(self.z_next.device)
            self.priority[idx] = err[i].to(self.priority.device)
        self.ptr = (self.ptr + b) % self.capacity
        self.size = min(self.capacity, self.size + b)
        return float(err.mean().item())

    def sample_prioritized(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.size > 0, "Calibration buffer is empty"
        probs = self.priority[: self.size].pow(0.7)
        probs = probs / probs.sum()
        idx = torch.multinomial(probs, num_samples=min(batch_size, self.size), replacement=True)
        return self.z_t[idx], self.a_t[idx], self.z_next[idx]
