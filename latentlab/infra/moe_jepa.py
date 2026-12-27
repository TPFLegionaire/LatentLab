"""Preliminary Sparse Mixture-of-Experts World Model (`latentlab/infra/moe_jepa.py`).

Why Explore Sparse MoE Inside a JEPA Predictor (`MoE-JEPA`)?
  Physical and digital dynamics are inherently *multi-regime* (piecewise smooth):
    - Free-space motion / camera panning follows smooth inertial continuity;
    - Rigid/articulated 3D contact (`PandaLift` / `PandaDoor`) introduces stiff impulsive boundaries;
    - Digital UI interactions (`Chromium` click / tab switch) trigger discrete state rewrites.

  A single dense FFN predictor either blurs across regimes or burns massive active FLOPs on every
  rollout step (hurting `512`-world parallel CEM latency). `MoEActionJEPA` explores:
    1. **Shared + Routed Dynamics Decomposition (`DeepSeekMoE` style)**:
       1 always-active Shared Inertial Expert + `E` Routed Regime Experts (`Top-K`), conditioned
       jointly on `(spatial_token z_t, action_embedding a_t)`.
    2. **Auxiliary-Loss-Free Bias Load Balancing (`AuxFreeTopKRouter`)**:
       Updates a detached per-expert routing bias `b_e` via sign of load imbalance (DeepSeek-V3 style)
       so load-balancing gradients never fight JEPA representation geometry or induce collapse!

Note: Shipped as a runnable preliminary exploration module + micro-probe benchmark; scaling to
multi-node `3.8B-A1.1B` Expert-Parallel (`EP`) video+control pretraining is an open `[TODO-MOE]`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from latentlab.models.continuous_jepa import epps_pulley_sigreg
from latentlab.models.micro_jepa import ConvSpatialEncoder


class AuxFreeTopKRouter(nn.Module):
    """Auxiliary-loss-free Top-K router conditioned on `(token, action)` (`DeepSeek-V3` bias balancing).

    Selects Top-K experts using `sigmoid(logits) + detached_bias`, while renormalization weights use
    clean unbiased `sigmoid(logits)` — achieving balanced expert utilization with ZERO auxiliary loss
    polluting the JEPA latent prediction objective.
    """

    def __init__(
        self,
        dim: int,
        num_experts: int = 4,
        top_k: int = 1,
        bias_update_speed: float = 1e-2,
    ) -> None:
        super().__init__()
        assert 1 <= top_k <= num_experts
        self.num_experts = num_experts
        self.top_k = top_k
        self.bias_update_speed = bias_update_speed
        self.gate = nn.Linear(dim * 2, num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts))
        self.register_buffer("last_load_frac", torch.full((num_experts,), 1.0 / float(num_experts)))
        self._inv_max_ent = 1.0 / max(1e-6, float(torch.log(torch.tensor(float(num_experts))).item()))

    def forward(self, h_tok: torch.Tensor, cond_act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # h_tok: (B, S, D), cond_act: (B, D)
        b, s, d = h_tok.shape
        cond_exp = cond_act.unsqueeze(1).expand(b, s, d)
        logits = self.gate(torch.cat([h_tok, cond_exp], dim=-1))  # (B, S, E)
        scores = torch.sigmoid(logits)
        biased_scores = scores + self.expert_bias.view(1, 1, -1)

        topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1).indices  # (B, S, K)
        topk_raw = torch.gather(scores, dim=-1, index=topk_idx)
        topk_weights = topk_raw / (topk_raw.sum(dim=-1, keepdim=True) + 1e-6)

        with torch.no_grad():
            # Zero-sync GPU histogram via bincount (replaces heavy one_hot + .item() host stall)
            counts = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts).float()
            load_frac = counts / (counts.sum() + 1e-8)
            self.last_load_frac.copy_(load_frac)
            if self.training:
                target = 1.0 / float(self.num_experts)
                # Under-loaded experts get +bias, overloaded experts get -bias
                self.expert_bias.add_(torch.sign(target - load_frac) * self.bias_update_speed)
                self.expert_bias.clamp_(-0.35, 0.35)

            ent = -(load_frac * (load_frac + 1e-8).log()).sum()
            balance_ratio = ent * self._inv_max_ent

        return topk_idx, topk_weights.to(h_tok.dtype), balance_ratio


class _SwiGLUExpert(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(u) * v)


class GroupedSwiGLUExperts(nn.Module):
    """Stacked E-expert SwiGLU module powered by Hopper native `torch._grouped_mm` (zero CPU-GPU syncs)."""

    def __init__(self, num_experts: int, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w12 = nn.Parameter(torch.empty(num_experts, dim, hidden_dim * 2))
        self.w3 = nn.Parameter(torch.empty(num_experts, hidden_dim, dim))
        # Match nn.Linear kaiming_uniform_ initialization scale
        bound1 = 1.0 / (dim**0.5)
        bound2 = 1.0 / (hidden_dim**0.5)
        nn.init.uniform_(self.w12, -bound1, bound1)
        nn.init.uniform_(self.w3, -bound2, bound2)

    def forward(self, flat_h: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        # flat_h: (N, D), topk_idx: (N, K), topk_w: (N, K)
        n_tok, k = topk_idx.shape
        flat_e = topk_idx.reshape(-1)  # (N*K,)
        flat_w = topk_w.reshape(-1, 1)  # (N*K, 1)

        if flat_h.is_cuda and hasattr(torch, "_grouped_mm"):
            # Zero-sync sort-by-expert + Hopper native grouped GEMM (0 cudaStreamSynchronize!)
            order = torch.argsort(flat_e, stable=False)
            tok_ids = torch.div(order, k, rounding_mode="floor")
            counts = torch.bincount(flat_e, minlength=self.num_experts).to(torch.int32)
            offs = counts.cumsum(0, dtype=torch.int32)

            x_perm = flat_h.index_select(0, tok_ids)
            # PyTorch 2.10 AMP autocast does not auto-cast `torch._grouped_mm`; under autocast (e.g. BF16
            # after FP32 LayerNorm), explicitly cast inputs/weights to the active autocast dtype so both
            # Hopper TensorCores and TorchDynamo's `meta_grouped_mm` run natively in BF16!
            if torch.is_autocast_enabled("cuda"):
                mm_dtype = torch.get_autocast_dtype("cuda")
            else:
                mm_dtype = x_perm.dtype
            x_mm = x_perm.to(mm_dtype)
            w12 = self.w12.to(mm_dtype)
            w3 = self.w3.to(mm_dtype)
            uv = torch._grouped_mm(x_mm, w12, offs=offs)
            u, v = uv.chunk(2, dim=-1)
            h_act = F.silu(u) * v
            y_perm = torch._grouped_mm(h_act, w3, offs=offs)

            weighted = (y_perm * flat_w.index_select(0, order).to(y_perm.dtype)).to(flat_h.dtype)
            out = torch.zeros_like(flat_h)
            out.index_add_(0, tok_ids, weighted)
            return out

        # Clean CPU / non-grouped_mm fallback (exact same weights & math)
        out = torch.zeros_like(flat_h)
        for e_id in range(self.num_experts):
            match = topk_idx == e_id
            if bool(match.any().item()):
                tok_pos, k_pos = torch.where(match)
                x_e = flat_h[tok_pos]
                u, v = (x_e @ self.w12[e_id].to(x_e.dtype)).chunk(2, dim=-1)
                e_out = (F.silu(u) * v) @ self.w3[e_id].to(x_e.dtype)
                out.index_add_(0, tok_pos, (e_out * topk_w[tok_pos, k_pos].unsqueeze(-1).to(e_out.dtype)).to(out.dtype))
        return out


class SparseMoEPredictorBlock(nn.Module):
    """Action-AdaLN Fused-SDPA Attention + (1 Shared Inertial Expert + E Grouped-GEMM Routed Experts)."""

    def __init__(
        self,
        dim: int = 256,
        n_heads: int = 8,
        num_routed_experts: int = 4,
        top_k: int = 1,
        expert_hidden_mult: float = 1.5,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_proj = nn.Linear(dim, dim, bias=False)
        self.ada1 = nn.Linear(dim, dim * 2)

        self.norm2 = nn.LayerNorm(dim)
        self.ada2 = nn.Linear(dim, dim * 2)

        exp_h = max(64, int(round(dim * expert_hidden_mult)))
        self.shared_expert = _SwiGLUExpert(dim, exp_h)
        self.router = AuxFreeTopKRouter(dim, num_experts=num_routed_experts, top_k=top_k)
        self.routed_experts = GroupedSwiGLUExperts(num_routed_experts, dim, exp_h)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        b, s, d = z.shape
        s1, b1 = self.ada1(cond).unsqueeze(1).chunk(2, dim=-1)
        h1 = self.norm1(z) * (1.0 + 0.3 * torch.tanh(s1)) + 0.3 * b1
        qkv = self.qkv(h1).reshape(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2).reshape(b, s, d)
        z = z + self.attn_proj(attn_out)

        s2, b2 = self.ada2(cond).unsqueeze(1).chunk(2, dim=-1)
        h2 = self.norm2(z) * (1.0 + 0.3 * torch.tanh(s2)) + 0.3 * b2

        out_shared = self.shared_expert(h2)
        topk_idx, topk_w, bal_ratio = self.router(h2, cond)

        out_routed = self.routed_experts(
            h2.reshape(-1, d),
            topk_idx.reshape(-1, self.top_k),
            topk_w.reshape(-1, self.top_k),
        )

        z_out = z + 0.5 * out_shared + 0.5 * out_routed.view_as(h2)
        return z_out, {"router_balance": bal_ratio}


@dataclass
class MoEJEPAConfig:
    action_dim: int = 4
    latent_dim: int = 192
    n_layers: int = 3
    n_heads: int = 6
    num_routed_experts: int = 4
    top_k: int = 1
    expert_hidden_mult: float = 1.5
    ema_decay: float = 0.992


class MoEActionJEPA(nn.Module):
    """Preliminary Sparse-MoE Action-JEPA World Model (`Shared Inertial + Routed Regime Experts`)."""

    def __init__(self, cfg: MoEJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.latent_dim
        self.encoder = ConvSpatialEncoder(d)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.action_mlp = nn.Sequential(nn.Linear(cfg.action_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.pred_pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.blocks = nn.ModuleList(
            [
                SparseMoEPredictorBlock(
                    dim=d,
                    n_heads=cfg.n_heads,
                    num_routed_experts=cfg.num_routed_experts,
                    top_k=cfg.top_k,
                    expert_hidden_mult=cfg.expert_hidden_mult,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.pred_norm = nn.LayerNorm(d)
        self.pred_out = nn.Linear(d, d)
        nn.init.normal_(self.pred_out.weight, std=0.01)
        nn.init.zeros_(self.pred_out.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(x)

    @torch.no_grad()
    def update_ema(self) -> None:
        from latentlab.infra.jepa_kernels import foreach_ema_update_

        foreach_ema_update_(self.encoder, self.target_encoder, self.cfg.ema_decay)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        cond = self.action_mlp(action.to(z.dtype))
        h = z + self.pred_pos
        bal_acc: Optional[torch.Tensor] = None
        for blk in self.blocks:
            h, st = blk(h, cond)
            rb = st["router_balance"]
            bal_acc = rb if bal_acc is None else (bal_acc + rb)
        z_next = F.layer_norm(z + self.pred_out(self.pred_norm(h)), (z.shape[-1],))
        assert bal_acc is not None
        return z_next, {"router_balance": bal_acc / float(max(1, len(self.blocks)))}

    def get_expert_load_distribution(self) -> torch.Tensor:
        loads = torch.stack([blk.router.last_load_frac for blk in self.blocks], dim=0)
        return loads.mean(dim=0)

    def compute_world_model_loss(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        x2: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        z0 = self.encode(x0)
        with torch.no_grad():
            z1_t = self.encode_target(x1)
            z2_t = self.encode_target(x2)
        z1_p, st1 = self.predict_next(z0, actions[:, 0])
        z2_p, _ = self.predict_next(z1_p, actions[:, 1])
        l_pred = F.smooth_l1_loss(z1_p.float(), z1_t.float()) + 0.7 * F.smooth_l1_loss(z2_p.float(), z2_t.float())
        zc = (z0.float() - z0.float().mean(dim=0, keepdim=True)).reshape(-1, z0.shape[-1])
        l_sig = 0.12 * epps_pulley_sigreg(zc, n_proj=128)
        tot = l_pred + l_sig
        if torch.compiler.is_compiling():
            return tot, {}
        return tot, {
            "pred": round(float(l_pred.item()), 5),
            "sigreg": round(float(l_sig.item()), 5),
            "router_balance": round(float(st1["router_balance"].item()), 4),
        }

    def parameter_breakdown(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        routed_all = sum(
            sum(p.numel() for p in blk.routed_experts.parameters()) for blk in self.blocks
        )
        routed_active = int(round(routed_all * float(self.cfg.top_k) / float(self.cfg.num_routed_experts)))
        active = tot - routed_all + routed_active
        return {
            "total_trainable_params": tot,
            "active_params_per_token": active,
            "routed_expert_params": routed_all,
        }
