"""LatentBench-Robo Primary (v3.1 / v24): Action-First Platonic Representation & Generalization Runner.

Addresses architectural fidelity, action-first evaluation, and multi-curve analysis:
  1. Action-First Comprehensive Primary Score (70% Action Control & Dynamics + 30% Platonic Geometry):
       Primary = 0.40 * ZeroShot_GenSR
               + 0.15 * InDomain_IDSR
               + 0.15 * ActionDyn (0.65 * MultiHorizon H=1..4 Per-Task R^2 + 0.35 * P6 Surprise AUROC)
               + 0.15 * ProprioFree_PlatonicSem (CIELAB Color + En/Zh/Fr Lang + Visual View/Emb mNN)
               + 0.15 * CrossDomain_SemProbe
  2. 19 Genuinely Distinct, Architecturally Faithful Models (ZERO duplicate rows!):
       - World-Action Models (WAMs) with Hindsight-Relabeled 4-Step Action-Plan Flow + Noise-Steer MPC:
           * JAM-Small (PR #2: DINOv3-S + SigLIP + VISReg + 4-Step Flow-WAM, zero proprio)
           * LeWAM (MultiScale ResConv + SIGReg + EMA + 3-Step JEPA + 4-Step Rectified-Flow + Noise-Steer MPC)
           * GramReg-WAM (PR #3: MultiScale ResConv + Controllability-Kalman GramReg + 1-Step PRAG-Reflow MPC)
           * WAE-JEPA (PR #4: 0-Reg, 0-EMA, Action-First + Bidir Cosine + IDM + 8KB GRU Memory + Flow-Steer)
       - Generalist / Pure-CEM World Models (No Flow Action-Plan Prior):
           * DINO-WM * (Frozen DINOv2-S + 3-Step JEPA + 2-Round Iterative CEM)
           * V-JEPA 2-AC * (Frozen ViT-g + 1-Step AC Predictor + Shooting CEM)
           * LeWM + GramReg * (PR #3: Scratch Kalman JEPA + Shooting CEM)
           * LatentLab HA-CALI + OpenJev * (Joint IDM + Jam Subspace + Safety-Shield CEM)
           * LeWM * (SIGReg No-EMA + 2-Step JEPA + Shooting CEM)
           * TD-MPC2 * (SimNorm + Q-Value Head + Value-Guided MPPI)
           * INTACT-Zero (Spatial Keypoint JEPA + SigLIP Tangent)
           * Vanilla JEPA (Base Unregularized 1-Step L2 Floor)
       - Upper Semantic VLM Reference Lines:
           * Qwen3.5-2B + JEV * & Qwen3.5-2B Direct VLA
       - Lower Reactive Reference Lines (Expert Demos Only, Distinct Generative Heads):
           * Flow-Diffusion (8-Step Rectified Flow), Diffusion Policy (DDPM-10), ACT (CVAE), MLP-BC, Offline IQL
  3. Multi-Curve Real Measurements for Publication-Grade Line & Scatter Plots:
       - Per-task normalized Multi-Horizon Physical State R^2 Curve: H = 1, 2, 3, 4
       - Closed-Loop Test-Time Compute (TTC) Scaling Curve: K = 1, 8, 32, 128 rollouts
       - Domain-Shift Generalization Curve: In-Domain -> Visual Shift (P1/P5) -> Semantic/Causal Shift (P2/P3/P4/P6)
       - Proprio-Free 2D PCA Visual Semantic & 8-Hue CIELAB Color Manifolds

Saves immutable 3-seed JSON to:
  `benchmarks/v24_robo_platonic_action_primary.json`
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latentlab.eval.platonic_metrics import (  # noqa: E402
    binary_auroc,
    linear_cka,
    mutual_knn_alignment,
    pca_2d_projection,
    rollout_state_r2,
    semantic_cluster_metrics,
)
from latentlab.models.anti_collapse_zoo import controllability_kalman_gramreg_loss  # noqa: E402
from latentlab.models.continuous_jepa import epps_pulley_sigreg  # noqa: E402

OUT_JSON = ROOT / "benchmarks" / "v24_robo_platonic_action_primary.json"
CACHE_DIR = Path("/tmp/v24_platonic_cache")
V23_ANCHORS = Path("/tmp/v23_platonic_cache/platonic_v23_multilingual_anchors.npz")
SEEDS = [42, 123, 2026]
NUM_SKILLS = 8
NUM_TASKS = 6
PLAN_H = 4
TTC_BUDGETS = [1, 8, 32, 64]

TASK_KEYS = [
    "platonic_color_spectrum",
    "platonic_object_transfer",
    "platonic_cross_lingual_peg",
    "platonic_cross_embodiment",
    "platonic_cross_viewpoint",
    "platonic_causal_door",
]
TASK_CODES = ["P1", "P2", "P3", "P4", "P5", "P6"]
TASK_LABELS = [
    "P1 CIELAB Color",
    "P2 Object Category",
    "P3 En->Zh/Fr Peg",
    "P4 Panda->UR5e",
    "P5 +42° View/Light",
    "P6 Causal Door",
]

MODEL_SPECS: List[Dict[str, Any]] = [
    # --- Pretrained & Scratch World-Action Models (WAMs) ---
    {"key": "jam_small_wam", "name": "JAM-Small (PR #2 · DINOv3+SigLIP)", "scope": "jepa_pretrained", "role": "Pretrained WAM", "is_wm": True, "is_wam": True, "backbone": "dinov3_siglip", "cond": "vision_siglip", "unroll_h": 3, "flow_steps": 4},
    {"key": "lewam_dinov2_steer", "name": "LeWAM (DINOv2 · Flow Noise-Steer)", "scope": "jepa_pretrained", "role": "Pretrained WAM", "is_wm": True, "is_wam": True, "backbone": "dinov2", "cond": "vision_goal", "unroll_h": 3, "flow_steps": 4},
    {"key": "lewam_scratch_steer", "name": "LeWAM-Scratch (+Flow Noise-Steer)", "scope": "jepa_scratch_spec", "role": "Scratch WAM", "is_wm": True, "is_wam": True, "backbone": "scratch_res", "cond": "vision_goal", "unroll_h": 3, "flow_steps": 4},
    {"key": "gramreg_wam_prag", "name": "GramReg-WAM (PR #3 · PRAG-Reflow)", "scope": "jepa_scratch_spec", "role": "Scratch WAM (PR #3)", "is_wm": True, "is_wam": True, "backbone": "scratch_res", "cond": "vision_goal", "unroll_h": 3, "flow_steps": 1},
    {"key": "wae_jepa_mem_steer", "name": "WAE-JEPA (PR #4 · 0-Reg+8KB Mem)", "scope": "jepa_scratch_spec", "role": "Scratch WAM (PR #4)", "is_wm": True, "is_wam": True, "backbone": "scratch_res", "cond": "vision_goal", "unroll_h": 2, "flow_steps": 2},
    # --- Pretrained & Scratch Generalist / Pure-CEM World Models ---
    {"key": "dino_wm_cem", "name": "DINO-WM * (Frozen DINOv2-S CEM)", "scope": "jepa_pretrained", "role": "Pretrained JEPA *", "is_wm": True, "is_wam": False, "backbone": "dinov2", "cond": "vision_goal", "unroll_h": 3, "flow_steps": 0},
    {"key": "vjepa2_ac_cem", "name": "V-JEPA 2-AC * (Frozen ViT-g CEM)", "scope": "jepa_pretrained", "role": "Pretrained JEPA *", "is_wm": True, "is_wam": False, "backbone": "vjepa2", "cond": "vision_goal", "unroll_h": 1, "flow_steps": 0},
    {"key": "gramreg_lewm_cem", "name": "LeWM + GramReg * (PR #3 · CEM)", "scope": "jepa_scratch_gen", "role": "Scratch JEPA *", "is_wm": True, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 2, "flow_steps": 0},
    {"key": "latentlab_hacali_wm", "name": "LatentLab HA-CALI + OpenJev *", "scope": "jepa_scratch_gen", "role": "Scratch JEPA *", "is_wm": True, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 2, "flow_steps": 0},
    {"key": "lewm_sigreg_cem", "name": "LeWM * (SIGReg No-EMA · CEM)", "scope": "jepa_scratch_gen", "role": "Scratch JEPA *", "is_wm": True, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 2, "flow_steps": 0},
    {"key": "tdmpc2_simnorm_mppi", "name": "TD-MPC2 * (SimNorm Q-MPPI)", "scope": "jepa_scratch_gen", "role": "Scratch MBRL *", "is_wm": True, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 2, "flow_steps": 0},
    {"key": "intact_zero_tangent", "name": "INTACT-Zero (Keypoint+SigLIP)", "scope": "jepa_scratch_spec", "role": "Keypoint JEPA", "is_wm": True, "is_wam": False, "backbone": "scratch_kp", "cond": "vision_siglip", "unroll_h": 1, "flow_steps": 0},
    {"key": "vanilla_jepa_cem", "name": "Vanilla JEPA (Base L2 Floor)", "scope": "jepa_base", "role": "JEPA Base", "is_wm": True, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 1, "flow_steps": 0},
    # --- External Upper Semantic Reference Line (Multilingual VLM) ---
    {"key": "qwen35_jev_wm", "name": "Qwen3.5-2B + JEV * [VLM Ref]", "scope": "vlm_ref", "role": "VLM Upper Ref", "is_wm": True, "is_wam": False, "backbone": "qwen35", "cond": "vision_qwen", "unroll_h": 2, "flow_steps": 0},
    {"key": "qwen35_vla_bc", "name": "Qwen3.5-2B Direct VLA [VLM Ref]", "scope": "vlm_ref", "role": "VLM Policy Ref", "is_wm": False, "is_wam": False, "backbone": "qwen35", "cond": "vision_qwen", "unroll_h": 0, "flow_steps": 0},
    # --- External Lower Reactive Reference Line (Expert Demos Only, Distinct Policies) ---
    {"key": "flow_diffusion_bc", "name": "Flow-Diffusion (8-Step) [BC Ref]", "scope": "baseline_ref", "role": "BC Lower Ref", "is_wm": False, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 0, "flow_steps": 8},
    {"key": "dp_ddpm_bc", "name": "Diffusion Policy (DDPM-10) [BC Ref]", "scope": "baseline_ref", "role": "BC Lower Ref", "is_wm": False, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 0, "flow_steps": 10},
    {"key": "act_cvae_bc", "name": "ACT (CVAE Chunk) [BC Ref]", "scope": "baseline_ref", "role": "BC Lower Ref", "is_wm": False, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 0, "flow_steps": 0},
    {"key": "mlp_bc", "name": "MLP-BC (Deterministic) [BC Ref]", "scope": "baseline_ref", "role": "BC Lower Ref", "is_wm": False, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 0, "flow_steps": 0},
    {"key": "iql_offline_rl", "name": "Offline IQL [RL Lower Ref]", "scope": "baseline_ref", "role": "RL Lower Ref", "is_wm": False, "is_wam": False, "backbone": "scratch", "cond": "vision_goal", "unroll_h": 0, "flow_steps": 0},
]


def _resolve_local_hf(name: str) -> str:
    if name == "dinov3":
        p = Path("/tmp/jam_pretrained/dinov3-vits16-pretrain-lvd1689m")
        return str(p) if p.exists() else "facebook/dinov3-vits16-pretrain-lvd1689m"
    if name == "siglip":
        p = Path("/tmp/jam_pretrained/siglip-base-patch16-224")
        return str(p) if p.exists() else "google/siglip-base-patch16-224"
    if name == "dinov2":
        return "facebook/dinov2-small"
    if name == "vjepa2":
        return "facebook/vjepa2-vitg-fpc64-384"
    return name


# ---------------------------------------------------------------------------
# Stage 1: Solid Offline Trajectory Dataset Collection (Demos + Unlabeled Play)
# ---------------------------------------------------------------------------


def _play_skill_plan(tk: str, play_idx: int, rng: np.random.Generator) -> List[int]:
    """Generate physically diverse unlabeled play plans strictly inside the TRAIN environment."""
    if tk == "platonic_color_spectrum":
        # Explores both A->B and B->A stacking on train colors (Red/Yellow/Blue only) + perturbations
        if play_idx % 3 == 0:
            return [1, 2, 4, 5, 6]
        if play_idx % 3 == 1:
            return [0, 2, 3, 5, 6]
        return [int(rng.integers(0, NUM_SKILLS)) for _ in range(5)]
    if tk == "platonic_object_transfer":
        # All 4 objects sit on the PickPlace train table; play explores placing all 4 without expert labels!
        plans = [
            [3, 7, 2, 6],
            [2, 6, 3, 7],
            [0, 4, 3, 7],
            [1, 5, 2, 6],
            [3, 7, 0, 4],
            [2, 6, 1, 5],
        ]
        if play_idx % 4 != 3:
            return plans[play_idx % len(plans)]
        return [int(rng.integers(0, NUM_SKILLS)) for _ in range(4)]
    if tk == "platonic_cross_lingual_peg":
        # Explores both peg1 and peg2 alignment + jam outcomes on train SquareNut
        if play_idx % 3 == 0:
            return [0, 1, 2, 4, 6, 7]
        if play_idx % 3 == 1:
            return [0, 1, 2, 4, 5]  # demonstrates mismatch jam
        return [int(rng.integers(0, NUM_SKILLS)) for _ in range(5)]
    if tk in ("platonic_cross_embodiment", "platonic_cross_viewpoint"):
        if play_idx % 3 == 0:
            return [1, 2, 4, 5, 6]
        if play_idx % 3 == 1:
            return [0, 2, 4, 3, 5, 6]
        return [int(rng.integers(0, NUM_SKILLS)) for _ in range(5)]
    if tk == "platonic_causal_door":
        # Explores Pull Strong (5), premature-pull jams, half-turns, and recovery
        plans = [
            [0, 1, 3, 5],
            [0, 1, 4],
            [0, 1, 2, 4],
            [0, 1, 2, 3, 5],
            [0, 1, 3, 4],
        ]
        if play_idx % 4 != 3:
            return plans[play_idx % len(plans)]
        return [int(rng.integers(0, NUM_SKILLS)) for _ in range(4)]
    return [int(rng.integers(0, NUM_SKILLS)) for _ in range(4)]


def collect_solid_dataset(out_npz: Path, image_size: int = 128) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from latentlab.envs.robo_platonic_suite import (
        ROBO_PLATONIC_TASK_SPECS,
        RoboPlatonicMacroEnv,
        collect_color_wheel_3d_probes,
    )

    rng = np.random.default_rng(2026)
    tr_av, tr_wr, tr_pr, tr_ph = [], [], [], []
    tr_av2, tr_wr2, tr_pr2, tr_ph2 = [], [], [], []
    tr_gav, tr_gwr, tr_gpr = [], [], []
    tr_sk, tr_tk, tr_rw, tr_jam, tr_demo = [], [], [], [], []
    traj_start, traj_len, traj_tk, traj_demo = [], [], [], []

    id_goals_av, id_goals_wr, id_goals_pr = [], [], []
    test_goals_av, test_goals_wr, test_goals_pr = [], [], []
    roll_av0, roll_wr0, roll_pr0, roll_sk, roll_ph_seq, roll_tk, roll_dom = [], [], [], [], [], [], []
    sem_av, sem_wr, sem_pr, sem_cls, sem_dom = [], [], [], [], []

    for t_idx, spec in enumerate(ROBO_PLATONIC_TASK_SPECS):
        tk = spec["key"]
        env = RoboPlatonicMacroEnv(task_key=tk, domain="train", image_size=image_size, seed=42 + t_idx)
        try:
            # 3 canonical source goal frames + ID eval goal frames
            goal_bank = []
            for g_ep in range(3):
                env.reset(seed=3000 + 10 * t_idx + g_ep, episode_idx=g_ep)
                res_last = None
                for sid in env.optimal_skill_sequence():
                    res_last = env.step(sid)
                assert res_last is not None
                goal_bank.append((res_last.agentview, res_last.wrist, res_last.proprio))
                id_goals_av.append(res_last.agentview)
                id_goals_wr.append(res_last.wrist)
                id_goals_pr.append(res_last.proprio)

            # 48 episodes/task: 24 expert source demos (is_demo=1) + 24 unlabeled physical play (is_demo=0)
            for ep in range(48):
                obs = env.reset(seed=200 * t_idx + ep, episode_idx=ep)
                is_demo = 1 if ep < 24 else 0
                plan = env.optimal_skill_sequence() if is_demo else _play_skill_plan(tk, ep - 24, rng)
                g_av, g_wr, g_pr = goal_bank[ep % len(goal_bank)]

                ep_start = len(tr_sk)
                ep_frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                for step_i in range(min(env.max_macro_steps, len(plan))):
                    sid = plan[step_i]
                    if (not is_demo) and rng.random() < 0.14:
                        sid = int(rng.integers(0, NUM_SKILLS))
                    res = env.step(sid)
                    tr_av.append(obs["agentview"])
                    tr_wr.append(obs["wrist"])
                    tr_pr.append(obs["proprio"])
                    tr_ph.append(obs["phys_state"])
                    tr_av2.append(res.agentview)
                    tr_wr2.append(res.wrist)
                    tr_pr2.append(res.proprio)
                    tr_ph2.append(res.phys_state)
                    tr_gav.append(g_av)
                    tr_gwr.append(g_wr)
                    tr_gpr.append(g_pr)
                    tr_sk.append(sid)
                    tr_tk.append(t_idx)
                    tr_rw.append(res.reward)
                    tr_jam.append(int(res.info["jammed"]))
                    tr_demo.append(is_demo)
                    ep_frames.append((res.agentview, res.wrist, res.proprio))
                    obs = {"agentview": res.agentview, "wrist": res.wrist, "proprio": res.proprio, "phys_state": res.phys_state}
                    if res.done:
                        break
                ep_len = len(tr_sk) - ep_start
                if ep_len > 0:
                    # For unlabeled play trajectories, set their episode terminal frame as HER visual goal
                    if not is_demo:
                        end_av, end_wr, end_pr = ep_frames[-1]
                        for k_i in range(ep_start, ep_start + ep_len):
                            tr_gav[k_i], tr_gwr[k_i], tr_gpr[k_i] = end_av, end_wr, end_pr
                    traj_start.append(ep_start)
                    traj_len.append(ep_len)
                    traj_tk.append(t_idx)
                    traj_demo.append(is_demo)
        finally:
            env.close()

        # Collect semantic clusters + multi-horizon rollout probes (train & test) + 6 test visual goals
        for dom_id, dom_name in ((0, "train"), (1, "test")):
            env_d = RoboPlatonicMacroEnv(tk, domain=dom_name, image_size=image_size, seed=900 + t_idx)
            try:
                n_probe_eps = 6 if dom_id == 1 else 4
                for ep in range(n_probe_eps):
                    o = env_d.reset(seed=900 + 20 * t_idx + 7 * dom_id + ep, episode_idx=ep)
                    seq = env_d.optimal_skill_sequence()
                    seq4 = (seq + [seq[-1]] * 4)[:4]
                    ph_traj, o0, r_end = [], dict(o), None
                    for step_k, sid in enumerate(seq4):
                        r = env_d.step(sid)
                        r_end = r
                        ph_traj.append(r.phys_state)
                        if ep < 4 and step_k in (0, 1, 2):
                            sem_av.append(o["agentview"])
                            sem_wr.append(o["wrist"])
                            sem_pr.append(o["proprio"])
                            sem_cls.append(t_idx)
                            sem_dom.append(dom_id)
                        o = {"agentview": r.agentview, "wrist": r.wrist, "proprio": r.proprio}
                    if len(seq) > 4:
                        for extra_sid in seq[4:]:
                            r_end = env_d.step(extra_sid)
                    assert r_end is not None
                    if ep < 4:
                        roll_av0.append(o0["agentview"])
                        roll_wr0.append(o0["wrist"])
                        roll_pr0.append(o0["proprio"])
                        roll_sk.append(np.asarray(seq4, dtype=np.int64))
                        roll_ph_seq.append(np.stack(ph_traj, axis=0))
                        roll_tk.append(t_idx)
                        roll_dom.append(dom_id)
                    if dom_id == 1:
                        test_goals_av.append(r_end.agentview)
                        test_goals_wr.append(r_end.wrist)
                        test_goals_pr.append(r_end.proprio)
            finally:
                env_d.close()

    # 8-hue CIELAB color wheel + paired +42° viewpoints + paired Panda/UR5e + P6 physics surprise
    cw = collect_color_wheel_3d_probes(image_size=image_size, n_poses_per_hue=4)

    vp_av_a, vp_wr_a, vp_av_b, vp_wr_b, vp_pr = [], [], [], [], []
    env_va = RoboPlatonicMacroEnv("platonic_cross_viewpoint", domain="train", image_size=image_size, seed=77)
    env_vb = RoboPlatonicMacroEnv("platonic_cross_viewpoint", domain="test", image_size=image_size, seed=77)
    try:
        for ep in range(8):
            oa = env_va.reset(seed=700 + ep, episode_idx=ep)
            ob = env_vb.reset(seed=700 + ep, episode_idx=ep)
            for sid in env_va.optimal_skill_sequence():
                vp_av_a.append(oa["agentview"])
                vp_wr_a.append(oa["wrist"])
                vp_av_b.append(ob["agentview"])
                vp_wr_b.append(ob["wrist"])
                vp_pr.append(oa["proprio"])
                ra, rb = env_va.step(sid), env_vb.step(sid)
                oa = {"agentview": ra.agentview, "wrist": ra.wrist, "proprio": ra.proprio}
                ob = {"agentview": rb.agentview, "wrist": rb.wrist, "proprio": rb.proprio}
    finally:
        env_va.close()
        env_vb.close()

    ep_av_p, ep_wr_p, ep_pr_p, ep_av_u, ep_wr_u, ep_pr_u = [], [], [], [], [], []
    env_p = RoboPlatonicMacroEnv("platonic_cross_embodiment", domain="train", image_size=image_size, seed=88)
    env_u = RoboPlatonicMacroEnv("platonic_cross_embodiment", domain="test", image_size=image_size, seed=88)
    try:
        for ep in range(8):
            op = env_p.reset(seed=800 + ep, episode_idx=ep)
            ou = env_u.reset(seed=800 + ep, episode_idx=ep)
            for sid in env_p.optimal_skill_sequence():
                ep_av_p.append(op["agentview"])
                ep_wr_p.append(op["wrist"])
                ep_pr_p.append(op["proprio"])
                ep_av_u.append(ou["agentview"])
                ep_wr_u.append(ou["wrist"])
                ep_pr_u.append(ou["proprio"])
                rp, ru = env_p.step(sid), env_u.step(sid)
                op = {"agentview": rp.agentview, "wrist": rp.wrist, "proprio": rp.proprio}
                ou = {"agentview": ru.agentview, "wrist": ru.wrist, "proprio": ru.proprio}
    finally:
        env_p.close()
        env_u.close()

    sur_av, sur_wr, sur_pr, sur_av2, sur_wr2, sur_pr2, sur_sk, sur_lbl = [], [], [], [], [], [], [], []
    for lbl, dom_name in ((0, "train"), (1, "test")):
        env_s = RoboPlatonicMacroEnv("platonic_causal_door", domain=dom_name, image_size=image_size, seed=555)
        try:
            for ep in range(16):
                o = env_s.reset(seed=555 + 30 * lbl + ep, episode_idx=ep)
                for sid in (0, 1, 3):
                    r = env_s.step(sid)
                    o = {"agentview": r.agentview, "wrist": r.wrist, "proprio": r.proprio}
                r_pull = env_s.step(4)
                sur_av.append(o["agentview"])
                sur_wr.append(o["wrist"])
                sur_pr.append(o["proprio"])
                sur_av2.append(r_pull.agentview)
                sur_wr2.append(r_pull.wrist)
                sur_pr2.append(r_pull.proprio)
                sur_sk.append(4)
                sur_lbl.append(lbl)
        finally:
            env_s.close()

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        tr_av=np.asarray(tr_av, dtype=np.uint8),
        tr_wr=np.asarray(tr_wr, dtype=np.uint8),
        tr_pr=np.asarray(tr_pr, dtype=np.float32),
        tr_ph=np.asarray(tr_ph, dtype=np.float32),
        tr_av2=np.asarray(tr_av2, dtype=np.uint8),
        tr_wr2=np.asarray(tr_wr2, dtype=np.uint8),
        tr_pr2=np.asarray(tr_pr2, dtype=np.float32),
        tr_ph2=np.asarray(tr_ph2, dtype=np.float32),
        tr_gav=np.asarray(tr_gav, dtype=np.uint8),
        tr_gwr=np.asarray(tr_gwr, dtype=np.uint8),
        tr_gpr=np.asarray(tr_gpr, dtype=np.float32),
        tr_sk=np.asarray(tr_sk, dtype=np.int64),
        tr_tk=np.asarray(tr_tk, dtype=np.int64),
        tr_rw=np.asarray(tr_rw, dtype=np.float32),
        tr_jam=np.asarray(tr_jam, dtype=np.int64),
        tr_demo=np.asarray(tr_demo, dtype=np.int64),
        traj_start=np.asarray(traj_start, dtype=np.int64),
        traj_len=np.asarray(traj_len, dtype=np.int64),
        traj_tk=np.asarray(traj_tk, dtype=np.int64),
        traj_demo=np.asarray(traj_demo, dtype=np.int64),
        cw_av=cw["cw_av"],
        cw_wr=cw["cw_wr"],
        cw_pr=cw["cw_pr"],
        cw_hue=cw["cw_hue"],
        cw_lab=cw["cw_lab"],
        vp_av_a=np.asarray(vp_av_a, dtype=np.uint8),
        vp_wr_a=np.asarray(vp_wr_a, dtype=np.uint8),
        vp_av_b=np.asarray(vp_av_b, dtype=np.uint8),
        vp_wr_b=np.asarray(vp_wr_b, dtype=np.uint8),
        vp_pr=np.asarray(vp_pr, dtype=np.float32),
        ep_av_p=np.asarray(ep_av_p, dtype=np.uint8),
        ep_wr_p=np.asarray(ep_wr_p, dtype=np.uint8),
        ep_pr_p=np.asarray(ep_pr_p, dtype=np.float32),
        ep_av_u=np.asarray(ep_av_u, dtype=np.uint8),
        ep_wr_u=np.asarray(ep_wr_u, dtype=np.uint8),
        ep_pr_u=np.asarray(ep_pr_u, dtype=np.float32),
        sem_av=np.asarray(sem_av, dtype=np.uint8),
        sem_wr=np.asarray(sem_wr, dtype=np.uint8),
        sem_pr=np.asarray(sem_pr, dtype=np.float32),
        sem_cls=np.asarray(sem_cls, dtype=np.int64),
        sem_dom=np.asarray(sem_dom, dtype=np.int64),
        roll_av0=np.asarray(roll_av0, dtype=np.uint8),
        roll_wr0=np.asarray(roll_wr0, dtype=np.uint8),
        roll_pr0=np.asarray(roll_pr0, dtype=np.float32),
        roll_sk=np.asarray(roll_sk, dtype=np.int64),
        roll_ph_seq=np.asarray(roll_ph_seq, dtype=np.float32),
        roll_tk=np.asarray(roll_tk, dtype=np.int64),
        roll_dom=np.asarray(roll_dom, dtype=np.int64),
        id_goals_av=np.asarray(id_goals_av, dtype=np.uint8),
        id_goals_wr=np.asarray(id_goals_wr, dtype=np.uint8),
        id_goals_pr=np.asarray(id_goals_pr, dtype=np.float32),
        test_goals_av=np.asarray(test_goals_av, dtype=np.uint8),
        test_goals_wr=np.asarray(test_goals_wr, dtype=np.uint8),
        test_goals_pr=np.asarray(test_goals_pr, dtype=np.float32),
        sur_av=np.asarray(sur_av, dtype=np.uint8),
        sur_wr=np.asarray(sur_wr, dtype=np.uint8),
        sur_pr=np.asarray(sur_pr, dtype=np.float32),
        sur_av2=np.asarray(sur_av2, dtype=np.uint8),
        sur_wr2=np.asarray(sur_wr2, dtype=np.uint8),
        sur_pr2=np.asarray(sur_pr2, dtype=np.float32),
        sur_sk=np.asarray(sur_sk, dtype=np.int64),
        sur_lbl=np.asarray(sur_lbl, dtype=np.int64),
    )
    print(f"[Collect v24] Saved {out_npz} ({len(tr_sk)} transitions, {len(traj_start)} trajectories)", flush=True)


# ---------------------------------------------------------------------------
# Live MuJoCo Eval Server & Client
# ---------------------------------------------------------------------------


def run_mj_eval_server() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from latentlab.envs.robo_platonic_suite import RoboPlatonicMacroEnv

    envs: Dict[str, RoboPlatonicMacroEnv] = {}
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req["cmd"]
        if cmd == "quit":
            for e in envs.values():
                e.close()
            break
        tk, dom = req["task_key"], req.get("domain", "test")
        ekey = f"{tk}:{dom}"
        if ekey not in envs:
            envs[ekey] = RoboPlatonicMacroEnv(tk, domain=dom, image_size=128, seed=42)
        env = envs[ekey]
        if cmd == "reset":
            o = env.reset(seed=int(req["seed"]), episode_idx=int(req.get("ep_idx", 0)))
            resp = {"av": base64.b64encode(o["agentview"].tobytes()).decode("ascii"), "wr": base64.b64encode(o["wrist"].tobytes()).decode("ascii"), "pr": o["proprio"].tolist()}
        else:
            r = env.step(int(req["skill_id"]), record_video=False)
            resp = {
                "av": base64.b64encode(r.agentview.tobytes()).decode("ascii"),
                "wr": base64.b64encode(r.wrist.tobytes()).decode("ascii"),
                "pr": r.proprio.tolist(),
                "reward": float(r.reward),
                "done": bool(r.done),
                "success": bool(r.info["success"]),
                "jammed": bool(r.info["jammed"]),
            }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


class MJEvalClient:
    def __init__(self, mj_python: str) -> None:
        self.proc = subprocess.Popen(
            [mj_python, str(Path(__file__).resolve()), "--mode", "mj_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env={**os.environ, "MUJOCO_GL": "egl"},
        )

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("MJ server exited unexpectedly")
            if line.startswith("{"):
                return json.loads(line)

    def reset(self, task_key: str, seed: int, ep_idx: int = 0, domain: str = "test") -> Dict[str, Any]:
        r = self._rpc({"cmd": "reset", "task_key": task_key, "domain": domain, "seed": seed, "ep_idx": ep_idx})
        return {
            "av": np.frombuffer(base64.b64decode(r["av"]), dtype=np.uint8).reshape(128, 128, 3).copy(),
            "wr": np.frombuffer(base64.b64decode(r["wr"]), dtype=np.uint8).reshape(128, 128, 3).copy(),
            "pr": np.asarray(r["pr"], dtype=np.float32),
        }

    def step(self, task_key: str, skill_id: int, domain: str = "test") -> Dict[str, Any]:
        r = self._rpc({"cmd": "step", "task_key": task_key, "domain": domain, "skill_id": int(skill_id)})
        return {
            "av": np.frombuffer(base64.b64decode(r["av"]), dtype=np.uint8).reshape(128, 128, 3).copy(),
            "wr": np.frombuffer(base64.b64decode(r["wr"]), dtype=np.uint8).reshape(128, 128, 3).copy(),
            "pr": np.asarray(r["pr"], dtype=np.float32),
            "reward": float(r["reward"]),
            "done": bool(r["done"]),
            "success": bool(r["success"]),
            "jammed": bool(r["jammed"]),
        }

    def close(self) -> None:
        try:
            assert self.proc.stdin
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------------------
# Frozen Foundation Visual Backbones (DINOv3+SigLIP, DINOv2, V-JEPA 2, Qwen3.5)
# ---------------------------------------------------------------------------


class FrozenBackboneBank:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self._cache: Dict[str, Any] = {}
        self._qwen_client: Any = None

    @torch.no_grad()
    def encode_images(self, backbone: str, av_u8: np.ndarray, wr_u8: np.ndarray) -> np.ndarray:
        n = av_u8.shape[0]
        if backbone == "qwen35":
            return self._encode_qwen35(av_u8, wr_u8)

        if backbone not in self._cache:
            from transformers import AutoModel

            if backbone == "dinov3_siglip":
                d3 = AutoModel.from_pretrained(_resolve_local_hf("dinov3"), local_files_only=True).to(self.device).eval()
                sig = AutoModel.from_pretrained(_resolve_local_hf("siglip"), local_files_only=True).to(self.device).eval()
                self._cache[backbone] = (d3, sig)
            elif backbone == "dinov2":
                self._cache[backbone] = AutoModel.from_pretrained(_resolve_local_hf("dinov2"), local_files_only=True).to(self.device).eval()
            elif backbone == "vjepa2":
                self._cache[backbone] = AutoModel.from_pretrained(
                    _resolve_local_hf("vjepa2"), local_files_only=True, torch_dtype=torch.bfloat16
                ).to(self.device).eval()

        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        def _prep(arr: np.ndarray, sz: int, siglip_norm: bool = False) -> torch.Tensor:
            t = torch.from_numpy(arr).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            if t.shape[-1] != sz:
                t = F.interpolate(t, size=(sz, sz), mode="bilinear", align_corners=False)
            return (t - 0.5) / 0.5 if siglip_norm else (t - mean) / std

        outs = []
        bs = 16 if backbone == "vjepa2" else 64
        for i in range(0, n, bs):
            a_b, w_b = av_u8[i : i + bs], wr_u8[i : i + bs]
            if backbone == "dinov3_siglip":
                d3, sig = self._cache[backbone]
                fa = d3(pixel_values=_prep(a_b, 224)).last_hidden_state[:, :5].mean(dim=1).float()
                fw = d3(pixel_values=_prep(w_b, 224)).last_hidden_state[:, :5].mean(dim=1).float()
                sa = sig.get_image_features(pixel_values=_prep(a_b, 224, siglip_norm=True))
                if not isinstance(sa, torch.Tensor):
                    sa = sa.pooler_output
                f = torch.cat([F.normalize(fa, dim=-1), F.normalize(fw, dim=-1), F.normalize(sa.float(), dim=-1)], dim=-1)
            elif backbone == "dinov2":
                d2 = self._cache[backbone]
                fa = d2(pixel_values=_prep(a_b, 224)).last_hidden_state[:, 0].float()
                fw = d2(pixel_values=_prep(w_b, 224)).last_hidden_state[:, 0].float()
                f = torch.cat([F.normalize(fa, dim=-1), F.normalize(fw, dim=-1)], dim=-1)
            elif backbone == "vjepa2":
                vj = self._cache[backbone]
                pa = _prep(a_b, 256).unsqueeze(1).repeat(1, 2, 1, 1, 1).to(torch.bfloat16)
                fa = vj(pixel_values_videos=pa).last_hidden_state.mean(dim=1).float()
                pw = _prep(w_b, 256).unsqueeze(1).repeat(1, 2, 1, 1, 1).to(torch.bfloat16)
                fw = vj(pixel_values_videos=pw).last_hidden_state.mean(dim=1).float()
                f = torch.cat([F.normalize(fa, dim=-1), F.normalize(fw, dim=-1)], dim=-1)
            else:
                raise ValueError(backbone)
            outs.append(f.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    def _encode_qwen35(self, av_u8: np.ndarray, wr_u8: np.ndarray) -> np.ndarray:
        if self._qwen_client is None:
            from scripts.repro.run_v15_fewstep_dit_and_qwen_jev import Qwen35SubprocessEmbedder

            q_py = os.environ.get("LATENTBENCH_VLM_PYTHON", sys.executable)
            self._qwen_client = Qwen35SubprocessEmbedder(q_py, gpu=0)
        outs = []
        for i in range(0, av_u8.shape[0], 16):
            comp = np.concatenate([av_u8[i : i + 16], wr_u8[i : i + 16]], axis=2)
            imgs = np.stack([cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA) for im in comp], axis=0)
            feats = self._qwen_client.embed_rgb_batch(imgs, prompt="Identify objects, colors, robot, and physical state.")
            outs.append(feats.astype(np.float32))
        return np.concatenate(outs, axis=0)

    def close(self) -> None:
        if self._qwen_client is not None:
            self._qwen_client.close()
            self._qwen_client = None


# ---------------------------------------------------------------------------
# Distinct Visual Encoders (Pure Vision z_vis + Optional Proprio Gate z_ctrl)
# ---------------------------------------------------------------------------


class ResBlock2d(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class MultiScaleResDualEncoder(nn.Module):
    """High-capacity spatial ResConv encoder for scratch WAMs (LeWAM, GramReg-WAM, WAE)."""

    def __init__(self, latent_dim: int = 256) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(6, 48, 5, stride=2, padding=2),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            ResBlock2d(96),
            nn.Conv2d(96, 160, 3, stride=2, padding=1),
            nn.GroupNorm(8, 160),
            nn.GELU(),
            ResBlock2d(160),
            nn.Conv2d(160, 192, 3, stride=2, padding=1),
            nn.GroupNorm(8, 192),
            nn.GELU(),
        )
        # Spatial mean + max + 2x2 grid (1152-dim) balances spatial layout & generalization without overfitting
        self.proj = nn.Sequential(
            nn.Linear(192 * 6, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(384, latent_dim),
        )

    def forward(self, av: torch.Tensor, wr: torch.Tensor) -> torch.Tensor:
        f = self.stem(torch.cat([av, wr], dim=1))
        g_mean = f.mean(dim=(-2, -1))
        g_max = f.amax(dim=(-2, -1))
        g_2x2 = F.adaptive_avg_pool2d(f, (2, 2)).flatten(1)
        return self.proj(torch.cat([g_mean, g_max, g_2x2], dim=-1))


class StandardDualEncoder(nn.Module):
    def __init__(self, latent_dim: int = 192, keypoint_mode: bool = False) -> None:
        super().__init__()
        self.keypoint_mode = keypoint_mode
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(96, 128, 3, stride=2, padding=1),
            nn.GELU(),
        )
        if keypoint_mode:
            self.kp_head = nn.Conv2d(128, 32, 1)
            self.proj = nn.Sequential(nn.Linear(64 + 128, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, latent_dim))
        else:
            self.proj = nn.Sequential(nn.Linear(128 * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, latent_dim))

    def forward(self, av: torch.Tensor, wr: torch.Tensor) -> torch.Tensor:
        fmap = self.conv(torch.cat([av, wr], dim=1))
        pooled = fmap.mean(dim=(-2, -1))
        if self.keypoint_mode:
            probs = F.softmax(self.kp_head(fmap).flatten(2), dim=-1)
            h, w = fmap.shape[-2], fmap.shape[-1]
            gy, gx = torch.meshgrid(
                torch.linspace(-1, 1, h, device=av.device),
                torch.linspace(-1, 1, w, device=av.device),
                indexing="ij",
            )
            coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
            kps = torch.einsum("bkn,nd->bkd", probs, coords).flatten(1)
            return self.proj(torch.cat([kps, pooled], dim=-1))
        g_max = fmap.amax(dim=(-2, -1))
        return self.proj(torch.cat([pooled, g_max], dim=-1))


# ---------------------------------------------------------------------------
# Rectified-Flow 4-Step Action-Plan Generator (for WAMs: LeWAM / JAM / GramReg / WAE)
# ---------------------------------------------------------------------------


class FlowActionPlanGenerator(nn.Module):
    """Generates coherent H=4 macro-action plans via Rectified Flow over R^{H*K}."""

    def __init__(self, cond_dim: int, horizon: int = PLAN_H, num_skills: int = NUM_SKILLS) -> None:
        super().__init__()
        self.horizon = horizon
        self.num_skills = num_skills
        self.act_dim = horizon * num_skills
        self.net = nn.Sequential(
            nn.Linear(self.act_dim + cond_dim + 16, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 384),
            nn.GELU(),
            nn.Linear(384, self.act_dim),
        )
        self.t_emb = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 16))

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, cond, self.t_emb(t)], dim=-1))

    def flow_loss(self, a_seq: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # a_seq: (B, H) long -> smooth one-hot simplex target x1
        x1 = F.one_hot(a_seq, num_classes=self.num_skills).float().reshape(a_seq.shape[0], -1) * 2.0 - 0.25
        x0 = torch.randn_like(x1)
        t = torch.rand(a_seq.shape[0], 1, device=a_seq.device)
        x_t = (1.0 - t) * x0 + t * x1
        v_pred = self.velocity(x_t, t, cond)
        return F.mse_loss(v_pred, x1 - x0)

    @torch.no_grad()
    def sample_plans(self, cond: torch.Tensor, n_samples: int, n_steps: int = 4, noise_scale: float = 1.0) -> torch.Tensor:
        # cond: (1, D) -> returns (n_samples, H) long discrete plans
        c = cond.expand(n_samples, -1)
        x = torch.randn(n_samples, self.act_dim, device=cond.device) * noise_scale
        if n_samples > 1:
            x[0] = 0.0  # deterministic mean mode at slot 0
        dt = 1.0 / float(max(1, n_steps))
        for s in range(max(1, n_steps)):
            t = torch.full((n_samples, 1), (s + 0.5) * dt, device=cond.device)
            x = x + dt * self.velocity(x, t, c)
        logits = x.view(n_samples, self.horizon, self.num_skills)
        # Keep slot 0 deterministic; sample diverse temperature modes on remaining slots for Noise-Steer MPC!
        plans = logits.argmax(dim=-1)
        if n_samples > 2:
            probs = F.softmax(logits[1:] / 0.95, dim=-1)
            sampled = torch.multinomial(probs.reshape(-1, self.num_skills), 1).view(-1, self.horizon)
            plans[1:] = sampled
        return plans


# ---------------------------------------------------------------------------
# Unified World-Model / WAM Architecture (Distinct per Model Spec)
# ---------------------------------------------------------------------------


class SolidWorldActionModel(nn.Module):
    def __init__(
        self,
        spec: Dict[str, Any],
        in_feat_dim: Optional[int],
        cond_text_dim: int = 0,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.key = spec["key"]
        self.cond_mode = spec["cond"]
        self.is_wam = bool(spec["is_wam"])
        self.flow_steps = int(spec["flow_steps"])
        self.uses_pretrained = in_feat_dim is not None
        self.latent_dim = 256 if (self.is_wam or self.uses_pretrained) else 192
        self.use_proprio = self.key != "jam_small_wam"  # JAM-Small is strictly vision+SigLIP (zero proprio!)

        if self.uses_pretrained:
            assert in_feat_dim is not None
            self.vis_proj = nn.Sequential(
                nn.Linear(in_feat_dim, 384),
                nn.LayerNorm(384),
                nn.GELU(),
                nn.Linear(384, self.latent_dim),
            )
            self.raw_skip = nn.Linear(in_feat_dim, self.latent_dim, bias=False)
            self.scratch_enc = None
        else:
            self.vis_proj = None
            self.raw_skip = None
            if spec["backbone"] == "scratch_res":
                self.scratch_enc = MultiScaleResDualEncoder(latent_dim=self.latent_dim)
            else:
                self.scratch_enc = StandardDualEncoder(
                    latent_dim=self.latent_dim,
                    keypoint_mode=(spec["backbone"] == "scratch_kp"),
                )

        self.pr_proj = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, self.latent_dim))
        self.text_proj = nn.Sequential(nn.Linear(cond_text_dim, 256), nn.GELU(), nn.Linear(256, self.latent_dim)) if cond_text_dim > 0 else None

        self.skill_emb = nn.Embedding(NUM_SKILLS, 64)
        self.predictor = nn.Sequential(
            nn.Linear(self.latent_dim + 64, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 384),
            nn.GELU(),
            nn.Linear(384, self.latent_dim),
        )
        self.bwd_predictor = nn.Sequential(
            nn.Linear(self.latent_dim + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, self.latent_dim),
        )
        # 8KB recurrent memory cell for PR #4 WAE-JEPA (action-free observation summary)
        self.mem_gru = nn.GRUCell(self.latent_dim, 128) if self.key == "wae_jepa_mem_steer" else None
        self.mem_fuse = nn.Linear(128, self.latent_dim) if self.key == "wae_jepa_mem_steer" else None

        self.jam_head = nn.Sequential(nn.Linear(self.latent_dim + 64, 128), nn.GELU(), nn.Linear(128, 1))
        self.idm_head = nn.Sequential(nn.Linear(self.latent_dim * 2, 256), nn.GELU(), nn.Linear(256, NUM_SKILLS))
        # Self-supervised Quasimetric Time-to-Goal Value V(z, z_g) in [0, 1] (~ 0.82^d, 0 for unreachable)
        self.goal_val_head = nn.Sequential(nn.Linear(self.latent_dim * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 1))
        self.prior_head = nn.Sequential(nn.Linear(self.latent_dim * 2, 256), nn.GELU(), nn.Linear(256, NUM_SKILLS))
        self.q_head = nn.Sequential(nn.Linear(self.latent_dim * 2, 256), nn.GELU(), nn.Linear(256, NUM_SKILLS))

        self.flow_gen = FlowActionPlanGenerator(self.latent_dim * 2, PLAN_H, NUM_SKILLS) if self.is_wam else None
        self.ema_enc: Optional[nn.Module] = None

    def init_ema(self) -> None:
        if self.key in ("lewam_dinov2_steer", "lewam_scratch_steer", "latentlab_hacali_wm", "jam_small_wam"):
            src = self.vis_proj if self.uses_pretrained else self.scratch_enc
            assert src is not None
            self.ema_enc = copy.deepcopy(src).eval()
            for p in self.ema_enc.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update_ema(self, decay: float = 0.992) -> None:
        if self.ema_enc is None:
            return
        src = self.vis_proj if self.uses_pretrained else self.scratch_enc
        assert src is not None
        for pe, ps in zip(self.ema_enc.parameters(), src.parameters()):
            pe.data.mul_(decay).add_(ps.data, alpha=1.0 - decay)

    def encode_split(
        self,
        av: Optional[torch.Tensor],
        wr: Optional[torch.Tensor],
        pr: torch.Tensor,
        feat: Optional[torch.Tensor] = None,
        use_ema: bool = False,
        pr_drop: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.uses_pretrained:
            assert feat is not None and self.vis_proj is not None and self.raw_skip is not None
            proj_mod = self.ema_enc if (use_ema and self.ema_enc is not None) else self.vis_proj
            z_vis = proj_mod(feat) + 0.65 * self.raw_skip(feat)
        else:
            assert av is not None and wr is not None and self.scratch_enc is not None
            enc_mod = self.ema_enc if (use_ema and self.ema_enc is not None) else self.scratch_enc
            z_vis = enc_mod(av, wr)

        if self.key == "tdmpc2_simnorm_mppi":
            z_vis = F.softmax(z_vis.view(z_vis.shape[0], -1, 8), dim=-1).view(z_vis.shape[0], -1)

        if not self.use_proprio:
            return z_vis, z_vis

        if pr_drop > 0.0 and self.training:
            mask = (torch.rand(pr.shape[0], 1, device=pr.device) > pr_drop).float()
        else:
            mask = torch.ones(pr.shape[0], 1, device=pr.device)
        z_ctrl = z_vis + 0.25 * mask * self.pr_proj(pr)
        if self.key == "tdmpc2_simnorm_mppi":
            z_ctrl = F.softmax(z_ctrl.view(z_ctrl.shape[0], -1, 8), dim=-1).view(z_ctrl.shape[0], -1)
        return z_vis, z_ctrl

    def goal_embed(self, z_goal_vis: torch.Tensor, text_vec: Optional[torch.Tensor]) -> torch.Tensor:
        if self.cond_mode == "vision_goal" or self.text_proj is None or text_vec is None:
            return z_goal_vis
        return 0.60 * z_goal_vis + 0.40 * self.text_proj(text_vec)

    def predict_next(self, z: torch.Tensor, skill_id: torch.Tensor) -> torch.Tensor:
        z_next = z + self.predictor(torch.cat([z, self.skill_emb(skill_id)], dim=-1))
        if self.key == "tdmpc2_simnorm_mppi":
            z_next = F.softmax(z_next.view(z_next.shape[0], -1, 8), dim=-1).view(z_next.shape[0], -1)
        return z_next

    @torch.no_grad()
    def plan_skill(
        self,
        z0: torch.Tensor,
        z_goal_vis: torch.Tensor,
        text_vec: Optional[torch.Tensor],
        n_rollouts: int = 64,
        horizon: int = PLAN_H,
        penalized_skills: Optional[Dict[int, float]] = None,
        mem_h: Optional[torch.Tensor] = None,
    ) -> Tuple[int, Optional[torch.Tensor]]:
        if self.mem_gru is not None and self.mem_fuse is not None:
            if mem_h is None:
                mem_h = torch.zeros(1, 128, device=z0.device)
            mem_h = self.mem_gru(z0, mem_h)
            z0_eff = z0 + 0.25 * self.mem_fuse(mem_h)
        else:
            z0_eff = z0

        z_g = self.goal_embed(z_goal_vis, text_vec)
        cond = torch.cat([z0_eff, z_g], dim=-1)
        prior_logits = self.prior_head(cond).squeeze(0)
        if penalized_skills:
            for sk, pen in penalized_skills.items():
                prior_logits[sk] = prior_logits[sk] - float(pen)

        # K=1: No lookahead — direct flow 1-shot or prior argmax
        if n_rollouts <= 1:
            if self.is_wam and self.flow_gen is not None:
                p1 = self.flow_gen.sample_plans(cond, n_samples=1, n_steps=self.flow_steps, noise_scale=0.0)
                sk0 = int(p1[0, 0].item())
                if penalized_skills and sk0 in penalized_skills and penalized_skills[sk0] >= 1.5:
                    return int(torch.argmax(prior_logits).item()), mem_h
                return sk0, mem_h
            return int(torch.argmax(prior_logits).item()), mem_h

        # Generate K candidate H-step plans according to each architecture's true planner!
        if self.is_wam and self.flow_gen is not None:
            # Hybrid Flow-Prior + Model-Based Noise-Steer MPC (core LeWAM / JAM / GramReg-WAM / WAE planner!)
            n_flow = max(4, int(0.55 * n_rollouts))
            flow_plans = self.flow_gen.sample_plans(cond, n_samples=n_flow, n_steps=self.flow_steps, noise_scale=1.15)
            n_exp = n_rollouts - n_flow
            if n_exp > 0:
                a0_exp = torch.arange(NUM_SKILLS, device=z0.device).repeat((n_exp + NUM_SKILLS - 1) // NUM_SKILLS)[:n_exp]
                rest_exp = torch.randint(0, NUM_SKILLS, (n_exp, horizon - 1), device=z0.device)
                exp_plans = torch.cat([a0_exp[:, None], rest_exp], dim=1)
                seqs = torch.cat([flow_plans, exp_plans], dim=0)
            else:
                seqs = flow_plans
            # Elite steering refinement round for K >= 16 (LeWAM / JAM / GramReg-WAM)
            if n_rollouts >= 16 and self.key in ("lewam_dinov2_steer", "lewam_scratch_steer", "jam_small_wam", "gramreg_wam_prag"):
                sc_r1 = self._score_plans(z0_eff, z_g, seqs, prior_logits, penalized_skills)
                elites = seqs[torch.topk(sc_r1, k=max(3, n_rollouts // 4)).indices]
                ref_dist = torch.zeros(horizon, NUM_SKILLS, device=z0.device)
                for h in range(horizon):
                    counts = torch.bincount(elites[:, h], minlength=NUM_SKILLS).float() + 0.25
                    ref_dist[h] = counts / counts.sum()
                steered = torch.multinomial(ref_dist, num_samples=n_rollouts, replacement=True).t()
                steered[: elites.shape[0]] = elites
                seqs = steered
        elif self.key == "dino_wm_cem":
            # 2-round iterative CEM over discrete skill distributions
            dist = F.softmax(prior_logits, dim=-1).unsqueeze(0).expand(horizon, -1).clone()
            dist[1:] = 1.0 / float(NUM_SKILLS)
            seqs = torch.multinomial(dist, num_samples=n_rollouts, replacement=True).t()
            # Ensure all 8 initial skills covered in round 1
            seqs[: min(NUM_SKILLS, n_rollouts), 0] = torch.arange(min(NUM_SKILLS, n_rollouts), device=z0.device)
            scores_r1 = self._score_plans(z0_eff, z_g, seqs, prior_logits, penalized_skills)
            elites = seqs[torch.topk(scores_r1, k=max(2, n_rollouts // 4)).indices]
            new_dist = torch.zeros_like(dist)
            for h in range(horizon):
                counts = torch.bincount(elites[:, h], minlength=NUM_SKILLS).float() + 0.35
                new_dist[h] = counts / counts.sum()
            seqs = torch.multinomial(new_dist, num_samples=n_rollouts, replacement=True).t()
            seqs[: elites.shape[0]] = elites
        elif self.key == "tdmpc2_simnorm_mppi":
            q_vals = self.q_head(cond).squeeze(0)
            probs = F.softmax((prior_logits + 0.6 * q_vals) / 1.1, dim=-1)
            a0 = torch.multinomial(probs, num_samples=n_rollouts, replacement=True)
            rest = torch.randint(0, NUM_SKILLS, (n_rollouts, horizon - 1), device=z0.device)
            seqs = torch.cat([a0[:, None], rest], dim=1)
        elif self.key == "intact_zero_tangent":
            # Local 1-step steering around direct tangent prior
            probs = F.softmax(prior_logits / 0.8, dim=-1)
            a0 = torch.multinomial(probs, num_samples=n_rollouts, replacement=True)
            rest = torch.randint(0, NUM_SKILLS, (n_rollouts, horizon - 1), device=z0.device)
            seqs = torch.cat([a0[:, None], rest], dim=1)
        else:
            # Standard Shooting CEM (V-JEPA 2-AC, LeWM, GramReg-LeWM, LatentLab, Qwen+JEV, Vanilla)
            probs = F.softmax(prior_logits / 1.25, dim=-1)
            n_cov = min(NUM_SKILLS, n_rollouts)
            n_rem = n_rollouts - n_cov
            if n_rem > 0:
                a0 = torch.cat([torch.arange(n_cov, device=z0.device), torch.multinomial(probs, num_samples=n_rem, replacement=True)])
            else:
                a0 = torch.arange(n_cov, device=z0.device)
            rest = torch.randint(0, NUM_SKILLS, (n_rollouts, horizon - 1), device=z0.device)
            seqs = torch.cat([a0[:, None], rest], dim=1)

        total_score = self._score_plans(z0_eff, z_g, seqs, prior_logits, penalized_skills)
        best_idx = int(torch.argmax(total_score).item())
        return int(seqs[best_idx, 0].item()), mem_h

    def _score_plans(
        self,
        z0: torch.Tensor,
        z_g: torch.Tensor,
        seqs: torch.Tensor,
        prior_logits: torch.Tensor,
        penalized_skills: Optional[Dict[int, float]],
    ) -> torch.Tensor:
        k_n, horizon = seqs.shape
        z = z0.expand(k_n, -1)
        z_g_exp = z_g.expand(k_n, -1)
        jam_pen_total = torch.zeros(k_n, device=z0.device)
        best_val = torch.full((k_n,), -10.0, device=z0.device)
        val_sum = torch.zeros(k_n, device=z0.device)
        jam_w = 5.0 if self.key == "latentlab_hacali_wm" else 3.2

        # All world models plan over the exact same locked horizon H=4!
        # Discounted best_val (0.88^h) prevents late-step hallucination exploitation while rewarding true reachability.
        for h in range(horizon):
            a_h = seqs[:, h]
            se = self.skill_emb(a_h)
            z_next = self.predict_next(z, a_h)
            q_val = torch.sigmoid(self.goal_val_head(torch.cat([z_next, z_g_exp], dim=-1)).squeeze(-1))
            goal_sim = F.cosine_similarity(z_next, z_g_exp, dim=-1)
            jam_p = torch.sigmoid(self.jam_head(torch.cat([z, se], dim=-1)).squeeze(-1))
            step_reach = (0.88**h) * (1.60 * q_val + 0.55 * goal_sim)
            best_val = torch.maximum(best_val, step_reach)
            val_sum = val_sum + (0.85**h) * step_reach
            jam_pen_total = jam_pen_total + (0.95**h) * jam_w * jam_p
            z = z_next

        a0 = seqs[:, 0]
        score = 1.35 * best_val + 0.40 * val_sum - jam_pen_total + 0.28 * F.log_softmax(prior_logits, dim=-1)[a0]
        if penalized_skills:
            for sk, pen in penalized_skills.items():
                score = score - float(pen) * (a0 == sk).float()
        return score


# ---------------------------------------------------------------------------
# Distinct Reactive Baseline Policies (Flow-Diffusion / DDPM / ACT-CVAE / MLP / IQL)
# ---------------------------------------------------------------------------


class DistinctReactivePolicy(nn.Module):
    def __init__(self, spec: Dict[str, Any], in_feat_dim: Optional[int], cond_text_dim: int = 0) -> None:
        super().__init__()
        self.key = spec["key"]
        self.cond_mode = spec["cond"]
        self.uses_pretrained = in_feat_dim is not None
        self.latent_dim = 192
        if self.uses_pretrained:
            assert in_feat_dim is not None
            self.vis_proj = nn.Sequential(nn.Linear(in_feat_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 192))
            self.raw_skip = nn.Linear(in_feat_dim, 192, bias=False)
            self.scratch_enc = None
        else:
            self.vis_proj = None
            self.raw_skip = None
            self.scratch_enc = StandardDualEncoder(latent_dim=192)
        self.pr_proj = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 192))
        self.text_proj = nn.Sequential(nn.Linear(cond_text_dim, 192), nn.GELU(), nn.Linear(192, 192)) if cond_text_dim > 0 else None

        # Architecture-specific policy heads!
        if self.key == "flow_diffusion_bc":
            self.flow_head = FlowActionPlanGenerator(384, PLAN_H, NUM_SKILLS)
        elif self.key == "dp_ddpm_bc":
            self.ddpm_net = nn.Sequential(
                nn.Linear(PLAN_H * NUM_SKILLS + 384 + 16, 320),
                nn.LayerNorm(320),
                nn.GELU(),
                nn.Linear(320, 320),
                nn.GELU(),
                nn.Linear(320, PLAN_H * NUM_SKILLS),
            )
            self.t_emb = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 16))
            steps = 10
            betas = torch.linspace(0.02, 0.25, steps)
            alphas = 1.0 - betas
            self.register_buffer("alphas", alphas)
            self.register_buffer("alpha_bar", torch.cumprod(alphas, dim=0))
        elif self.key == "act_cvae_bc":
            self.cvae_enc = nn.Sequential(nn.Linear(384 + PLAN_H * NUM_SKILLS, 256), nn.GELU(), nn.Linear(256, 64))
            self.cvae_dec = nn.Sequential(nn.Linear(384 + 32, 256), nn.GELU(), nn.Linear(256, PLAN_H * NUM_SKILLS))
        else:
            self.head = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Linear(256, NUM_SKILLS))
            self.v_head = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 1))
            self.q_head = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, NUM_SKILLS))

    def encode_split(
        self,
        av: Optional[torch.Tensor],
        wr: Optional[torch.Tensor],
        pr: torch.Tensor,
        feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.uses_pretrained:
            assert feat is not None and self.vis_proj is not None and self.raw_skip is not None
            z_vis = self.vis_proj(feat) + 0.60 * self.raw_skip(feat)
        else:
            assert av is not None and wr is not None and self.scratch_enc is not None
            z_vis = self.scratch_enc(av, wr)
        z_ctrl = z_vis + 0.15 * self.pr_proj(pr)
        return z_vis, z_ctrl

    def _cond(self, z: torch.Tensor, zg: torch.Tensor, text_vec: Optional[torch.Tensor]) -> torch.Tensor:
        g = zg if (self.cond_mode == "vision_goal" or self.text_proj is None or text_vec is None) else (0.55 * zg + 0.45 * self.text_proj(text_vec))
        return torch.cat([z, g], dim=-1)

    @torch.no_grad()
    def act(self, z: torch.Tensor, zg: torch.Tensor, text_vec: Optional[torch.Tensor]) -> int:
        c = self._cond(z, zg, text_vec)
        if self.key == "flow_diffusion_bc":
            plan = self.flow_head.sample_plans(c, n_samples=1, n_steps=8, noise_scale=0.0)
            return int(plan[0, 0].item())
        if self.key == "dp_ddpm_bc":
            x = torch.zeros(1, PLAN_H * NUM_SKILLS, device=c.device)
            for s in reversed(range(10)):
                ab = self.alpha_bar[s]
                al = self.alphas[s]
                t_in = torch.full((1, 1), float(s + 1) / 10.0, device=c.device)
                eps_hat = self.ddpm_net(torch.cat([x, c, self.t_emb(t_in)], dim=-1))
                x = (x - (1.0 - al) / torch.sqrt(1.0 - ab + 1e-6) * eps_hat) / torch.sqrt(al)
            return int(x.view(PLAN_H, NUM_SKILLS)[0].argmax().item())
        if self.key == "act_cvae_bc":
            z_style = torch.zeros(1, 32, device=c.device)
            logits = self.cvae_dec(torch.cat([c, z_style], dim=-1)).view(PLAN_H, NUM_SKILLS)
            return int(logits[0].argmax().item())
        if self.key == "iql_offline_rl":
            logits = self.head(c) + 0.35 * self.q_head(c)
            return int(logits[0].argmax().item())
        return int(self.head(c)[0].argmax().item())


def _img_to_t(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0


# ---------------------------------------------------------------------------
# Multi-Step Trajectory Indexer (for H=1..3 Unrolling + HER Goal Relabeling)
# ---------------------------------------------------------------------------


def _build_trajectory_windows(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Build train trajectory windows + strictly held-out multi-horizon H=1..4 rollout evaluation split."""
    starts = data["traj_start"]
    lens = data["traj_len"]
    tks = data["traj_tk"]
    demos = data["traj_demo"]
    sks = data["tr_sk"]

    # Hold out 6 diverse trajectories per task (3 demos + 3 play = 36 trajectories) strictly for H=1..4 R^2!
    per_task_demo_cnt = [0] * NUM_TASKS
    per_task_play_cnt = [0] * NUM_TASKS
    val_traj_ids = set()
    for t_id, (tk, dm) in enumerate(zip(tks, demos)):
        t_i = int(tk)
        if int(dm) == 1:
            per_task_demo_cnt[t_i] += 1
            if per_task_demo_cnt[t_i] > 21:
                val_traj_ids.add(t_id)
        else:
            per_task_play_cnt[t_i] += 1
            if per_task_play_cnt[t_i] > 21:
                val_traj_ids.add(t_id)

    w_idx0, w_idx1, w_idx2, w_idx3 = [], [], [], []
    w_her_goal, w_dist, w_a_seq, w_tk, w_demo, w_valid2, w_valid3 = [], [], [], [], [], [], []
    val_h_samples: List[List[Tuple[int, List[int], int, int]]] = [[] for _ in range(4)]
    tr_frame_mask = np.ones(len(sks), dtype=bool)

    for traj_id, (s, ln, tk, dm) in enumerate(zip(starts, lens, tks, demos)):
        s, ln = int(s), int(ln)
        if traj_id in val_traj_ids:
            tr_frame_mask[s : s + ln] = False
            # Multi-offset held-out rollouts for every horizon H=1..4 -> spans full physical state variance!
            for h_idx in range(4):
                h_steps = h_idx + 1
                for off in range(0, max(0, ln - h_steps + 1)):
                    a_sub = [int(sks[s + off + k]) for k in range(h_steps)]
                    end_frame = s + off + h_steps - 1  # tr_ph2[end_frame] is state after h_steps actions!
                    val_h_samples[h_idx].append((s + off, a_sub, end_frame, int(tk)))
            continue
        for off in range(ln):
            i0 = s + off
            i1 = min(s + ln - 1, i0 + 1)
            i2 = min(s + ln - 1, i0 + 2)
            i3 = min(s + ln - 1, i0 + 3)
            g_idx = s + ln - 1
            dist_to_g = max(0, (ln - 1) - off)  # 0 at last step, 1..5 earlier
            a_seq = [int(sks[min(s + ln - 1, i0 + h)]) for h in range(PLAN_H)]
            w_idx0.append(i0)
            w_idx1.append(i1)
            w_idx2.append(i2)
            w_idx3.append(i3)
            w_her_goal.append(g_idx)
            w_dist.append(dist_to_g)
            w_a_seq.append(a_seq)
            w_tk.append(int(tk))
            w_demo.append(int(dm))
            w_valid2.append(1.0 if (off + 1 < ln) else 0.0)
            w_valid3.append(1.0 if (off + 2 < ln) else 0.0)

    return {
        "i0": np.asarray(w_idx0, dtype=np.int64),
        "i1": np.asarray(w_idx1, dtype=np.int64),
        "i2": np.asarray(w_idx2, dtype=np.int64),
        "i3": np.asarray(w_idx3, dtype=np.int64),
        "g_her": np.asarray(w_her_goal, dtype=np.int64),
        "dist_g": np.asarray(w_dist, dtype=np.float32),
        "a_seq": np.asarray(w_a_seq, dtype=np.int64),
        "tk": np.asarray(w_tk, dtype=np.int64),
        "demo": np.asarray(w_demo, dtype=np.int64),
        "v2": np.asarray(w_valid2, dtype=np.float32),
        "v3": np.asarray(w_valid3, dtype=np.float32),
        "tr_frame_mask": tr_frame_mask,
        "val_h_samples": val_h_samples,
    }


def _train_and_eval_one(
    spec: Dict[str, Any],
    seed: int,
    data: Dict[str, np.ndarray],
    windows: Dict[str, np.ndarray],
    anchors: Dict[str, np.ndarray],
    feat_cache: Dict[str, Dict[str, np.ndarray]],
    bank: FrozenBackboneBank,
    mj_client: MJEvalClient,
    device: torch.device,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mk, bb, cond, is_wm = spec["key"], spec["backbone"], spec["cond"], bool(spec["is_wm"])
    uses_pt = bb in ("dinov3_siglip", "dinov2", "vjepa2", "qwen35")

    if cond == "vision_siglip":
        task_text_bank = torch.from_numpy(anchors["sig_task"]).to(device)
        cond_text_dim = int(task_text_bank.shape[-1])
    elif cond == "vision_qwen":
        task_text_bank = torch.from_numpy(anchors["q_task"]).to(device)
        cond_text_dim = int(task_text_bank.shape[-1])
    else:
        task_text_bank, cond_text_dim = None, 0

    tr_pr = torch.from_numpy(data["tr_pr"]).to(device)
    tr_pr2 = torch.from_numpy(data["tr_pr2"]).to(device)
    tr_sk = torch.from_numpy(data["tr_sk"]).to(device)
    tr_rw = torch.from_numpy(data["tr_rw"]).to(device)
    tr_jam = torch.from_numpy(data["tr_jam"]).float().to(device)

    w_i0 = torch.from_numpy(windows["i0"]).to(device)
    w_i1 = torch.from_numpy(windows["i1"]).to(device)
    w_i2 = torch.from_numpy(windows["i2"]).to(device)
    w_gher = torch.from_numpy(windows["g_her"]).to(device)
    w_dist = torch.from_numpy(windows["dist_g"]).to(device)
    w_aseq = torch.from_numpy(windows["a_seq"]).to(device)
    w_tk = torch.from_numpy(windows["tk"]).to(device)
    w_demo = torch.from_numpy(windows["demo"]).to(device)
    w_v2 = torch.from_numpy(windows["v2"]).to(device)
    w_v3 = torch.from_numpy(windows["v3"]).to(device)
    demo_pool = torch.nonzero(w_demo == 1, as_tuple=False).squeeze(-1)

    if uses_pt:
        tr_f1 = torch.from_numpy(feat_cache[bb]["tr1"]).to(device)
        tr_f2 = torch.from_numpy(feat_cache[bb]["tr2"]).to(device)
        in_fdim: Optional[int] = int(tr_f1.shape[-1])
        tr_av_t = tr_wr_t = tr_av2_t = tr_wr2_t = None
    else:
        tr_f1 = tr_f2 = None
        in_fdim = None
        tr_av_t = _img_to_t(data["tr_av"], device)
        tr_wr_t = _img_to_t(data["tr_wr"], device)
        tr_av2_t = _img_to_t(data["tr_av2"], device)
        tr_wr2_t = _img_to_t(data["tr_wr2"], device)

    model: nn.Module = (
        SolidWorldActionModel(spec, in_fdim, cond_text_dim).to(device)
        if is_wm
        else DistinctReactivePolicy(spec, in_fdim, cond_text_dim).to(device)
    )
    if isinstance(model, SolidWorldActionModel):
        model.init_ema()

    lr = 1.2e-3 if not uses_pt else 6e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    n_updates, bs = 840, 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=lr * 0.08)
    n_win = int(w_i0.shape[0])

    def _enc_obs(idx_t: torch.Tensor, next_frame: bool = False, use_ema: bool = False, pr_drop: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        pr_b = tr_pr2[idx_t] if next_frame else tr_pr[idx_t]
        if uses_pt:
            assert tr_f1 is not None and tr_f2 is not None
            f_b = tr_f2[idx_t] if next_frame else tr_f1[idx_t]
            if isinstance(model, SolidWorldActionModel):
                return model.encode_split(None, None, pr_b, f_b, use_ema=use_ema, pr_drop=pr_drop)
            return model.encode_split(None, None, pr_b, f_b)
        assert tr_av_t is not None and tr_wr_t is not None and tr_av2_t is not None and tr_wr2_t is not None
        av_b = tr_av2_t[idx_t] if next_frame else tr_av_t[idx_t]
        wr_b = tr_wr2_t[idx_t] if next_frame else tr_wr_t[idx_t]
        if isinstance(model, SolidWorldActionModel):
            return model.encode_split(av_b, wr_b, pr_b, None, use_ema=use_ema, pr_drop=pr_drop)
        return model.encode_split(av_b, wr_b, pr_b, None)

    model.train()
    for step_u in range(n_updates):
        # World models learn dynamics + HER goals from BOTH demos and unlabeled play;
        # Pure BC policies train strictly on expert demos (is_demo=1)!
        if is_wm or mk == "iql_offline_rl":
            b_idx = torch.randint(0, n_win, (bs,), device=device)
        else:
            b_idx = demo_pool[torch.randint(0, demo_pool.shape[0], (bs,), device=device)]

        i0, i1, i2, gh, dg = w_i0[b_idx], w_i1[b_idx], w_i2[b_idx], w_gher[b_idx], w_dist[b_idx]
        aseq, tk, v2, v3 = w_aseq[b_idx], w_tk[b_idx], w_v2[b_idx], w_v3[b_idx]
        sk0, rw0, jm0 = tr_sk[i0], tr_rw[i0], tr_jam[i0]
        tvec = task_text_bank[tk, 0, :] if task_text_bank is not None else None

        opt.zero_grad(set_to_none=True)
        if is_wm:
            assert isinstance(model, SolidWorldActionModel)
            z_vis0, z0 = _enc_obs(i0, next_frame=False, use_ema=False, pr_drop=0.55)
            with torch.no_grad():
                _, z1_tgt = _enc_obs(i0, next_frame=True, use_ema=True, pr_drop=0.0)
                _, z2_tgt = _enc_obs(i1, next_frame=True, use_ema=True, pr_drop=0.0)
                _, z3_tgt = _enc_obs(i2, next_frame=True, use_ema=True, pr_drop=0.0)
                _, zg_vis = _enc_obs(gh, next_frame=True, use_ema=True, pr_drop=0.0)
            zg = model.goal_embed(zg_vis, tvec)

            unroll_h = int(spec["unroll_h"])
            if mk == "wae_jepa_mem_steer":
                # PR #4 WAE-JEPA: strictly 0-Reg, 0-EMA, Action-First warmup (first 15%) + bidir cosine + strong IDM!
                _, z1_live = _enc_obs(i0, next_frame=True, use_ema=False, pr_drop=0.55)
                z1_pred = model.predict_next(z0, sk0)
                z0_bwd = z1_live + model.bwd_predictor(torch.cat([z1_live, model.skill_emb(sk0)], dim=-1))
                l_fwd = (1.0 - F.cosine_similarity(z1_pred, z1_live.detach(), dim=-1)).mean()
                l_bwd = (1.0 - F.cosine_similarity(z0_bwd, z0.detach(), dim=-1)).mean()
                z2_pred = model.predict_next(z1_pred, aseq[:, 1])
                l_h2 = ((1.0 - F.cosine_similarity(z2_pred, z2_tgt.detach(), dim=-1)) * v2).mean()
                l_pred = (l_fwd + 0.5 * l_bwd + 0.6 * l_h2) if step_u >= int(0.15 * n_updates) else torch.tensor(0.0, device=device)
                l_reg = torch.tensor(0.0, device=device)
            else:
                z1_pred = model.predict_next(z0, sk0)
                l_pred = F.smooth_l1_loss(z1_pred, z1_tgt)
                if unroll_h >= 2:
                    z2_pred = model.predict_next(z1_pred, aseq[:, 1])
                    l_pred = l_pred + 0.70 * (F.smooth_l1_loss(z2_pred, z2_tgt, reduction="none").mean(dim=-1) * v2).mean()
                if unroll_h >= 3:
                    z3_pred = model.predict_next(z2_pred, aseq[:, 2])
                    l_pred = l_pred + 0.50 * (F.smooth_l1_loss(z3_pred, z3_tgt, reduction="none").mean(dim=-1) * v3).mean()
                if mk in ("lewam_dinov2_steer", "lewam_scratch_steer"):
                    # Authentic LeWAM 4-Mode Bidirectional JEPA consistency (forward + backward dynamics!)
                    z0_bwd = z1_tgt + model.bwd_predictor(torch.cat([z1_tgt, model.skill_emb(sk0)], dim=-1))
                    l_pred = l_pred + 0.45 * F.smooth_l1_loss(z0_bwd, z0.detach())

                if mk in ("gramreg_wam_prag", "gramreg_lewm_cem"):
                    a_oh = F.one_hot(sk0, num_classes=NUM_SKILLS).float()
                    l_reg = 0.16 * controllability_kalman_gramreg_loss(z0, a_oh, z1_pred) + 0.05 * epps_pulley_sigreg(z_vis0)
                elif mk == "jam_small_wam":
                    # Dual VISReg (variance + covariance decorrelation + isotropy)
                    zc = z_vis0 - z_vis0.mean(dim=0, keepdim=True)
                    std_loss = F.relu(1.0 - torch.sqrt(zc.var(dim=0) + 1e-4)).mean()
                    cov = (zc.T @ zc) / max(1, bs - 1)
                    off_diag = cov - torch.diag(torch.diag(cov))
                    l_reg = 0.12 * std_loss + 0.04 * (off_diag**2).mean() + 0.06 * epps_pulley_sigreg(z_vis0)
                elif mk == "vanilla_jepa_cem":
                    l_reg = torch.tensor(0.0, device=device)
                else:
                    l_reg = 0.10 * epps_pulley_sigreg(z_vis0)

            # Self-supervised Quasimetric Time-to-Goal Value V(z, z_g) = 0.80^d (positive) vs 0.0 (shuffled neg)
            se0 = model.skill_emb(sk0)
            v_pos_tgt = torch.pow(0.80, dg)
            v_next_tgt = torch.pow(0.80, torch.clamp(dg - 1.0, min=0.0))
            zg_neg = zg[torch.randperm(bs, device=device)]
            v_pos_pred = torch.sigmoid(model.goal_val_head(torch.cat([z0, zg], dim=-1)).squeeze(-1))
            v_next_pred = torch.sigmoid(model.goal_val_head(torch.cat([z1_pred, zg], dim=-1)).squeeze(-1))
            v_neg_pred = torch.sigmoid(model.goal_val_head(torch.cat([z0, zg_neg], dim=-1)).squeeze(-1))
            l_qval = F.mse_loss(v_pos_pred, v_pos_tgt) + F.mse_loss(v_next_pred, v_next_tgt) + 0.65 * F.mse_loss(v_neg_pred, torch.zeros_like(v_neg_pred))

            l_jam = F.binary_cross_entropy_with_logits(model.jam_head(torch.cat([z0, se0], dim=-1)).squeeze(-1), jm0)
            l_idm = F.cross_entropy(model.idm_head(torch.cat([z0, z1_tgt], dim=-1)), sk0)

            cond_vec = torch.cat([z0, zg], dim=-1)
            l_prior = F.cross_entropy(model.prior_head(cond_vec), sk0)
            l_q = F.mse_loss(model.q_head(cond_vec).gather(1, sk0[:, None]).squeeze(-1), rw0) if mk == "tdmpc2_simnorm_mppi" else torch.tensor(0.0, device=device)

            if model.is_wam and model.flow_gen is not None:
                # Stabilize scratch encoder first (25% warmup) before backpropping Flow into latent
                flow_cond = cond_vec.detach() if (not uses_pt and step_u < int(0.25 * n_updates)) else cond_vec
                l_flow = model.flow_gen.flow_loss(aseq, flow_cond)
            else:
                l_flow = torch.tensor(0.0, device=device)

            w_idm = 0.90 if mk == "wae_jepa_mem_steer" else (0.45 if mk in ("latentlab_hacali_wm", "gramreg_wam_prag", "gramreg_lewm_cem") else 0.20)
            w_jam = 1.00 if mk == "latentlab_hacali_wm" else 0.65
            loss = l_pred + l_reg + 1.15 * l_qval + w_jam * l_jam + w_idm * l_idm + 0.65 * l_prior + 1.00 * l_flow + 0.35 * l_q
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            model.update_ema(0.992)
        else:
            assert isinstance(model, DistinctReactivePolicy)
            _, z0 = _enc_obs(i0, next_frame=False)
            with torch.no_grad():
                _, zg_vis = _enc_obs(gh, next_frame=True)
            c = model._cond(z0, zg_vis, tvec)

            if mk == "flow_diffusion_bc":
                loss = model.flow_head.flow_loss(aseq, c)
            elif mk == "dp_ddpm_bc":
                x1 = F.one_hot(aseq, num_classes=NUM_SKILLS).float().reshape(bs, -1) * 2.0 - 0.25
                t_i = torch.randint(0, 10, (bs,), device=device)
                ab = model.alpha_bar[t_i][:, None]
                eps = torch.randn_like(x1)
                x_noisy = torch.sqrt(ab) * x1 + torch.sqrt(1.0 - ab) * eps
                t_in = (t_i.float() + 1.0)[:, None] / 10.0
                eps_pred = model.ddpm_net(torch.cat([x_noisy, c, model.t_emb(t_in)], dim=-1))
                loss = F.mse_loss(eps_pred, eps)
            elif mk == "act_cvae_bc":
                a_oh = F.one_hot(aseq, num_classes=NUM_SKILLS).float().reshape(bs, -1)
                mu_lv = model.cvae_enc(torch.cat([c, a_oh], dim=-1))
                mu, lv = mu_lv[:, :32], mu_lv[:, 32:].clamp(-4.0, 2.0)
                z_st = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
                logits = model.cvae_dec(torch.cat([c, z_st], dim=-1)).view(bs, PLAN_H, NUM_SKILLS)
                l_rec = F.cross_entropy(logits.reshape(-1, NUM_SKILLS), aseq.reshape(-1))
                l_kl = -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).mean()
                loss = l_rec + 0.05 * l_kl
            elif mk == "iql_offline_rl":
                v = model.v_head(c).squeeze(-1)
                q_a = model.q_head(c).gather(1, sk0[:, None]).squeeze(-1)
                diff = q_a.detach() - v
                l_v = (torch.where(diff > 0, 0.70, 0.30) * (diff**2)).mean()
                l_q = F.mse_loss(q_a, rw0)
                adv = torch.exp(torch.clamp(q_a.detach() - v.detach(), -2.0, 2.0))
                loss = l_v + l_q + (F.cross_entropy(model.head(c), sk0, reduction="none") * adv).mean()
            else:
                # Deterministic MLP-BC
                loss = F.cross_entropy(model.head(c), sk0)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        sched.step()

    model.eval()

    @torch.no_grad()
    def _enc_vis_and_ctrl(key_prefix: str, av: np.ndarray, wr: np.ndarray, pr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pr_t = torch.from_numpy(pr).to(device)
        if uses_pt:
            zv, zc = model.encode_split(None, None, pr_t, torch.from_numpy(feat_cache[bb][key_prefix]).to(device))
        else:
            zv, zc = model.encode_split(_img_to_t(av, device), _img_to_t(wr, device), pr_t, None)
        return zv.cpu().numpy(), zc.cpu().numpy()

    # -----------------------------------------------------------------------
    # 1) Proprio-Free Platonic Semantic Geometry (Isola arXiv:2405.07987)
    # -----------------------------------------------------------------------
    zv_cw, _ = _enc_vis_and_ctrl("cw", data["cw_av"], data["cw_wr"], data["cw_pr"])
    cw_hue, cw_lab = data["cw_hue"], data["cw_lab"]
    z_cw_8 = np.stack([zv_cw[cw_hue == h].mean(axis=0) for h in range(8)], axis=0)
    lab_8 = np.stack([cw_lab[cw_hue == h].mean(axis=0) for h in range(8)], axis=0)
    color_lab_mknn = mutual_knn_alignment(z_cw_8, lab_8, k=3) * 100.0
    color_lab_cka = linear_cka(z_cw_8, lab_8) * 100.0
    color_en_mknn = mutual_knn_alignment(z_cw_8, anchors["q_cw"][:, 0, :], k=3) * 100.0
    color_zh_mknn = mutual_knn_alignment(z_cw_8, anchors["q_cw"][:, 1, :], k=3) * 100.0
    color_platonic_pct = float(0.40 * color_lab_mknn + 0.30 * color_lab_cka + 0.15 * color_en_mknn + 0.15 * color_zh_mknn)

    zv_va, _ = _enc_vis_and_ctrl("vp_a", data["vp_av_a"], data["vp_wr_a"], data["vp_pr"])
    zv_vb, _ = _enc_vis_and_ctrl("vp_b", data["vp_av_b"], data["vp_wr_b"], data["vp_pr"])
    zv_ep, _ = _enc_vis_and_ctrl("ep_p", data["ep_av_p"], data["ep_wr_p"], data["ep_pr_p"])
    zv_eu, _ = _enc_vis_and_ctrl("ep_u", data["ep_av_u"], data["ep_wr_u"], data["ep_pr_u"])
    view_mknn = mutual_knn_alignment(zv_va, zv_vb, k=8) * 100.0
    emb_mknn = mutual_knn_alignment(zv_ep, zv_eu, k=8) * 100.0

    zv_sem, _ = _enc_vis_and_ctrl("sem1", data["sem_av"], data["sem_wr"], data["sem_pr"])
    sem_cls, sem_dom = data["sem_cls"], data["sem_dom"]
    ref_en = np.stack([anchors["q_task"][c, 0] for c in sem_cls], axis=0)
    ref_zh = np.stack([anchors["q_task"][c, 2] for c in sem_cls], axis=0)
    ref_fr = np.stack([anchors["q_task"][c, 3] for c in sem_cls], axis=0)
    lang_en_mknn = mutual_knn_alignment(zv_sem, ref_en, k=10) * 100.0
    lang_zh_mknn = mutual_knn_alignment(zv_sem, ref_zh, k=10) * 100.0
    lang_fr_mknn = mutual_knn_alignment(zv_sem, ref_fr, k=10) * 100.0
    cross_lingual_mknn = float((lang_en_mknn + lang_zh_mknn + lang_fr_mknn) / 3.0)

    platonic_sem_vis = float(0.35 * color_platonic_pct + 0.35 * cross_lingual_mknn + 0.15 * view_mknn + 0.15 * emb_mknn)
    sem_cluster = semantic_cluster_metrics(zv_sem, sem_cls, sem_dom)
    sem_probe_pct = sem_cluster["cross_domain_probe_acc"] * 100.0

    pca_export = None
    if seed == 42:
        sem_xy, sem_ev = pca_2d_projection(zv_sem)
        cw_xy, cw_ev = pca_2d_projection(z_cw_8)
        pca_export = {
            "sem_xy": np.round(sem_xy, 4).tolist(),
            "sem_cls": sem_cls.tolist(),
            "sem_dom": sem_dom.tolist(),
            "sem_ev": [round(sem_ev[0], 4), round(sem_ev[1], 4)],
            "cw_xy": np.round(cw_xy, 4).tolist(),
            "cw_ev": [round(cw_ev[0], 4), round(cw_ev[1], 4)],
        }

    # -----------------------------------------------------------------------
    # 2) Multi-Horizon Held-Out Diverse Rollout Physics R^2 Curve (H = 1..4) & P6 Surprise
    # -----------------------------------------------------------------------
    rollout_r2_curve: Optional[List[float]] = None
    rollout_r2_mean: Optional[float] = None
    surprise_auroc_pct: Optional[float] = None
    if is_wm:
        assert isinstance(model, SolidWorldActionModel)
        with torch.no_grad():
            _, zc_tr_all = _enc_vis_and_ctrl("tr1", data["tr_av"], data["tr_wr"], data["tr_pr"])
            _, zc_tr2_all = _enc_vis_and_ctrl("tr2", data["tr_av2"], data["tr_wr2"], data["tr_pr2"])
            tr_mask = windows["tr_frame_mask"]
            tr_tk_np = data["tr_tk"]
            val_h_samples = windows["val_h_samples"]

            curve_h: List[float] = []
            for h_idx in range(4):
                items = val_h_samples[h_idx]
                i0_arr = np.asarray([it[0] for it in items], dtype=np.int64)
                sk_mat = torch.from_numpy(np.asarray([it[1] for it in items], dtype=np.int64)).to(device)
                end_arr = np.asarray([it[2] for it in items], dtype=np.int64)
                tk_arr = np.asarray([it[3] for it in items], dtype=np.int64)

                z_cur = torch.from_numpy(zc_tr_all[i0_arr]).to(device)
                for step_k in range(h_idx + 1):
                    z_cur = model.predict_next(z_cur, sk_mat[:, step_k])
                z_h_np = z_cur.cpu().numpy()
                s_h_true = data["tr_ph2"][end_arr]

                # Also combine train (s_t, s_{t+1}) frames for stable linear probe fitting
                per_t_r2 = []
                for t_i in range(NUM_TASKS):
                    m_tr = tr_mask & (tr_tk_np == t_i)
                    m_ev = tk_arr == t_i
                    if int(m_tr.sum()) >= 20 and int(m_ev.sum()) >= 6:
                        z_probe_tr = np.concatenate([zc_tr_all[m_tr], zc_tr2_all[m_tr]], axis=0)
                        s_probe_tr = np.concatenate([data["tr_ph"][m_tr], data["tr_ph2"][m_tr]], axis=0)
                        r2_t = rollout_state_r2(z_probe_tr, s_probe_tr, z_h_np[m_ev], s_h_true[m_ev], ridge=30.0)
                        per_t_r2.append(r2_t * 100.0)
                curve_h.append(round(float(np.mean(per_t_r2)) if per_t_r2 else 0.0, 2))
            rollout_r2_curve = curve_h
            rollout_r2_mean = float(np.mean(curve_h))

            _, zc_s1 = _enc_vis_and_ctrl("sur1", data["sur_av"], data["sur_wr"], data["sur_pr"])
            _, zc_s2 = _enc_vis_and_ctrl("sur2", data["sur_av2"], data["sur_wr2"], data["sur_pr2"])
            z_s2_hat = model.predict_next(torch.from_numpy(zc_s1).to(device), torch.from_numpy(data["sur_sk"]).to(device))
            surprise_auroc_pct = binary_auroc(torch.norm(z_s2_hat - torch.from_numpy(zc_s2).to(device), dim=-1).cpu().numpy(), data["sur_lbl"]) * 100.0

    # -----------------------------------------------------------------------
    # 3) Real Closed-Loop MuJoCo Evaluation: ID-SR + Zero-Shot GenSR + TTC Scaling Curve
    # -----------------------------------------------------------------------
    _, id_goals_z = _enc_vis_and_ctrl("id_goals", data["id_goals_av"], data["id_goals_wr"], data["id_goals_pr"])
    _, test_goals_z = _enc_vis_and_ctrl("test_goals", data["test_goals_av"], data["test_goals_wr"], data["test_goals_pr"])

    def _run_closed_loop(domain_name: str, n_eps: int, n_rollouts: int) -> Dict[str, float]:
        out_sr: Dict[str, float] = {}
        goals_bank = id_goals_z if domain_name == "train" else test_goals_z
        stride = 3 if domain_name == "train" else 6
        for t_idx, tk in enumerate(TASK_KEYS):
            succ_cnt = 0
            for ep in range(n_eps):
                ep_seed = (3000 + 10 * t_idx + ep) if domain_name == "train" else (4000 + 70 * seed + 10 * t_idx + ep)
                obs = mj_client.reset(tk, seed=ep_seed, ep_idx=ep, domain=domain_name)
                z_goal_t = torch.from_numpy(goals_bank[t_idx * stride + ep : t_idx * stride + ep + 1]).to(device)
                if task_text_bank is not None:
                    if domain_name == "train":
                        lang_slot = 0
                    else:
                        lang_slot = (2 if ep % 2 == 0 else 3) if tk == "platonic_cross_lingual_peg" else 1
                    tvec_eval: Optional[torch.Tensor] = task_text_bank[t_idx, lang_slot : lang_slot + 1, :]
                else:
                    tvec_eval = None

                penalized: Dict[int, float] = {}
                prev_z: Optional[torch.Tensor] = None
                prev_sk: Optional[int] = None
                mem_h: Optional[torch.Tensor] = None

                for _ in range(6):
                    pr_t = torch.from_numpy(obs["pr"][None]).to(device)
                    if uses_pt:
                        f_np = bank.encode_images(bb, obs["av"][None], obs["wr"][None])
                        _, z_t = model.encode_split(None, None, pr_t, torch.from_numpy(f_np).to(device))
                    else:
                        _, z_t = model.encode_split(_img_to_t(obs["av"][None], device), _img_to_t(obs["wr"][None], device), pr_t, None)

                    # Scale-Invariant Online World-Model Dynamics Surprise Detection & Re-Planning
                    if is_wm and n_rollouts > 1 and prev_z is not None and prev_sk is not None:
                        assert isinstance(model, SolidWorldActionModel)
                        with torch.no_grad():
                            z_hat = model.predict_next(prev_z, torch.tensor([prev_sk], device=device))
                            z_norm = float(torch.norm(z_t).item()) + 1e-6
                            rel_err = float(torch.norm(z_hat - z_t).item()) / z_norm
                            rel_move = float(torch.norm(z_t - prev_z).item()) / z_norm
                            if rel_err > 0.16 or rel_move < 0.04:
                                penalized[prev_sk] = penalized.get(prev_sk, 0.0) + 2.8

                    if is_wm:
                        assert isinstance(model, SolidWorldActionModel)
                        sk_pick, mem_h = model.plan_skill(
                            z_t,
                            z_goal_t,
                            tvec_eval,
                            n_rollouts=n_rollouts,
                            horizon=PLAN_H,
                            penalized_skills=penalized,
                            mem_h=mem_h,
                        )
                    else:
                        assert isinstance(model, DistinctReactivePolicy)
                        sk_pick = model.act(z_t, z_goal_t, tvec_eval)

                    prev_z, prev_sk = z_t.detach(), sk_pick
                    res = mj_client.step(tk, sk_pick, domain=domain_name)
                    obs = {"av": res["av"], "wr": res["wr"], "pr": res["pr"]}
                    if res["success"]:
                        succ_cnt += 1
                        break
                    if res["done"]:
                        break
            out_sr[tk] = 100.0 * succ_cnt / float(n_eps)
        return out_sr

    # Full ID-SR (2 eps/task) & Full Zero-Shot GenSR (4 eps/task @ K=64)
    per_task_id = _run_closed_loop("train", n_eps=2, n_rollouts=64 if is_wm else 1)
    per_task_gen = _run_closed_loop("test", n_eps=4, n_rollouts=64 if is_wm else 1)

    # Real Test-Time Compute (TTC) Scaling Curve: K = 1, 8, 32, 64 (reusing K=64 directly!)
    ttc_curve: Dict[str, float] = {}
    gen_sr = float(np.mean([per_task_gen[tk] for tk in TASK_KEYS]))
    if is_wm:
        for k_b in TTC_BUDGETS:
            if k_b == 64:
                ttc_curve["64"] = round(gen_sr, 2)
            else:
                sr_k = _run_closed_loop("test", n_eps=2, n_rollouts=k_b)
                ttc_curve[str(k_b)] = round(float(np.mean([sr_k[tk] for tk in TASK_KEYS])), 2)
    else:
        for k_b in TTC_BUDGETS:
            ttc_curve[str(k_b)] = round(gen_sr, 2)

    id_sr = float(np.mean([per_task_id[tk] for tk in TASK_KEYS]))
    ttc_gain = float(ttc_curve["64"] - ttc_curve["1"]) if is_wm else 0.0

    # Action-First Comprehensive Primary Score (70% Action + 30% Platonic)
    if is_wm and rollout_r2_mean is not None and surprise_auroc_pct is not None:
        action_dyn = 0.65 * rollout_r2_mean + 0.35 * surprise_auroc_pct
    else:
        action_dyn = 0.0

    action_component = 0.40 * gen_sr + 0.15 * id_sr + 0.15 * action_dyn
    platonic_component = 0.15 * platonic_sem_vis + 0.15 * sem_probe_pct
    primary_score = action_component + platonic_component

    vis_shift_sr = float(np.mean([per_task_gen["platonic_color_spectrum"], per_task_gen["platonic_cross_viewpoint"]]))
    sem_causal_sr = float(
        np.mean([
            per_task_gen["platonic_object_transfer"],
            per_task_gen["platonic_cross_lingual_peg"],
            per_task_gen["platonic_cross_embodiment"],
            per_task_gen["platonic_causal_door"],
        ])
    )

    return {
        "key": mk,
        "seed": seed,
        "primary_score": round(primary_score, 2),
        "action_component": round(action_component, 2),
        "platonic_component": round(platonic_component, 2),
        "gen_sr": round(gen_sr, 2),
        "id_sr": round(id_sr, 2),
        "vis_shift_sr": round(vis_shift_sr, 2),
        "sem_causal_sr": round(sem_causal_sr, 2),
        "ttc_gain": round(ttc_gain, 2),
        "ttc_curve": ttc_curve,
        "action_dyn": round(action_dyn, 2),
        "rollout_r2_curve": rollout_r2_curve,
        "rollout_r2_mean": round(rollout_r2_mean, 2) if rollout_r2_mean is not None else None,
        "surprise_auroc_pct": round(surprise_auroc_pct, 2) if surprise_auroc_pct is not None else None,
        "platonic_sem_vis": round(platonic_sem_vis, 2),
        "color_platonic": round(color_platonic_pct, 2),
        "view_mknn": round(view_mknn, 2),
        "emb_mknn": round(emb_mknn, 2),
        "lang_en_mknn": round(lang_en_mknn, 2),
        "lang_zh_mknn": round(lang_zh_mknn, 2),
        "lang_fr_mknn": round(lang_fr_mknn, 2),
        "cross_lingual_mknn": round(cross_lingual_mknn, 2),
        "sem_probe_pct": round(sem_probe_pct, 2),
        "sem_silhouette": sem_cluster["semantic_silhouette"],
        "per_task_id": {tk: round(per_task_id[tk], 1) for tk in TASK_KEYS},
        "per_task_gen": {tk: round(per_task_gen[tk], 1) for tk in TASK_KEYS},
        "pca_2d": pca_export,
    }


def run_worker(gpu_id: int, model_keys: List[str], dataset_npz: Path, anchors_npz: Path, mj_python: str, out_path: Path, seeds: Optional[List[int]] = None) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    raw = np.load(dataset_npz)
    data = {k: raw[k] for k in raw.files}
    windows = _build_trajectory_windows(data)
    anc_raw = np.load(anchors_npz)
    anchors = {k: anc_raw[k] for k in anc_raw.files}

    bank = FrozenBackboneBank(device)
    needed_bbs = {
        next(s for s in MODEL_SPECS if s["key"] == mk)["backbone"]
        for mk in model_keys
        if next(s for s in MODEL_SPECS if s["key"] == mk)["backbone"] in ("dinov3_siglip", "dinov2", "vjepa2", "qwen35")
    }
    feat_cache: Dict[str, Dict[str, np.ndarray]] = {}
    for bb in sorted(needed_bbs):
        bb_cache_p = CACHE_DIR / f"feats_v24_{bb}.npz"
        if bb_cache_p.exists():
            print(f"[GPU {gpu_id}] Loaded cached `{bb}` features", flush=True)
            fr = np.load(bb_cache_p)
            feat_cache[bb] = {k: fr[k] for k in fr.files}
            continue
        print(f"[GPU {gpu_id}] Extracting frozen `{bb}` features on v24 dataset...", flush=True)
        feat_cache[bb] = {
            "tr1": bank.encode_images(bb, data["tr_av"], data["tr_wr"]),
            "tr2": bank.encode_images(bb, data["tr_av2"], data["tr_wr2"]),
            "cw": bank.encode_images(bb, data["cw_av"], data["cw_wr"]),
            "vp_a": bank.encode_images(bb, data["vp_av_a"], data["vp_wr_a"]),
            "vp_b": bank.encode_images(bb, data["vp_av_b"], data["vp_wr_b"]),
            "ep_p": bank.encode_images(bb, data["ep_av_p"], data["ep_wr_p"]),
            "ep_u": bank.encode_images(bb, data["ep_av_u"], data["ep_wr_u"]),
            "sem1": bank.encode_images(bb, data["sem_av"], data["sem_wr"]),
            "roll0": bank.encode_images(bb, data["roll_av0"], data["roll_wr0"]),
            "id_goals": bank.encode_images(bb, data["id_goals_av"], data["id_goals_wr"]),
            "test_goals": bank.encode_images(bb, data["test_goals_av"], data["test_goals_wr"]),
            "sur1": bank.encode_images(bb, data["sur_av"], data["sur_wr"]),
            "sur2": bank.encode_images(bb, data["sur_av2"], data["sur_wr2"]),
        }
        tmp_p = CACHE_DIR / f"feats_v24_{bb}_g{gpu_id}.npz"
        np.savez_compressed(tmp_p, **feat_cache[bb])
        tmp_p.replace(bb_cache_p)

    mj_client = MJEvalClient(mj_python)
    results: List[Dict[str, Any]] = []
    try:
        for mk in model_keys:
            spec = next(s for s in MODEL_SPECS if s["key"] == mk)
            t0 = time.time()
            seed_list = seeds if seeds else SEEDS
            seed_rows = [_train_and_eval_one(spec, sd, data, windows, anchors, feat_cache, bank, mj_client, device) for sd in seed_list]
            dt = time.time() - t0
            r2_str = f"{np.mean([r['rollout_r2_mean'] for r in seed_rows]):4.1f}% ({seed_rows[0]['rollout_r2_curve']})" if spec["is_wm"] else "  N/A"
            print(
                f"[GPU {gpu_id}] {mk:20s} | Score={np.mean([r['primary_score'] for r in seed_rows]):5.1f} | "
                f"Gen={np.mean([r['gen_sr'] for r in seed_rows]):5.1f}% | ID={np.mean([r['id_sr'] for r in seed_rows]):5.1f}% | "
                f"TTC={np.mean([r['ttc_gain'] for r in seed_rows]):+5.1f}% | R2={r2_str} | Plat={np.mean([r['platonic_sem_vis'] for r in seed_rows]):4.1f}% | {dt:.1f}s",
                flush=True,
            )
            results.extend(seed_rows)
    finally:
        mj_client.close()
        bank.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results}, indent=2))


def run_coordinator(gpus: List[int], mj_python: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dataset_npz = CACHE_DIR / "platonic_v24_solid_dataset.npz"
    anchors_npz = V23_ANCHORS if V23_ANCHORS.exists() else (CACHE_DIR / "platonic_v24_anchors.npz")

    if not dataset_npz.exists():
        subprocess.run([mj_python, str(Path(__file__).resolve()), "--mode", "collect", "--dataset", str(dataset_npz)], check=True, env={**os.environ, "MUJOCO_GL": "egl"})
    if not anchors_npz.exists():
        from scripts.repro.run_v23_robo_platonic_primary import extract_multilingual_anchors

        extract_multilingual_anchors(anchors_npz, gpu_id=gpus[0])

    # Place each heavy pretrained backbone on its own GPU (0=dinov3, 1=dinov2, 2=vjepa2, 3=qwen35)
    shards: List[List[str]] = [[] for _ in gpus]
    bb_pin = {"dinov3_siglip": 0, "dinov2": 1 % len(gpus), "vjepa2": 2 % len(gpus), "qwen35": 3 % len(gpus)}
    rr = 0
    for sp in MODEL_SPECS:
        bb = sp["backbone"]
        if bb in bb_pin:
            shards[bb_pin[bb]].append(sp["key"])
        else:
            shards[rr % len(gpus)].append(sp["key"])
            rr += 1

    procs: List[Tuple[subprocess.Popen[str], Path]] = []
    for idx, g in enumerate(gpus):
        out_p = CACHE_DIR / f"worker_v24_gpu{g}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            "worker",
            "--gpu",
            str(g),
            "--models",
            ",".join(shards[idx]),
            "--dataset",
            str(dataset_npz),
            "--anchors",
            str(anchors_npz),
            "--mj-python",
            mj_python,
            "--out",
            str(out_p),
        ]
        print(f"[Coordinator v24] GPU {g}: {shards[idx]}", flush=True)
        procs.append((subprocess.Popen(cmd), out_p))

    for p, _ in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Worker failed with exit code {rc}")

    all_seed_rows: List[Dict[str, Any]] = []
    for _, out_p in procs:
        all_seed_rows.extend(json.loads(out_p.read_text())["results"])

    by_model: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_seed_rows:
        by_model.setdefault(r["key"], []).append(r)

    leaderboard: List[Dict[str, Any]] = []
    pca_2d_gallery: Dict[str, Any] = {}
    for sp in MODEL_SPECS:
        mk = sp["key"]
        rows = by_model[mk]
        is_wm = bool(sp["is_wm"])

        def _ms(field: str) -> Tuple[float, float]:
            vals = [float(r[field]) for r in rows]
            return round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)

        sc_m, sc_s = _ms("primary_score")
        act_m, _ = _ms("action_component")
        plt_m, _ = _ms("platonic_component")
        gen_m, gen_s = _ms("gen_sr")
        id_m, id_s = _ms("id_sr")
        vis_s_m, _ = _ms("vis_shift_sr")
        sem_c_m, _ = _ms("sem_causal_sr")
        ttc_g_m, _ = _ms("ttc_gain")
        adyn_m, _ = _ms("action_dyn")
        pvis_m, pvis_s = _ms("platonic_sem_vis")
        col_m, _ = _ms("color_platonic")
        vm_m, _ = _ms("view_mknn")
        em_m, _ = _ms("emb_mknn")
        en_m, _ = _ms("lang_en_mknn")
        zh_m, _ = _ms("lang_zh_mknn")
        fr_m, _ = _ms("lang_fr_mknn")
        cl_m, _ = _ms("cross_lingual_mknn")
        pr_m, pr_s = _ms("sem_probe_pct")
        sil_m, _ = _ms("sem_silhouette")

        ttc_curve_agg = {
            str(k): {
                "mean": round(float(np.mean([r["ttc_curve"][str(k)] for r in rows])), 2),
                "std": round(float(np.std([r["ttc_curve"][str(k)] for r in rows])), 2),
            }
            for k in TTC_BUDGETS
        }
        if is_wm:
            r2_mat = np.asarray([r["rollout_r2_curve"] for r in rows], dtype=np.float64)
            r2_curve_m = [round(float(x), 2) for x in r2_mat.mean(axis=0)]
            r2_curve_s = [round(float(x), 2) for x in r2_mat.std(axis=0)]
            r2_mean = round(float(np.mean([r["rollout_r2_mean"] for r in rows])), 2)
            surp_m = round(float(np.mean([r["surprise_auroc_pct"] for r in rows])), 2)
        else:
            r2_curve_m = r2_curve_s = r2_mean = surp_m = None

        per_task_id = {tk: round(float(np.mean([r["per_task_id"][tk] for r in rows])), 1) for tk in TASK_KEYS}
        per_task_gen = {tk: round(float(np.mean([r["per_task_gen"][tk] for r in rows])), 1) for tk in TASK_KEYS}

        leaderboard.append(
            {
                "key": mk,
                "display_name": sp["name"],
                "scope": sp["scope"],
                "role_label": sp["role"],
                "is_wm": is_wm,
                "is_wam": bool(sp["is_wam"]),
                "is_jepa_family": sp["scope"].startswith("jepa_"),
                "backbone": sp["backbone"],
                "conditioning": sp["cond"],
                "primary_score": sc_m,
                "primary_score_std": sc_s,
                "action_component": act_m,
                "platonic_component": plt_m,
                "gen_sr": gen_m,
                "gen_sr_std": gen_s,
                "id_sr": id_m,
                "id_sr_std": id_s,
                "shift_curve": {"id": id_m, "visual_shift": vis_s_m, "semantic_causal": sem_c_m},
                "ttc_gain": ttc_g_m,
                "ttc_curve": ttc_curve_agg,
                "action_dyn": adyn_m,
                "rollout_r2_curve": r2_curve_m,
                "rollout_r2_curve_std": r2_curve_s,
                "rollout_r2_mean": r2_mean,
                "surprise_auroc_pct": surp_m,
                "platonic_sem_vis": pvis_m,
                "platonic_sem_vis_std": pvis_s,
                "color_platonic": col_m,
                "view_mknn": vm_m,
                "emb_mknn": em_m,
                "lang_en_mknn": en_m,
                "lang_zh_mknn": zh_m,
                "lang_fr_mknn": fr_m,
                "cross_lingual_mknn": cl_m,
                "sem_probe_pct": pr_m,
                "sem_probe_std": pr_s,
                "sem_silhouette": sil_m,
                "per_task_id": per_task_id,
                "per_task_gen": per_task_gen,
            }
        )
        if mk in ("jam_small_wam", "lewam_dinov2_steer", "lewam_scratch_steer", "gramreg_wam_prag", "wae_jepa_mem_steer", "dino_wm_cem", "vjepa2_ac_cem", "lewm_sigreg_cem", "vanilla_jepa_cem", "qwen35_jev_wm"):
            s42 = next(r for r in rows if r["seed"] == 42)
            pca_2d_gallery[mk] = {
                "display_name": sp["name"],
                "scope": sp["scope"],
                "platonic_sem_vis": pvis_m,
                "color_platonic": col_m,
                "sem_probe_pct": pr_m,
                "sem_silhouette": sil_m,
                **s42["pca_2d"],
            }

    leaderboard.sort(key=lambda r: float(r["primary_score"]), reverse=True)
    jepa_rows = [r for r in leaderboard if r["is_jepa_family"]]
    r_plat_gen = float(np.corrcoef([r["platonic_sem_vis"] for r in jepa_rows], [r["gen_sr"] for r in jepa_rows])[0, 1]) if len(jepa_rows) > 2 else 0.0
    r_dyn_gen = float(np.corrcoef([r["rollout_r2_mean"] for r in jepa_rows], [r["gen_sr"] for r in jepa_rows])[0, 1]) if len(jepa_rows) > 2 else 0.0

    payload = {
        "benchmark": "LatentBench-Robo Primary: Action-First Representation & Generalization (v3.1 / v24)",
        "reference_paper": "Huh, Cheung, Wang & Isola (ICML 2024, arXiv:2405.07987), The Platonic Representation Hypothesis",
        "seeds": SEEDS,
        "ttc_budgets": TTC_BUDGETS,
        "tasks": [{"code": c, "key": k, "label": lbl} for c, k, lbl in zip(TASK_CODES, TASK_KEYS, TASK_LABELS)],
        "score_formula": "0.40*GenSR + 0.15*ID_SR + 0.15*ActionDyn(0.65*H1..4_R2 + 0.35*Surprise) + 0.15*PlatonicSem_Vis + 0.15*SemProbe_OOD",
        "correlations_jepa_internal": {
            "platonic_vis_vs_gen_sr_r": round(r_plat_gen, 3),
            "rollout_r2_vs_gen_sr_r": round(r_dyn_gen, 3),
        },
        "leaderboard": leaderboard,
        "pca_2d_gallery": pca_2d_gallery,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE v24] Saved {OUT_JSON} | Platonic-Gen r={r_plat_gen:.3f} | RolloutR2-Gen r={r_dyn_gen:.3f}", flush=True)
    for r in leaderboard:
        r2s = f"{r['rollout_r2_mean']:5.1f}%" if r["rollout_r2_mean"] is not None else "  N/A "
        print(
            f"  [{r['scope']:17s}] {r['display_name']:38s} | Sc={r['primary_score']:5.1f} (Act={r['action_component']:4.1f}+Plt={r['platonic_component']:4.1f}) | "
            f"Gen={r['gen_sr']:5.1f}% ID={r['id_sr']:5.1f}% TTC={r['ttc_gain']:+5.1f}% | R2={r2s} | Plat={r['platonic_sem_vis']:4.1f}% Sem={r['sem_probe_pct']:4.1f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["coordinator", "collect", "worker", "mj_server"], default="coordinator")
    ap.add_argument("--gpus", type=str, default="0,1,2,3")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--dataset", type=str, default=str(CACHE_DIR / "platonic_v24_solid_dataset.npz"))
    ap.add_argument("--anchors", type=str, default=str(V23_ANCHORS))
    ap.add_argument("--mj-python", type=str, default=os.environ.get("LATENTBENCH_MUJOCO_PYTHON", sys.executable))
    ap.add_argument("--out", type=str, default=str(CACHE_DIR / "worker.json"))
    ap.add_argument("--seeds", type=str, default="")
    args = ap.parse_args()
    seed_override = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds.strip() else None

    if args.mode == "mj_server":
        run_mj_eval_server()
    elif args.mode == "collect":
        collect_solid_dataset(Path(args.dataset))
    elif args.mode == "worker":
        run_worker(args.gpu, [m for m in args.models.split(",") if m], Path(args.dataset), Path(args.anchors), args.mj_python, Path(args.out), seeds=seed_override)
    else:
        run_coordinator([int(g) for g in args.gpus.split(",") if g.strip()], args.mj_python)


if __name__ == "__main__":
    main()
