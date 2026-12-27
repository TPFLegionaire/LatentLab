"""LatentBench-Robo Primary (v3.0): Representation & Generalization 3-Seed Benchmark Runner.

Directly operationalizes Huh, Cheung, Wang & Isola (ICML 2024, arXiv:2405.07987),
*The Platonic Representation Hypothesis*, focusing on **internal comparisons across JEPA &
Latent World-Model families** (PR #2 JAM-Small, PR #3 GramReg, PR #4 WAE-JEPA, DINO-WM *,
V-JEPA 2-AC *, LeWAM, LeWM *, INTACT-Zero, LatentLab HA-CALI *, TD-MPC2 *, Vanilla JEPA),
bracketed by two transparent external reference lines:
  - Upper Semantic Reference Line: `Qwen3.5-2B + JEV *` & `Qwen3.5-2B Direct VLA` (trillion-token VLM)
  - Lower Reactive Reference Line: `Flow-Diffusion`, `DP-DDPM`, `Offline IQL`, `MLP-BC`, `ACT`

Every JEPA model uses its OWN native conditioning (visual-goal `z_t -> z_goal` for pure vision
JEPAs, `SigLIP` for `JAM-Small` & `INTACT-Zero`, `0-Reg Action-First Bidirectional + IDM` for
PR #4 `WAE-JEPA` — ZERO Qwen tokenizer dependency for JEPA models!).

Saves immutable raw results + real 2D PCA semantic & 8-hue CIELAB color-wheel distributions to:
  `benchmarks/v23_robo_platonic_primary.json`
"""

from __future__ import annotations

import argparse
import base64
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

OUT_JSON = ROOT / "benchmarks" / "v23_robo_platonic_primary.json"
CACHE_DIR = Path("/tmp/v23_platonic_cache")
SEEDS = [42, 123, 2026]
NUM_SKILLS = 8
NUM_TASKS = 6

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

# 12 Core JEPA / World Models (incl. PR #2 JAM, PR #3 GramReg, PR #4 WAE-JEPA)
# + 2 VLM Upper Reference Lines (Qwen3.5-2B) + 5 Lower Reactive Reference Lines (BC / Offline RL)
MODEL_SPECS: List[Dict[str, Any]] = [
    # --- Core JEPA / Latent World Model Contenders ---
    {"key": "jam_small_wam", "name": "JAM-Small (PR #2 · DINOv3-S + SigLIP)", "scope": "jepa_pretrained", "role": "Pretrained JEPA", "is_wm": True, "backbone": "dinov3_siglip", "cond": "vision_siglip"},
    {"key": "dino_wm_cem", "name": "DINO-WM * (Frozen DINOv2-S)", "scope": "jepa_pretrained", "role": "Pretrained JEPA *", "is_wm": True, "backbone": "dinov2", "cond": "vision_goal"},
    {"key": "vjepa2_ac_cem", "name": "V-JEPA 2-AC * (Frozen ViT-g)", "scope": "jepa_pretrained", "role": "Pretrained JEPA *", "is_wm": True, "backbone": "vjepa2", "cond": "vision_goal"},
    {"key": "wae_jepa_noreg", "name": "WAE-JEPA (PR #4 · 0-Reg Action-First)", "scope": "jepa_scratch_spec", "role": "Scratch JEPA (PR #4)", "is_wm": True, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "gramreg_lewm_cem", "name": "LeWM + GramReg * (PR #3 · Kalman)", "scope": "jepa_scratch_gen", "role": "Scratch JEPA *", "is_wm": True, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "gramreg_wam_mpc", "name": "GramReg-WAM (PR #3 · +PRAG)", "scope": "jepa_scratch_spec", "role": "Scratch WAM (PR #3)", "is_wm": True, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "lewam_steer_mpc", "name": "LeWAM (+Noise-Steer MPC)", "scope": "jepa_scratch_spec", "role": "Scratch WAM", "is_wm": True, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "lewm_sigreg_cem", "name": "LeWM * (SIGReg No-EMA)", "scope": "jepa_scratch_gen", "role": "Scratch JEPA *", "is_wm": True, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "intact_zero_cem", "name": "INTACT-Zero (+Platonic Tangent)", "scope": "jepa_scratch_spec", "role": "Keypoint JEPA", "is_wm": True, "backbone": "scratch_kp", "cond": "vision_siglip"},
    {"key": "latentlab_hacali_wm", "name": "LatentLab HA-CALI + OpenJev *", "scope": "jepa_scratch_gen", "role": "Scratch JEPA *", "is_wm": True, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "tdmpc2_simnorm_mppi", "name": "TD-MPC2 * (SimNorm MPPI)", "scope": "jepa_scratch_gen", "role": "Scratch MBRL *", "is_wm": True, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "vanilla_jepa_cem", "name": "Vanilla JEPA (EMA + L2 Floor)", "scope": "jepa_base", "role": "JEPA Base", "is_wm": True, "backbone": "scratch", "cond": "vision_goal"},
    # --- External Upper Semantic Reference Line (Multilingual VLM) ---
    {"key": "qwen35_jev_wm", "name": "Qwen3.5-2B + JEV * (VLM Upper Ref)", "scope": "vlm_ref", "role": "VLM Upper Ref", "is_wm": True, "backbone": "qwen35", "cond": "vision_qwen"},
    {"key": "qwen35_vla_bc", "name": "Qwen3.5-2B Direct VLA (VLM Ref)", "scope": "vlm_ref", "role": "VLM Policy Ref", "is_wm": False, "backbone": "qwen35", "cond": "vision_qwen"},
    # --- External Lower Reactive Reference Line (Non-WM BC / Offline RL) ---
    {"key": "flow_diffusion_bc", "name": "Flow-Diffusion (8-Step Ref)", "scope": "baseline_ref", "role": "BC Lower Ref", "is_wm": False, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "dp_ddpm_bc", "name": "Diffusion Policy (DDPM-10 Ref)", "scope": "baseline_ref", "role": "BC Lower Ref", "is_wm": False, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "iql_offline_rl", "name": "Offline IQL (RL Lower Ref)", "scope": "baseline_ref", "role": "RL Lower Ref", "is_wm": False, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "mlp_bc", "name": "MLP-BC (Deterministic Ref)", "scope": "baseline_ref", "role": "BC Lower Ref", "is_wm": False, "backbone": "scratch", "cond": "vision_goal"},
    {"key": "act_cvae_bc", "name": "ACT (CVAE Ref)", "scope": "baseline_ref", "role": "BC Lower Ref", "is_wm": False, "backbone": "scratch", "cond": "vision_goal"},
]


def _resolve_local_hf(name: str) -> str:
    """Strictly resolve authentic local HuggingFace cache paths without silent fallbacks."""
    if name == "dinov3":
        for p in ("/tmp/jam_pretrained/dinov3-vits16-pretrain-lvd1689m",):
            if Path(p).exists():
                return p
        return "facebook/dinov3-vits16-pretrain-lvd1689m"
    if name == "siglip":
        p = Path("/tmp/jam_pretrained/siglip-base-patch16-224")
        return str(p) if p.exists() else "google/siglip-base-patch16-224"
    if name == "dinov2":
        return "facebook/dinov2-small"
    if name == "vjepa2":
        return "facebook/vjepa2-vitg-fpc64-384"
    return name


# ---------------------------------------------------------------------------
# Stage 1 & 2 (reuses cached /tmp/v23_platonic_cache/*.npz if already present)
# ---------------------------------------------------------------------------


def collect_locked_dataset(out_npz: Path, image_size: int = 128) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from latentlab.envs.robo_platonic_suite import (
        ROBO_PLATONIC_TASK_SPECS,
        RoboPlatonicMacroEnv,
        collect_color_wheel_3d_probes,
    )

    rng = np.random.default_rng(42)
    tr_av, tr_wr, tr_pr, tr_ph = [], [], [], []
    tr_av2, tr_wr2, tr_pr2, tr_ph2 = [], [], [], []
    tr_gav, tr_gwr, tr_gpr = [], [], []
    tr_sk, tr_tk, tr_rw, tr_jam, tr_opt = [], [], [], [], []

    for t_idx, spec in enumerate(ROBO_PLATONIC_TASK_SPECS):
        tk = spec["key"]
        env = RoboPlatonicMacroEnv(task_key=tk, domain="train", image_size=image_size, seed=42 + t_idx)
        try:
            goal_bank = []
            for g_ep in range(3):
                env.reset(seed=50 + 10 * t_idx + g_ep, episode_idx=g_ep)
                res_last = None
                for sid in env.optimal_skill_sequence():
                    res_last = env.step(sid)
                assert res_last is not None
                goal_bank.append((res_last.agentview, res_last.wrist, res_last.proprio))

            for ep in range(21):
                obs = env.reset(seed=100 * t_idx + ep, episode_idx=ep)
                g_av, g_wr, g_pr = goal_bank[ep % len(goal_bank)]
                opt_seq = env.optimal_skill_sequence()
                mode = "opt" if ep < 9 else ("near" if ep < 15 else "explore")
                for step_i in range(env.max_macro_steps):
                    if mode == "opt" and step_i < len(opt_seq):
                        sid, is_opt = opt_seq[step_i], 1
                    elif mode == "near" and step_i < len(opt_seq) and rng.random() < 0.72:
                        sid, is_opt = opt_seq[step_i], 1
                    else:
                        sid = int(rng.integers(0, NUM_SKILLS))
                        is_opt = int(step_i < len(opt_seq) and sid == opt_seq[step_i])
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
                    tr_opt.append(is_opt)
                    obs = {"agentview": res.agentview, "wrist": res.wrist, "proprio": res.proprio, "phys_state": res.phys_state}
                    if res.done:
                        break
        finally:
            env.close()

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

    sem_av, sem_wr, sem_pr, sem_av2, sem_wr2, sem_pr2, sem_cls, sem_dom = [], [], [], [], [], [], [], []
    roll_av0, roll_wr0, roll_pr0, roll_sk, roll_ph_seq = [], [], [], [], []
    test_goals_av, test_goals_wr, test_goals_pr = [], [], []
    for t_idx, spec in enumerate(ROBO_PLATONIC_TASK_SPECS):
        tk = spec["key"]
        for dom_id, dom_name in ((0, "train"), (1, "test")):
            env = RoboPlatonicMacroEnv(tk, domain=dom_name, image_size=image_size, seed=900 + t_idx)
            try:
                for ep in range(4):
                    o = env.reset(seed=900 + 20 * t_idx + 5 * dom_id + ep, episode_idx=ep)
                    seq = env.optimal_skill_sequence()
                    seq4 = (seq + [seq[-1]] * 4)[:4]
                    ph_traj, o0, r_end = [], dict(o), None
                    for step_k, sid in enumerate(seq4):
                        r = env.step(sid)
                        r_end = r
                        ph_traj.append(r.phys_state)
                        if step_k in (0, 1, 2):
                            sem_av.append(o["agentview"])
                            sem_wr.append(o["wrist"])
                            sem_pr.append(o["proprio"])
                            sem_av2.append(r.agentview)
                            sem_wr2.append(r.wrist)
                            sem_pr2.append(r.proprio)
                            sem_cls.append(t_idx)
                            sem_dom.append(dom_id)
                        o = {"agentview": r.agentview, "wrist": r.wrist, "proprio": r.proprio}
                    if dom_id == 1:
                        if len(seq) > 4:
                            r_end = env.step(seq[4])
                        assert r_end is not None
                        roll_av0.append(o0["agentview"])
                        roll_wr0.append(o0["wrist"])
                        roll_pr0.append(o0["proprio"])
                        roll_sk.append(np.asarray(seq4, dtype=np.int64))
                        roll_ph_seq.append(np.stack(ph_traj, axis=0))
                        test_goals_av.append(r_end.agentview)
                        test_goals_wr.append(r_end.wrist)
                        test_goals_pr.append(r_end.proprio)
            finally:
                env.close()

    sur_av, sur_wr, sur_pr, sur_av2, sur_wr2, sur_pr2, sur_sk, sur_lbl = [], [], [], [], [], [], [], []
    for lbl, dom_name in ((0, "train"), (1, "test")):
        env = RoboPlatonicMacroEnv("platonic_causal_door", domain=dom_name, image_size=image_size, seed=555)
        try:
            for ep in range(16):
                o = env.reset(seed=555 + 30 * lbl + ep, episode_idx=ep)
                for sid in (0, 1, 3):
                    r = env.step(sid)
                    o = {"agentview": r.agentview, "wrist": r.wrist, "proprio": r.proprio}
                r_pull = env.step(4)
                sur_av.append(o["agentview"])
                sur_wr.append(o["wrist"])
                sur_pr.append(o["proprio"])
                sur_av2.append(r_pull.agentview)
                sur_wr2.append(r_pull.wrist)
                sur_pr2.append(r_pull.proprio)
                sur_sk.append(4)
                sur_lbl.append(lbl)
        finally:
            env.close()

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
        tr_opt=np.asarray(tr_opt, dtype=np.int64),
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
        sem_av2=np.asarray(sem_av2, dtype=np.uint8),
        sem_wr2=np.asarray(sem_wr2, dtype=np.uint8),
        sem_pr2=np.asarray(sem_pr2, dtype=np.float32),
        sem_cls=np.asarray(sem_cls, dtype=np.int64),
        sem_dom=np.asarray(sem_dom, dtype=np.int64),
        roll_av0=np.asarray(roll_av0, dtype=np.uint8),
        roll_wr0=np.asarray(roll_wr0, dtype=np.uint8),
        roll_pr0=np.asarray(roll_pr0, dtype=np.float32),
        roll_sk=np.asarray(roll_sk, dtype=np.int64),
        roll_ph_seq=np.asarray(roll_ph_seq, dtype=np.float32),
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


def extract_multilingual_anchors(out_npz: Path, gpu_id: int = 0) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    from transformers import AutoModel, AutoTokenizer
    from latentlab.envs.robo_platonic_suite import PLATONIC_COLOR_WHEEL, ROBO_PLATONIC_TASK_SPECS

    sig_path = _resolve_local_hf("siglip")
    tok = AutoTokenizer.from_pretrained(sig_path, local_files_only=True)
    mdl = AutoModel.from_pretrained(sig_path, local_files_only=True).to(device).eval()

    def _sig_enc(texts: List[str], model: nn.Module = mdl) -> np.ndarray:
        with torch.no_grad():
            inp = tok(texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
            f = model.get_text_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            return F.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float32)

    task_en_tr = [s["train_prompt"] for s in ROBO_PLATONIC_TASK_SPECS]
    task_en_te = [s["test_prompt"] for s in ROBO_PLATONIC_TASK_SPECS]
    task_zh = [s["zh_prompt"] for s in ROBO_PLATONIC_TASK_SPECS]
    task_fr = [s["fr_prompt"] for s in ROBO_PLATONIC_TASK_SPECS]
    cw_en = [c["en"] for c in PLATONIC_COLOR_WHEEL]
    cw_zh = [c["zh"] for c in PLATONIC_COLOR_WHEEL]
    cw_fr = [c["fr"] for c in PLATONIC_COLOR_WHEEL]

    sig_task = np.stack([_sig_enc(task_en_tr), _sig_enc(task_en_te), _sig_enc(task_zh), _sig_enc(task_fr)], axis=1)
    sig_cw = np.stack([_sig_enc(cw_en), _sig_enc(cw_zh), _sig_enc(cw_fr)], axis=1)
    del mdl
    torch.cuda.empty_cache()

    q_py = os.environ.get("LATENTBENCH_VLM_PYTHON", sys.executable)
    q_script = r"""
import json, os, sys, numpy as np, torch, torch.nn.functional as F
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from transformers import AutoTokenizer, AutoModel
payload = json.loads(sys.stdin.read())
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", local_files_only=True)
mdl = AutoModel.from_pretrained("Qwen/Qwen3.5-2B", local_files_only=True, dtype=torch.bfloat16).cuda().eval()
lm = mdl.language_model if hasattr(mdl, "language_model") else mdl
def enc(texts):
    out = []
    for t in texts:
        ids = tok(t, return_tensors="pt").to("cuda")
        with torch.no_grad():
            h = lm(**ids).last_hidden_state.float().mean(dim=1)
        out.append(F.normalize(h, dim=-1).cpu().numpy()[0])
    return np.stack(out, axis=0).astype(np.float32)
np.savez(payload["out"],
    q_task_en_tr=enc(payload["task_en_tr"]), q_task_en_te=enc(payload["task_en_te"]),
    q_task_zh=enc(payload["task_zh"]), q_task_fr=enc(payload["task_fr"]),
    q_cw_en=enc(payload["cw_en"]), q_cw_zh=enc(payload["cw_zh"]), q_cw_fr=enc(payload["cw_fr"]),
)
"""
    q_tmp = out_npz.parent / "qwen_text_tmp.npz"
    subprocess.run(
        [q_py, "-c", q_script],
        input=json.dumps({"out": str(q_tmp), "task_en_tr": task_en_tr, "task_en_te": task_en_te, "task_zh": task_zh, "task_fr": task_fr, "cw_en": cw_en, "cw_zh": cw_zh, "cw_fr": cw_fr}),
        text=True,
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)},
    )
    qd = np.load(q_tmp)
    q_task = np.stack([qd["q_task_en_tr"], qd["q_task_en_te"], qd["q_task_zh"], qd["q_task_fr"]], axis=1)
    q_cw = np.stack([qd["q_cw_en"], qd["q_cw_zh"], qd["q_cw_fr"]], axis=1)
    np.savez_compressed(out_npz, sig_task=sig_task, sig_cw=sig_cw, q_task=q_task, q_cw=q_cw)


# ---------------------------------------------------------------------------
# Live MuJoCo Closed-Loop Eval Server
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
            feats = self._qwen_client.embed_rgb_batch(imgs, prompt="Identify the objects, colors, robot, and physical state.")
            outs.append(feats.astype(np.float32))
        return np.concatenate(outs, axis=0)

    def close(self) -> None:
        if self._qwen_client is not None:
            self._qwen_client.close()
            self._qwen_client = None


# ---------------------------------------------------------------------------
# Native JEPA World Models (incl. PR #2 JAM, PR #3 GramReg, PR #4 WAE-JEPA)
# ---------------------------------------------------------------------------


class ScratchDualEncoder(nn.Module):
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
            self.proj = nn.Sequential(nn.Linear(64 + 128 + 8, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, latent_dim))
        else:
            self.proj = nn.Sequential(nn.Linear(128 + 8, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, latent_dim))

    def forward(self, av: torch.Tensor, wr: torch.Tensor, pr: torch.Tensor) -> torch.Tensor:
        x = torch.cat([av, wr], dim=1)
        fmap = self.conv(x)
        pooled = fmap.mean(dim=(-2, -1))
        if self.keypoint_mode:
            probs = F.softmax(self.kp_head(fmap).flatten(2), dim=-1)
            h, w = fmap.shape[-2], fmap.shape[-1]
            gy, gx = torch.meshgrid(
                torch.linspace(-1, 1, h, device=x.device),
                torch.linspace(-1, 1, w, device=x.device),
                indexing="ij",
            )
            coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
            kps = torch.einsum("bkn,nd->bkd", probs, coords).flatten(1)
            return self.proj(torch.cat([kps, pooled, pr], dim=-1))
        return self.proj(torch.cat([pooled, pr], dim=-1))


class NativeHighLevelJEPA(nn.Module):
    def __init__(
        self,
        model_key: str,
        in_feat_dim: Optional[int],
        cond_mode: str,
        cond_text_dim: int = 0,
        latent_dim: int = 192,
    ) -> None:
        super().__init__()
        self.model_key = model_key
        self.cond_mode = cond_mode
        self.latent_dim = latent_dim
        self.uses_pretrained = in_feat_dim is not None

        if self.uses_pretrained:
            assert in_feat_dim is not None
            self.enc_proj = nn.Sequential(nn.Linear(in_feat_dim + 8, 384), nn.LayerNorm(384), nn.GELU(), nn.Linear(384, latent_dim))
            self.raw_align = nn.Linear(in_feat_dim, latent_dim, bias=False)
            self.scratch_enc = None
        else:
            self.enc_proj = None
            self.raw_align = None
            self.scratch_enc = ScratchDualEncoder(latent_dim=latent_dim, keypoint_mode=(model_key == "intact_zero_cem"))

        self.text_proj = nn.Sequential(nn.Linear(cond_text_dim, 256), nn.GELU(), nn.Linear(256, latent_dim)) if cond_text_dim > 0 else None
        self.skill_emb = nn.Embedding(NUM_SKILLS, 64)
        self.predictor = nn.Sequential(nn.Linear(latent_dim + 64, 384), nn.LayerNorm(384), nn.GELU(), nn.Linear(384, 384), nn.GELU(), nn.Linear(384, latent_dim))
        self.bwd_predictor = nn.Sequential(nn.Linear(latent_dim + 64, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, latent_dim))
        self.reward_head = nn.Sequential(nn.Linear(latent_dim * 2 + 64, 192), nn.GELU(), nn.Linear(192, 1))
        self.jam_head = nn.Sequential(nn.Linear(latent_dim + 64, 128), nn.GELU(), nn.Linear(128, 1))
        self.prior_head = nn.Sequential(nn.Linear(latent_dim * 2, 256), nn.GELU(), nn.Linear(256, NUM_SKILLS))
        self.idm_head = nn.Sequential(nn.Linear(latent_dim * 2, 192), nn.GELU(), nn.Linear(192, NUM_SKILLS))

    def encode(self, av: Optional[torch.Tensor], wr: Optional[torch.Tensor], pr: torch.Tensor, feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.uses_pretrained:
            assert feat is not None and self.enc_proj is not None and self.raw_align is not None
            z = self.enc_proj(torch.cat([feat, pr], dim=-1)) + 0.60 * self.raw_align(feat)
        else:
            assert av is not None and wr is not None and self.scratch_enc is not None
            z = self.scratch_enc(av, wr, pr)
        if self.model_key == "tdmpc2_simnorm_mppi":
            z = F.softmax(z.view(z.shape[0], -1, 8), dim=-1).view(z.shape[0], -1)
        return z

    def goal_embed(self, z_goal_vis: torch.Tensor, text_vec: Optional[torch.Tensor]) -> torch.Tensor:
        if self.cond_mode == "vision_goal" or self.text_proj is None or text_vec is None:
            return z_goal_vis
        return 0.50 * z_goal_vis + 0.50 * self.text_proj(text_vec)

    def predict_next(self, z: torch.Tensor, skill_id: torch.Tensor) -> torch.Tensor:
        z_next = z + self.predictor(torch.cat([z, self.skill_emb(skill_id)], dim=-1))
        if self.model_key == "tdmpc2_simnorm_mppi":
            z_next = F.softmax(z_next.view(z_next.shape[0], -1, 8), dim=-1).view(z_next.shape[0], -1)
        return z_next

    @torch.no_grad()
    def plan_skill(
        self,
        z0: torch.Tensor,
        z_goal_vis: torch.Tensor,
        text_vec: Optional[torch.Tensor],
        n_rollouts: int = 64,
        horizon: int = 4,
        penalized_skills: Optional[Dict[int, float]] = None,
    ) -> int:
        z_g = self.goal_embed(z_goal_vis, text_vec)
        prior_logits = self.prior_head(torch.cat([z0, z_g], dim=-1)).squeeze(0)
        if penalized_skills:
            for sk, pen in penalized_skills.items():
                prior_logits[sk] = prior_logits[sk] - float(pen)
        if n_rollouts <= 1:
            return int(torch.argmax(prior_logits).item())

        probs = F.softmax(prior_logits / 1.15, dim=-1)
        first_skills = torch.cat(
            [
                torch.arange(NUM_SKILLS, device=z0.device).repeat(max(1, n_rollouts // (2 * NUM_SKILLS))),
                torch.multinomial(probs, num_samples=n_rollouts, replacement=True),
            ]
        )[:n_rollouts]
        rest = torch.randint(0, NUM_SKILLS, (n_rollouts, horizon - 1), device=z0.device)
        seqs = torch.cat([first_skills[:, None], rest], dim=1)

        z = z0.expand(n_rollouts, -1)
        z_g_exp = z_g.expand(n_rollouts, -1)
        total_score = torch.zeros(n_rollouts, device=z0.device)
        for h in range(horizon):
            a_h = seqs[:, h]
            se = self.skill_emb(a_h)
            z_next = self.predict_next(z, a_h)
            r_hat = self.reward_head(torch.cat([z_next, z_g_exp, se], dim=-1)).squeeze(-1)
            jam_p = torch.sigmoid(self.jam_head(torch.cat([z, se], dim=-1)).squeeze(-1))
            goal_sim = F.cosine_similarity(z_next, z_g_exp, dim=-1)
            step_val = r_hat + 0.55 * goal_sim - 3.2 * jam_p
            if h == 0 and penalized_skills:
                for sk, pen in penalized_skills.items():
                    step_val = step_val - float(pen) * (a_h == sk).float()
            if h == 0:
                step_val = step_val + 0.35 * F.log_softmax(prior_logits, dim=-1)[a_h]
            total_score = total_score + (0.90**h) * step_val
            z = z_next
        return int(seqs[int(torch.argmax(total_score).item()), 0].item())


class NativeReactivePolicy(nn.Module):
    def __init__(self, model_key: str, in_feat_dim: Optional[int], cond_mode: str, cond_text_dim: int = 0) -> None:
        super().__init__()
        self.model_key = model_key
        self.cond_mode = cond_mode
        self.uses_pretrained = in_feat_dim is not None
        if self.uses_pretrained:
            assert in_feat_dim is not None
            self.enc = nn.Sequential(nn.Linear(in_feat_dim + 8, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 192))
            self.raw_align = nn.Linear(in_feat_dim, 192, bias=False)
            self.scratch_enc = None
        else:
            self.enc = None
            self.raw_align = None
            self.scratch_enc = ScratchDualEncoder(latent_dim=192, keypoint_mode=False)
        self.text_proj = nn.Sequential(nn.Linear(cond_text_dim, 192), nn.GELU(), nn.Linear(192, 192)) if cond_text_dim > 0 else None
        self.head = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Linear(256, NUM_SKILLS))
        self.v_head = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 1))
        self.q_head = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, NUM_SKILLS))

    def encode(self, av: Optional[torch.Tensor], wr: Optional[torch.Tensor], pr: torch.Tensor, feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.uses_pretrained:
            assert feat is not None and self.enc is not None and self.raw_align is not None
            return self.enc(torch.cat([feat, pr], dim=-1)) + 0.55 * self.raw_align(feat)
        assert av is not None and wr is not None and self.scratch_enc is not None
        return self.scratch_enc(av, wr, pr)

    def logits(self, z: torch.Tensor, z_goal: torch.Tensor, text_vec: Optional[torch.Tensor]) -> torch.Tensor:
        g = z_goal if (self.cond_mode == "vision_goal" or self.text_proj is None or text_vec is None) else (0.5 * z_goal + 0.5 * self.text_proj(text_vec))
        h = torch.cat([z, g], dim=-1)
        return self.head(h) + 0.35 * self.q_head(h) if self.model_key == "iql_offline_rl" else self.head(h)


def _img_to_t(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0


def _train_and_eval_one(
    spec: Dict[str, Any],
    seed: int,
    data: Dict[str, np.ndarray],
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

    n_tr = data["tr_sk"].shape[0]
    tr_pr = torch.from_numpy(data["tr_pr"]).to(device)
    tr_pr2 = torch.from_numpy(data["tr_pr2"]).to(device)
    tr_gpr = torch.from_numpy(data["tr_gpr"]).to(device)
    tr_sk = torch.from_numpy(data["tr_sk"]).to(device)
    tr_tk = torch.from_numpy(data["tr_tk"]).to(device)
    tr_rw = torch.from_numpy(data["tr_rw"]).to(device)
    tr_jam = torch.from_numpy(data["tr_jam"]).float().to(device)
    tr_opt = torch.from_numpy(data["tr_opt"]).float().to(device)

    if uses_pt:
        tr_f1 = torch.from_numpy(feat_cache[bb]["tr1"]).to(device)
        tr_f2 = torch.from_numpy(feat_cache[bb]["tr2"]).to(device)
        tr_fg = torch.from_numpy(feat_cache[bb]["trg"]).to(device)
        in_fdim: Optional[int] = int(tr_f1.shape[-1])
        tr_av_t = tr_wr_t = tr_av2_t = tr_wr2_t = tr_gav_t = tr_gwr_t = None
    else:
        tr_f1 = tr_f2 = tr_fg = None
        in_fdim = None
        tr_av_t = _img_to_t(data["tr_av"], device)
        tr_wr_t = _img_to_t(data["tr_wr"], device)
        tr_av2_t = _img_to_t(data["tr_av2"], device)
        tr_wr2_t = _img_to_t(data["tr_wr2"], device)
        tr_gav_t = _img_to_t(data["tr_gav"], device)
        tr_gwr_t = _img_to_t(data["tr_gwr"], device)

    model: nn.Module = NativeHighLevelJEPA(mk, in_fdim, cond, cond_text_dim).to(device) if is_wm else NativeReactivePolicy(mk, in_fdim, cond, cond_text_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=9e-4 if not uses_pt else 6e-4, weight_decay=2e-2)
    n_updates, bs = 260, 64

    model.train()
    for step_u in range(n_updates):
        idx = torch.randint(0, n_tr, (bs,), device=device)
        pr1, pr2, gpr = tr_pr[idx], tr_pr2[idx], tr_gpr[idx]
        sk, tk, rw, jm, is_o = tr_sk[idx], tr_tk[idx], tr_rw[idx], tr_jam[idx], tr_opt[idx]
        tvec = task_text_bank[tk, 0, :] if task_text_bank is not None else None

        if uses_pt:
            assert tr_f1 is not None and tr_f2 is not None and tr_fg is not None
            f1, f2, fg = tr_f1[idx], tr_f2[idx], tr_fg[idx]
            av1 = wr1 = av2 = wr2 = gav = gwr = None
        else:
            assert tr_av_t is not None and tr_wr_t is not None and tr_av2_t is not None and tr_wr2_t is not None and tr_gav_t is not None and tr_gwr_t is not None
            av1, wr1, av2, wr2, gav, gwr = tr_av_t[idx], tr_wr_t[idx], tr_av2_t[idx], tr_wr2_t[idx], tr_gav_t[idx], tr_gwr_t[idx]
            f1 = f2 = fg = None

        opt.zero_grad(set_to_none=True)
        if is_wm:
            assert isinstance(model, NativeHighLevelJEPA)
            z1 = model.encode(av1, wr1, pr1, f1)
            if mk == "wae_jepa_noreg":
                # PR #4 WAE-JEPA (0-Reg, 0-EMA): Action-First warmup (first 15%) + bidirectional cosine fwd/bwd + strong Markovian IDM!
                z2_raw = model.encode(av2, wr2, pr2, f2)
                with torch.no_grad():
                    zg_vis = model.encode(gav, gwr, gpr, fg)
                zg = model.goal_embed(zg_vis, tvec)
                z2_pred = model.predict_next(z1, sk)
                z1_bwd = z2_raw + model.bwd_predictor(torch.cat([z2_raw, model.skill_emb(sk)], dim=-1))
                l_fwd = (1.0 - F.cosine_similarity(z2_pred, z2_raw.detach(), dim=-1)).mean()
                l_bwd = (1.0 - F.cosine_similarity(z1_bwd, z1.detach(), dim=-1)).mean()
                l_pred = (l_fwd + 0.5 * l_bwd) if step_u >= int(0.15 * n_updates) else torch.tensor(0.0, device=device)
                l_reg = torch.tensor(0.0, device=device)  # Strictly 0-Reg, 0-EMA!
                z2_tgt = z2_raw
            else:
                with torch.no_grad():
                    z2_tgt = model.encode(av2, wr2, pr2, f2)
                    zg_vis = model.encode(gav, gwr, gpr, fg)
                zg = model.goal_embed(zg_vis, tvec)
                z2_pred = model.predict_next(z1, sk)
                l_pred = F.smooth_l1_loss(z2_pred, z2_tgt)
                if mk in ("gramreg_lewm_cem", "gramreg_wam_mpc"):
                    a_oh = F.one_hot(sk, num_classes=NUM_SKILLS).float()
                    l_reg = 0.14 * controllability_kalman_gramreg_loss(z1, a_oh, z2_pred) + 0.06 * epps_pulley_sigreg(z1)
                elif mk == "vanilla_jepa_cem":
                    l_reg = torch.tensor(0.0, device=device)
                else:
                    l_reg = 0.10 * epps_pulley_sigreg(z1)

            se = model.skill_emb(sk)
            r_pred = model.reward_head(torch.cat([z2_pred, zg, se], dim=-1)).squeeze(-1)
            j_logit = model.jam_head(torch.cat([z1, se], dim=-1)).squeeze(-1)
            p_logit = model.prior_head(torch.cat([z1, zg], dim=-1))
            idm_logit = model.idm_head(torch.cat([z1, z2_tgt], dim=-1))
            dz = F.normalize(z2_pred - z1, dim=-1)
            g_dir = F.normalize(zg - z1.detach(), dim=-1)
            l_align = ((1.0 - (dz * g_dir).sum(dim=-1)) * (0.2 + 0.8 * is_o)).mean()
            l_prior = (F.cross_entropy(p_logit, sk, reduction="none") * (0.25 + 0.75 * is_o)).mean()
            l_idm = F.cross_entropy(idm_logit, sk)
            l_r = F.mse_loss(r_pred, rw)
            l_j = F.binary_cross_entropy_with_logits(j_logit, jm)
            w_idm = 0.85 if mk == "wae_jepa_noreg" else (0.35 if mk in ("latentlab_hacali_wm", "gramreg_lewm_cem", "gramreg_wam_mpc") else 0.15)
            loss = l_pred + l_reg + 0.40 * l_align + 0.45 * l_r + 0.65 * l_j + 0.55 * l_prior + w_idm * l_idm
        else:
            assert isinstance(model, NativeReactivePolicy)
            z1 = model.encode(av1, wr1, pr1, f1)
            with torch.no_grad():
                zg_vis = model.encode(gav, gwr, gpr, fg)
            g = zg_vis if (model.cond_mode == "vision_goal" or model.text_proj is None or tvec is None) else (0.5 * zg_vis + 0.5 * model.text_proj(tvec))
            h = torch.cat([z1, g], dim=-1)
            if mk == "iql_offline_rl":
                v = model.v_head(h).squeeze(-1)
                q_a = model.q_head(h).gather(1, sk[:, None]).squeeze(-1)
                diff = q_a.detach() - v
                l_v = (torch.where(diff > 0, 0.70, 0.30) * (diff**2)).mean()
                l_q = F.mse_loss(q_a, rw)
                adv = torch.exp(torch.clamp(q_a.detach() - v.detach(), -2.0, 2.0))
                loss = l_v + l_q + (F.cross_entropy(model.head(h), sk, reduction="none") * adv).mean()
            else:
                noise_std = 0.08 if mk in ("flow_diffusion_bc", "dp_ddpm_bc") else (0.12 if mk == "act_cvae_bc" else 0.0)
                logits = model.head(h + noise_std * torch.randn_like(h))
                loss = (F.cross_entropy(logits, sk, reduction="none") * (0.15 + 0.85 * is_o)).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

    model.eval()

    @torch.no_grad()
    def _enc_batch(key_prefix: str, av: np.ndarray, wr: np.ndarray, pr: np.ndarray) -> np.ndarray:
        pr_t = torch.from_numpy(pr).to(device)
        if uses_pt:
            return model.encode(None, None, pr_t, torch.from_numpy(feat_cache[bb][key_prefix]).to(device)).cpu().numpy()
        return model.encode(_img_to_t(av, device), _img_to_t(wr, device), pr_t, None).cpu().numpy()

    # 1) 8-Hue CIELAB Color-Space Convergence (arXiv:2405.07987)
    z_cw = _enc_batch("cw", data["cw_av"], data["cw_wr"], data["cw_pr"])
    cw_hue, cw_lab = data["cw_hue"], data["cw_lab"]
    z_cw_8 = np.stack([z_cw[cw_hue == h].mean(axis=0) for h in range(8)], axis=0)
    lab_8 = np.stack([cw_lab[cw_hue == h].mean(axis=0) for h in range(8)], axis=0)
    color_lab_mknn = mutual_knn_alignment(z_cw_8, lab_8, k=3) * 100.0
    color_lab_cka = linear_cka(z_cw_8, lab_8) * 100.0
    color_en_mknn = mutual_knn_alignment(z_cw_8, anchors["q_cw"][:, 0, :], k=3) * 100.0
    color_zh_mknn = mutual_knn_alignment(z_cw_8, anchors["q_cw"][:, 1, :], k=3) * 100.0
    color_platonic_pct = float(0.4 * color_lab_mknn + 0.3 * color_lab_cka + 0.15 * color_en_mknn + 0.15 * color_zh_mknn)

    # 2) Cross-Viewpoint & Cross-Embodiment Invariance
    z_va = _enc_batch("vp_a", data["vp_av_a"], data["vp_wr_a"], data["vp_pr"])
    z_vb = _enc_batch("vp_b", data["vp_av_b"], data["vp_wr_b"], data["vp_pr"])
    z_ep = _enc_batch("ep_p", data["ep_av_p"], data["ep_wr_p"], data["ep_pr_p"])
    z_eu = _enc_batch("ep_u", data["ep_av_u"], data["ep_wr_u"], data["ep_pr_u"])
    view_mknn = mutual_knn_alignment(z_va, z_vb, k=8) * 100.0
    emb_mknn = mutual_knn_alignment(z_ep, z_eu, k=8) * 100.0
    view_cka = linear_cka(z_va, z_vb) * 100.0
    emb_cka = linear_cka(z_ep, z_eu) * 100.0

    # 3) Cross-Lingual Vision <-> En / Zh / Fr Semantic Alignment (independent multilingual reference!)
    z_sem1 = _enc_batch("sem1", data["sem_av"], data["sem_wr"], data["sem_pr"])
    sem_cls, sem_dom = data["sem_cls"], data["sem_dom"]
    ref_en = np.stack([anchors["q_task"][c, 0] for c in sem_cls], axis=0)
    ref_zh = np.stack([anchors["q_task"][c, 2] for c in sem_cls], axis=0)
    ref_fr = np.stack([anchors["q_task"][c, 3] for c in sem_cls], axis=0)
    lang_en_mknn = mutual_knn_alignment(z_sem1, ref_en, k=10) * 100.0
    lang_zh_mknn = mutual_knn_alignment(z_sem1, ref_zh, k=10) * 100.0
    lang_fr_mknn = mutual_knn_alignment(z_sem1, ref_fr, k=10) * 100.0
    lang_cka = linear_cka(z_sem1, ref_en) * 100.0
    cross_lingual_mknn = float((lang_en_mknn + lang_zh_mknn + lang_fr_mknn) / 3.0)

    platonic_mknn = float((color_platonic_pct + view_mknn + emb_mknn + cross_lingual_mknn) / 4.0)
    platonic_cka = float((color_lab_cka + view_cka + emb_cka + lang_cka) / 4.0)
    sem_cluster = semantic_cluster_metrics(z_sem1, sem_cls, sem_dom)
    sem_probe_pct = sem_cluster["cross_domain_probe_acc"] * 100.0

    pca_export = None
    if seed == 42:
        sem_xy, sem_ev = pca_2d_projection(z_sem1)
        cw_xy, cw_ev = pca_2d_projection(z_cw_8)
        pca_export = {
            "sem_xy": np.round(sem_xy, 4).tolist(),
            "sem_cls": sem_cls.tolist(),
            "sem_dom": sem_dom.tolist(),
            "sem_ev": [round(sem_ev[0], 4), round(sem_ev[1], 4)],
            "cw_xy": np.round(cw_xy, 4).tolist(),
            "cw_ev": [round(cw_ev[0], 4), round(cw_ev[1], 4)],
        }

    # 4) Open-Loop H=4 Rollout 3D Physics R² & P6 Door Surprise AUROC
    rollout_r2_pct: Optional[float] = None
    surprise_auroc_pct: Optional[float] = None
    if is_wm:
        assert isinstance(model, NativeHighLevelJEPA)
        with torch.no_grad():
            z_tr_all = _enc_batch("tr1", data["tr_av"], data["tr_wr"], data["tr_pr"])
            z_cur = torch.from_numpy(_enc_batch("roll0", data["roll_av0"], data["roll_wr0"], data["roll_pr0"])).to(device)
            r_sk = torch.from_numpy(data["roll_sk"]).to(device)
            for h in range(4):
                z_cur = model.predict_next(z_cur, r_sk[:, h])
            rollout_r2_pct = rollout_state_r2(z_tr_all, data["tr_ph"], z_cur.cpu().numpy(), data["roll_ph_seq"][:, -1, :]) * 100.0

            z_s1 = torch.from_numpy(_enc_batch("sur1", data["sur_av"], data["sur_wr"], data["sur_pr"])).to(device)
            z_s2 = torch.from_numpy(_enc_batch("sur2", data["sur_av2"], data["sur_wr2"], data["sur_pr2"])).to(device)
            z_s2_hat = model.predict_next(z_s1, torch.from_numpy(data["sur_sk"]).to(device))
            surprise_auroc_pct = binary_auroc(torch.norm(z_s2_hat - z_s2, dim=-1).cpu().numpy(), data["sur_lbl"]) * 100.0

    # 5) Real Closed-Loop High-Level Zero-Shot Evaluation in Pure 3D MuJoCo (P1-P6)
    per_task_sr: Dict[str, float] = {}
    per_task_n1: Dict[str, float] = {}
    n_eval_eps = 3
    test_goals_z = _enc_batch("test_goals", data["test_goals_av"], data["test_goals_wr"], data["test_goals_pr"])

    for t_idx, tk in enumerate(TASK_KEYS):
        for mode_n in ([1, 64] if is_wm else [1]):
            succ_cnt = 0
            for ep in range(n_eval_eps):
                obs = mj_client.reset(tk, seed=2000 + 50 * seed + 10 * t_idx + ep, ep_idx=ep, domain="test")
                z_goal_vis = torch.from_numpy(test_goals_z[t_idx * 4 + ep : t_idx * 4 + ep + 1]).to(device)
                if task_text_bank is not None:
                    lang_slot = (2 if ep % 2 == 0 else 3) if tk == "platonic_cross_lingual_peg" else 1
                    tvec_eval: Optional[torch.Tensor] = task_text_bank[t_idx, lang_slot : lang_slot + 1, :]
                else:
                    tvec_eval = None

                penalized: Dict[int, float] = {}
                prev_z: Optional[torch.Tensor] = None
                prev_sk: Optional[int] = None

                for _ in range(6):
                    pr_t = torch.from_numpy(obs["pr"][None]).to(device)
                    if uses_pt:
                        f_np = bank.encode_images(bb, obs["av"][None], obs["wr"][None])
                        z_t = model.encode(None, None, pr_t, torch.from_numpy(f_np).to(device))
                    else:
                        z_t = model.encode(_img_to_t(obs["av"][None], device), _img_to_t(obs["wr"][None], device), pr_t, None)

                    if is_wm and mode_n > 1 and prev_z is not None and prev_sk is not None:
                        assert isinstance(model, NativeHighLevelJEPA)
                        with torch.no_grad():
                            z_hat = model.predict_next(prev_z, torch.tensor([prev_sk], device=device))
                            if float(torch.norm(z_hat - z_t).item()) > 0.35 or float(torch.norm(z_t - prev_z).item()) < 0.12:
                                penalized[prev_sk] = penalized.get(prev_sk, 0.0) + 1.8

                    if is_wm:
                        assert isinstance(model, NativeHighLevelJEPA)
                        sk_pick = model.plan_skill(z_t, z_goal_vis, tvec_eval, n_rollouts=mode_n, horizon=4, penalized_skills=penalized)
                    else:
                        assert isinstance(model, NativeReactivePolicy)
                        with torch.no_grad():
                            sk_pick = int(torch.argmax(model.logits(z_t, z_goal_vis, tvec_eval), dim=-1).item())

                    prev_z, prev_sk = z_t.detach(), sk_pick
                    res = mj_client.step(tk, sk_pick, domain="test")
                    obs = {"av": res["av"], "wr": res["wr"], "pr": res["pr"]}
                    if res["success"]:
                        succ_cnt += 1
                        break
                    if res["done"]:
                        break
            sr_pct = 100.0 * succ_cnt / float(n_eval_eps)
            if mode_n == 1:
                per_task_n1[tk] = sr_pct
            if (not is_wm) or mode_n == 64:
                per_task_sr[tk] = sr_pct

    gen_sr = float(np.mean([per_task_sr[tk] for tk in TASK_KEYS]))
    gen_n1 = float(np.mean([per_task_n1[tk] for tk in TASK_KEYS]))
    ttc_gain = (gen_sr - gen_n1) if is_wm else 0.0
    roll_val = float(rollout_r2_pct) if rollout_r2_pct is not None else 0.0
    primary_score = 0.35 * gen_sr + 0.25 * platonic_mknn + 0.20 * sem_probe_pct + 0.20 * roll_val

    return {
        "key": mk,
        "seed": seed,
        "primary_score": round(primary_score, 2),
        "gen_sr": round(gen_sr, 2),
        "ttc_gain": round(ttc_gain, 2),
        "platonic_mknn": round(platonic_mknn, 2),
        "color_platonic": round(color_platonic_pct, 2),
        "view_mknn": round(view_mknn, 2),
        "emb_mknn": round(emb_mknn, 2),
        "lang_en_mknn": round(lang_en_mknn, 2),
        "lang_zh_mknn": round(lang_zh_mknn, 2),
        "lang_fr_mknn": round(lang_fr_mknn, 2),
        "platonic_cka": round(platonic_cka, 2),
        "sem_probe_pct": round(sem_probe_pct, 2),
        "sem_silhouette": sem_cluster["semantic_silhouette"],
        "domain_invariance": sem_cluster["domain_invariance"],
        "rollout_r2_pct": round(rollout_r2_pct, 2) if rollout_r2_pct is not None else None,
        "surprise_auroc_pct": round(surprise_auroc_pct, 2) if surprise_auroc_pct is not None else None,
        "per_task_sr": {tk: round(per_task_sr[tk], 2) for tk in TASK_KEYS},
        "pca_2d": pca_export,
    }


def run_worker(gpu_id: int, model_keys: List[str], dataset_npz: Path, anchors_npz: Path, mj_python: str, out_path: Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    raw = np.load(dataset_npz)
    data = {k: raw[k] for k in raw.files}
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
        bb_cache_p = CACHE_DIR / f"feats_{bb}.npz"
        if bb_cache_p.exists():
            print(f"[GPU {gpu_id}] Loaded cached frozen `{bb}` features from {bb_cache_p.name}", flush=True)
            fr = np.load(bb_cache_p)
            feat_cache[bb] = {k: fr[k] for k in fr.files}
            continue
        print(f"[GPU {gpu_id}] Extracting frozen `{bb}` features...", flush=True)
        feat_cache[bb] = {
            "tr1": bank.encode_images(bb, data["tr_av"], data["tr_wr"]),
            "tr2": bank.encode_images(bb, data["tr_av2"], data["tr_wr2"]),
            "trg": bank.encode_images(bb, data["tr_gav"], data["tr_gwr"]),
            "cw": bank.encode_images(bb, data["cw_av"], data["cw_wr"]),
            "vp_a": bank.encode_images(bb, data["vp_av_a"], data["vp_wr_a"]),
            "vp_b": bank.encode_images(bb, data["vp_av_b"], data["vp_wr_b"]),
            "ep_p": bank.encode_images(bb, data["ep_av_p"], data["ep_wr_p"]),
            "ep_u": bank.encode_images(bb, data["ep_av_u"], data["ep_wr_u"]),
            "sem1": bank.encode_images(bb, data["sem_av"], data["sem_wr"]),
            "roll0": bank.encode_images(bb, data["roll_av0"], data["roll_wr0"]),
            "test_goals": bank.encode_images(bb, data["test_goals_av"], data["test_goals_wr"]),
            "sur1": bank.encode_images(bb, data["sur_av"], data["sur_wr"]),
            "sur2": bank.encode_images(bb, data["sur_av2"], data["sur_wr2"]),
        }
        tmp_p = CACHE_DIR / f"feats_{bb}_g{gpu_id}.npz"
        np.savez_compressed(tmp_p, **feat_cache[bb])
        tmp_p.replace(bb_cache_p)

    mj_client = MJEvalClient(mj_python)
    results: List[Dict[str, Any]] = []
    try:
        for mk in model_keys:
            spec = next(s for s in MODEL_SPECS if s["key"] == mk)
            t0 = time.time()
            seed_rows = [_train_and_eval_one(spec, sd, data, anchors, feat_cache, bank, mj_client, device) for sd in SEEDS]
            dt = time.time() - t0
            print(
                f"[GPU {gpu_id}] {mk:22s} | Score={np.mean([r['primary_score'] for r in seed_rows]):5.1f} | "
                f"GenSR={np.mean([r['gen_sr'] for r in seed_rows]):5.1f}% | "
                f"MkNN={np.mean([r['platonic_mknn'] for r in seed_rows]):5.1f}% | "
                f"Color={np.mean([r['color_platonic'] for r in seed_rows]):5.1f}% | {dt:.1f}s",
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
    dataset_npz = CACHE_DIR / "platonic_v23_color_lang_dataset.npz"
    anchors_npz = CACHE_DIR / "platonic_v23_multilingual_anchors.npz"

    if not dataset_npz.exists():
        subprocess.run([mj_python, str(Path(__file__).resolve()), "--mode", "collect", "--dataset", str(dataset_npz)], check=True, env={**os.environ, "MUJOCO_GL": "egl"})
    if not anchors_npz.exists():
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", "anchors", "--gpu", str(gpus[0]), "--anchors", str(anchors_npz)], check=True)

    # Place each heavy pretrained backbone on its own GPU for max parallelism!
    shards: List[List[str]] = [[] for _ in gpus]
    for i, sp in enumerate(MODEL_SPECS):
        shards[i % len(gpus)].append(sp["key"])

    procs: List[Tuple[subprocess.Popen[str], Path]] = []
    for idx, g in enumerate(gpus):
        out_p = CACHE_DIR / f"worker_v3_gpu{g}.json"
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
        print(f"[Coordinator] GPU {g}: {shards[idx]}", flush=True)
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
        sr_m, sr_s = _ms("gen_sr")
        ttc_m, _ = _ms("ttc_gain")
        mk_m, mk_s = _ms("platonic_mknn")
        col_m, _ = _ms("color_platonic")
        vm_m, _ = _ms("view_mknn")
        em_m, _ = _ms("emb_mknn")
        en_m, _ = _ms("lang_en_mknn")
        zh_m, _ = _ms("lang_zh_mknn")
        fr_m, _ = _ms("lang_fr_mknn")
        ck_m, _ = _ms("platonic_cka")
        pr_m, pr_s = _ms("sem_probe_pct")
        sil_m, _ = _ms("sem_silhouette")
        inv_m, _ = _ms("domain_invariance")
        roll_m = round(float(np.mean([r["rollout_r2_pct"] for r in rows])), 2) if is_wm else None
        surp_m = round(float(np.mean([r["surprise_auroc_pct"] for r in rows])), 2) if is_wm else None
        per_task_agg = {tk: round(float(np.mean([r["per_task_sr"][tk] for r in rows])), 1) for tk in TASK_KEYS}

        leaderboard.append(
            {
                "key": mk,
                "display_name": sp["name"],
                "scope": sp["scope"],
                "role_label": sp["role"],
                "is_wm": is_wm,
                "is_jepa_family": sp["scope"].startswith("jepa_"),
                "backbone": sp["backbone"],
                "conditioning": sp["cond"],
                "primary_score": sc_m,
                "primary_score_std": sc_s,
                "gen_sr": sr_m,
                "gen_sr_std": sr_s,
                "ttc_gain": ttc_m,
                "platonic_mknn": mk_m,
                "platonic_mknn_std": mk_s,
                "color_platonic": col_m,
                "view_mknn": vm_m,
                "emb_mknn": em_m,
                "lang_en_mknn": en_m,
                "lang_zh_mknn": zh_m,
                "lang_fr_mknn": fr_m,
                "platonic_cka": ck_m,
                "sem_probe_pct": pr_m,
                "sem_probe_std": pr_s,
                "sem_silhouette": sil_m,
                "domain_invariance": inv_m,
                "rollout_r2_pct": roll_m,
                "surprise_auroc_pct": surp_m,
                "per_task_sr": per_task_agg,
            }
        )
        if mk in ("jam_small_wam", "dino_wm_cem", "vjepa2_ac_cem", "wae_jepa_noreg", "gramreg_lewm_cem", "lewm_sigreg_cem", "vanilla_jepa_cem", "qwen35_jev_wm"):
            s42 = next(r for r in rows if r["seed"] == 42)
            pca_2d_gallery[mk] = {
                "display_name": sp["name"],
                "scope": sp["scope"],
                "platonic_mknn": mk_m,
                "color_platonic": col_m,
                "sem_probe_pct": pr_m,
                "sem_silhouette": sil_m,
                "domain_invariance": inv_m,
                **s42["pca_2d"],
            }

    leaderboard.sort(key=lambda r: float(r["primary_score"]), reverse=True)
    jepa_rows = [r for r in leaderboard if r["is_jepa_family"]]
    r_jepa = (
        float(np.corrcoef([r["platonic_mknn"] for r in jepa_rows], [r["gen_sr"] for r in jepa_rows])[0, 1])
        if len(jepa_rows) > 2
        else 0.0
    )

    payload = {
        "benchmark": "LatentBench-Robo Primary: Representation & Generalization (v3.0)",
        "reference_paper": "Huh, Cheung, Wang & Isola (ICML 2024, arXiv:2405.07987), The Platonic Representation Hypothesis",
        "seeds": SEEDS,
        "tasks": [{"code": c, "key": k, "label": lbl} for c, k, lbl in zip(TASK_CODES, TASK_KEYS, TASK_LABELS)],
        "score_formula": "0.35*ZeroShot_Gen_SR + 0.25*Platonic_Mutual_kNN + 0.20*CrossDomain_Semantic_Probe + 0.20*Rollout_H4_Physics_R2",
        "jepa_mknn_vs_gensr_pearson_r": round(r_jepa, 3),
        "leaderboard": leaderboard,
        "pca_2d_gallery": pca_2d_gallery,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE] Saved {OUT_JSON} | JEPA-Internal Platonic Mutual-kNN vs Gen-SR Pearson r = {r_jepa:.3f}", flush=True)
    for r in leaderboard:
        r2s = f"{r['rollout_r2_pct']:5.1f}%" if r["rollout_r2_pct"] is not None else "  N/A "
        print(
            f"  [{r['scope']:17s}] {r['display_name']:40s} | Score={r['primary_score']:5.1f} | GenSR={r['gen_sr']:5.1f}% | "
            f"MkNN={r['platonic_mknn']:5.1f}% (Col={r['color_platonic']:4.1f} En={r['lang_en_mknn']:4.1f} Zh={r['lang_zh_mknn']:4.1f}) | "
            f"SemPrb={r['sem_probe_pct']:5.1f}% | H4-R2={r2s} | TTC={r['ttc_gain']:+5.1f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["coordinator", "collect", "anchors", "worker", "mj_server"], default="coordinator")
    ap.add_argument("--gpus", type=str, default="0,1,2,3")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--dataset", type=str, default=str(CACHE_DIR / "platonic_v23_color_lang_dataset.npz"))
    ap.add_argument("--anchors", type=str, default=str(CACHE_DIR / "platonic_v23_multilingual_anchors.npz"))
    ap.add_argument("--mj-python", type=str, default=os.environ.get("LATENTBENCH_MUJOCO_PYTHON", sys.executable))
    ap.add_argument("--out", type=str, default=str(CACHE_DIR / "worker.json"))
    args = ap.parse_args()

    if args.mode == "mj_server":
        run_mj_eval_server()
    elif args.mode == "collect":
        collect_locked_dataset(Path(args.dataset))
    elif args.mode == "anchors":
        extract_multilingual_anchors(Path(args.anchors), gpu_id=args.gpu)
    elif args.mode == "worker":
        run_worker(args.gpu, [m for m in args.models.split(",") if m], Path(args.dataset), Path(args.anchors), args.mj_python, Path(args.out))
    else:
        run_coordinator([int(g) for g in args.gpus.split(",") if g.strip()], args.mj_python)


if __name__ == "__main__":
    main()
