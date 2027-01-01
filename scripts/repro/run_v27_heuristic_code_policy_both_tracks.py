"""LatentBench-Robo Track 1 & Track 2 — Zero-Demo Heuristic / Code-as-Policy 3-Seed Benchmark Runner.

Evaluates `Track1HeuristicCodePolicy` (Track 1: 10 tasks × 3 seeds `42, 123, 2026` × [12 Clean + 8 OOD])
and `Track2PlatonicCodePolicy` (Track 2 Primary: P1–P6 × 3 seeds `42, 123, 2026` × [2 ID + 4 Zero-Shot Test])
under the exact locked LatentBench-Robo protocols with ZERO demo data, ZERO neural weights,
and ZERO privileged simulator state.

Credit & Inspiration:
  Jiayi Weng (@trinkle23897), *Beating Neural Nets with Code*
  (https://trinkle23897.github.io/beating-neural-nets/).

Usage:
  MUJOCO_GL=egl python3 scripts/repro/run_v27_heuristic_code_policy_both_tracks.py --track both
  MUJOCO_GL=egl python3 scripts/repro/run_v27_heuristic_code_policy_both_tracks.py --track both --quick
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latentlab.envs.robo_jepa_suite import ROBO_V2_TASK_SPECS, RoboV2JEPASimEnv  # noqa: E402
from latentlab.envs.robo_platonic_suite import ROBO_PLATONIC_TASK_SPECS, RoboPlatonicMacroEnv  # noqa: E402
from latentlab.models.heuristic_code_policy import (  # noqa: E402
    Track1HeuristicCodePolicy,
    Track2PlatonicCodePolicy,
)

SEEDS_FULL = [42, 123, 2026]
POLICY_FILE = ROOT / "latentlab" / "models" / "heuristic_code_policy.py"


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _eval_track1_task(args: Tuple[Dict[str, Any], List[int], int, int]) -> Tuple[str, Dict[str, Any], str]:
    spec, seeds, n_clean, n_ood = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    tk = str(spec["key"])
    a_dim = int(spec["action_dim"])
    max_steps = int(spec["max_steps"])
    n_sub = 4 if tk == "panda_bifurcate_antonym" else 1

    ev_clean = RoboV2JEPASimEnv(tk, image_size=128, ood_lighting_and_cam=False, unseen_language=False, seed=0)
    ev_ood = RoboV2JEPASimEnv(
        tk,
        image_size=128,
        ood_lighting_and_cam=(tk != "panda_bifurcate_antonym"),
        unseen_language=(tk == "panda_bifurcate_antonym"),
        seed=777,
    )
    pol = Track1HeuristicCodePolicy(tk, action_dim=a_dim)

    sr_per_seed: List[float] = []
    ood_per_seed: List[float] = []
    prog_per_seed: List[float] = []
    safe_per_seed: List[float] = []
    lat_samples_ms: List[float] = []
    log_lines: List[str] = []

    try:
        for sd in seeds:
            ok_c, sf_c, prog_sum = 0, 0, 0.0
            for ep_i in range(n_clean):
                sid = ep_i % n_sub
                obs = ev_clean.reset(seed=sd * 100 + ep_i * 13, subtask_id=sid)
                pol.reset()
                succ, haz, max_p = False, False, 0.0
                for _ in range(max_steps):
                    t0 = time.perf_counter()
                    a = pol.act(obs["agentview"], obs["wrist"], obs["proprio"], obs["language"])
                    lat_samples_ms.append(1000.0 * (time.perf_counter() - t0))
                    r = ev_clean.step(a)
                    obs = {"agentview": r.agentview, "wrist": r.wrist, "proprio": r.proprio, "language": r.info["language"]}
                    succ = bool(r.info["success"])
                    haz = bool(r.info["hazard"])
                    max_p = max(max_p, float(r.info["progress"]))
                    if r.done:
                        break
                ok_c += int(succ)
                sf_c += int(not haz)
                prog_sum += max_p

            ok_o = 0
            for ep_i in range(n_ood):
                sid = ep_i % n_sub
                obs = ev_ood.reset(seed=sd * 100 + ep_i * 13, subtask_id=sid)
                pol.reset()
                succ = False
                for _ in range(max_steps):
                    a = pol.act(obs["agentview"], obs["wrist"], obs["proprio"], obs["language"])
                    r = ev_ood.step(a)
                    obs = {"agentview": r.agentview, "wrist": r.wrist, "proprio": r.proprio, "language": r.info["language"]}
                    succ = bool(r.info["success"])
                    if r.done:
                        break
                ok_o += int(succ)

            sr_c = round(100.0 * ok_c / n_clean, 2)
            sr_o = round(100.0 * ok_o / n_ood, 2)
            pr_c = round(100.0 * prog_sum / n_clean, 2)
            sf_pct = round(100.0 * sf_c / n_clean, 2)
            sr_per_seed.append(sr_c)
            ood_per_seed.append(sr_o)
            prog_per_seed.append(pr_c)
            safe_per_seed.append(sf_pct)
            log_lines.append(f"[Track1 | {tk:24s} | seed={sd:4d}] clean={sr_c:5.1f}% ood={sr_o:5.1f}% safe={sf_pct:5.1f}%")
    finally:
        ev_clean.close()
        ev_ood.close()

    task_entry = {
        "task_key": tk,
        "title": spec["title"],
        "tier": spec["tier"],
        "collapse_guard": "N/A (non-neural heuristic code policy; zero learned latent encoder)",
        "methods": {
            "heuristic_code_policy": {
                "sr_per_seed": sr_per_seed,
                "sr_mean": round(float(np.mean(sr_per_seed)), 2),
                "sr_std": round(float(np.std(sr_per_seed)), 2),
                "ood_or_unseen_sr_per_seed": ood_per_seed,
                "ood_or_unseen_sr_mean": round(float(np.mean(ood_per_seed)), 2),
                "progress_mean": round(float(np.mean(prog_per_seed)), 2),
                "safety_compliance_mean": round(float(np.mean(safe_per_seed)), 2),
                "step_latency_ms": round(float(np.mean(lat_samples_ms)), 4),
            }
        },
    }
    return tk, task_entry, "\n".join(log_lines)


def _eval_track2_task(args: Tuple[int, Dict[str, Any], List[int]]) -> Tuple[str, Dict[str, Any], str]:
    t_idx, spec, seeds = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    tk = str(spec["key"])
    code = str(spec["code"])

    ev_tr = RoboPlatonicMacroEnv(tk, domain="train", image_size=128, seed=0)
    ev_te = RoboPlatonicMacroEnv(tk, domain="test", image_size=128, seed=0)
    pol = Track2PlatonicCodePolicy(tk)

    id_per_seed: List[float] = []
    gen_per_seed: List[float] = []
    lat_ms: List[float] = []
    log_lines: List[str] = []

    try:
        for sd in seeds:
            ok_id = 0
            for ep in range(2):
                obs = ev_tr.reset(seed=3000 + 10 * t_idx + ep, episode_idx=ep)
                pol.reset()
                for _ in range(6):
                    t0 = time.perf_counter()
                    sk = pol.act(obs["agentview"], obs["wrist"], obs["proprio"], obs["language"])
                    lat_ms.append(1000.0 * (time.perf_counter() - t0))
                    r = ev_tr.step(sk)
                    obs = {"agentview": r.agentview, "wrist": r.wrist, "proprio": r.proprio, "language": r.info["language"]}
                    if r.info["success"]:
                        ok_id += 1
                        break
                    if r.done:
                        break

            ok_gen = 0
            for ep in range(4):
                obs = ev_te.reset(seed=4000 + 70 * sd + 10 * t_idx + ep, episode_idx=ep)
                pol.reset()
                for _ in range(6):
                    t0 = time.perf_counter()
                    sk = pol.act(obs["agentview"], obs["wrist"], obs["proprio"], obs["language"])
                    lat_ms.append(1000.0 * (time.perf_counter() - t0))
                    r = ev_te.step(sk)
                    obs = {"agentview": r.agentview, "wrist": r.wrist, "proprio": r.proprio, "language": r.info["language"]}
                    if r.info["success"]:
                        ok_gen += 1
                        break
                    if r.done:
                        break

            id_sr = round(100.0 * ok_id / 2.0, 2)
            gen_sr = round(100.0 * ok_gen / 4.0, 2)
            id_per_seed.append(id_sr)
            gen_per_seed.append(gen_sr)
            log_lines.append(f"[Track2 | {code} {tk:26s} | seed={sd:4d}] ID-SR={id_sr:5.1f}% GenSR={gen_sr:5.1f}%")
    finally:
        ev_tr.close()
        ev_te.close()

    return (
        tk,
        {
            "code": code,
            "task_key": tk,
            "id_sr_per_seed": id_per_seed,
            "id_sr_mean": round(float(np.mean(id_per_seed)), 2),
            "gen_sr_per_seed": gen_per_seed,
            "gen_sr_mean": round(float(np.mean(gen_per_seed)), 2),
            "step_latency_ms": round(float(np.mean(lat_ms)), 4),
        },
        "\n".join(log_lines),
    )


def run_track1(seeds: List[int], quick: bool, workers: int, out_path: Path, log_path: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    n_clean = 6 if quick else 12
    n_ood = 4 if quick else 8
    tasks_out: Dict[str, Any] = {}
    all_logs: List[str] = [
        f"# LatentBench-Robo Track 1 — Zero-Demo Heuristic Code-Policy ({len(seeds)} seeds: {seeds})",
        f"# git_sha={_git_sha()} | python={platform.python_version()} | policy_bytes={POLICY_FILE.stat().st_size}",
    ]
    work = [(spec, seeds, n_clean, n_ood) for spec in ROBO_V2_TASK_SPECS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for tk, entry, logs in ex.map(_eval_track1_task, work):
            tasks_out[tk] = entry
            all_logs.append(logs)
            m = entry["methods"]["heuristic_code_policy"]
            print(f"[Track1 Summary] {tk:25s}: Clean={m['sr_mean']:5.1f}% ± {m['sr_std']:4.1f}% | OOD={m['ood_or_unseen_sr_mean']:5.1f}% | Safe={m['safety_compliance_mean']:5.1f}% | {m['step_latency_ms']:.3f}ms", flush=True)

    simple_keys = [s["key"] for s in ROBO_V2_TASK_SPECS if s["tier"] == "tier2_sim_simple"]
    hard_keys = [s["key"] for s in ROBO_V2_TASK_SPECS if s["tier"] == "tier3_sim_hard"]
    simple_sr = float(np.mean([tasks_out[k]["methods"]["heuristic_code_policy"]["sr_mean"] for k in simple_keys]))
    hard_sr = float(np.mean([tasks_out[k]["methods"]["heuristic_code_policy"]["sr_mean"] for k in hard_keys]))
    weighted_sr = 0.45 * simple_sr + 0.55 * hard_sr
    unweighted_sr = float(np.mean([tasks_out[k]["methods"]["heuristic_code_policy"]["sr_mean"] for k in tasks_out]))
    ood_sr = float(np.mean([tasks_out[k]["methods"]["heuristic_code_policy"]["ood_or_unseen_sr_mean"] for k in tasks_out]))
    safe_sr = float(np.mean([tasks_out[k]["methods"]["heuristic_code_policy"]["safety_compliance_mean"] for k in tasks_out]))
    lat_ms = float(np.mean([tasks_out[k]["methods"]["heuristic_code_policy"]["step_latency_ms"] for k in tasks_out]))
    elapsed = round(time.perf_counter() - t0, 2)

    summary_line = (
        f"TRACK1 OVERALL: Simple={simple_sr:.2f}% | Hard={hard_sr:.2f}% | "
        f"Weighted_45_55={weighted_sr:.2f}% | OOD={ood_sr:.2f}% | Safe={safe_sr:.2f}% | "
        f"Latency={lat_ms:.4f}ms | Elapsed={elapsed}s"
    )
    all_logs.append(summary_line)
    print(summary_line, flush=True)

    payload = {
        "benchmark": "LatentBench-Robo",
        "track": "track1_robo_sft",
        "method_family": "Heuristic Code-Policy (Zero-Demo Non-Neural)",
        "provenance": "Zero-Train Non-Neural Code-Policy (Classical CV + Geometric Visual Servoing; ZERO demo data, ZERO neural weights, ZERO privileged simulator state)",
        "credit": "Inspired by Jiayi Weng (@trinkle23897), Beating Neural Nets with Code (https://trinkle23897.github.io/beating-neural-nets/)",
        "code_size_bytes": int(POLICY_FILE.stat().st_size),
        "backbones": {"vision": "Classical RGB/Ratio Blob CV + Calibrated Pinhole (0 params)", "language": "Keyword Parser (0 params)"},
        "hardware": {"device": "CPU (zero GPU inference required)", "elapsed_sec": elapsed, "git_sha": _git_sha()},
        "protocol_disclosures": {
            "dataset_seed": None,
            "transitions_per_task": 0,
            "train_updates": 0,
            "privileged_state_access": False,
            "control_replan_steps": 1,
            "notes": "Strictly uses only (agentview 128x128 RGB, wrist 128x128 RGB, 8D proprio, language string) and task_key. Non-JEPA Code-as-Policy reference demonstrating that endpoint robotics policies can be solved by compact code, while JEPA uses robotics as a world-model dynamics & representation probe.",
        },
        "seeds": seeds,
        "quick": quick,
        "summary": {
            "heuristic_code_policy": {
                "simple_sr": round(simple_sr, 2),
                "hard_sr": round(hard_sr, 2),
                "unweighted_sr": round(unweighted_sr, 2),
                "weighted_sr_45_55": round(weighted_sr, 2),
                "ood_sr": round(ood_sr, 2),
                "safety_sr": round(safe_sr, 2),
                "latency_ms": round(lat_ms, 4),
            }
        },
        "tasks": tasks_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(all_logs) + "\n")
    return payload


def run_track2(seeds: List[int], quick: bool, workers: int, out_path: Path, log_path: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tasks_out: Dict[str, Any] = {}
    all_logs: List[str] = [
        f"# LatentBench-Robo Track 2 Primary — Zero-Demo Heuristic Code-Policy ({len(seeds)} seeds: {seeds})",
        f"# git_sha={_git_sha()} | python={platform.python_version()} | policy_bytes={POLICY_FILE.stat().st_size}",
    ]
    work = [(t_idx, spec, seeds) for t_idx, spec in enumerate(ROBO_PLATONIC_TASK_SPECS)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for tk, entry, logs in ex.map(_eval_track2_task, work):
            tasks_out[tk] = entry
            all_logs.append(logs)
            print(f"[Track2 Summary] {entry['code']} {tk:26s}: ID-SR={entry['id_sr_mean']:5.1f}% | GenSR={entry['gen_sr_mean']:5.1f}% | {entry['step_latency_ms']:.3f}ms", flush=True)

    id_sr_per_seed = [float(np.mean([tasks_out[s["key"]]["id_sr_per_seed"][i] for s in ROBO_PLATONIC_TASK_SPECS])) for i in range(len(seeds))]
    gen_sr_per_seed = [float(np.mean([tasks_out[s["key"]]["gen_sr_per_seed"][i] for s in ROBO_PLATONIC_TASK_SPECS])) for i in range(len(seeds))]
    vis_shift_sr = float(np.mean([tasks_out["platonic_color_spectrum"]["gen_sr_mean"], tasks_out["platonic_cross_viewpoint"]["gen_sr_mean"]]))
    sem_causal_sr = float(
        np.mean([
            tasks_out["platonic_object_transfer"]["gen_sr_mean"],
            tasks_out["platonic_cross_lingual_peg"]["gen_sr_mean"],
            tasks_out["platonic_cross_embodiment"]["gen_sr_mean"],
            tasks_out["platonic_causal_door"]["gen_sr_mean"],
        ])
    )
    id_sr = float(np.mean(id_sr_per_seed))
    gen_sr = float(np.mean(gen_sr_per_seed))
    # Action-First Primary Formula: 0.40*GenSR + 0.15*ID-SR + 0.15*ActionDyn(0/NA) + 0.15*PlatVis(0/NA) + 0.15*SemProbe(0/NA)
    primary_per_seed = [round(0.40 * g + 0.15 * d, 2) for g, d in zip(gen_sr_per_seed, id_sr_per_seed)]
    primary_mean = float(np.mean(primary_per_seed))
    primary_std = float(np.std(primary_per_seed))
    lat_ms = float(np.mean([tasks_out[k]["step_latency_ms"] for k in tasks_out]))
    elapsed = round(time.perf_counter() - t0, 2)

    summary_line = (
        f"TRACK2 OVERALL: Primary(Control-Only)={primary_mean:.2f} ± {primary_std:.2f} / 55.00 max | "
        f"ID-SR={id_sr:.2f}% | GenSR={gen_sr:.2f}% | VisShift={vis_shift_sr:.2f}% | Sem/Causal={sem_causal_sr:.2f}% | "
        f"ActionDyn=N/A | PlatVis=N/A | SemProbe=N/A | Latency={lat_ms:.4f}ms | Elapsed={elapsed}s"
    )
    all_logs.append(summary_line)
    print(summary_line, flush=True)

    payload = {
        "benchmark": "LatentBench-Robo Primary (v3.1 Action-First Representation & Generalization)",
        "track": "track2_robo_primary",
        "method_family": "Heuristic Code-Policy (Zero-Demo Non-Neural)",
        "provenance": "Zero-Train Non-Neural Code-Policy (Closed-Loop Visual Color Verification + Multilingual Keyword Parser; ZERO demo data, ZERO neural weights, ZERO privileged simulator state)",
        "credit": "Inspired by Jiayi Weng (@trinkle23897), Beating Neural Nets with Code (https://trinkle23897.github.io/beating-neural-nets/)",
        "code_size_bytes": int(POLICY_FILE.stat().st_size),
        "hardware": {"device": "CPU (zero GPU inference required)", "elapsed_sec": elapsed, "git_sha": _git_sha()},
        "seeds": seeds,
        "quick": quick,
        "summary": {
            "heuristic_code_policy": {
                "primary_score_mean": round(primary_mean, 2),
                "primary_score_std": round(primary_std, 2),
                "primary_score_per_seed": primary_per_seed,
                "control_ceiling_max": 55.0,
                "id_sr_mean": round(id_sr, 2),
                "gen_sr_mean": round(gen_sr, 2),
                "vis_shift_sr_mean": round(vis_shift_sr, 2),
                "sem_causal_sr_mean": round(sem_causal_sr, 2),
                "ttc_gain": 0.0,
                "rollout_r2_h1_4": None,
                "surprise_auroc_pct": None,
                "platonic_vis_pct": None,
                "sem_probe_pct": None,
                "latency_ms": round(lat_ms, 4),
            }
        },
        "tasks": tasks_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(all_logs) + "\n")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Zero-Demo Heuristic Code-Policy on LatentBench-Robo Track 1 & Track 2")
    ap.add_argument("--track", choices=["track1", "track2", "both"], default="both")
    ap.add_argument("--quick", action="store_true", help="1-seed fast check")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    seeds = [42] if args.quick else SEEDS_FULL
    if args.track in ("track1", "both"):
        run_track1(
            seeds=seeds,
            quick=args.quick,
            workers=args.workers,
            out_path=ROOT / "benchmarks" / "v27_robo_track1_heuristic_code_policy.json",
            log_path=ROOT / "docs" / "robo" / "heuristic_code_policy" / "logs" / "track1_3seed.log",
        )
    if args.track in ("track2", "both"):
        run_track2(
            seeds=seeds,
            quick=args.quick,
            workers=min(args.workers, 6),
            out_path=ROOT / "benchmarks" / "v27_robo_track2_heuristic_code_policy.json",
            log_path=ROOT / "docs" / "robo" / "heuristic_code_policy" / "logs" / "track2_3seed.log",
        )


if __name__ == "__main__":
    main()
