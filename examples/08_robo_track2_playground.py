"""08_robo_track2_playground.py — 3-second CPU playground for LatentBench-Robo Track 2 (Primary).

Inspects the 6 pure-3D high-level semantic tasks (P1–P6), runs a live Platonic geometry
& rollout-dynamics diagnostic (Mutual-kNN, Linear CKA, Cross-Domain Probe, Rollout R²,
and Surprise AUROC), and prints the Track 2 Top-10 leaderboard from archived 3-seed JSON.

Usage:
    python examples/08_robo_track2_playground.py
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from latentbench.scoreboard import load_robo_platonic_primary_leaderboard  # noqa: E402
from latentlab.envs.robo_platonic_suite import PLATONIC_COLOR_WHEEL, ROBO_PLATONIC_TASK_SPECS  # noqa: E402
from latentlab.eval.platonic_metrics import (  # noqa: E402
    binary_auroc,
    linear_cka,
    mutual_knn_alignment,
    rollout_state_r2,
    semantic_cluster_metrics,
)


def run_platonic_probe_demo(seed: int = 42) -> None:
    """Compare a structured Platonic latent against a distractor-hijacked latent on CPU."""
    rng = np.random.default_rng(seed)
    n_classes, per_class, dim = 4, 16, 16
    labels = np.repeat(np.arange(n_classes), per_class)
    domains = np.tile(np.array([0, 1]), len(labels) // 2)  # e.g., En vs Zh/Fr or Panda vs UR5e

    # Ground-truth semantic anchor space (e.g., DINOv2 / Platonic visual reference)
    anchors = np.eye(n_classes, dim) * 3.5
    z_ref = anchors[labels] + rng.normal(scale=0.18, size=(len(labels), dim))

    # 1) Structured World Model latent: orthogonal rotation + mild domain-invariant noise
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    z_good = (z_ref @ q) + rng.normal(scale=0.12, size=(len(labels), dim))

    # 2) Distractor-hijacked latent: variance dominated by domain shift, weak task signal
    domain_vec = rng.normal(scale=2.5, size=(2, dim))
    z_bad = domain_vec[domains] + rng.normal(scale=0.8, size=(len(labels), dim))

    # Synthetic 3D target state for multi-horizon rollout R² probe
    proj = rng.normal(size=(4, 5))
    state = z_ref[:, :4] @ proj

    print("\n=== 2. Live Platonic Geometry & Rollout Diagnostics (CPU, <1s) ===")
    print(f"{'Latent Regime':28s} | {'mKNN':>6s} | {'CKA':>6s} | {'XDom%':>6s} | {'R²':>6s} | {'SurpAUROC':>9s}")
    print("-" * 76)
    for name, z, surp_sep in [
        ("Structured Platonic WM", z_good, (0.15, 0.85)),
        ("Distractor-Hijacked Latent", z_bad, (0.48, 0.52)),
    ]:
        mknn = mutual_knn_alignment(z, z_ref, k=6)
        cka = linear_cka(z, z_ref)
        cm = semantic_cluster_metrics(z, labels, domains)
        r2 = rollout_state_r2(z[::2], state[::2], z[1::2], state[1::2])
        # Surprise AUROC: in-distribution transitions (0) vs physics violation (1)
        surp_scores = np.concatenate([
            rng.normal(loc=surp_sep[0], scale=0.12, size=32),
            rng.normal(loc=surp_sep[1], scale=0.12, size=32),
        ])
        surp_labels = np.concatenate([np.zeros(32), np.ones(32)])
        auroc = binary_auroc(surp_scores, surp_labels)
        print(
            f"{name:28s} | {mknn:6.3f} | {cka:6.3f} | {cm['cross_domain_probe_acc'] * 100:5.1f}% | "
            f"{r2:6.3f} | {auroc * 100:8.1f}%"
        )


def main() -> None:
    print("=== 1. LatentBench-Robo Track 2 (Primary · P1–P6 Pure-3D Semantic Suite) ===")
    for spec in ROBO_PLATONIC_TASK_SPECS:
        print(f"  [{spec['code']}] {spec['key']:32s} | train='{spec['train_prompt']}' -> test='{spec['test_prompt']}'")
    train_hues = [c["name"] for c in PLATONIC_COLOR_WHEEL if c["split"] == "train"]
    test_hues = [c["name"] for c in PLATONIC_COLOR_WHEEL if c["split"] == "test"]
    print(f"  CIELAB Color Wheel: {len(train_hues)} train hues ({', '.join(train_hues)}) -> {len(test_hues)} unseen test hues")

    run_platonic_probe_demo()

    primary = load_robo_platonic_primary_leaderboard()
    if primary:
        print("\n=== 3. Track 2 Primary Leaderboard Top-10 (v24 · 3 Seeds · Locked H=4) ===")
        print(f"{'#':>2s} {'Method':34s} | {'Primary':>7s} | {'ID%':>5s} | {'Gen%':>5s} | {'R²%':>5s} | {'Plat%':>5s}")
        print("-" * 76)
        for rank, row in enumerate(primary.get("leaderboard", [])[:10], start=1):
            r2_s = f"{row['rollout_r2_mean']:5.1f}" if row.get("rollout_r2_mean") is not None else "  N/A"
            plat_v = float(row.get("platonic_sem_vis", row.get("platonic_mknn", 0.0)))
            print(
                f"{rank:2d} {str(row['display_name'])[:34]:34s} | {row['primary_score']:7.1f} | "
                f"{float(row.get('id_sr', 0.0)):5.1f} | {row['gen_sr']:5.1f} | {r2_s} | {plat_v:5.1f}"
            )
    print("\nNext: run `latentbench --leaderboard --track robo` for all 20 models, or `latentbench --play` for more demos.")


if __name__ == "__main__":
    main()
