"""CPU unit tests for LatentBench-Robo Primary v3.0 (Platonic Representation & Generalization)."""

from __future__ import annotations

import numpy as np

from latentlab.envs.robo_platonic_suite import NUM_MACRO_SKILLS, PLATONIC_COLOR_WHEEL, ROBO_PLATONIC_TASK_SPECS
from latentlab.eval.platonic_metrics import (
    binary_auroc,
    linear_cka,
    mutual_knn_alignment,
    pca_2d_projection,
    rollout_state_r2,
    semantic_cluster_metrics,
)


def test_platonic_task_specs_and_cielab_color_wheel_contracts() -> None:
    assert len(ROBO_PLATONIC_TASK_SPECS) == 6
    codes = [s["code"] for s in ROBO_PLATONIC_TASK_SPECS]
    assert codes == ["P1", "P2", "P3", "P4", "P5", "P6"]
    for spec in ROBO_PLATONIC_TASK_SPECS:
        assert spec["num_skills"] == NUM_MACRO_SKILLS
        assert len(spec["skill_names"]) == NUM_MACRO_SKILLS
        assert spec["train_prompt"] and spec["test_prompt"] and spec["zh_prompt"] and spec["fr_prompt"]

    assert len(PLATONIC_COLOR_WHEEL) == 8
    train_hues = [c["name"] for c in PLATONIC_COLOR_WHEEL if c["split"] == "train"]
    test_hues = [c["name"] for c in PLATONIC_COLOR_WHEEL if c["split"] == "test"]
    assert len(train_hues) == 3 and len(test_hues) == 5


def test_isola_mutual_knn_cka_cluster_rollout_and_auroc_cpu() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(48, 16))
    # Orthogonal rotation preserves exact Euclidean/cosine geometry -> Mutual-kNN = 1.0, CKA = 1.0
    q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    y_rot = x @ q
    y_rand = rng.normal(size=(48, 16))

    assert mutual_knn_alignment(x, y_rot, k=6) > 0.99
    assert linear_cka(x, y_rot) > 0.99
    assert mutual_knn_alignment(x, y_rand, k=6) < 0.45

    # Clean 3-class semantic cluster across 2 mixed domains -> high cross-domain probe & silhouette
    cls = np.repeat(np.arange(3), 16)
    dom = np.tile(np.array([0, 1]), 24)
    centers = np.eye(3, 12) * 4.0
    z_clean = centers[cls] + rng.normal(scale=0.15, size=(48, 12))
    cm = semantic_cluster_metrics(z_clean, cls, dom)
    assert cm["cross_domain_probe_acc"] >= 0.95
    assert cm["semantic_silhouette"] > 0.60
    assert cm["domain_invariance"] > 0.85

    # Rollout state R2 + binary AUROC + 2D PCA projection (split interleaved across all 3 classes)
    s = z_clean[:, :4] @ rng.normal(size=(4, 5))
    r2 = rollout_state_r2(z_clean[::2], s[::2], z_clean[1::2], s[1::2])
    assert r2 > 0.90

    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert binary_auroc(scores, labels) == 1.0

    xy, ev = pca_2d_projection(z_clean)
    assert xy.shape == (48, 2)
    assert 0.0 <= ev[0] <= 1.0 and 0.0 <= ev[1] <= 1.0
