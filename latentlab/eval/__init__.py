"""Evaluation metrics for LatentLab & LatentBench (including Platonic Representation Alignment)."""

from latentlab.eval.platonic_metrics import (
    binary_auroc,
    linear_cka,
    mutual_knn_alignment,
    pca_2d_projection,
    rollout_state_r2,
    semantic_cluster_metrics,
)

__all__ = [
    "binary_auroc",
    "linear_cka",
    "mutual_knn_alignment",
    "pca_2d_projection",
    "rollout_state_r2",
    "semantic_cluster_metrics",
]
