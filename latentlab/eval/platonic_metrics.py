"""Platonic Representation Alignment & World-Model Geometry Metrics (`platonic_metrics.py`).

Implements the core representational alignment and semantic distribution metrics from
Huh, Cheung, Wang & Isola (ICML 2024, arXiv:2405.07987), *The Platonic Representation Hypothesis*:
  1. `mutual_knn_alignment(X, Y, k)` — Exact Mutual k-Nearest Neighbor overlap across modalities/views/robots
  2. `linear_cka(X, Y)`              — Centered Kernel Alignment (Kornblith et al. / Huh & Isola)
  3. `semantic_cluster_metrics(Z, labels, domains)` — Semantic Silhouette + Cross-Domain Linear Probe Acc
  4. `rollout_state_r2(Z_pred, S_true)` — Ridge-regression R² from H-step open-loop rolled-out latents to 3D physics
  5. `pca_2d_projection(Z)`          — Deterministic 2D SVD/PCA projection for visualizing latent semantic distribution
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def mutual_knn_alignment(x: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    """Exact Mutual k-NN alignment score in [0, 1] (Huh & Isola, ICML 2024, arXiv:2405.07987)."""
    xn = _l2_normalize(x)
    yn = _l2_normalize(y)
    n = min(xn.shape[0], yn.shape[0])
    if n < 4:
        return 0.0
    xn, yn = xn[:n], yn[:n]
    kk = max(1, min(int(k), n - 2))

    sim_x = xn @ xn.T
    sim_y = yn @ yn.T
    np.fill_diagonal(sim_x, -np.inf)
    np.fill_diagonal(sim_y, -np.inf)

    nn_x = np.argpartition(-sim_x, kth=kk - 1, axis=1)[:, :kk]
    nn_y = np.argpartition(-sim_y, kth=kk - 1, axis=1)[:, :kk]

    overlap = 0.0
    for i in range(n):
        overlap += len(set(nn_x[i].tolist()).intersection(nn_y[i].tolist())) / float(kk)
    return float(overlap / n)


def linear_cka(x: np.ndarray, y: np.ndarray, eps: float = 1e-10) -> float:
    """Centered Linear CKA in [0, 1] between two `(N, D)` representation matrices."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = min(xa.shape[0], ya.shape[0])
    if n < 3:
        return 0.0
    xa = xa[:n] - xa[:n].mean(axis=0, keepdims=True)
    ya = ya[:n] - ya[:n].mean(axis=0, keepdims=True)
    cross = xa.T @ ya
    hsic_xy = float(np.sum(cross * cross))
    hsic_xx = float(np.sum((xa.T @ xa) ** 2))
    hsic_yy = float(np.sum((ya.T @ ya) ** 2))
    denom = float(np.sqrt(max(eps, hsic_xx * hsic_yy)))
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def semantic_cluster_metrics(
    z: np.ndarray,
    semantic_labels: np.ndarray,
    domain_ids: np.ndarray,
    ridge: float = 1.0,
) -> Dict[str, float]:
    """Measure semantic cluster tightness & cross-domain (unseen color/object/view/robot) transfer."""
    zn = _l2_normalize(z)
    labels = np.asarray(semantic_labels, dtype=np.int64).reshape(-1)
    doms = np.asarray(domain_ids, dtype=np.int64).reshape(-1)
    n = min(zn.shape[0], labels.shape[0], doms.shape[0])
    zn, labels, doms = zn[:n], labels[:n], doms[:n]
    dist = np.clip(1.0 - (zn @ zn.T), 0.0, 2.0)

    def _sil(cls_arr: np.ndarray) -> float:
        uniq = np.unique(cls_arr)
        if len(uniq) < 2:
            return 0.0
        scores = []
        for i in range(n):
            same = cls_arr == cls_arr[i]
            same[i] = False
            if not np.any(same):
                continue
            a_i = float(dist[i, same].mean())
            b_i = min(float(dist[i, cls_arr == c].mean()) for c in uniq if c != cls_arr[i])
            scores.append((b_i - a_i) / max(a_i, b_i, 1e-8))
        return float(np.mean(scores)) if scores else 0.0

    sem_sil = _sil(labels)
    dom_sil = _sil(doms)

    tr_mask = doms == 0
    te_mask = doms == 1
    probe_acc = 0.0
    if np.any(tr_mask) and np.any(te_mask):
        z_tr, y_tr = zn[tr_mask], labels[tr_mask]
        z_te, y_te = zn[te_mask], labels[te_mask]
        classes = np.unique(labels)
        y_oh = np.zeros((z_tr.shape[0], len(classes)), dtype=np.float64)
        cls_to_idx = {int(c): idx for idx, c in enumerate(classes)}
        for i, c in enumerate(y_tr):
            y_oh[i, cls_to_idx[int(c)]] = 1.0
        x_tr = np.concatenate([z_tr, np.ones((z_tr.shape[0], 1))], axis=1)
        x_te = np.concatenate([z_te, np.ones((z_te.shape[0], 1))], axis=1)
        reg = ridge * np.eye(x_tr.shape[1], dtype=np.float64)
        reg[-1, -1] = 1e-4
        w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_oh)
        preds = classes[np.argmax(x_te @ w, axis=1)]
        probe_acc = float(np.mean(preds == y_te))

    return {
        "semantic_silhouette": round(sem_sil, 4),
        "domain_invariance": round(float(np.clip(1.0 - max(0.0, dom_sil), 0.0, 1.0)), 4),
        "cross_domain_probe_acc": round(probe_acc, 4),
    }


def rollout_state_r2(
    z_train: np.ndarray,
    s_train: np.ndarray,
    z_rollout_test: np.ndarray,
    s_true_test: np.ndarray,
    ridge: float = 1.0,
) -> float:
    """Measure open-loop H-step latent rollout physics fidelity via linear readout R² in [0, 1]."""
    zt = np.asarray(z_train, dtype=np.float64)
    st = np.asarray(s_train, dtype=np.float64)
    zr = np.asarray(z_rollout_test, dtype=np.float64)
    sr = np.asarray(s_true_test, dtype=np.float64)
    if zt.shape[0] < 8 or zr.shape[0] < 4:
        return 0.0
    mu = zt.mean(axis=0, keepdims=True)
    sd = zt.std(axis=0, keepdims=True) + 1e-6
    x_tr = np.concatenate([(zt - mu) / sd, np.ones((zt.shape[0], 1))], axis=1)
    x_te = np.concatenate([(zr - mu) / sd, np.ones((zr.shape[0], 1))], axis=1)
    reg = ridge * np.eye(x_tr.shape[1], dtype=np.float64)
    reg[-1, -1] = 1e-4
    w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ st)
    pred = x_te @ w
    ss_res = float(np.sum((sr - pred) ** 2))
    ss_tot = float(np.sum((sr - sr.mean(axis=0, keepdims=True)) ** 2)) + 1e-8
    return float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC for physics-shift latent surprise detection."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(wins / (len(pos) * len(neg)))


def pca_2d_projection(z: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Deterministic 2D SVD projection of normalized embeddings + explained variance ratios."""
    zn = _l2_normalize(z)
    zc = zn - zn.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(zc, full_matrices=False)
    coords = u[:, :2] * s[:2]
    coords = coords / (float(np.max(np.abs(coords))) + 1e-8)
    tot_var = float(np.sum(s**2)) + 1e-8
    ev = (float((s[0] ** 2) / tot_var), float((s[1] ** 2) / tot_var) if len(s) > 1 else 0.0)
    return coords.astype(np.float32), ev


__all__ = [
    "binary_auroc",
    "linear_cka",
    "mutual_knn_alignment",
    "pca_2d_projection",
    "rollout_state_r2",
    "semantic_cluster_metrics",
]
