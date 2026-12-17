"""Ground-truth evaluation helpers (image-space IoU matching, pitch-space matching, team/role scoring)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """xyxy x xyxy -> IoU matrix."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def match(cost: np.ndarray, gate: float) -> list[tuple[int, int]]:
    """Hungarian matching on a cost matrix, keeping only pairs with cost <= gate."""
    if cost.size == 0:
        return []
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(r, c) if cost[i, j] <= gate]


def match_iou(pred_xyxy: np.ndarray, gt_xyxy: np.ndarray, thr: float = 0.5) -> list[tuple[int, int]]:
    return match(1.0 - iou_matrix(pred_xyxy, gt_xyxy), 1.0 - thr)


def best_permutation_accuracy(pairs: list[tuple[int, int]], n_pred: int = 2, n_gt: int = 2) -> tuple[float, dict[int, int]]:
    """pairs of (our team id, gt team id): accuracy under the best one-to-one mapping of our ids to gt ids.
    Our ids outside range(n_pred) (unknown / outlier) count as wrong."""
    import itertools
    if not pairs:
        return float("nan"), {}
    best = (-1.0, {})
    for perm in itertools.permutations(range(n_gt), n_pred):
        m = dict(zip(range(n_pred), perm))
        acc = np.mean([m.get(p, -99) == g for p, g in pairs])
        if acc > best[0]:
            best = (float(acc), m)
    return best


def summarise(err: np.ndarray) -> dict:
    err = np.asarray(err, float)
    if len(err) == 0:
        return dict(n=0)
    return dict(n=int(len(err)), median=round(float(np.median(err)), 2), mean=round(float(err.mean()), 2),
                p90=round(float(np.percentile(err, 90)), 2), within_2m=round(float((err <= 2).mean()), 3),
                within_5m=round(float((err <= 5).mean()), 3))
