"""Homography and pitch-space geometry helpers (pure numpy/OpenCV, no models)."""
from __future__ import annotations

import cv2
import numpy as np


def compute_homography(
    image_pts: np.ndarray, pitch_pts: np.ndarray, ransac_threshold: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate H mapping image pixels -> pitch metres. Needs >= 4 points.

    Returns (H, inlier_mask). With exactly 4 points RANSAC is skipped.
    """
    src = np.asarray(image_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(pitch_pts, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst):
        raise ValueError("image_pts and pitch_pts must have the same length")
    if len(src) < 4:
        raise ValueError("At least 4 point correspondences are required")
    method = 0 if (len(src) == 4 or ransac_threshold <= 0) else cv2.RANSAC  # threshold <= 0: plain least squares (noisy clicks)
    H, mask = cv2.findHomography(src, dst, method, ransac_threshold)
    if H is None:
        raise ValueError("Homography estimation failed (degenerate points?)")
    return H, (mask.ravel().astype(bool) if mask is not None else np.ones(len(src), bool))


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map Nx2 points through H (with perspective divide)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts.copy()
    out = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.asarray(H, dtype=np.float64))
    return out.reshape(-1, 2)


def reprojection_error(H: np.ndarray, image_pts: np.ndarray, pitch_pts: np.ndarray) -> float:
    """Mean error in pitch units (metres) after mapping image_pts through H."""
    mapped = apply_homography(H, image_pts)
    return float(np.linalg.norm(mapped - np.asarray(pitch_pts, dtype=np.float64), axis=1).mean())


def invert_homography(H: np.ndarray) -> np.ndarray:
    return np.linalg.inv(H)


def bbox_foot_points(xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of each box (where a player touches the ground)."""
    b = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], axis=1)


def bbox_centers(xyxy: np.ndarray) -> np.ndarray:
    b = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], axis=1)


def inside_pitch(xy: np.ndarray, length: float = 105.0, width: float = 68.0, margin: float = 0.0) -> np.ndarray:
    """Boolean mask: which pitch-space points lie within the pitch (+/- margin)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return (
        (xy[:, 0] >= -margin) & (xy[:, 0] <= length + margin)
        & (xy[:, 1] >= -margin) & (xy[:, 1] <= width + margin)
    )


class HomographySmoother:
    """Exponential smoothing of a stream of homographies (normalised so H[2,2]=1).

    Averaging matrix entries is an approximation that works well when frame to
    frame change is small. Large jumps (cuts, bad detections) reset the filter.
    """

    def __init__(self, alpha: float = 0.2, reset_threshold_m: float = 8.0, probe_pts: np.ndarray | None = None):
        self.alpha = alpha
        self.reset_threshold_m = reset_threshold_m
        self.probe = np.array([[0.0, 0.0], [1920.0, 0.0], [1920.0, 1080.0], [0.0, 1080.0]]) if probe_pts is None else probe_pts
        self.H: np.ndarray | None = None

    @staticmethod
    def _norm(H: np.ndarray) -> np.ndarray:
        return H / H[2, 2]

    def update(self, H: np.ndarray | None) -> np.ndarray | None:
        """Feed a new estimate (or None if unavailable); return the smoothed H."""
        if H is None:
            return self.H
        H = self._norm(np.asarray(H, dtype=np.float64))
        if self.H is None:
            self.H = H
            return self.H
        jump = np.linalg.norm(apply_homography(H, self.probe) - apply_homography(self.H, self.probe), axis=1).max()
        if jump > self.reset_threshold_m:
            self.H = H
        else:
            self.H = self._norm((1 - self.alpha) * self.H + self.alpha * H)
        return self.H


def warp_boxes(M: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Axis-aligned bounding boxes of the four corners of each box mapped through homography M."""
    b = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    if len(b) == 0:
        return b
    corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1).reshape(-1, 2)
    w = apply_homography(M, corners).reshape(-1, 4, 2)
    return np.concatenate([w.min(axis=1), w.max(axis=1)], axis=1)
