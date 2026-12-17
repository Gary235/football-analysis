"""Independent verification of a calibration: do projected pitch lines land on white line pixels?"""
from __future__ import annotations

import cv2
import numpy as np

from .pitchmodel import pitch_polylines, project, sample_line_points

_SAMPLES = None


def line_samples() -> np.ndarray:
    global _SAMPLES
    if _SAMPLES is None:
        _SAMPLES = sample_line_points(pitch_polylines(), 0.4)
    return _SAMPLES


def line_mask(frame: np.ndarray, work_width: int = 960) -> tuple[np.ndarray, float]:
    """Boolean mask of thin bright lines on grass, at `work_width` (returns mask, scale)."""
    s = min(1.0, work_width / frame.shape[1])
    small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    k = max(5, int(round(0.016 * small.shape[1])) | 1)  # a line is thinner than ~1.6 % of the width
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # grass nearby: line pixels sit in a green neighbourhood (rejects ad boards, stands, graphics)
    grass = ((hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 40)).astype(np.uint8)
    near_grass = cv2.dilate(grass, np.ones((k, k), np.uint8)) > 0
    thr = max(18, float(np.percentile(th[near_grass], 96)) if near_grass.any() else 30)
    return (th > thr) & near_grass & (hsv[..., 1] < 110), s


def line_support(frame_or_mask, H_pitch2img: np.ndarray, work_width: int = 960, tol_px: float = 3.0, grass_frac: float | None = None) -> dict:
    """Fraction of visible projected line samples lying within tol_px of a detected line pixel.

    Returns dict(support, visible_m, n_visible). `support` is meaningless when few samples are visible, which the
    caller must check (visible_m)."""
    if isinstance(frame_or_mask, tuple):
        mask, s = frame_or_mask
    else:
        mask, s = line_mask(frame_or_mask, work_width)
    h, w = mask.shape
    dt = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    q = project(H_pitch2img, line_samples()) * s
    ok = ~np.isnan(q).any(axis=1)
    ok &= (q[:, 0] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] >= 0) & (q[:, 1] < h - 1)
    if ok.sum() < 5:
        return dict(support=0.0, visible_m=0.0, n_visible=int(ok.sum()))
    d = dt[q[ok, 1].astype(int), q[ok, 0].astype(int)]
    return dict(support=float((d <= tol_px).mean()), visible_m=float(ok.sum() * 0.4), n_visible=int(ok.sum()))
