"""Grass/pitch mask: drops detections that are not standing on the pitch
(spectators, photographers, stewards, adjacent areas)."""
from __future__ import annotations

import cv2
import numpy as np


def pitch_mask(frame: np.ndarray, scale: float = 0.25, close_px: int = 15) -> np.ndarray:
    """Boolean mask (at `scale` of the frame size) of the playing surface.

    Green pixels, closed so players/lines inside the pitch are filled, keeping
    only large connected regions.
    """
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = ((h > 32) & (h < 85) & (s > 60) & (v > 50)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(green, connectivity=8)
    keep = np.zeros_like(green)
    min_area = 0.02 * green.size
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    return keep > 0


def on_pitch(mask: np.ndarray, foot_xy: np.ndarray, scale: float = 0.25, tol_px: int = 2) -> np.ndarray:
    """Which foot points (full-frame pixels) land on/near the pitch mask."""
    out = np.zeros(len(foot_xy), bool)
    hh, ww = mask.shape
    for i, (x, y) in enumerate(np.asarray(foot_xy).reshape(-1, 2)):
        cx, cy = int(x * scale), int((y - 3) * scale)
        x0, x1 = max(cx - tol_px, 0), min(cx + tol_px + 1, ww)
        y0, y1 = max(cy - 1, 0), min(cy + 2, hh)  # only the row at the feet: grass *behind* a person does not count
        out[i] = bool(x1 > x0 and y1 > y0 and mask[y0:y1, x0:x1].any())
    return out


def grass_lab(frame: np.ndarray, mask: np.ndarray, scale: float = 0.25) -> np.ndarray | None:
    """Median Lab colour of the pitch surface (OpenCV 8-bit Lab), used as the
    reference when estimating kit colours."""
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    px = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[mask]
    return np.median(px.astype(np.float64), axis=0) if len(px) > 50 else None


def near_pitch(mask: np.ndarray, xy: np.ndarray, scale: float = 0.25, r_px: int = 10) -> np.ndarray:
    """Points (e.g. the ball, which may be airborne) within r_px mask-pixels of the pitch."""
    out = np.zeros(len(xy), bool)
    hh, ww = mask.shape
    for i, (x, y) in enumerate(np.asarray(xy).reshape(-1, 2)):
        cx, cy = int(x * scale), int(y * scale)
        out[i] = bool(mask[max(cy - r_px, 0):min(cy + r_px + 1, hh), max(cx - r_px, 0):min(cx + r_px + 1, ww)].any())
    return out
