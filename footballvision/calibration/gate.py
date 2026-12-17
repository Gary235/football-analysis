"""Geometry plausibility and the confidence gate. Low confidence means NO calibration (positions/distance/speed are n/a)."""
from __future__ import annotations

import numpy as np

from .pitchmodel import L_DEF, W_DEF, project

CONF_THRESHOLD = 0.5  # frames below this are not calibrated; documented and measured in docs/CALIBRATION.md


def plausibility(H_img2pitch: np.ndarray, frame_w: int, frame_h: int, L: float = L_DEF, W: float = W_DEF) -> dict:
    """Hard geometric checks on an image->pitch homography (pitch metres, top-left origin).

    Footprint = the lower 60 % of the frame (sky/stands above are not on the ground plane). Rejects: points behind the horizon, non-convex/degenerate footprints, absurd visible area, a view centre far off the
    pitch, extreme perspective (too grazing) and wildly different scales across the image."""
    Hm = np.asarray(H_img2pitch, float)
    res = dict(ok=False, reason="", area_m2=0.0, centre=(np.nan, np.nan), scale_ratio=np.nan)
    if not np.isfinite(Hm).all() or abs(np.linalg.det(Hm)) < 1e-18:
        res["reason"] = "singular"; return res
    px = np.array([[0, 0.4 * frame_h], [frame_w, 0.4 * frame_h], [frame_w, frame_h], [0, frame_h], [frame_w / 2, frame_h / 2],
                   [frame_w / 2, frame_h * 0.95]], float)
    q = np.c_[px, np.ones(len(px))] @ Hm.T
    if (q[:, 2] <= 0).any():  # the field region of the frame (below 40 % height) must lie in front of the horizon
        res["reason"] = "horizon inside the field region"; return res
    P = q[:, :2] / q[:, 2:3]
    quad = P[:4]
    cross = [np.cross(quad[(i + 1) % 4] - quad[i], quad[(i + 2) % 4] - quad[(i + 1) % 4]) for i in range(4)]
    if not (all(c > 0 for c in cross) or all(c < 0 for c in cross)):
        res["reason"] = "non-convex footprint"; return res
    area = 0.5 * abs(sum(quad[i, 0] * quad[(i + 1) % 4, 1] - quad[(i + 1) % 4, 0] * quad[i, 1] for i in range(4)))
    centre = P[4]
    # metres per pixel near the bottom vs the top edge of the frame (perspective strength)
    def mpp(y):
        a = np.array([[frame_w * 0.4, y], [frame_w * 0.6, y]], float)
        b = np.c_[a, np.ones(2)] @ Hm.T
        return np.linalg.norm(b[0, :2] / b[0, 2] - b[1, :2] / b[1, 2]) / (0.2 * frame_w)
    top, bot = mpp(frame_h * 0.35), mpp(frame_h * 0.95)
    ratio = max(top, bot) / max(min(top, bot), 1e-9)
    res.update(area_m2=float(area), centre=(float(centre[0]), float(centre[1])), scale_ratio=float(ratio))
    if area < 40:
        res["reason"] = "visible area too small"
    elif area > 15000:
        res["reason"] = "visible area absurd (> pitch+surround)"  # a real pitch is 7140 m2; wide shots see some surround too
    elif not (-30 <= centre[0] <= L + 30 and -30 <= centre[1] <= W + 30):
        res["reason"] = "view centre far outside the pitch"
    elif ratio > 40:
        res["reason"] = "extreme perspective"
    else:
        res["ok"] = True
    return res


def combine_confidence(support: float, visible_m: float, rep_err: float | None, n_keypoints: int | None, plaus_ok: bool,
                       age_frames: int = 0, motion_ok: bool = True, max_age: int = 150) -> float:
    """Single 0..1 confidence. Hard zeros: implausible geometry, too little visible line (cannot verify), failed motion tracking.

    support: share of visible projected line samples within 3 px of a detected line (independent check, our own code)
    rep_err: backend reprojection error in metres-equivalent (lower is better) when the homography came from a detector
    age_frames: frames since the nearest keyframe when propagated by camera-motion estimation"""
    if not plaus_ok or not motion_ok or visible_m < 25.0:
        return 0.0
    c = 0.75 * min(support / 0.6, 1.0)  # 0.6 support (imperfect line mask) already counts as fully verified
    if rep_err is not None:
        c += 0.15 * max(0.0, 1.0 - rep_err / 6.0)
    if n_keypoints is not None:
        c += 0.10 * min(n_keypoints / 8.0, 1.0)
    else:
        c += 0.10 * 0.5
    c *= max(0.0, 1.0 - age_frames / max_age)
    return float(np.clip(c, 0.0, 1.0))
