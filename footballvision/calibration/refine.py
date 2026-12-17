"""Line-based refinement of a calibration: nudge the homography so projected pitch lines sit on detected line pixels.

Used to polish clicked / propagated calibrations. It can only fix small errors (a few percent of the frame), by design:
the objective has many local minima (every painted line looks like every other one)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from .lines import line_mask, line_samples
from .pitchmodel import project


def refine_homography(frame_or_mask, H_pitch2img: np.ndarray, max_shift_px: float = 25.0, cap_px: float = 40.0) -> tuple[np.ndarray, dict]:
    mask, s = frame_or_mask if isinstance(frame_or_mask, tuple) else line_mask(frame_or_mask)
    dt = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    h, w = dt.shape
    samples = line_samples()[::2]
    q0 = project(H_pitch2img, samples) * s
    vis = ~np.isnan(q0).any(axis=1) & (q0[:, 0] > 2) & (q0[:, 0] < w - 3) & (q0[:, 1] > 2) & (q0[:, 1] < h - 3)
    if vis.sum() < 20:
        return H_pitch2img, dict(improved=False, reason="too few visible line samples")
    # parametrise by the image displacement of 4 anchor pitch points spread over the visible samples
    pv = samples[vis]
    lo, hi = pv.min(axis=0), pv.max(axis=0)
    anchors = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]], np.float32)
    a_img = (project(H_pitch2img, anchors)).astype(np.float32)
    if np.isnan(a_img).any():
        return H_pitch2img, dict(improved=False, reason="anchors behind horizon")

    def Hof(delta):
        Hn = cv2.getPerspectiveTransform(anchors, a_img + delta.reshape(4, 2).astype(np.float32))
        return Hn

    def resid(delta):
        q = project(Hof(delta), samples) * s
        ok = ~np.isnan(q).any(axis=1) & (q[:, 0] > 0) & (q[:, 0] < w - 1) & (q[:, 1] > 0) & (q[:, 1] < h - 1)
        d = np.full(len(samples), cap_px, np.float64)
        d[ok] = np.minimum(map_coordinates(dt, [q[ok, 1], q[ok, 0]], order=1), cap_px)
        return np.concatenate([d, 0.02 * delta])  # light prior against drifting

    r0 = resid(np.zeros(8))[:len(samples)].mean()
    res = least_squares(resid, np.zeros(8), loss="soft_l1", f_scale=2.0, bounds=(-max_shift_px / s, max_shift_px / s), x_scale=5.0, diff_step=0.5, max_nfev=80)
    Hn = Hof(res.x)
    r1 = resid(res.x)[:len(samples)].mean()
    return (Hn / Hn[2, 2], dict(improved=bool(r1 < r0), cost_before=float(r0), cost_after=float(r1), max_shift_px=float(np.abs(res.x).max())))
