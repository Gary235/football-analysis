"""Pitch line model (metres, origin top-left, x along length 0..105, y along width 0..68) and projection helpers."""
from __future__ import annotations

import numpy as np

L_DEF, W_DEF = 105.0, 68.0


def pitch_polylines(L: float = L_DEF, W: float = W_DEF, n_arc: int = 40) -> list[np.ndarray]:
    """All painted lines as polylines (Nx2, pitch metres). Goal posts/crossbars are ignored (not on the ground)."""
    cy = W / 2
    lines = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float), np.array([[L / 2, 0], [L / 2, W]], float)]
    for x0, s in ((0.0, 1), (L, -1)):
        for d, hw in ((16.5, 20.16), (5.5, 9.16)):
            lines.append(np.array([[x0, cy - hw], [x0 + s * d, cy - hw], [x0 + s * d, cy + hw], [x0, cy + hw]], float))
        # penalty arc: part of the 9.15 m circle around the spot (11 m) outside the box (x > 16.5)
        ang = np.arccos((16.5 - 11) / 9.15)
        t = np.linspace(-ang, ang, n_arc)
        lines.append(np.stack([x0 + s * (11 + 9.15 * np.cos(t)), cy + 9.15 * np.sin(t)], 1))
    t = np.linspace(0, 2 * np.pi, 2 * n_arc)
    lines.append(np.stack([L / 2 + 9.15 * np.cos(t), cy + 9.15 * np.sin(t)], 1))
    return lines


def sample_line_points(polys: list[np.ndarray], step_m: float = 0.5) -> np.ndarray:
    pts = []
    for p in polys:
        for a, b in zip(p[:-1], p[1:]):
            n = max(int(np.linalg.norm(b - a) / step_m), 1)
            pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(pts)


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to Nx2 points (returns NaN where the point is at/behind the horizon)."""
    p = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / q[:, 2:3]
    out[q[:, 2] <= 1e-9] = np.nan
    return out


def draw_pitch_lines(img: np.ndarray, H_pitch2img: np.ndarray, color=(0, 0, 255), thickness: int = 2) -> np.ndarray:
    import cv2
    h, w = img.shape[:2]
    for poly in pitch_polylines():
        q = project(H_pitch2img, poly)
        for a, b in zip(q[:-1], q[1:]):
            if np.isnan(a).any() or np.isnan(b).any() or max(abs(a).max(), abs(b).max()) > 20000:
                continue
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, thickness, cv2.LINE_AA)
    return img
