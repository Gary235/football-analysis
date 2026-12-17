"""Pitch model: landmark coordinates (metres) and top-down drawing.

Coordinate system: origin at the top-left corner of the pitch as drawn,
x along the length (0..length), y along the width (0..width), metres.
"""
from __future__ import annotations

import cv2
import numpy as np


def landmarks(length: float = 105.0, width: float = 68.0) -> dict[str, tuple[float, float]]:
    """Named pitch landmarks in metres (FIFA-standard box sizes)."""
    L, W = length, width
    cy = W / 2
    pa_w, pa_d = 40.32, 16.5  # penalty area width (y span) and depth
    ga_w, ga_d = 18.32, 5.5  # goal area
    pts = {
        "corner_tl": (0, 0), "corner_tr": (L, 0), "corner_bl": (0, W), "corner_br": (L, W),
        "halfway_t": (L / 2, 0), "halfway_b": (L / 2, W), "center": (L / 2, cy),
        "pa_l_tl": (0, cy - pa_w / 2), "pa_l_bl": (0, cy + pa_w / 2),
        "pa_l_tr": (pa_d, cy - pa_w / 2), "pa_l_br": (pa_d, cy + pa_w / 2),
        "pa_r_tr": (L, cy - pa_w / 2), "pa_r_br": (L, cy + pa_w / 2),
        "pa_r_tl": (L - pa_d, cy - pa_w / 2), "pa_r_bl": (L - pa_d, cy + pa_w / 2),
        "ga_l_tr": (ga_d, cy - ga_w / 2), "ga_l_br": (ga_d, cy + ga_w / 2),
        "ga_r_tl": (L - ga_d, cy - ga_w / 2), "ga_r_bl": (L - ga_d, cy + ga_w / 2),
    }
    pts.update({
        "ga_l_tl": (0, cy - ga_w / 2), "ga_l_bl": (0, cy + ga_w / 2),
        "ga_r_tr": (L, cy - ga_w / 2), "ga_r_br": (L, cy + ga_w / 2),
        "pen_spot_l": (11, cy), "pen_spot_r": (L - 11, cy),
        "cc_l": (L / 2 - 9.15, cy), "cc_r": (L / 2 + 9.15, cy),  # centre circle, on the halfway-line axis
        "cc_t": (L / 2, cy - 9.15), "cc_b": (L / 2, cy + 9.15),
        # where the penalty arc meets the penalty-box line (16.5 m from the goal line), and goal-post feet
        "arc_l_t": (16.5, cy - 7.31), "arc_l_b": (16.5, cy + 7.31), "arc_r_t": (L - 16.5, cy - 7.31), "arc_r_b": (L - 16.5, cy + 7.31),
        "post_l_t": (0, cy - 3.66), "post_l_b": (0, cy + 3.66), "post_r_t": (L, cy - 3.66), "post_r_b": (L, cy + 3.66),
    })
    return pts


def landmark_array(names: list[str], length: float = 105.0, width: float = 68.0) -> np.ndarray:
    lm = landmarks(length, width)
    missing = [n for n in names if n not in lm]
    if missing:
        raise KeyError(f"Unknown pitch landmarks: {missing}")
    return np.array([lm[n] for n in names], dtype=np.float64)


def draw_pitch(
    length: float = 105.0,
    width: float = 68.0,
    px_per_m: int = 8,
    margin_m: float = 2.0,
    grass=(70, 130, 60),
    line=(255, 255, 255),
) -> np.ndarray:
    """Return a BGR image of a top-down pitch (with margin)."""
    s, m = px_per_m, margin_m

    def P(x: float, y: float) -> tuple[int, int]:
        return int(round((x + m) * s)), int(round((y + m) * s))

    img = np.full((int(round((width + 2 * m) * s)), int(round((length + 2 * m) * s)), 3), grass, np.uint8)
    t = max(1, s // 4)
    L, W, cy = length, width, width / 2
    cv2.rectangle(img, P(0, 0), P(L, W), line, t, cv2.LINE_AA)
    cv2.line(img, P(L / 2, 0), P(L / 2, W), line, t, cv2.LINE_AA)
    cv2.circle(img, P(L / 2, cy), int(9.15 * s), line, t, cv2.LINE_AA)
    cv2.circle(img, P(L / 2, cy), max(2, s // 3), line, -1, cv2.LINE_AA)
    for side in (0, 1):
        sx = (lambda d: d) if side == 0 else (lambda d: L - d)
        for depth, span in ((16.5, 40.32), (5.5, 18.32)):
            cv2.rectangle(img, P(sx(0), cy - span / 2), P(sx(depth), cy + span / 2), line, t, cv2.LINE_AA)
        cv2.circle(img, P(sx(11), cy), max(2, s // 3), line, -1, cv2.LINE_AA)
        # penalty arc (portion outside the box)
        ang = float(np.degrees(np.arccos((16.5 - 11) / 9.15)))
        start, end = (-ang, ang) if side == 0 else (180 - ang, 180 + ang)
        cv2.ellipse(img, P(sx(11), cy), (int(9.15 * s), int(9.15 * s)), 0, start, end, line, t, cv2.LINE_AA)
    return img


def to_canvas(xy: np.ndarray, px_per_m: int = 8, margin_m: float = 2.0) -> np.ndarray:
    """Pitch metres -> pixel coordinates on the image returned by draw_pitch."""
    return (np.asarray(xy, dtype=np.float64) + margin_m) * px_per_m
