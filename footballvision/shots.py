"""Shot (cut) detection and wide-shot selection for broadcast-style clips."""
from __future__ import annotations

import cv2
import numpy as np


def detect_cuts(path: str, step: int = 2, thresh: float = 0.4, diff_thresh: float = 60.0) -> tuple[list[tuple[int, int]], float, int]:
    """Hard cuts via HSV-histogram correlation between consecutive sampled frames.
    Returns ([(start_frame, end_frame)], fps, n_frames)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    prev, pg, cuts, i = None, None, [0], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            small = cv2.resize(f, (160, 90))
            h = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [24, 16], [0, 180, 0, 256])
            cv2.normalize(h, h)
            g = cv2.cvtColor(cv2.resize(f, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None and (cv2.compareHist(prev, h, cv2.HISTCMP_CORREL) < thresh
                                     or float(np.abs(g - pg).mean()) > diff_thresh):
                cuts.append(i)  # histogram jump OR big structural change (two grassy shots share histograms)
            prev, pg = h, g
        i += 1
    cap.release()
    cuts.append(i)
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a], fps, i


def grass_fraction(frame: np.ndarray) -> float:
    hsv = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 0] > 32) & (hsv[..., 0] < 85) & (hsv[..., 1] > 60) & (hsv[..., 2] > 50)).mean())


def classify_shot(path: str, start: int, end: int, n: int = 5, min_grass: float = 0.25, detector=None,
                  max_person_h: float = 0.40, min_people: int = 4) -> dict:
    """Wide tactical shot = visible grass AND (when a detector is given) several small people:
    >= `min_people` persons whose median box height is <= `max_person_h` of the frame. Grass alone
    passes player close-ups and goal-mouth replays (seen on the first Kaggle clip)."""
    cap = cv2.VideoCapture(str(path))
    fr, heights, counts = [], [], []
    for k in np.linspace(start, max(start, end - 1), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, f = cap.read()
        if ok:
            fr.append(grass_fraction(f))
            if detector is not None:
                from .fieldmask import on_pitch, pitch_mask
                from .geometry import bbox_foot_points
                b = detector(f).players.xyxy
                b = b[on_pitch(pitch_mask(f), bbox_foot_points(b))] if len(b) else b  # spectators/stands don't count
                counts.append(len(b))
                heights.extend(((b[:, 3] - b[:, 1]) / f.shape[0]).tolist())
    cap.release()
    g = float(np.median(fr)) if fr else 0.0
    wide = g >= min_grass
    out = dict(start=start, end=end, grass=round(g, 3))
    if detector is not None:
        out.update(people=float(np.median(counts)) if counts else 0.0, person_h=round(float(np.median(heights)), 3) if heights else None)
        wide = wide and out["people"] >= min_people and out["person_h"] is not None and out["person_h"] <= max_person_h
    out["wide"] = wide
    return out
