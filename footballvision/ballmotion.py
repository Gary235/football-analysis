"""Ball candidates from motion on a FIXED camera (panorama, tripod): background subtraction + small round blobs.

Why: on SoccerTrack v2 the COCO "sports ball" class fires mostly on static things (97 % of its candidates sat in 30 fixed 20-px cells:
lights, logos, painted spots) and found the real ball (about 8 px wide) in only 12 % of frames even at confidence 0.02. A moving small
blob is a much better proposal; a per-blob score and the temporal ball filter then choose among proposals.
Not for moving (broadcast) cameras: there everything moves; use the detector there.
"""
from __future__ import annotations

import cv2
import numpy as np


class MotionBallProposer:
    def __init__(self, min_area: int = 6, max_area: int = 220, history: int = 60, var_threshold: float = 24.0, max_aspect: float = 2.2,
                 work_scale: float = 1.0):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=False)
        self.min_area, self.max_area, self.max_aspect, self.s = min_area, max_area, max_aspect, work_scale
        self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def __call__(self, frame: np.ndarray, person_xyxy: np.ndarray | None = None, top: int = 30) -> np.ndarray:
        """Returns K x 6: x1, y1, x2, y2, score, overlaps_person (1 if the blob touches a person box). Original pixels."""
        img = frame if self.s == 1.0 else cv2.resize(frame, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)
        fg = self.bg.apply(img)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k)
        n, _lab, st, _cen = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n <= 1:
            return np.zeros((0, 6), np.float32)
        x, y, w, h, a = st[1:, 0], st[1:, 1], st[1:, 2], st[1:, 3], st[1:, 4]
        asp = np.maximum(w, h) / np.maximum(np.minimum(w, h), 1)
        fill = a / np.maximum(w * h, 1)
        keep = (a >= self.min_area * self.s ** 2) & (a <= self.max_area * self.s ** 2) & (asp <= self.max_aspect) & (fill >= 0.35)
        if not keep.any():
            return np.zeros((0, 6), np.float32)
        b = np.c_[x[keep], y[keep], x[keep] + w[keep], y[keep] + h[keep]].astype(np.float32) / self.s
        # brightness of the blob vs its surround: the ball is usually lighter than the grass
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sc = np.zeros(len(b), np.float32)
        for i, (x1, y1, x2, y2) in enumerate(b.astype(int)):
            inner = gray[y1:y2 + 1, x1:x2 + 1]
            pad = gray[max(0, y1 - 4):y2 + 5, max(0, x1 - 4):x2 + 5]
            if inner.size and pad.size:
                sc[i] = float(inner.mean()) - float(np.median(pad))
        ov = np.zeros(len(b), np.float32)
        if person_xyxy is not None and len(person_xyxy):
            P = np.asarray(person_xyxy, np.float32)
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            ov = ((cx[:, None] >= P[None, :, 0] - 2) & (cx[:, None] <= P[None, :, 2] + 2) & (cy[:, None] >= P[None, :, 1] - 2)
                  & (cy[:, None] <= P[None, :, 3] + 2)).any(axis=1).astype(np.float32)
        out = np.c_[b, sc, ov]
        out = out[np.argsort(-(out[:, 4] - 30 * out[:, 5]))][:top]
        return out.astype(np.float32)
