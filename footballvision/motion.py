"""Camera-motion compensation for hand-held / panning footage.

Estimates a homography mapping the current frame into the coordinate frame of
the first frame (where pitch calibration was done) by chaining sparse optical
flow between consecutive processed frames. Drift accumulates over long clips;
re-anchoring on pitch landmarks (learned keypoints) is the real fix.
"""
from __future__ import annotations

import cv2
import numpy as np


class CameraMotion:
    def __init__(self, work_width: int = 960, max_corners: int = 800):
        self.work_width, self.max_corners = work_width, max_corners
        self.prev: np.ndarray | None = None
        self.M = np.eye(3)  # current frame -> first frame (in input-frame pixels)
        self.s = 1.0
        self.lost = False  # True when the last step was rejected or the accumulated motion became implausible

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        self.s = self.work_width / frame.shape[1]
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)

    def update(self, frame: np.ndarray, boxes_xyxy: np.ndarray | None = None) -> np.ndarray:
        g = self._gray(frame)
        if self.prev is not None:
            mask = np.full(g.shape, 255, np.uint8)
            # ignore the bottom 25% (foreground heads/hands that move with the camera operator)
            mask[int(0.75 * g.shape[0]):] = 0
            if boxes_xyxy is not None:
                for x1, y1, x2, y2 in (np.asarray(boxes_xyxy) * self.s).astype(int):
                    mask[max(y1 - 4, 0):y2 + 4, max(x1 - 4, 0):x2 + 4] = 0
            p0 = cv2.goodFeaturesToTrack(self.prev, self.max_corners, 0.01, 8, mask=mask)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, winSize=(31, 31), maxLevel=4)
                ok = st.ravel() == 1
                if ok.sum() >= 12:
                    # cur -> prev
                    Hs, inl = cv2.findHomography(p1[ok], p0[ok], cv2.RANSAC, 2.0)
                    if Hs is not None and inl is not None and inl.sum() >= 10 and self._plausible(Hs):
                        D = np.diag([self.s, self.s, 1.0])
                        H_cp = np.linalg.inv(D) @ Hs @ D
                        self.M = self.M @ H_cp
                        self.M /= self.M[2, 2]
                        self.lost = not self._plausible(self.M, cumulative=True)
                    else:
                        self.lost = True
        self.prev = g
        return self.M

    @staticmethod
    def _plausible(H: np.ndarray, cumulative: bool = False) -> bool:
        """Reject wild homographies (fast zoom, cuts, textureless frames): scale, shear and perspective bounds."""
        H = H / H[2, 2]
        det = abs(np.linalg.det(H[:2, :2]))
        lo, hi = (0.1, 10.0) if cumulative else (0.6, 1.6)
        return lo < det < hi and abs(H[2, 0]) < 2e-3 and abs(H[2, 1]) < 2e-3

