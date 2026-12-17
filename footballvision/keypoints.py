"""Pitch registration: image <-> pitch homography.

Two sources of correspondences:
 1. Manual calibration (JSON, a handful of clicked landmarks) - works today for
    a fixed camera.
 2. Learned keypoint detector (YOLO-pose style) - interface only; needs a model
    trained on pitch landmarks (see README).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from .geometry import HomographySmoother, compute_homography
from .pitch import landmark_array


class KeypointSource(Protocol):
    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (image_pts Nx2, pitch_pts Nx2 in metres) or None if unavailable."""


def load_calibration(path: str | Path, length: float = 105.0, width: float = 68.0) -> tuple[np.ndarray, np.ndarray]:
    """Read {"points": [{"name": "corner_tl", "image": [x, y]}, ...]}."""
    data = json.loads(Path(path).read_text())
    pts = data["points"]
    names = [p["name"] for p in pts]
    img = np.array([p["image"] for p in pts], dtype=np.float64)
    return img, landmark_array(names, length, width)


class StaticCalibration:
    """Fixed camera: the same correspondences for every frame."""

    def __init__(self, image_pts: np.ndarray, pitch_pts: np.ndarray):
        self.image_pts, self.pitch_pts = image_pts, pitch_pts

    def __call__(self, frame: np.ndarray):
        return self.image_pts, self.pitch_pts


class LearnedKeypointDetector:  # pragma: no cover - stub
    """Placeholder for a YOLO-pose pitch keypoint model.

    Expected behaviour: detect visible landmarks per frame, keep those above a
    confidence threshold, return their image positions with the matching
    entries of `pitch.landmarks()`. Not implemented in Phase 1 skeleton.
    """

    def __init__(self, weights: str):
        raise NotImplementedError("Train/provide a pitch keypoint model; see README 'Pitch keypoints'.")


class PitchMapper:
    """Turns a keypoint source into a (smoothed) homography per frame."""

    def __init__(self, source: KeypointSource | None, alpha: float = 0.2, ransac_threshold: float = 5.0):
        self.source = source
        self.ransac = ransac_threshold
        self.smoother = HomographySmoother(alpha=alpha)

    def homography(self, frame: np.ndarray) -> np.ndarray | None:
        H = None
        if self.source is not None:
            corr = self.source(frame)
            if corr is not None and len(corr[0]) >= 4:
                try:
                    H, _ = compute_homography(corr[0], corr[1], self.ransac)
                except ValueError:
                    H = None
        return self.smoother.update(H)
