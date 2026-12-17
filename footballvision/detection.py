"""Player/ball detection. Ultralytics is imported lazily (heavy, optional)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import supervision as sv

from .config import DetectionConfig


@dataclass
class FrameDetections:
    players: sv.Detections
    ball: sv.Detections  # at most the single best ball candidate


class Detector(Protocol):
    def __call__(self, frame: np.ndarray) -> FrameDetections: ...


def best_ball(ball: sv.Detections) -> sv.Detections:
    """Keep only the highest-confidence ball candidate."""
    if len(ball) <= 1:
        return ball
    return ball[[int(np.argmax(ball.confidence))]]


class YoloDetector:
    """Wraps an Ultralytics YOLO model. Weights are NOT bundled; see README."""

    def __init__(self, cfg: DetectionConfig):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "ultralytics is not installed. Run: pip install -r requirements-detection.txt"
            ) from exc
        self.cfg = cfg
        self.model = YOLO(cfg.weights)  # downloads a known name (e.g. yolo11n.pt) if absent

    def __call__(self, frame: np.ndarray) -> FrameDetections:
        c = self.cfg
        res = self.model.predict(
            frame, imgsz=c.imgsz, conf=min(c.person_conf, c.ball_conf), device=c.device, verbose=False
        )[0]
        det = sv.Detections.from_ultralytics(res)
        cls = det.class_id if det.class_id is not None else np.zeros(len(det), int)
        is_p = np.isin(cls, c.person_class_ids) & (det.confidence >= c.person_conf)
        is_b = np.isin(cls, c.ball_class_ids) & (det.confidence >= c.ball_conf)
        return FrameDetections(players=det[is_p], ball=best_ball(det[is_b]))
