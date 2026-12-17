"""Calibration file format (JSON, version 1) and the per-frame lookup used by the pipeline and viewer.

{ "version": 1, "video": "...", "width": W, "height": H, "fps": 25.0, "stride": 3, "backend": "pnlcalib|manual|dataset",
  "gate": 0.5, "keyframes": [{"frame": f, "source": "pnlcalib|manual", "H_pitch2img": [9], "conf": c, ...}],
  "frames": [{"frame": f, "conf": c, "H_pitch2img": [9] | null, "src": "key|prop|none", "support": s, "reason": "..."}],
  "summary": {...} }
Homographies are in ORIGINAL video pixels and pitch metres with the origin at the top-left corner (105 x 68)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .gate import CONF_THRESHOLD


class FrameCalibration:
    def __init__(self, data: dict, gate: float | None = None):
        self.data = data
        self.gate = CONF_THRESHOLD if gate is None else gate
        self.by_frame = {int(f["frame"]): f for f in data["frames"]}
        self.frames = sorted(self.by_frame)

    @classmethod
    def load(cls, path: str | Path, gate: float | None = None) -> "FrameCalibration":
        return cls(json.loads(Path(path).read_text()), gate)

    def _entry(self, frame: int) -> dict | None:
        if frame in self.by_frame:
            return self.by_frame[frame]
        if not self.frames:
            return None
        k = int(np.searchsorted(self.frames, frame))  # nearest processed frame (stride mismatch tolerance)
        cands = [self.frames[i] for i in (k - 1, k) if 0 <= i < len(self.frames)]
        near = min(cands, key=lambda f: abs(f - frame))
        return self.by_frame[near] if abs(near - frame) <= max(self.data.get("stride", 1), 1) else None

    def confidence(self, frame: int) -> float:
        e = self._entry(frame)
        return float(e["conf"]) if e else 0.0

    def H_pitch2img(self, frame: int) -> np.ndarray | None:
        """None when the frame is not calibrated (confidence below the gate)."""
        e = self._entry(frame)
        if not e or e.get("H_pitch2img") is None or e["conf"] < self.gate:
            return None
        return np.array(e["H_pitch2img"], float).reshape(3, 3)

    def H_img2pitch(self, frame: int) -> np.ndarray | None:
        H = self.H_pitch2img(frame)
        return None if H is None else np.linalg.inv(H)

    def summary(self) -> dict:
        conf = np.array([f["conf"] for f in self.data["frames"]]) if self.data["frames"] else np.zeros(1)
        return dict(frames=len(conf), calibrated_fraction=round(float((conf >= self.gate).mean()), 3),
                    conf_mean=round(float(conf.mean()), 3), conf_p10=round(float(np.percentile(conf, 10)), 3),
                    conf_median=round(float(np.median(conf)), 3), gate=self.gate)


def save(data: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(data, separators=(",", ":")))


def merge_calibrations(auto: dict, manual: dict) -> dict:
    """Per frame, keep whichever calibration is more confident. Used when click keyframes are added to a run whose automatic
    calibration passed the gate on some shots but not others: the clicks must not throw the good automatic frames away."""
    by = {int(f["frame"]): f for f in auto["frames"]}
    for f in manual["frames"]:
        a = by.get(int(f["frame"]))
        if a is None or (f.get("H_pitch2img") is not None and f["conf"] > a["conf"]):
            by[int(f["frame"])] = {**f, "src": "manual-" + str(f.get("src", ""))}
    data = {**auto, "backend": "pnlcalib+manual", "frames": [by[k] for k in sorted(by)],
            "keyframes": list(auto.get("keyframes", [])) + list(manual.get("keyframes", []))}
    data["summary"] = FrameCalibration(data, data.get("gate")).summary()
    return data


def manual_keyframe(frame: int, points: list[dict], width: int, height: int) -> dict:
    """Solve a click calibration: points = [{"name": landmark, "image": [x, y]}, ...] (>= 4 well spread). Raises ValueError
    on degenerate input. Returns a keyframe dict with H_pitch2img and its landmark reprojection error in metres."""
    from ..geometry import apply_homography, compute_homography
    from ..pitch import landmark_array

    names = [p["name"] for p in points]
    img = np.array([p["image"] for p in points], float)
    if len(points) < 4:
        raise ValueError("need at least 4 landmarks")
    # spread: the landmarks' convex hull must cover a meaningful part of the frame (guards against 4 near-collinear clicks)
    import cv2
    hull = cv2.contourArea(cv2.convexHull(img.astype(np.float32)))
    if hull < 0.03 * width * height:
        raise ValueError("landmarks cover less than 3 % of the frame: too clustered for a stable homography")
    pit = landmark_array(names)
    # least squares over ALL clicks (RANSAC with a tight threshold throws away good but imprecise clicks), then drop gross
    # mis-clicks one at a time while more than 4 remain: a click that is >2.5x the median error and >3 m off
    keep = np.arange(len(names))
    for _ in range(max(0, len(names) - 4)):
        H_i2p, _m = compute_homography(img[keep], pit[keep], ransac_threshold=0)
        e = np.linalg.norm(apply_homography(H_i2p, img[keep]) - pit[keep], axis=1)
        w = int(np.argmax(e))
        if len(keep) > 4 and e[w] > 3.0 and e[w] > 2.5 * np.median(e):
            keep = np.delete(keep, w)
        else:
            break
    H_i2p, _m = compute_homography(img[keep], pit[keep], ransac_threshold=0)
    err = np.linalg.norm(apply_homography(H_i2p, img) - pit, axis=1)
    inl = np.isin(np.arange(len(names)), keep)
    warnings = []
    if len(keep) < 8:
        warnings.append(f"only {len(keep)} landmarks used: with fewer than 8 well spread landmarks the error on wide cameras can exceed 3 m (4 landmarks: tens of metres in our SoccerTrack test)")
    if err.max() > 3.0:
        warnings.append(f"largest landmark error {err.max():.1f} m: re-check that landmark")
    return dict(frame=int(frame), source="manual", H_pitch2img=np.linalg.inv(H_i2p).ravel().tolist(), conf=1.0,
                landmark_error_m=dict(mean=float(err.mean()), max=float(err.max())), n_points=len(points), inliers=int(inl.sum()), warnings=warnings, points=points)
