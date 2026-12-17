"""Multi-object tracking: ByteTrack.

supervision <= 0.26 ships `sv.ByteTrack`; newer releases moved trackers to the
separate `trackers` package (`trackers.ByteTrackTracker`). Both are supported.
"""
from __future__ import annotations

import numpy as np
import supervision as sv

from .config import TrackingConfig


def _make_tracker(cfg: TrackingConfig):
    try:
        from trackers import ByteTrackTracker

        return ByteTrackTracker(
            lost_track_buffer=cfg.lost_track_buffer,
            frame_rate=cfg.frame_rate,
            track_activation_threshold=cfg.track_activation_threshold,
            minimum_consecutive_frames=cfg.minimum_consecutive_frames,
            minimum_iou_threshold=cfg.minimum_iou_threshold,
        )
    except ImportError:
        return sv.ByteTrack(
            track_activation_threshold=cfg.track_activation_threshold,
            lost_track_buffer=cfg.lost_track_buffer,
            minimum_matching_threshold=1.0 - cfg.minimum_iou_threshold,
            frame_rate=cfg.frame_rate,
            minimum_consecutive_frames=cfg.minimum_consecutive_frames,
        )


class PlayerTracker:
    def __init__(self, cfg: TrackingConfig):
        self.tracker = _make_tracker(cfg)

    def update(self, players: sv.Detections) -> sv.Detections:
        """Returns detections with `tracker_id` set; untracked (id -1) are dropped."""
        if hasattr(self.tracker, "update_with_detections"):
            out = self.tracker.update_with_detections(players)
        else:
            out = self.tracker.update(players)
        if out.tracker_id is None or len(out) == 0:
            return out[[]] if len(out) else out
        return out[out.tracker_id >= 0]


def colour_distance(a, b, space: str = "hsv") -> np.ndarray:
    """Distance between jersey colours (rows), 0 = same kit, about 1+ = different kit. HSV hue is circular (OpenCV 0..180)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if space == "hsv":
        dh = np.abs(a[..., 0] - b[..., 0]); dh = np.minimum(dh, 180 - dh)
        d = np.sqrt((2.0 * dh) ** 2 + (a[..., 1] - b[..., 1]) ** 2 + (0.5 * (a[..., 2] - b[..., 2])) ** 2)
    else:
        d = np.linalg.norm(a - b, axis=-1)
    return d / 60.0


class PitchTracker:
    """Constant-velocity tracker that associates in PITCH METRES (Hungarian, distance gate that grows while a track is
    unseen). For a fixed calibrated camera this beats IoU association on tiny boxes sampled at 5 fps, where a 1 m step is
    only a few pixels of box overlap. Tracks survive `max_missed` processed frames without a detection.

    Options (measured in docs/TRACKING-RESULTS.md): `two_stage` matches tracks seen in the previous frame first (tight gate) and only
    gives the leftovers to coasting tracks, so a track whose player was missed cannot steal a neighbour's detection; `colour_w` adds
    jersey-colour distance to the cost and `colour_max` forbids matches between clearly different kits."""

    def __init__(self, cfg: TrackingConfig, vel_alpha: float = 0.5, space: str = "hsv"):
        self.gate, self.growth, self.max_missed, self.alpha = cfg.pitch_gate_m, cfg.pitch_gate_growth_m, cfg.pitch_max_missed, vel_alpha
        self.two_stage, self.colour_w, self.colour_max, self.space = cfg.pitch_two_stage, cfg.pitch_colour_w, cfg.pitch_colour_max, space
        self.iou_w = cfg.pitch_iou_w
        self.boxes = None
        self.tracks: dict[int, dict] = {}
        self.next_id, self.t = 0, 0

    def _match(self, ids, dets, pitch_xy, colors, assigned):
        from scipy.optimize import linear_sum_assignment
        if not ids or not dets:
            return
        pred = np.array([self.tracks[i]["pos"] + self.tracks[i]["vel"] * (self.t - self.tracks[i]["seen"]) for i in ids])
        gates = np.array([self.gate + self.growth * (self.t - self.tracks[i]["seen"] - 1) for i in ids])
        P = pitch_xy[dets]
        dist = np.linalg.norm(pred[:, None] - P[None], axis=2)
        dist[np.isnan(dist)] = 1e6
        ok = dist <= gates[:, None]
        cost = dist.copy()  # metres, as in the original tracker (colour/IoU weights below are metres per unit)
        if colors is not None and (self.colour_w > 0 or self.colour_max < 1e5):
            tc = np.array([self.tracks[i]["col"] if self.tracks[i]["col"] is not None else np.full(3, np.nan) for i in ids])
            cd = colour_distance(tc[:, None], colors[dets][None], self.space)
            known = ~np.isnan(cd)
            ok &= ~(known & (cd > self.colour_max))
            cost = cost + self.colour_w * np.where(known, np.minimum(cd, 2.0), 0.5)
        if self.iou_w > 0 and self.boxes is not None:
            # image-space evidence: overlap of the track's last box, shifted by its pixel velocity, with the detection box
            tb = np.array([self.tracks[i]["box"] + np.r_[self.tracks[i]["bvel"], self.tracks[i]["bvel"]] * (self.t - self.tracks[i]["seen"]) for i in ids])
            db = self.boxes[dets]
            ix = np.clip(np.minimum(tb[:, None, 2], db[None, :, 2]) - np.maximum(tb[:, None, 0], db[None, :, 0]), 0, None)
            iy = np.clip(np.minimum(tb[:, None, 3], db[None, :, 3]) - np.maximum(tb[:, None, 1], db[None, :, 1]), 0, None)
            inter = ix * iy
            ar = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
            iou = inter / np.maximum(ar(tb)[:, None] + ar(db)[None] - inter, 1e-9)
            cost = cost - self.iou_w * iou
            ok |= iou > 0.5  # a clearly overlapping box is the same person even if the mapped foot point jumped
        masked = np.where(ok, cost + 10.0, 1e6)
        for r, c in zip(*linear_sum_assignment(masked)):
            if masked[r, c] < 1e6:
                tr, d = self.tracks[ids[r]], dets[c]
                dt = self.t - tr["seen"]
                tr["vel"] = self.alpha * (pitch_xy[d] - tr["pos"]) / dt + (1 - self.alpha) * tr["vel"]
                if self.boxes is not None:
                    b = self.boxes[d]
                    tr["bvel"] = 0.5 * (np.r_[(b[0] + b[2]) / 2, b[3]] - np.r_[(tr["box"][0] + tr["box"][2]) / 2, tr["box"][3]]) / dt + 0.5 * tr["bvel"]
                    tr["box"] = b.copy()
                tr["pos"], tr["seen"] = pitch_xy[d].copy(), self.t
                if colors is not None and not np.isnan(colors[d]).any():
                    tr["col"] = colors[d].copy() if tr["col"] is None else 0.8 * tr["col"] + 0.2 * colors[d]
                assigned[d] = ids[r]

    def update(self, players: sv.Detections, pitch_xy: np.ndarray, colors: np.ndarray | None = None) -> sv.Detections:
        self.t += 1
        self.boxes = np.asarray(players.xyxy, float) if len(players) else np.zeros((0, 4))
        n = len(players)
        assigned = [-1] * n
        ids = list(self.tracks)
        if self.two_stage:
            recent = [i for i in ids if self.t - self.tracks[i]["seen"] == 1]
            self._match(recent, list(range(n)), pitch_xy, colors, assigned)
            rest = [c for c in range(n) if assigned[c] == -1]
            self._match([i for i in ids if i not in recent], rest, pitch_xy, colors, assigned)
        else:
            self._match(ids, list(range(n)), pitch_xy, colors, assigned)
        for c in range(n):
            if assigned[c] == -1 and not np.isnan(pitch_xy[c]).any():
                col = colors[c].copy() if colors is not None and not np.isnan(colors[c]).any() else None
                self.tracks[self.next_id] = {"pos": pitch_xy[c].copy(), "vel": np.zeros(2), "seen": self.t, "col": col, "box": self.boxes[c].copy(), "bvel": np.zeros(2)}
                assigned[c] = self.next_id
                self.next_id += 1
        for i in [i for i, tr in self.tracks.items() if self.t - tr["seen"] > self.max_missed]:
            del self.tracks[i]
        keep = np.array([a >= 0 for a in assigned], bool) if n else np.zeros(0, bool)
        out = players[keep] if n else players
        if len(out):
            out.tracker_id = np.array([a for a in assigned if a >= 0], int)
        return out
