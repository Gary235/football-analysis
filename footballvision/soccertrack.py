"""SoccerTrack v2 (CC BY 4.0, Scott et al.) loaders and calibration.

Handles the schema mismatches documented in the dataset's docs/format-gsr.md:
  * files are a SoccerNet-COCO *object* ({info, images, annotations, categories}), not a flat array
  * `image_id` is a STRING: "3" + info.id + 6-digit frame (1-indexed), e.g. "3905000001" -> frame 1
  * role / jersey (a STRING) / team / player_id are nested under `attributes`
  * `bbox_image` and `bbox_pitch` are dicts, numbers may be strings
  * `bbox_pitch` left/middle/right triplet is degenerate: only the MIDDLE point carries information
  * declared width/height are wrong for 9 of 10 matches (3840x1504 is match 132831's geometry);
    normalised pitch-line coordinates must be multiplied by the declared constants to get pixels
  * extra record kinds ("pitch", "camera") and placeholder objects with null bbox_pitch must be skipped
Files are ~2.7 GB: parse by streaming (ijson), never json.load.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DECLARED_W, DECLARED_H = 3840, 1504  # what every GSR file declares (true only for match 132831)
PITCH_L, PITCH_W = 105.0, 68.0


def _f(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_frame(image_id) -> int:
    """'3905000001' -> 1 (video frame number as stored, 1-indexed). Ints pass through unchanged."""
    return int(str(image_id)[-6:])


@dataclass
class GtObject:
    frame: int          # frame number as stored (1-indexed in the released files)
    track_id: int
    role: str           # player | goalkeeper | referee | other
    team: str | None    # left | right | None
    jersey: int | None
    player_id: int | None
    x: float            # bbox_image top-left, pixels (true video pixel space)
    y: float
    w: float
    h: float
    px: float           # pitch position, metres, CENTRE origin (x right, y towards the near touchline)
    py: float


def normalise_object(rec: dict) -> GtObject | None:
    """One annotation record -> GtObject, or None for pitch/camera records, placeholders and ball records without boxes."""
    if rec.get("supercategory", "object") != "object":
        return None
    bp = rec.get("bbox_pitch")
    if not isinstance(bp, dict):
        if isinstance(rec.get("bbox_pitch"), (list, tuple)) and len(bp) >= 2:  # the *documented* flat schema
            bp = {"x_bottom_middle": bp[0], "y_bottom_middle": bp[1]}
        else:
            return None
    # the triplet is degenerate: trust the middle point only
    px, py = _f(bp.get("x_bottom_middle")), _f(bp.get("y_bottom_middle"))
    if px is None or py is None:
        return None
    attrs = rec.get("attributes") or {}
    role = attrs.get("role", rec.get("role", "player"))
    jersey = attrs.get("jersey", rec.get("jersey_number"))
    try:
        jersey = int(jersey) if jersey not in (None, "", "null") else None
    except (TypeError, ValueError):
        jersey = None
    bi = rec.get("bbox_image")
    if isinstance(bi, (list, tuple)):
        bi = dict(zip("xywh", bi))
    if not isinstance(bi, dict):
        return None
    x, y, w, h = (_f(bi.get(k)) for k in ("x", "y", "w", "h"))
    if None in (x, y, w, h):
        return None
    pid = attrs.get("player_id", rec.get("player_id"))
    return GtObject(parse_frame(rec["image_id"]), int(rec.get("track_id", -1)), str(role), attrs.get("team", rec.get("team_side")),
                    jersey, int(pid) if isinstance(pid, (int, float)) or (isinstance(pid, str) and pid.isdigit()) else None,
                    x, y, w, h, px, py)


def iter_gsr(path: str | Path, frame_range: tuple[int, int] | None = None):
    """Stream GtObjects from a (huge) GSR file; optionally keep only frames in [lo, hi)."""
    import ijson
    with open(path, "rb") as fh:
        for rec in ijson.items(fh, "annotations.item"):
            if rec.get("supercategory") != "object":
                continue
            o = normalise_object(rec)
            if o is None:
                continue
            if frame_range and not (frame_range[0] <= o.frame < frame_range[1]):
                continue
            yield o


def gsr_to_arrays(path: str | Path, cache: str | Path | None = None) -> dict[str, np.ndarray]:
    """Whole-half arrays (about 1.5 M objects), cached as npz so the 2.7 GB parse happens once."""
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}
    rows = list(iter_gsr(path))
    role = {"player": 0, "goalkeeper": 1, "referee": 2}
    team = {"left": 0, "right": 1}
    a = dict(
        frame=np.array([o.frame for o in rows], np.int32), track=np.array([o.track_id for o in rows], np.int32),
        role=np.array([role.get(o.role, 3) for o in rows], np.int8), team=np.array([team.get(o.team, -1) for o in rows], np.int8),
        jersey=np.array([-1 if o.jersey is None else o.jersey for o in rows], np.int16),
        box=np.array([[o.x, o.y, o.w, o.h] for o in rows], np.float32), pitch=np.array([[o.px, o.py] for o in rows], np.float32))
    if cache:
        np.savez_compressed(cache, **a)
    return a


def pitch_lines_to_pixels(norm_xy: np.ndarray) -> np.ndarray:
    """Normalised pitch-line coordinates -> pixels using the (wrong but self-consistent) declared 3840x1504."""
    return np.asarray(norm_xy, float) * np.array([DECLARED_W, DECLARED_H])


def centre_to_topleft(p: np.ndarray) -> np.ndarray:
    """GSR (origin at centre) -> footballvision pitch frame (origin top-left, 105 x 68)."""
    return np.asarray(p, float) + np.array([PITCH_L / 2, PITCH_W / 2])


def load_mot(path: str | Path) -> dict[int, np.ndarray]:
    """MOT txt `frame,id,x,y,w,h,...` -> {frame: array(id,x,y,w,h)} (0-based frames)."""
    out: dict[int, list] = {}
    for r in csv.reader(open(path)):
        out.setdefault(int(r[0]), []).append([float(v) for v in r[1:6]])
    return {k: np.array(v) for k, v in out.items()}


class FisheyeHomography:
    """Dataset calibration: raw image -> fisheye undistortion (K, D, Knew) -> inverse(H) -> pitch (top-left origin metres).

    `H` in `<match>_homography.npy` maps pitch metres to UNDISTORTED image pixels. The 65 hand-annotated keypoints
    reproject with a median error of 3.9 px (pitch -> image). Works on a stitched panorama, so a plain homography on
    raw pixels (error tens of metres) is not usable.
    """

    def __init__(self, raw_dir: str | Path, match: str):
        r = Path(raw_dir) / f"{match}_"
        z = np.load(f"{r}camera_intrinsics.npz", allow_pickle=True)
        self.K, self.D, self.Knew = z["K"], z["D"], z["Knew"]
        self.H = np.load(f"{r}homography.npy")
        self.Hinv = np.linalg.inv(self.H)
        self.keypoints = {tuple(float(v) for v in k.strip("()").split(",")): v[:2] for k, v in json.load(open(f"{r}keypoints.json")).items()}

    def to_pitch(self, pts: np.ndarray) -> np.ndarray:
        import cv2
        p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        if len(p) == 0:
            return p.reshape(-1, 2)
        u = cv2.fisheye.undistortPoints(p, self.K, self.D, P=self.Knew)
        return cv2.perspectiveTransform(u.reshape(-1, 1, 2), self.Hinv).reshape(-1, 2)

    def to_image(self, pitch_pts: np.ndarray) -> np.ndarray:
        """Pitch (top-left origin) -> undistorted image pixels (not the raw clip)."""
        import cv2
        return cv2.perspectiveTransform(np.asarray(pitch_pts, np.float64).reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def keypoint_errors_m(self) -> np.ndarray:
        pitch = np.array(list(self.keypoints))
        img = np.array(list(self.keypoints.values()), float)
        return np.linalg.norm(self.to_pitch(img) - pitch, axis=1)
