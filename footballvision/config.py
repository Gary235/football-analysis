"""Configuration dataclasses, loadable from YAML."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class VideoConfig:
    stride: int = 1  # process every Nth frame
    max_frames: int | None = None  # stop early (handy for experiments)
    resize_width: int | None = None  # downscale before detection


@dataclass
class DetectionConfig:
    weights: str = "weights/yolo11n.pt"  # see README for how to fetch
    imgsz: int = 960
    device: str | None = None  # None = ultralytics default
    person_conf: float = 0.3
    ball_conf: float = 0.15
    # Class ids. Defaults are COCO. Football-finetuned models differ.
    person_class_ids: list[int] = field(default_factory=lambda: [0])
    ball_class_ids: list[int] = field(default_factory=lambda: [32])
    ball_max_gap_s: float = 1.0  # interpolate ball over gaps up to this long
    ball_filter: str = "basic"  # basic = best box + static/speed cleaning (old); viterbi = scored candidates + offline path (balltrack.py)
    ball_motion: bool = False  # add motion-blob ball candidates (FIXED cameras only: panorama, tripod)
    ball_classifier: str | None = None  # joblib from scripts/train_ball_classifier.py scoring each candidate (else detector conf)
    ball_max_speed_ms: float = 35.0
    ball_min_logodds: float = -1e9  # viterbi: hide ball path segments whose candidates average below this log-odds (precision vs coverage)
    ball_static_pitch: bool = False  # basic filter: also drop pitch-fixed false positives (penalty spot on a panning camera)
    ball_candidates: int = 1  # ball candidates kept per frame (>1 lets the temporal ball filter choose; 1 = best only, the old behaviour)


@dataclass
class TrackingConfig:
    track_activation_threshold: float = 0.3
    lost_track_buffer: int = 30
    minimum_iou_threshold: float = 0.1
    minimum_consecutive_frames: int = 1
    frame_rate: int = 25
    cut_threshold: float = 60.0  # mean abs gray difference (64x36) between processed frames that counts as a scene cut
    method: str = "bytetrack"  # or "pitch": associate in pitch metres (needs a calibrated fixed camera / point_mapper)
    closeup_person_h: float = 0.35  # median player box height / frame height above this = close-up, frame skipped
    stabilise: bool = True  # with motion compensation, run the tracker in frame-0 coordinates
    fill_gap_frames: int = 8  # bridge detector misses up to this many processed frames (rows flagged interp=1)
    smooth_window: int = 5  # centred triangular smoothing of boxes/positions; 0/1 = off
    # pitch-metres tracker (method: pitch): association gate, gate growth per unseen processed frame, frames a lost track survives
    pitch_gate_m: float = 2.5
    pitch_gate_growth_m: float = 0.9
    pitch_max_missed: int = 15
    pitch_two_stage: bool = False  # match tracks seen last frame first; coasting tracks only get the leftovers
    pitch_colour_w: float = 0.0  # weight of jersey-colour distance in the association cost (0 = off)
    pitch_iou_w: float = 0.0  # weight of image-space box overlap (track box shifted by its pixel velocity) in the association cost
    pitch_colour_max: float = 1e9  # forbid matches with a colour distance above this (about 1 = a different kit)
    # offline tracklet stitching after tracking (footballvision/stitch.py): joins fragments across detection gaps
    stitch: bool = False
    stitch_max_gap_s: float = 6.0
    stitch_max_speed_ms: float = 8.0
    stitch_slack_m: float = 2.0
    stitch_w_app: float = 1.0
    stitch_max_cost: float = 1.0
    min_track_frames: int = 0  # drop player tracks with fewer measured rows than this (after stitching): flickering false positives


@dataclass
class TeamConfig:
    n_teams: int = 2
    warmup_samples: int = 200  # crops gathered before fitting KMeans
    color_space: str = "lab"  # "lab" or "hsv"


@dataclass
class PitchConfig:
    length_m: float = 105.0
    width_m: float = 68.0
    # Path to a JSON calibration: {"points": [{"name": "corner_tl", "image": [x, y]}, ...]}
    calibration: str | None = None
    smoothing_alpha: float = 0.2  # EMA weight of the newest homography
    ransac_threshold_px: float = 5.0
    auto_calibration: str | None = None  # calibration.json from `footballvision calibrate-auto` (per-frame H + confidence + gate)
    drop_outside_m: float | None = None  # calibrated clips: drop players mapped more than this far outside the pitch (staff, subs, spectators)
    require_grass: bool = True  # drop detections whose feet are not on green pitch (spectators, photographers)
    compensate_motion: bool = False  # hand-held/panning camera: chain optical-flow homographies to frame 0


@dataclass
class OutputConfig:
    out_dir: str = "output"
    write_csv: bool = True
    write_json: bool = True
    render_topdown: bool = True
    render_px_per_m: int = 8
    fps: float | None = None  # None = source fps / stride
    overlay_width: int = 1280  # overlay video width (panoramas need more)
    render_overlay: bool = True  # boxes/ids/teams drawn on the source video


@dataclass
class Config:
    video: VideoConfig = field(default_factory=VideoConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    teams: TeamConfig = field(default_factory=TeamConfig)
    pitch: PitchConfig = field(default_factory=PitchConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _merge(obj: Any, data: dict[str, Any]) -> None:
    names = {f.name for f in fields(obj)}
    for key, value in data.items():
        if key not in names:
            raise ValueError(f"Unknown config key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current):
            _merge(current, value or {})
        else:
            setattr(obj, key, value)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    cfg = Config()
    if path:
        with open(path) as fh:
            _merge(cfg, yaml.safe_load(fh) or {})
    if overrides:
        _merge(cfg, overrides)
    return cfg
