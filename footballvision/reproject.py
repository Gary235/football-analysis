"""Pitch-projection step on its own: apply a (new) per-frame calibration to an existing run WITHOUT re-running detection/tracking.

Tracks keep their image-space foot points (x_px, y_px in original pixels), so changing the calibration only means mapping those
points again. Used by the upload job (track first, calibrate, then project) and after a click calibration in the local viewer.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import export
from .calibration.io import FrameCalibration
from .geometry import apply_homography
from .render import render_topdown

NAN = float("nan")


def load_rows(out_dir: str | Path) -> tuple[list[dict], dict]:
    data = json.loads((Path(out_dir) / "tracks.json").read_text())
    rows = []
    for f in data["frames"]:
        for o in f["objects"]:
            r = {**o, "frame": f["frame"]}
            for k in ("pitch_x", "pitch_y", "conf", "x_px", "y_px", "x1", "y1", "x2", "y2"):
                if r.get(k) is None:
                    r[k] = NAN
            rows.append(r)
    return rows, data["meta"]


def processed_frame_ids(meta: dict) -> list[int]:
    """iter_frames yields every stride-th frame from 0, so the processed ids follow from stride and count."""
    s = max(int(meta["stride"]), 1)
    return [i * s for i in range(int(meta["n_frames_processed"]))]


def project_run(out_dir: str | Path, calibration: str | Path | None, length_m: float = 105.0, width_m: float = 68.0,
                drop_outside_m: float | None = None, px_per_m: int = 8, render: bool = True, ball_static_pitch: bool = False) -> dict:
    """Re-map every row of output/<run>/tracks.json with `calibration` (calibration.json format; None = uncalibrated).
    Frames below the gate get NaN pitch coordinates (n/a), exactly like the pipeline. Rewrites tracks.csv/json and topdown.mp4.
    Returns the calibration summary (or {} when uncalibrated)."""
    out = Path(out_dir)
    rows, meta = load_rows(out)
    frame_ids = processed_frame_ids(meta)
    cal = FrameCalibration.load(calibration) if calibration else None
    cal_frames = []
    by_frame: dict[int, list[dict]] = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    for fid in frame_ids:
        H = cal.H_img2pitch(fid) if cal else None
        if cal:
            Hp = cal.H_pitch2img(fid)
            cal_frames.append([round(cal.confidence(fid), 3), None if Hp is None else [round(float(v), 7) for v in Hp.ravel()]])
        rs = by_frame.get(fid, [])
        if not rs:
            continue
        pts = np.array([[r["x_px"], r["y_px"]] for r in rs], float)
        pp = apply_homography(H, pts) if H is not None else np.full((len(rs), 2), NAN)
        for r, (x, y) in zip(rs, pp):
            r["pitch_x"], r["pitch_y"] = float(x), float(y)
    if drop_outside_m is not None:
        m = drop_outside_m

        def inside(r):
            x, y = r["pitch_x"], r["pitch_y"]
            return r["cls"] != "player" or math.isnan(x) or (-m <= x <= length_m + m and -m <= y <= width_m + m)
        rows = [r for r in rows if inside(r)]
    if ball_static_pitch:  # painted spots (penalty / centre spot) seen as "the ball": only visible once positions are on the pitch
        from .ball import _drop_pitch_static
        balls = [r for r in rows if r["cls"] == "ball"]
        kept = {id(r) for r in _drop_pitch_static(balls)}
        rows = [r for r in rows if r["cls"] != "ball" or id(r) in kept]
    calibrated = any(c[1] is not None for c in cal_frames)
    meta.update(calibrated=calibrated, calibration_frames=cal_frames if cal else None,
                calibration_summary=cal.summary() if cal else None, calibration_file=str(calibration) if calibration else None,
                pitch_length_m=length_m, pitch_width_m=width_m)
    export.write_csv(rows, out / "tracks.csv")
    export.write_json(rows, meta, out / "tracks.json")
    td = out / "topdown.mp4"
    if render and calibrated:
        render_topdown(rows, td, meta["fps"] / max(int(meta["stride"]), 1), length_m, width_m, px_per_m, frames=frame_ids)
    elif td.exists():
        td.unlink()
    return meta["calibration_summary"] or {}


def shot_coverage(shots: list[dict], meta: dict, gate: float = 0.5, need_below: float = 0.5, min_s: float = 1.0,
                  conf: list[float] | None = None) -> list[dict]:
    """Per shot (from cut detection): share of processed frames that passed the calibration gate, and whether the viewer should
    offer click-to-calibrate for it (a wide shot of >= min_s seconds where fewer than `need_below` of the frames are calibrated).
    `gaps` lists the uncalibrated stretches of >= min_s inside the shot, longest first, each with a frame in its middle to click on
    (`suggest_frame`/`suggest_t` = the longest gap). A click keyframe on a moving camera is only trusted for a few seconds around it
    (confidence decays with camera-motion propagation age), so a long panning shot needs one click per gap."""
    frame_ids = processed_frame_ids(meta)
    if conf is None:  # per processed frame; default: the per-frame calibration stored in the run
        conf = [c[0] for c in (meta.get("calibration_frames") or [])]
    stride, fps = max(int(meta["stride"]), 1), float(meta["fps"])
    pfps = fps / stride
    res = []
    for s in shots:
        idx = [i for i, f in enumerate(frame_ids) if s["start"] <= f < s["end"]]
        good = [i < len(conf) and conf[i] >= gate for i in idx]
        frac = sum(good) / len(idx) if idx else 0.0
        dur = (s["end"] - s["start"]) / fps
        gaps, run = [], []
        for i, g in zip(idx + [None], good + [True]):
            if not g:
                run.append(i)
            elif run:
                if len(run) / pfps >= min_s:
                    m = run[len(run) // 2]
                    gaps.append({"from_s": round(run[0] / pfps, 2), "to_s": round((run[-1] + 1) / pfps, 2), "frame": frame_ids[m], "t": round(m / pfps, 3)})
                run = []
        gaps.sort(key=lambda g: g["from_s"] - g["to_s"])
        need = bool(s.get("wide", True) and dur >= min_s and idx and frac < need_below and gaps)
        res.append({**s, "start_s": round(s["start"] / fps, 2), "end_s": round(s["end"] / fps, 2), "processed_frames": len(idx),
                    "calibrated_fraction": round(frac, 3), "needs_calibration": need, "gaps": gaps,
                    "suggest_frame": gaps[0]["frame"] if gaps else None, "suggest_t": gaps[0]["t"] if gaps else None})
    return res
