"""Ball post-processing: static false positives, speed gating, gap interpolation."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np


def _drop_pitch_static(rows: list[dict], share: float = 0.2, min_count: int = 5, min_span_s: float = 2.0) -> list[dict]:
    """Remove detections in a 1 m pitch cell (with its 8 neighbours: a spot straddles cells) that is static: at least `min_count`
    detections there AND either more than `share` of all calibrated detections or spread over at least `min_span_s` (a ball in play does
    not stay on one spot that long; a dead ball at a set piece is lost too)."""
    pts = [(i, r["pitch_x"], r["pitch_y"], r["time_s"]) for i, r in enumerate(rows) if not (np.isnan(r["pitch_x"]) or np.isnan(r["pitch_y"]))]
    if len(pts) < min_count:
        return rows
    cell = Counter((math.floor(x), math.floor(y)) for _i, x, y, _t in pts)
    times: dict = {}
    for _i, x, y, t in pts:
        times.setdefault((math.floor(x), math.floor(y)), []).append(t)
    bad = set()
    for c in cell:
        nb = [(c[0] + dx, c[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        v = sum(cell.get(k, 0) for k in nb)
        ts = [t for k in nb for t in times.get(k, [])]
        if v >= min_count and (v / len(pts) > share or max(ts) - min(ts) >= min_span_s):
            bad.add(c)
    drop = {i for i, x, y, _t in pts if any((math.floor(x) + dx, math.floor(y) + dy) in bad for dx in (-1, 0, 1) for dy in (-1, 0, 1))}
    return [r for i, r in enumerate(rows) if i not in drop]


def clean_ball_rows(ball_rows: list[dict], max_speed_px_s: float = 3000.0,
                    static_cell_px: int = 24, static_pitch: bool = False) -> list[dict]:
    """Drop static false positives and physically implausible jumps from per-frame
    ball detections (rows with x_px,y_px,frame,time_s).
    static_pitch: also drop detections that sit in the same 1 m PITCH cell (or a neighbour) for more than 20 % of the calibrated detections
    (at least 5): painted spots on a panning camera, where the pixel check cannot see them (the penalty spot was 45 % of the "ball"
    positions of an uploaded broadcast clip)."""
    rows = sorted((dict(r) for r in ball_rows), key=lambda r: r["frame"])
    if not rows:
        return rows
    if static_pitch:
        rows = _drop_pitch_static(rows)
        if not rows:
            return rows
    # 1. static false positives: a spot that holds a large share of all detections
    cells = Counter((int(r["x_px"] // static_cell_px), int(r["y_px"] // static_cell_px)) for r in rows)
    bad = {c for c, n in cells.items() if n >= 5 and n / len(rows) > 0.15}
    rows = [r for r in rows if (int(r["x_px"] // static_cell_px), int(r["y_px"] // static_cell_px)) not in bad]
    # 2. speed gate against the last accepted detection (confidence-weighted restart after 1 s)
    kept: list[dict] = []
    for r in rows:
        if kept:
            dt = max(r["time_s"] - kept[-1]["time_s"], 1e-3)
            d = float(np.hypot(r["x_px"] - kept[-1]["x_px"], r["y_px"] - kept[-1]["y_px"]))
            if dt < 1.0 and d > max_speed_px_s * dt + 40:
                continue
        r["interp"] = 0
        kept.append(r)
    return kept


def interpolate_ball(kept: list[dict], frame_ids: list[int], fps: float, max_gap_s: float = 1.0) -> list[dict]:
    """Insert interpolated rows on processed frames lying inside short gaps."""
    out: list[dict] = []
    fid = np.array(frame_ids)
    for a, b in zip(kept, kept[1:] + [None]):
        out.append(a)
        if b is None or (b["time_s"] - a["time_s"]) > max_gap_s:
            continue
        for f in fid[(fid > a["frame"]) & (fid < b["frame"])]:
            w = (f - a["frame"]) / (b["frame"] - a["frame"])
            row = dict(a)
            row.update(frame=int(f), time_s=round(f / fps, 3), conf=0.0, interp=1)
            for k in ("x_px", "y_px", "pitch_x", "pitch_y"):
                row[k] = (1 - w) * a[k] + w * b[k]  # NaN stays NaN
            out.append(row)
    return out
