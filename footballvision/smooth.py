"""Temporal clean-up of player tracks to stop boxes/dots from flickering.

Causes measured on real footage (see PLAN.md): the tracker emits nothing for a frame
when the detector misses a player (boxes blink off and on), and per-frame box/foot
estimates jitter. Fixes: bridge short gaps by interpolation (flag interp=1), then
smooth positions with a centred triangular window (zero lag, offline).
"""
from __future__ import annotations

import math
from collections import defaultdict

NUM = ("x_px", "y_px", "pitch_x", "pitch_y", "x1", "y1", "x2", "y2")


def fill_gaps(rows: list[dict], frame_ids: list[int], max_gap: int = 8) -> list[dict]:
    """Insert interpolated player rows for tracks missing <= max_gap processed frames."""
    pos = {f: i for i, f in enumerate(frame_ids)}
    by = defaultdict(list)
    for r in rows:
        if r["cls"] == "player":
            by[r["track_id"]].append(r)
    new = []
    for tid, rs in by.items():
        rs.sort(key=lambda r: r["frame"])
        for a, b in zip(rs, rs[1:]):
            ia, ib = pos[a["frame"]], pos[b["frame"]]
            if 1 < ib - ia <= max_gap + 1:
                for k in range(ia + 1, ib):
                    w = (k - ia) / (ib - ia)
                    r = dict(a)
                    r.update(frame=frame_ids[k], conf=0.0, interp=1)
                    r["time_s"] = round(a["time_s"] + w * (b["time_s"] - a["time_s"]), 3)
                    for key in NUM:
                        r[key] = (1 - w) * a[key] + w * b[key]
                    new.append(r)
    return rows + new


def smooth_tracks(rows: list[dict], frame_ids: list[int], window: int = 5) -> None:
    """In-place centred triangular smoothing of box and position per track (NaN-safe)."""
    if window < 3:
        return
    pos = {f: i for i, f in enumerate(frame_ids)}
    h = window // 2
    by = defaultdict(list)
    for r in rows:
        if r["cls"] == "player":
            by[r["track_id"]].append(r)
    for rs in by.values():
        rs.sort(key=lambda r: r["frame"])
        idx = [pos[r["frame"]] for r in rs]
        for key in NUM:
            vals = [r[key] for r in rs]
            out = []
            for i, ix in enumerate(idx):
                num = den = 0.0
                for j in range(max(0, i - h - 1), min(len(rs), i + h + 2)):
                    d = abs(idx[j] - ix)
                    if d > h or math.isnan(vals[j]):
                        continue
                    w = h + 1 - d
                    num += w * vals[j]
                    den += w
                out.append(num / den if den and not math.isnan(vals[i]) else vals[i])  # a gated (NaN) sample must stay NaN
            for r, v in zip(rs, out):
                r[key] = v
