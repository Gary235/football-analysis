"""Per-track (player) and ball statistics for the viewer's info panel."""
from __future__ import annotations

import math
from collections import defaultdict

from .distance import distance_table

HEAT_BINS = (21, 14)  # along length, along width


def heat_grid(points: list[tuple[float, float]], length: float, width: float, bins=HEAT_BINS) -> list[list[int]]:
    """Occupancy counts, rows = width bins, cols = length bins. Points outside the pitch are dropped."""
    nx, ny = bins
    g = [[0] * nx for _ in range(ny)]
    for x, y in points:
        if 0 <= x < length and 0 <= y < width:
            g[int(y / width * ny)][int(x / length * nx)] += 1
    return g


def track_stats(rows: list[dict], fps: float, length: float, width: float, calibrated: bool) -> dict[int, dict]:
    """{track_id: stats}. Ball is id -1. `distance_m`/speeds exist only when calibrated.
    A track is not a player: ID switches split one player into several tracks."""
    by: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by[-1 if r["cls"] == "ball" else r["track_id"]].append(r)
    dist = {d["track_id"]: d for d in distance_table(rows, fps)} if calibrated else {}
    out = {}
    for tid, rs in by.items():
        rs.sort(key=lambda r: r["frame"])
        measured = [r for r in rs if not r.get("interp")]
        st = dict(id=tid, kind="ball" if tid == -1 else "player",
                  team=rs[0]["team"] if tid != -1 else -1,
                  first_s=round(rs[0]["frame"] / fps, 2), last_s=round(rs[-1]["frame"] / fps, 2),
                  samples=len(rs), measured_fraction=round(len(measured) / len(rs), 3),
                  distance_m=None, avg_speed_ms=None, max_speed_ms=None, seconds=None, heat=None)
        teams = [r["team"] for r in rs]
        if tid != -1:
            st["team"] = max(set(teams), key=teams.count)
        if calibrated:
            pts = [(r["pitch_x"], r["pitch_y"]) for r in rs if not (math.isnan(r["pitch_x"]) or math.isnan(r["pitch_y"]))]
            st["heat"] = heat_grid(pts, length, width)
            if tid in dist:
                d = dist[tid]
                st.update(distance_m=d["distance_m"], avg_speed_ms=d["avg_speed_ms"], max_speed_ms=d["max_speed_ms"], seconds=d["seconds"])
        out[tid] = st
    return out
