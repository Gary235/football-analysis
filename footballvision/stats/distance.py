"""Per-track distance covered from pitch coordinates (needs calibration)."""
from __future__ import annotations

import math
from collections import defaultdict


def _smooth(frames: list[int], v: list[float], win_frames: float) -> list[float]:
    """Centred moving average over a window measured in video frames (robust to stride and gaps)."""
    out, lo, hi = [], 0, 0
    h = win_frames / 2
    for i, f in enumerate(frames):
        while frames[lo] < f - h:
            lo += 1
        while hi < len(frames) and frames[hi] <= f + h:
            hi += 1
        out.append(sum(v[lo:hi]) / (hi - lo))
    return out


def distance_table(rows: list[dict], fps: float, max_speed_ms: float = 11.0, smooth_s: float = 0.45) -> list[dict]:
    """One entry per track id: team, seconds visible, distance (m), mean/max speed.

    Positions are smoothed with a centred moving average of `smooth_s` seconds
    (raw per-frame foot positions jitter by ~0.2-0.5 m, which integrates to a large
    phantom distance at 25 fps: unsmoothed it overstated distance 2.2x on synthetic data); steps implying more than
    `max_speed_ms` (ID switches, homography jumps) are discarded, not summed.
    Note: a *track* is not a *player*. Every ID switch or occlusion splits a
    player in two, so per-player distance is underestimated until tracks are merged.
    """
    by_track: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        if r["cls"] == "player" and not (math.isnan(r["pitch_x"]) or math.isnan(r["pitch_y"])):
            by_track[r["track_id"]].append(r)
    out = []
    for tid, rs in by_track.items():
        rs.sort(key=lambda r: r["frame"])
        xs, ys = [r["pitch_x"] for r in rs], [r["pitch_y"] for r in rs]
        fr = [r["frame"] for r in rs]
        xs, ys = _smooth(fr, xs, smooth_s * fps), _smooth(fr, ys, smooth_s * fps)
        dist, top, covered = 0.0, 0.0, 0.0
        for i in range(1, len(rs)):
            dt = (rs[i]["frame"] - rs[i - 1]["frame"]) / fps
            if dt <= 0 or dt > 1.0:
                continue
            step = math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
            v = step / dt
            if v > max_speed_ms:
                continue
            dist += step
            covered += dt
            top = max(top, v)
        teams = [r["team"] for r in rs]
        out.append(dict(
            track_id=tid, team=max(set(teams), key=teams.count), frames=len(rs),
            seconds=round(covered, 2), distance_m=round(dist, 1),
            avg_speed_ms=round(dist / covered, 2) if covered else 0.0, max_speed_ms=round(top, 2),
        ))
    return sorted(out, key=lambda d: -d["distance_m"])
