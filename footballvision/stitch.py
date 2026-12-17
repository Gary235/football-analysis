"""Offline tracklet stitching: join track fragments that belong to the same person.

Measured on SoccerTrack v2 (docs/TRACKING-RESULTS.md): about three quarters of all ID switches happen right after a detection gap, i.e. the
tracker lost a player and started a new id when the detector found him again. After tracking we know the whole clip, so a fragment that
ends can be joined to a fragment that starts later if
  * the jump is physically possible: distance <= max_speed * gap + slack (pitch metres when calibrated, else pixels scaled by box height),
  * the end of the first fragment, extrapolated with its own velocity, lands near the start of the second,
  * the teams do not conflict, and the kit colours are similar,
  * the two fragments never overlap in time (one person is in one place).
Joins are solved globally (Hungarian) in passes with a growing gap limit, so short, unambiguous gaps are joined first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

PLAYER_HEIGHT_M = 1.8  # pixel fallback: metres per pixel ~ 1.8 / box height


@dataclass
class StitchParams:
    max_gap_s: float = 6.0
    max_speed_ms: float = 8.0      # player sprint speed; the plausibility gate is max_speed * gap + slack
    slack_m: float = 2.0
    extrapolate_s: float = 2.0     # how far the end velocity is trusted
    w_gap: float = 0.3             # cost per gap / max_gap
    w_app: float = 1.0             # cost per unit of colour distance (0..1)
    max_cost: float = 1.0          # joins above this are not made
    passes: tuple = (1.0, 2.5, 6.0)  # gap limits (s) of the successive passes, capped by max_gap_s


def _num(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return f


class _Tracklet:
    __slots__ = ("col", "f0", "f1", "frames", "id", "mpp", "p0", "p1", "t0", "t1", "team", "v0", "v1")

    def __init__(self, tid, rows, use_pitch, team, col):
        rows = sorted(rows, key=lambda r: r["time_s"])
        self.id, self.team, self.col = tid, team, col
        self.frames = {int(r["frame"]) for r in rows}
        self.t0, self.t1 = float(rows[0]["time_s"]), float(rows[-1]["time_s"])
        self.f0, self.f1 = int(rows[0]["frame"]), int(rows[-1]["frame"])
        if use_pitch:
            P = np.array([[r["pitch_x"], r["pitch_y"]] for r in rows], float)
            self.mpp = 1.0
        else:
            P = np.array([[r["x_px"], r["y_px"]] for r in rows], float)
            h = np.nanmedian([r["y2"] - r["y1"] for r in rows])
            self.mpp = PLAYER_HEIGHT_M / h if h and h > 0 else 0.05
        T = np.array([r["time_s"] for r in rows], float)
        ok = ~np.isnan(P).any(axis=1)
        P, T = P[ok], T[ok]
        if not len(P):
            self.p0 = self.p1 = None
            self.v0 = self.v1 = np.zeros(2)
            return
        self.p0, self.p1 = P[0] * self.mpp, P[-1] * self.mpp
        self.v0, self.v1 = self._vel(P[:5], T[:5]), self._vel(P[-5:], T[-5:])

    def _vel(self, P, T):
        if len(P) < 2 or T[-1] - T[0] < 1e-6:
            return np.zeros(2)
        return (P[-1] - P[0]) * self.mpp / (T[-1] - T[0])


def _colour_dist(a, b) -> float:
    if a is None or b is None:
        return 0.0  # unknown appearance is neutral (the team check still applies)
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(min(1.0, np.linalg.norm(a - b) / 80.0))  # HSV/Lab medians: ~80 units apart = different kits


def stitch_tracks(rows: list[dict], track_colors: dict | None = None, team_of: dict | None = None,
                  params: StitchParams | None = None, use_pitch: bool | None = None, cuts: list[int] | None = None) -> dict[int, int]:
    """Returns {old track id: new track id} for player rows (measured rows only are used to build tracklets).
    track_colors: {track id: [colour vectors]} from the team classifier; team_of: {track id: team} (-1 unknown).
    cuts: frames where the shot changes (scene cuts, skipped close-ups). In pixel mode nothing is joined across a cut (image positions
    before and after are unrelated); in pitch metres a join across a cut is allowed if it is physically possible."""
    cut_arr = np.array(sorted(cuts or []), int)
    p = params or StitchParams()
    by: dict[int, list] = {}
    for r in rows:
        if r["cls"] == "player" and not r.get("interp"):
            by.setdefault(int(r["track_id"]), []).append(r)
    if not by:
        return {}
    if use_pitch is None:
        vals = [r["pitch_x"] for rs in by.values() for r in rs]
        use_pitch = bool(vals) and np.mean([not math.isnan(_num(v)) for v in vals]) > 0.5
    cols = {t: (np.median(np.asarray(c, float), axis=0) if c else None) for t, c in (track_colors or {}).items()}
    mapping = {t: t for t in by}  # old id -> current root
    groups = {t: list(rs) for t, rs in by.items()}
    for limit in [g for g in p.passes if g <= p.max_gap_s] or [p.max_gap_s]:
        trk = {t: _Tracklet(t, rs, use_pitch, (team_of or {}).get(t, -1), cols.get(t)) for t, rs in groups.items()}
        ends = [t for t in trk if trk[t].p1 is not None]
        starts = [t for t in trk if trk[t].p0 is not None]
        if not ends or not starts:
            break
        C = np.full((len(ends), len(starts)), 1e6)
        for i, a in enumerate(ends):
            A = trk[a]
            for j, b in enumerate(starts):
                B = trk[b]
                if a == b:
                    continue
                gap = B.t0 - A.t1
                if gap <= 0 or gap > limit or (A.frames & B.frames):
                    continue
                if not use_pitch and len(cut_arr) and ((cut_arr > A.f1) & (cut_arr <= B.f0)).any():
                    continue
                if A.team >= 0 and B.team >= 0 and A.team != B.team:
                    continue
                jump = float(np.linalg.norm(B.p0 - A.p1))
                if jump > p.max_speed_ms * gap + p.slack_m:
                    continue
                pred = A.p1 + A.v1 * min(gap, p.extrapolate_s)
                resid = float(np.linalg.norm(B.p0 - pred))
                C[i, j] = resid / (p.slack_m + 2.0 * gap) + p.w_gap * gap / p.max_gap_s + p.w_app * _colour_dist(A.col, B.col)
        r_, c_ = linear_sum_assignment(C)
        joins = [(ends[i], starts[j]) for i, j in zip(r_, c_) if C[i, j] <= p.max_cost]
        if not joins:
            continue
        # apply: chains a->b->c collapse into the root of a
        nxt = dict(joins)
        has_prev = set(nxt.values())
        new_groups = {}
        for t in groups:
            if t in has_prev:
                continue
            chain, cur = [t], t
            while cur in nxt:
                cur = nxt[cur]; chain.append(cur)
            new_groups[t] = [r for c in chain for r in groups[c]]
            for c in chain:
                for old, root in mapping.items():
                    if root == c:
                        mapping[old] = t
            if len(chain) > 1 and track_colors is not None:
                cols[t] = np.nanmedian(np.array([cols[c] for c in chain if cols.get(c) is not None]), axis=0) if any(cols.get(c) is not None for c in chain) else None
            if team_of is not None:
                teams = [team_of.get(c, -1) for c in chain if team_of.get(c, -1) >= 0]
                team_of[t] = max(set(teams), key=teams.count) if teams else -1
        groups = new_groups
    return mapping


def apply_mapping(rows: list[dict], mapping: dict[int, int]) -> None:
    for r in rows:
        if r["cls"] == "player":
            r["track_id"] = mapping.get(int(r["track_id"]), int(r["track_id"]))
