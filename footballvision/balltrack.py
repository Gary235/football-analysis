"""Ball: per-candidate scoring + an OFFLINE most-plausible path over the whole clip (Viterbi), then gap interpolation.

Candidates come from the detector (top-k "sports ball" boxes) and, on fixed cameras, from motion blobs (ballmotion.py). Each candidate gets a
score (a small classifier trained on SoccerTrack v2 training-split frames, or the detector confidence), static false positives (things that
fire in the same place for a large share of the clip, e.g. the penalty spot, a light, a logo) are removed, and the path that maximises
score while keeping a physically possible ball speed is chosen; frames may be skipped (ball hidden). Coordinates are pitch metres when
calibrated, else pixels.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

FEATURES = ["w", "h", "aspect", "contrast", "b", "g", "r", "gray_std", "on_person", "person_dist", "y_rel", "det_conf", "is_motion"]


def candidate_features(frame: np.ndarray, cands: np.ndarray, persons: np.ndarray | None, is_motion: bool) -> np.ndarray:
    """cands: K x >=5 (x1, y1, x2, y2, score[, on_person]). Returns K x len(FEATURES)."""
    H = frame.shape[0]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out = np.zeros((len(cands), len(FEATURES)), np.float32)
    P = np.asarray(persons, np.float32).reshape(-1, 4) if persons is not None and len(persons) else np.zeros((0, 4), np.float32)
    feet = np.c_[(P[:, 0] + P[:, 2]) / 2, P[:, 3]] if len(P) else np.zeros((0, 2))
    ph = (P[:, 3] - P[:, 1]) if len(P) else np.zeros(0)
    for i, c in enumerate(cands):
        x1, y1, x2, y2 = (round(v) for v in c[:4])
        w, h = max(x2 - x1, 1), max(y2 - y1, 1)
        inner = frame[max(0, y1):y2 + 1, max(0, x1):x2 + 1].reshape(-1, 3)
        gi = gray[max(0, y1):y2 + 1, max(0, x1):x2 + 1]
        pad = gray[max(0, y1 - 4):y2 + 5, max(0, x1 - 4):x2 + 5]
        mean = inner.mean(axis=0) if inner.size else np.zeros(3)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        on = 0.0
        pd = 10.0
        if len(P):
            on = float(((cx >= P[:, 0] - 2) & (cx <= P[:, 2] + 2) & (cy >= P[:, 1] - 2) & (cy <= P[:, 3] + 2)).any())
            pd = float(np.min(np.hypot(feet[:, 0] - cx, feet[:, 1] - cy) / np.maximum(ph, 8)))
        out[i] = [w, h, max(w, h) / min(w, h), (float(gi.mean()) - float(np.median(pad))) if gi.size and pad.size else 0.0,
                  mean[0], mean[1], mean[2], float(gi.std()) if gi.size else 0.0, on, min(pd, 10.0), cy / H,
                  0.0 if is_motion else float(c[4]), float(is_motion)]
    return out


@dataclass
class BallTrackParams:
    max_speed: float = 35.0        # m/s (a hard shot); pixels/s when uncalibrated (set by the caller)
    max_skip: int = 5              # processed frames the ball may be invisible inside one path step
    skip_cost: float = 0.6         # per skipped frame
    min_score: float = 0.15        # candidates below this probability are ignored
    static_share: float = 0.2      # a 1 m (or 20 px) cell holding candidates in more than this share of frames is static
    static_cell: float = 1.0
    min_mean_logodds: float = -1e9  # report a path only if its chosen candidates average at least this log-odds (operating point)


def static_masks(xy: list[np.ndarray], cell: float, share: float) -> list[np.ndarray]:
    """xy per frame: K x 2. True = keep. A candidate is static if its cell (or a neighbour) holds candidates in more than `share` of the
    frames (and at least 5): the penalty spot, a light, a logo. A real ball rarely stays put that long; a dead ball does, and is lost."""
    cnt = Counter()
    for c in xy:
        for k in {(math.floor(x / cell), math.floor(y / cell)) for x, y in c if not (math.isnan(x) or math.isnan(y))}:
            cnt[k] += 1
    n = max(len(xy), 1)
    # per-cell counts (a 3 x 3 neighbourhood count, as in ball._drop_pitch_static, removed too many motion candidates on the dev clip:
    # anchored ball recall 0.28 -> 0.16), so the viterbi path keeps the rule it was tuned with
    bad = {k for k, v in cnt.items() if v / n > share and v >= 5}
    out = []
    for c in xy:
        m = np.ones(len(c), bool)
        for i, (x, y) in enumerate(c):
            if math.isnan(x) or math.isnan(y):
                continue
            cx, cy = math.floor(x / cell), math.floor(y / cell)
            m[i] = not any((cx + dx, cy + dy) in bad for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        out.append(m)
    return out


def viterbi_path(cands: list[np.ndarray], times: list[float], p: BallTrackParams) -> list[int]:
    """cands[i]: K_i x 3 (x, y, prob). Returns the chosen candidate index per frame (-1 = no ball). Maximises sum of log-odds of the chosen
    candidates minus skip and speed penalties; a step is only allowed if distance <= max_speed * dt."""
    n = len(cands)
    emit = [np.log(np.clip(c[:, 2], 1e-4, 1 - 1e-4) / (1 - np.clip(c[:, 2], 1e-4, 1 - 1e-4))) if len(c) else np.zeros(0) for c in cands]
    keep = [np.where(c[:, 2] >= p.min_score)[0] if len(c) else np.zeros(0, int) for c in cands]
    best = [np.full(len(k), -np.inf) for k in keep]       # best path score ending at (frame i, candidate keep[i][j])
    back = [np.full((len(k), 2), -1, int) for k in keep]   # predecessor (frame, j)
    for i in range(n):
        if not len(keep[i]):
            continue
        e = emit[i][keep[i]]
        best[i] = e.copy()  # path may start here
        xy = cands[i][keep[i], :2]
        for d in range(1, p.max_skip + 2):
            j = i - d
            if j < 0:
                break
            if not len(keep[j]):
                continue
            dt = max(times[i] - times[j], 1e-3)
            pxy = cands[j][keep[j], :2]
            dist = np.linalg.norm(xy[:, None] - pxy[None], axis=2)
            ok = dist <= p.max_speed * dt
            sc = best[j][None, :] - (d - 1) * p.skip_cost - 0.5 * dist / (p.max_speed * dt)
            sc = np.where(ok, sc, -np.inf)
            k = np.argmax(sc, axis=1)
            cand = sc[np.arange(len(k)), k] + e
            better = cand > best[i]
            best[i][better] = cand[better]
            back[i][better] = np.c_[np.full(better.sum(), j), k[better]]
    # several disjoint paths: take the best ending, walk back, block it, repeat while the path is worth it
    chosen = [-1] * n
    used = [np.zeros(len(k), bool) for k in keep]
    order = sorted(((best[i][jj], i, jj) for i in range(n) for jj in range(len(keep[i]))), reverse=True)
    for s, i, jj in order:
        if s <= 0 or used[i][jj] or chosen[i] != -1:
            continue
        path, ci, cj = [], i, jj
        while ci >= 0 and not used[ci][cj] and chosen[ci] == -1:
            path.append((ci, cj)); ci, cj = back[ci][cj]
        if len(path) < 2 and s < 2.0:
            continue
        if np.mean([emit[a][keep[a][b]] for a, b in path]) < p.min_mean_logodds:
            for a, b in path:
                used[a][b] = True  # weak path: not reported, and its candidates are not reused
            continue
        for a, b in path:
            used[a][b] = True; chosen[a] = int(keep[a][b])
    return chosen


def interpolate(chosen_xy: dict[int, tuple], frames: list[int], times: list[float], max_gap_s: float = 1.0) -> dict[int, tuple]:
    """Linear interpolation of the ball between chosen frames over gaps up to max_gap_s. Returns {frame index: (x, y, interp)}."""
    out = {i: (x, y, 0) for i, (x, y) in chosen_xy.items()}
    ks = sorted(chosen_xy)
    for a, b in itertools.pairwise(ks):
        if b - a > 1 and times[b] - times[a] <= max_gap_s:
            for k in range(a + 1, b):
                w = (times[k] - times[a]) / (times[b] - times[a])
                out[k] = (chosen_xy[a][0] + w * (chosen_xy[b][0] - chosen_xy[a][0]), chosen_xy[a][1] + w * (chosen_xy[b][1] - chosen_xy[a][1]), 1)
    return out


class BallTracker:
    """Pipeline side: collect scored candidates per processed frame, choose the ball path at the end of the clip."""

    def __init__(self, motion: bool = False, classifier: str | None = None, max_speed_ms: float = 35.0, max_gap_s: float = 1.0,
                 min_mean_logodds: float = -1e9):
        from .ballmotion import MotionBallProposer
        self.motion = MotionBallProposer() if motion else None
        self.clf = None
        if classifier:
            import joblib
            d = joblib.load(classifier)
            if list(d["features"]) != FEATURES:
                raise ValueError(f"{classifier}: feature list differs from this code version")
            self.clf = d["model"]
        self.max_speed, self.max_gap_s, self.min_lo = max_speed_ms, max_gap_s, min_mean_logodds
        self.frames, self.times, self.cands, self.width = [], [], [], 1

    def add(self, idx: int, t: float, frame: np.ndarray, scale: float, det_xyxy: np.ndarray, det_conf: np.ndarray,
            persons_xyxy: np.ndarray | None, to_pitch) -> None:
        """Boxes in the (possibly resized) processing frame; stored in original pixels with pitch coordinates (NaN if unknown)."""
        self.width = frame.shape[1] / scale
        parts = []
        if len(det_xyxy):
            d = np.c_[det_xyxy, det_conf].astype(np.float32)
            f = candidate_features(frame, d, persons_xyxy, False)
            pr = self.clf.predict_proba(f)[:, 1] if self.clf is not None else d[:, 4]
            parts.append(np.c_[d[:, :4], pr])
        if self.motion is not None:
            m = self.motion(frame, persons_xyxy)
            if len(m):
                f = candidate_features(frame, m, persons_xyxy, True)
                pr = self.clf.predict_proba(f)[:, 1] if self.clf is not None else np.where(m[:, 5] > 0, 0.05, 0.3)
                parts.append(np.c_[m[:, :4], pr])
        c = np.concatenate(parts) if parts else np.zeros((0, 5), np.float32)
        c[:, :4] /= scale
        ctr = np.c_[(c[:, 0] + c[:, 2]) / 2, (c[:, 1] + c[:, 3]) / 2]
        pp = to_pitch(ctr) if len(c) else np.zeros((0, 2))
        self.frames.append(idx); self.times.append(t); self.cands.append(np.c_[c, pp].astype(np.float64))

    def finish(self) -> list[dict]:
        if not self.cands:
            return []
        allp = np.concatenate([c[:, 5:7] for c in self.cands if len(c)]) if any(len(c) for c in self.cands) else np.zeros((0, 2))
        use_pitch = len(allp) > 0 and np.isfinite(allp).all(axis=1).mean() > 0.95
        px = [c[:, :4] for c in self.cands]
        ctr = [np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2] for b in px]
        keep = static_masks(ctr, max(20.0, self.width / 200), 0.2)  # screen-fixed (logos, lights, a static camera's painted spots)
        if any(len(c) and np.isfinite(c[:, 5]).any() for c in self.cands):
            km = static_masks([c[:, 5:7] for c in self.cands], 1.0, 0.2)  # pitch-fixed (penalty / centre spot on a panning camera)
            keep = [a & b for a, b in zip(keep, km)]
        xy = [(c[:, 5:7] if use_pitch else cc) for c, cc in zip(self.cands, ctr)]
        sel = [np.c_[x[k], c[k, 4]] for x, c, k in zip(xy, self.cands, keep)]
        idx = [np.where(k)[0] for k in keep]
        p = BallTrackParams(max_speed=self.max_speed if use_pitch else 0.6 * self.width, min_mean_logodds=self.min_lo)
        chosen = viterbi_path(sel, self.times, p)
        pick = {i: self.cands[i][idx[i][j]] for i, j in enumerate(chosen) if j >= 0}
        pos = {i: ((c[0] + c[2]) / 2, (c[1] + c[3]) / 2) for i, c in pick.items()}
        pit = {i: (c[5], c[6]) for i, c in pick.items()}
        fill_px = interpolate(pos, self.frames, self.times, self.max_gap_s)
        fill_pt = interpolate(pit, self.frames, self.times, self.max_gap_s)
        rows = []
        for i in sorted(fill_px):
            x, y, it = fill_px[i]
            ptx, pty, _ = fill_pt.get(i, (float("nan"), float("nan"), 1))
            c = pick.get(i)
            rows.append({"frame": self.frames[i], "time_s": round(self.times[i], 3), "track_id": -1, "cls": "ball", "team": -1, "x_px": float(x), "y_px": float(y),
                             "pitch_x": float(ptx), "pitch_y": float(pty), "conf": float(c[4]) if c is not None else 0.0,
                             "x1": float(c[0]) if c is not None else x - 4, "y1": float(c[1]) if c is not None else y - 4,
                             "x2": float(c[2]) if c is not None else x + 4, "y2": float(c[3]) if c is not None else y + 4, "interp": int(it)})
        return rows
