"""Team assignment by jersey colour clustering."""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans


def torso_crop(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
    """Central upper-body region of a player box (avoids legs, background)."""
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    h, w = y2 - y1, x2 - x1
    if h < 8 or w < 4:
        return None
    cy1, cy2 = y1 + int(0.15 * h), y1 + int(0.55 * h)
    cx1, cx2 = x1 + int(0.3 * w), x2 - int(0.3 * w)
    H, W = frame.shape[:2]
    crop = frame[max(cy1, 0):min(cy2, H), max(cx1, 0):min(cx2, W)]
    return crop if crop.size else None


DEFAULT_GRASS_LAB = np.array([150.0, 105.0, 165.0])


def jersey_color(crop: np.ndarray, color_space: str = "lab", grass: np.ndarray | None = None) -> np.ndarray | None:
    """Kit colour of a (often tiny, blurry, grass-contaminated) torso crop.

    Plain medians wash out: dark kits blend with grass on 10-px crops. Instead,
    drop obvious grass pixels, then keep the 40 % of pixels that differ most
    from the pitch colour (kit pixels, not anti-aliased edge pixels) and take
    their median.
    """
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass_px = (hsv[..., 0] > 25) & (hsv[..., 0] < 100) & (hsv[..., 1] > 40) & (hsv[..., 2] > 40)
    keep = ~grass_px
    if keep.sum() < max(4, 0.15 * keep.size):  # mostly grass: unusable crop
        return None
    conv = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB if color_space == "lab" else cv2.COLOR_BGR2HSV).astype(np.float64)
    px = conv[keep]
    if color_space == "lab":
        ref = DEFAULT_GRASS_LAB if grass is None else grass
        dev = np.linalg.norm(px - ref, axis=1)
        px = px[dev >= np.quantile(dev, 0.6)]
    return np.median(px, axis=0)


class TeamClassifier:
    """Fits KMeans on jersey colours gathered during a warmup, then assigns
    teams per detection and smooths per track with a majority vote."""

    OTHER = -2  # team id for colour outliers: referee, goalkeepers, unclear

    def __init__(self, n_teams: int = 2, warmup_samples: int = 200, color_space: str = "lab",
                 outlier_k: float = 5.0):
        self.n_teams, self.warmup, self.space = n_teams, warmup_samples, color_space
        self.outlier_k = outlier_k
        self._thr = np.full(n_teams, np.inf)
        self._samples: list[np.ndarray] = []
        self._km: KMeans | None = None
        self._votes: dict[int, Counter] = defaultdict(Counter)

    @property
    def fitted(self) -> bool:
        return self._km is not None

    def add_samples(self, colors: np.ndarray) -> None:
        if self.fitted:
            return
        self._samples.extend(np.asarray(colors).reshape(-1, 3))
        if len(self._samples) >= self.warmup:
            self.fit()

    def fit(self) -> None:
        """KMeans on warmup colours; then drop outliers (referee/goalkeeper/odd
        crops: far from both team centres) and refit so they don't skew centres."""
        X = np.array(self._samples)
        if len(X) < self.n_teams:
            return
        km = KMeans(n_clusters=self.n_teams, n_init=10, random_state=0).fit(X)
        for _ in range(2):  # refit without outliers so referee/GK don't pull the centres
            d, lab = self._dist(X, km)
            thr = self._cluster_thr(d, lab)
            inl = d <= thr[lab]
            if inl.sum() < max(self.n_teams * 5, 10):
                break
            km = KMeans(n_clusters=self.n_teams, n_init=10, random_state=0).fit(X[inl])
        d, lab = self._dist(X, km)
        self._km, self._thr = km, self._cluster_thr(d, lab)

    @staticmethod
    def _dist(X: np.ndarray, km: KMeans) -> tuple[np.ndarray, np.ndarray]:
        dd = np.linalg.norm(X[:, None] - km.cluster_centers_[None], axis=2)
        return dd.min(axis=1), dd.argmin(axis=1)

    def _cluster_thr(self, d: np.ndarray, lab: np.ndarray) -> np.ndarray:
        """Per-team outlier radius: a loose team (dark kit, varied lighting) gets a wider one."""
        return np.array([self.outlier_k * max(np.median(d[lab == c]) if (lab == c).any() else 4.0, 8.0)
                         for c in range(self.n_teams)])

    def colors_for(self, frame: np.ndarray, xyxy: np.ndarray, grass: np.ndarray | None = None) -> np.ndarray:
        """NaN rows for boxes without a usable crop."""
        out = np.full((len(xyxy), 3), np.nan)
        for i, box in enumerate(xyxy):
            crop = torso_crop(frame, box)
            if crop is not None:
                c = jersey_color(crop, self.space, grass)
                if c is not None:
                    out[i] = c
        return out

    def assign(self, colors: np.ndarray, track_ids: np.ndarray) -> np.ndarray:
        """Per-detection team id (-1 if unknown), stabilised by track-level vote."""
        teams = np.full(len(colors), -1, dtype=int)
        if not self.fitted:
            return teams
        valid = ~np.isnan(colors).any(axis=1)
        if valid.any():
            c = colors[valid]
            dist, lab = self._dist(c, self._km)
            far = dist > self._thr[lab]
            raw = np.where(far, self.OTHER, lab)
            for tid, t in zip(track_ids[valid], raw):
                self._votes[int(tid)][int(t)] += 1
        for i, tid in enumerate(track_ids):
            votes = self._votes.get(int(tid))
            if votes:
                teams[i] = votes.most_common(1)[0][0]
        return teams

    def assign_tracks(self, track_colors: dict[int, np.ndarray]) -> dict[int, int]:
        """Offline, much more robust than per-frame votes: cluster the *median* jersey
        colour of every track (tiny far-away crops are noisy per frame, not per track).
        Returns {track_id: team 0..n-1, or OTHER for colour outliers (referee, GK)}."""
        med = {t: np.median(np.asarray(c), axis=0) for t, c in track_colors.items() if len(c) >= 3}
        out = {t: -1 for t in track_colors}
        if len(med) < max(self.n_teams * 2, 4):
            return out
        ids = list(med)
        X = np.array([med[t] for t in ids])
        km = KMeans(n_clusters=self.n_teams, n_init=10, random_state=0).fit(X)
        for _ in range(3):  # refit without outliers so referee/GK don't pull the centres
            d, lab = self._dist(X, km)
            inl = d <= self._cluster_thr(d, lab)[lab]
            if inl.sum() < self.n_teams * 2 or inl.all():
                break
            km = KMeans(n_clusters=self.n_teams, n_init=10, random_state=0).fit(X[inl])
        d, lab = self._dist(X, km)
        far = d > self._cluster_thr(d, lab)[lab]
        self.track_centers = km.cluster_centers_
        for t, l, f in zip(ids, lab, far):
            out[t] = self.OTHER if f else int(l)
        return out
