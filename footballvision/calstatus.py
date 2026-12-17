"""Calibration status of one run, for the guided click-calibration flow in the LOCAL viewer.

Answers: which stretches of the clip have no usable pitch calibration, which of them are probably not calibratable at all (close-ups,
replays: the pipeline tracked almost nobody there), which ones the user marked "not calibratable", how far one click keyframe reaches,
and a best-guess homography for a frame (used only to SUGGEST which landmarks are visible, never as a calibration).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from .reproject import processed_frame_ids, shot_coverage

# A click keyframe on a moving camera: confidence 0.81 x (1 - age / 6 s) after camera-motion propagation (calibration/auto.py), so it passes
# the 0.5 gate for about 0.38 x 6 s = 2.3 s on either side. On a static camera it covers the whole motion segment.
MANUAL_REACH_S = 2.3
CLOSEUP_MIN_PLAYERS = 3  # median tracked players per frame below this: close-up / replay / crowd, nobody can click pitch landmarks there
SKIPS = "calibration_skips.json"

_cache: dict[str, tuple] = {}
_lock = threading.Lock()


def _read(p: Path) -> dict:
    return json.loads(p.read_text())


def _mtime(p: Path) -> tuple:
    """Cache key part: (mtime_ns, size); mtime alone repeats for writes within the filesystem's timestamp granularity."""
    if not p.exists():
        return (0, 0)
    st = p.stat()
    return (st.st_mtime_ns, st.st_size)


def load_skips(out: Path) -> list[dict]:
    f = out / "viewer" / SKIPS
    return _read(f).get("skips", []) if f.exists() else []


def set_skip(out: Path, from_s: float, to_s: float, skip: bool = True) -> list[dict]:
    """Mark (or unmark) a stretch as not calibratable so the viewer stops offering it. Stored with the run."""
    if not (to_s > from_s >= 0):
        raise ValueError("need 0 <= from_s < to_s")
    keep = [s for s in load_skips(out) if not (abs(s["from_s"] - from_s) < 0.05 and abs(s["to_s"] - to_s) < 0.05)]
    if skip:
        keep.append({"from_s": round(float(from_s), 3), "to_s": round(float(to_s), 3)})
    (out / "viewer" / SKIPS).write_text(json.dumps({"skips": keep}))
    return keep


def _people(data: dict, ids: list[int], height: int) -> tuple[list[int], list[float]]:
    """Measured (not interpolated) player boxes per processed frame: count and median height as a share of the frame height."""
    pos = {f: i for i, f in enumerate(ids)}
    cnt, hs = [0] * len(ids), [[] for _ in ids]
    for fr in data["frames"]:
        i = pos.get(fr["frame"])
        if i is None:
            continue
        for o in fr["objects"]:
            if o["cls"] == "player" and not o.get("interp") and o.get("y2") is not None:
                cnt[i] += 1
                hs[i].append((o["y2"] - o["y1"]) / max(height, 1))
    return cnt, [float(np.median(h)) if h else 0.0 for h in hs]


def status(out: str | Path, gate: float = 0.5) -> dict:
    out = Path(out)
    key = (_mtime(out / "tracks.json"), _mtime(out / "viewer" / SKIPS), _mtime(out / "shots.json"), _mtime(out / "calibration.json"))
    with _lock:
        hit = _cache.get(str(out))
        if hit and hit[0] == key:
            return hit[1]
    data = _read(out / "tracks.json")
    meta = data["meta"]
    ids = processed_frame_ids(meta)
    pfps = float(meta["fps"]) / max(int(meta["stride"]), 1)
    cf = meta.get("calibration_frames")
    if cf:
        conf = [c[0] for c in cf]
        g = (meta.get("calibration_summary") or {}).get("gate", gate)
    else:  # static calibration (whole clip) or none at all
        conf, g = [1.0 if meta.get("calibrated") else 0.0] * len(ids), gate
    shots = _read(out / "shots.json")["shots"] if (out / "shots.json").exists() else [{"start": 0, "end": (ids[-1] + 1) if ids else 0, "wide": True}]
    cov = shot_coverage(shots, meta, g, conf=conf)
    cnt, hmed = _people(data, ids, int(meta.get("height") or 1))
    skips = load_skips(out)
    static = None
    if (out / "calibration.json").exists():
        try:
            static = bool(_read(out / "calibration.json").get("static_camera"))
        except (OSError, ValueError):
            static = None
    stretches = []
    for si, s in enumerate(cov):
        for gp in s["gaps"]:
            a, b = round(gp["from_s"] * pfps), round(gp["to_s"] * pfps)
            players = float(np.median(cnt[a:b])) if b > a else 0.0
            likely_closeup = (not s.get("wide", True)) or players < CLOSEUP_MIN_PLAYERS
            skipped = any(k["from_s"] - 0.05 <= (gp["from_s"] + gp["to_s"]) / 2 <= k["to_s"] + 0.05 for k in skips)
            stretches.append({**gp, "shot": si, "players_median": players, "box_h_median": round(float(np.median(hmed[a:b])) if b > a else 0.0, 3),
                              "likely_closeup": bool(likely_closeup), "skipped": bool(skipped),
                              "open": not likely_closeup and not skipped})
    stretches.sort(key=lambda x: x["from_s"])
    ok = np.array(conf) >= g if conf else np.zeros(0, bool)
    res = {"gate": g, "calibrated": bool(meta.get("calibrated")), "calibrated_fraction": round(float(ok.mean()), 3) if len(ok) else 0.0,
           "processed_fps": pfps, "n": len(ids), "stride": int(meta["stride"]), "static_camera": static,
           "manual_reach_s": None if static else MANUAL_REACH_S, "shots": cov, "stretches": stretches,
           "open_stretches": sum(1 for x in stretches if x["open"]), "skips": skips}
    if (out / "viewer" / "shots.json").exists():  # written by the upload job: why auto-calibration was unavailable, if it was
        try:
            res["calibration_error"] = _read(out / "viewer" / "shots.json").get("calibration_error")
        except (OSError, ValueError):
            pass
    with _lock:
        _cache[str(out)] = (key, res)
    return res


def hint(out: str | Path, frame: int) -> dict:
    """Best automatic guess of the pitch->image homography near `frame`, whatever its confidence. Only for suggesting which landmarks
    are probably visible; the UI says so. None when the run has no per-frame calibration at all."""
    out = Path(out)
    for name in ("calibration_final.json", "calibration.json"):
        f = out / name
        if not f.exists():
            continue
        d = _read(f)
        cands = [x for x in d["frames"] if x.get("H_pitch2img") is not None]
        if not cands:
            continue
        best = min(cands, key=lambda x: (abs(int(x["frame"]) - frame), -x["conf"]))
        if abs(int(best["frame"]) - frame) > 3 * max(int(d.get("stride", 1)), 1):
            continue
        H = np.array(best["H_pitch2img"], float).reshape(3, 3)
        return {"H_pitch2img": (H / H[2, 2]).ravel().tolist(), "conf": best["conf"], "frame": int(best["frame"]), "source": name}
    return {"H_pitch2img": None}
