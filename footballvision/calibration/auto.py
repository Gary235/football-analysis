"""Automatic calibration: learned keypoints on KEYFRAMES (PnLCalib weights, CC BY 4.0, run in a separate process because
its code is GPL) + camera-motion propagation to every processed frame + an independent line-support check + the gate.

Why keyframes: the networks cost about 5 s/frame on 10 CPU cores; camera-motion estimation costs 14 ms/frame."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from ..geometry import apply_homography
from ..motion import CameraMotion
from .gate import CONF_THRESHOLD, combine_confidence, plausibility
from .io import save
from .lines import line_mask, line_support

ROOT = Path(__file__).resolve().parents[2]
T_CENTRE_TO_TL = np.array([[1, 0, 52.5], [0, 1, 34.0], [0, 0, 1.0]])


def run_worker(video: str, frames: list[int], device: str = "cpu", crop=None, refine: bool = True, on_record=None) -> list[dict]:
    """Run the PnLCalib worker process. `on_record(n_done, n_total)` is called as each keyframe's JSON line arrives."""
    cmd = [sys.executable, str(ROOT / "scripts" / "pnlcalib_worker.py"), str(video), "--frames", ",".join(map(str, frames)), "--device", device]
    if refine:
        cmd.append("--refine")
    if crop:
        cmd += ["--crop", ",".join(map(str, crop))]
    recs = []
    with tempfile.TemporaryFile("w+") as err:  # stderr to a file: a full pipe would block the worker
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True)
        for line in proc.stdout:
            if line.startswith("{"):
                recs.append(json.loads(line))
                if on_record:
                    on_record(len(recs), len(frames))
        rc = proc.wait()
        err.seek(0)
        tail = err.read()[-400:]
    if not recs and rc != 0:
        raise RuntimeError("PnLCalib worker failed (clone third_party/PnLCalib and download weights/pnlcalib/SV_kp, SV_lines): " + tail)
    return recs


def _read(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    return f if ok else None


def frame_ids_for(video: str, stride: int, max_frames: int | None = None) -> tuple[list[int], dict]:
    cap = cv2.VideoCapture(str(video))
    info = dict(width=int(cap.get(3)), height=int(cap.get(4)), fps=float(cap.get(5)) or 25.0, n=int(cap.get(7)))
    cap.release()
    ids = list(range(0, info["n"], stride))
    return (ids[:max_frames] if max_frames else ids), info


def calibrate_video(video: str, out_path: str | Path, stride: int = 3, key_every_s: float = 2.0, device: str = "cpu",
                    max_frames: int | None = None, manual_keyframes: list[dict] | None = None, worker_records: list[dict] | None = None,
                    gate: float = CONF_THRESHOLD, progress=None, key_progress=None) -> dict:
    t0 = time.perf_counter()
    ids, info = frame_ids_for(video, stride, max_frames)
    W, H = info["width"], info["height"]
    key_step = max(1, int(round(key_every_s * info["fps"] / stride)))
    key_ids = ids[::key_step]
    timing = {}
    # ---- 1. keyframes from the detector (or the user's clicks)
    keys: list[dict] = []
    cap = cv2.VideoCapture(str(video))
    if manual_keyframes:
        keys = [dict(k) for k in manual_keyframes]
    else:
        t = time.perf_counter()
        cache = Path(out_path).with_suffix(".worker.json")
        if worker_records is None and cache.exists():
            old = json.loads(cache.read_text())
            if {r["frame"] for r in old} >= set(key_ids):
                worker_records = old  # re-solving/gating is cheap; the networks are not
        recs = worker_records if worker_records is not None else run_worker(str(video), key_ids, device, on_record=key_progress)
        cache.write_text(json.dumps(recs))
        timing["detector_s"] = round(time.perf_counter() - t, 2)
        for r in recs:
            if not r.get("ok"):
                continue
            Hc = np.array(r["H_img2pitch_centre"], float)
            H_i2p = T_CENTRE_TO_TL @ Hc
            keys.append(dict(frame=int(r["frame"]), source="pnlcalib", H_pitch2img=np.linalg.inv(H_i2p).ravel().tolist(),
                             rep_err=r["rep_err"], n_keypoints=r["n_keypoints"], n_lines=r["n_lines"], net_s=r["net_s"]))
    # ---- 2. verify keyframes independently (line support + plausibility)
    for k in keys:
        f = _read(cap, k["frame"])
        Hp2i = np.array(k["H_pitch2img"]).reshape(3, 3)
        pl = plausibility(np.linalg.inv(Hp2i), W, H)
        sup = line_support(line_mask(f), Hp2i)
        k.update(support=sup["support"], visible_m=sup["visible_m"], plausible=pl["ok"], reason=pl["reason"])
        if k["source"] == "manual":
            k["conf"] = 1.0
        else:
            k["conf"] = combine_confidence(sup["support"], sup["visible_m"], k.get("rep_err"), k.get("n_keypoints"), pl["ok"])
    # ---- 3. camera motion over all processed frames (segments restart where tracking is lost)
    t = time.perf_counter()
    motion = CameraMotion()
    Ms, seg, segid, lost_at = [], [], 0, []
    for idx in ids:
        f = _read(cap, idx)
        if f is None:
            Ms.append(np.eye(3)); seg.append(-1); continue
        M = motion.update(f)
        if motion.lost:
            segid += 1; lost_at.append(idx); motion = CameraMotion(); M = motion.update(f)
        Ms.append(M.copy()); seg.append(segid)
        if progress:
            progress(idx)
    timing["motion_s"] = round(time.perf_counter() - t, 2)
    pos = {fid: i for i, fid in enumerate(ids)}
    # keyframes sit on processed frames; attach segment
    usable = [k for k in keys if k["frame"] in pos and k["conf"] >= 0.3]
    for k in usable:
        k["_i"] = pos[k["frame"]]
    # ---- 4. propagate + verify every frame
    t = time.perf_counter()
    frames_out, max_age = [], max(2, int(round(6.0 * info["fps"] / stride)))
    # fixed camera (a panorama, a tripod): the camera never moves, so a keyframe stays valid and propagation age is irrelevant
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    drift = max((float(np.abs(apply_homography(M, corners) - corners).max()) for M in Ms), default=0.0)
    static_camera = drift < 0.01 * W
    for i, fid in enumerate(ids):
        best = None
        frame_img = None
        for k in usable:
            if seg[k["_i"]] != seg[i]:
                continue
            age = abs(k["_i"] - i)
            if age > max_age:
                continue
            Hk = np.array(k["H_pitch2img"]).reshape(3, 3)
            if age == 0:
                Ht = Hk
            else:  # p_t = M_t^-1 M_k p_k
                Ht = np.linalg.inv(Ms[i]) @ Ms[pos[k["frame"]]] @ Hk
            cand = dict(H=Ht, key=k, age=age)
            if best is None or age < best["age"]:
                best = cand
            if age == 0:
                break
        entry = dict(frame=int(fid), conf=0.0, H_pitch2img=None, src="none", support=0.0, reason="no keyframe in range")
        if best is not None:
            if frame_img is None:
                frame_img = _read(cap, fid)
            Ht, k = best["H"], best["key"]
            pl = plausibility(np.linalg.inv(Ht), W, H)
            sup = line_support(line_mask(frame_img), Ht)
            if k["source"] == "manual":
                # a person verified this by eye: line support only raises confidence (thin lines on wide panoramas cannot verify it)
                c = combine_confidence(max(sup["support"], 0.45), max(sup["visible_m"], 25.0), 0.0, 8, pl["ok"], 0 if static_camera else best["age"], True, max_age)
            else:
                c = combine_confidence(sup["support"], sup["visible_m"], k.get("rep_err"), k.get("n_keypoints"), pl["ok"], best["age"], True, max_age)
            entry.update(conf=round(c, 4), H_pitch2img=(Ht / Ht[2, 2]).ravel().tolist(), src="key" if best["age"] == 0 else "prop",
                         support=round(sup["support"], 3), visible_m=round(sup["visible_m"], 1), reason=pl["reason"], age=int(best["age"]))
        frames_out.append(entry)
    _smooth_homographies(frames_out, seg, W, H)
    timing["propagate_verify_s"] = round(time.perf_counter() - t, 2)
    cap.release()
    for k in keys:
        k.pop("_i", None)
    conf = np.array([f["conf"] for f in frames_out]) if frames_out else np.zeros(1)
    data = dict(version=1, video=str(video), width=W, height=H, fps=info["fps"], stride=stride, backend="manual" if manual_keyframes else "pnlcalib",
                gate=gate, static_camera=bool(static_camera), keyframes=keys, frames=frames_out, motion_lost_at=lost_at,
                summary=dict(frames=len(frames_out), keyframes=len(keys), calibrated_fraction=round(float((conf >= gate).mean()), 3),
                             conf_mean=round(float(conf.mean()), 3), conf_p10=round(float(np.percentile(conf, 10)), 3),
                             total_s=round(time.perf_counter() - t0, 1), timing_s=timing))
    save(data, out_path)
    return data


def _smooth_homographies(frames: list[dict], seg: list[int], W: int, H: int, win: int = 5) -> None:
    """Smooth each calibrated frame's footprint (image corners in pitch metres) with a triangular window inside a segment,
    then re-solve H from the smoothed corners. Removes small frame-to-frame jitter without lag."""
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H], [W / 2, H / 2], [W / 2, 0.8 * H]], np.float32)
    ok = [f["H_pitch2img"] is not None and f["conf"] > 0 for f in frames]
    foot = [None] * len(frames)
    for i, f in enumerate(frames):
        if ok[i]:
            Hi = np.linalg.inv(np.array(f["H_pitch2img"]).reshape(3, 3))
            q = np.c_[corners, np.ones(len(corners))] @ Hi.T
            foot[i] = q[:, :2] / q[:, 2:3] if (q[:, 2] > 0).all() else None
    h = win // 2
    new = {}
    for i in range(len(frames)):
        if foot[i] is None:
            continue
        num, den = np.zeros_like(foot[i]), 0.0
        for j in range(max(0, i - h), min(len(frames), i + h + 1)):
            if foot[j] is None or seg[j] != seg[i]:
                continue
            w = h + 1 - abs(i - j)
            num += w * foot[j]; den += w
        sm = num / den
        Hn, _ = cv2.findHomography(sm.astype(np.float32), corners, 0)  # pitch metres -> image px
        if Hn is not None and np.isfinite(Hn).all():
            new[i] = (Hn / Hn[2, 2]).ravel().tolist()
    for i, v in new.items():
        frames[i]["H_pitch2img"] = v
