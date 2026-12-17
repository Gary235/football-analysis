"""Calibration quality report for clips WITHOUT ground truth: coverage, confidence, stability, plausibility, runtime.
    python scripts/eval_calibration_clips.py output/kaggle_10 output/kaggle_108 ... -> output/calibration_eval_clips.json"""
import csv, json, math, sys, collections
sys.path.insert(0, ".")
import numpy as np
from footballvision.calibration.gate import plausibility
from footballvision.calibration.io import FrameCalibration
from footballvision.calibration.pitchmodel import project

out = {}
for run in sys.argv[1:]:
    cal = FrameCalibration.load(f"{run}/calibration.json"); d = cal.data; W, H = d["width"], d["height"]
    conf = np.array([f["conf"] for f in d["frames"]]); ok = conf >= cal.gate
    reasons = collections.Counter(("calibrated" if f["conf"] >= cal.gate else (f.get("reason") or ("low line support" if f.get("src") != "none" else "no keyframe in range / close-up")) or "low confidence") for f in d["frames"])
    # stability: second difference (metres) of the pitch position of the image centre-bottom between consecutive calibrated frames
    pts = []
    for f in d["frames"]:
        if f["conf"] >= cal.gate and f["H_pitch2img"]:
            Hi = np.linalg.inv(np.array(f["H_pitch2img"]).reshape(3, 3)); q = np.c_[[[W / 2, H * 0.8]], [[1]]] @ Hi.T; pts.append((f["frame"], q[0, :2] / q[0, 2]))
    jit = []
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        if b[0] - a[0] == c[0] - b[0]:
            jit.append(float(np.linalg.norm(a[1] - 2 * b[1] + c[1])))
    areas = []
    for f in d["frames"]:
        if f["conf"] >= cal.gate and f["H_pitch2img"]:
            areas.append(plausibility(np.linalg.inv(np.array(f["H_pitch2img"]).reshape(3, 3)), W, H)["area_m2"])
    # plausibility of resulting player speeds
    rows = [r for r in csv.DictReader(open(f"{run}/tracks.csv")) if r["cls"] == "player" and r["pitch_x"] != "" and r["interp"] in ("0", "")]
    fps = d["fps"]; by = collections.defaultdict(list)
    for r in rows: by[r["track_id"]].append((int(r["frame"]), float(r["pitch_x"]), float(r["pitch_y"])))
    sp = []
    for v in by.values():
        v.sort()
        for a, b in zip(v, v[1:]):
            dt = (b[0] - a[0]) / fps
            if 0 < dt <= 1.0: sp.append(math.hypot(b[1] - a[1], b[2] - a[2]) / dt)
    sp = np.array(sp) if sp else np.zeros(1)
    s = d["summary"]; kf = d["keyframes"]
    out[run.split("/")[-1]] = dict(
        frames=len(conf), calibrated_fraction=round(float(ok.mean()), 3), conf_mean=round(float(conf.mean()), 3), conf_median=round(float(np.median(conf)), 3),
        conf_hist_0_to_1_by_0p2=np.histogram(conf, bins=[0, .2, .4, .6, .8, 1.0001])[0].tolist(),
        gating_reasons=dict(reasons), keyframes=len(kf), keyframes_ok=sum(1 for k in kf if k["conf"] >= cal.gate),
        keyframe_rep_err_median=round(float(np.median([k.get("rep_err") or 0 for k in kf])), 2) if kf else None,
        stability_second_diff_m=dict(median=round(float(np.median(jit)), 3) if jit else None, p90=round(float(np.percentile(jit, 90)), 3) if jit else None, n=len(jit)),
        footprint_area_m2=dict(min=round(float(min(areas))) if areas else None, median=round(float(np.median(areas))) if areas else None, max=round(float(max(areas))) if areas else None),
        player_speed=dict(samples=int(len(sp)), p50=round(float(np.percentile(sp, 50)), 2), p99=round(float(np.percentile(sp, 99)), 2), max=round(float(sp.max()), 2), share_over_11ms=round(float((sp > 11).mean()), 4)),
        runtime_s=s["timing_s"], runtime_per_processed_frame_s=round(s["total_s"] / max(len(conf), 1), 3))
json.dump(out, open("output/calibration_eval_clips.json", "w"), indent=1)
for k, v in out.items():
    print(k, "cal", v["calibrated_fraction"], "conf med", v["conf_median"], "stab", v["stability_second_diff_m"]["median"], "speed p99/max", v["player_speed"]["p99"], v["player_speed"]["max"], "area", v["footprint_area_m2"]["median"])
