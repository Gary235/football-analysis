"""Cache raw detections of a SoccerTrack mot clip at LOW thresholds, so tracker / stitching / ball-filter experiments re-run in a minute.

    python scripts/st_cache_dets.py MATCH [--stride 5] [--imgsz 3840] [--weights weights/yolo11n.pt] [--tag coco]

Writes output/st_cache/<match>_<tag>_s<stride>.pkl: {"frames": [frame ids], "persons": [N x 5 (x1,y1,x2,y2,conf)], "balls": [K x 5],
"timing_s": {...}}. Persons are kept from conf 0.10, ball candidates from conf 0.02 (top 20 per frame).
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ap = argparse.ArgumentParser()
ap.add_argument("match"); ap.add_argument("--stride", type=int, default=5); ap.add_argument("--imgsz", type=int, default=3840)
ap.add_argument("--weights", default="weights/yolo11n.pt"); ap.add_argument("--tag", default="coco")
ap.add_argument("--max-frames", type=int, help="stop after this many clip frames (a slice for expensive stride-1 tests)")
ap.add_argument("--person-cls", type=int, default=0); ap.add_argument("--ball-cls", type=int, default=32)
a = ap.parse_args()
from ultralytics import YOLO

model = YOLO(a.weights)
out = Path("output/st_cache"); out.mkdir(parents=True, exist_ok=True)
dst = out / (f"{a.match}_{a.tag}_s{a.stride}.pkl" if not a.max_frames else f"{a.match}_{a.tag}_s{a.stride}_n{a.max_frames}.pkl")
cap = cv2.VideoCapture(f"data/soccertrack/mot/clips/{a.match}.mp4")
res = {"frames": [], "persons": [], "balls": [], "weights": a.weights, "imgsz": a.imgsz}
t0, td, i = time.perf_counter(), 0.0, 0
while True:
    if not cap.grab() or (a.max_frames and i >= a.max_frames):
        break
    if i % a.stride == 0:
        _ok, f = cap.retrieve()
        t = time.perf_counter()
        r = model.predict(f, imgsz=a.imgsz, conf=0.02, verbose=False, max_det=600)[0]
        td += time.perf_counter() - t
        b = r.boxes
        xy, cf, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
        p = (cl == a.person_cls) & (cf >= 0.10)
        q = np.where(cl == a.ball_cls)[0]
        q = q[np.argsort(-cf[q])][:20]
        res["frames"].append(i); res["persons"].append(np.c_[xy[p], cf[p]].astype(np.float32)); res["balls"].append(np.c_[xy[q], cf[q]].astype(np.float32))
        if len(res["frames"]) % 100 == 0:
            print(len(res["frames"]), "frames", round(td / len(res["frames"]), 3), "s/frame detect", flush=True)
    i += 1
res["timing_s"] = {"detect_per_frame": round(td / max(len(res["frames"]), 1), 3), "total": round(time.perf_counter() - t0, 1)}
dst.write_bytes(pickle.dumps(res))
print("wrote", dst, res["timing_s"])
