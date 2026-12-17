"""SYNTHETIC demo: a generated pitch video with known ground-truth positions, run
through the full pipeline with an oracle detector (noisy boxes, 8 % dropouts).
It validates calibration -> top-down -> distance maths end to end. It says nothing
about detector quality on real footage. Output: output/synthetic/
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from footballvision.config import Config  # noqa: E402
from footballvision.detection import FrameDetections  # noqa: E402
from footballvision.geometry import apply_homography  # noqa: E402
from footballvision.keypoints import StaticCalibration  # noqa: E402
from footballvision.pipeline import run  # noqa: E402
from footballvision.pitch import landmark_array  # noqa: E402

W, H, FPS, N = 960, 540, 25, 500
rng = np.random.default_rng(7)
# pitch(m) -> image: camera on the halfway line, raised, looking at the pitch (a perspective homography)
src = np.float32([[0, 0], [105, 0], [105, 68], [0, 68]])
dst = np.float32([[170, 150], [790, 150], [940, 480], [20, 480]])
H_TRUE = cv2.getPerspectiveTransform(src, dst).astype(np.float64)

def wander(start, speed, n):
    p, v, out = np.array(start, float), rng.normal(size=2), []
    for _ in range(n):
        v = 0.97 * v + 0.25 * rng.normal(size=2)
        v = v / max(np.linalg.norm(v), 1e-6) * min(np.linalg.norm(v), speed)
        p = np.clip(p + v / FPS, [1, 1], [104, 67])
        out.append(p.copy())
    return np.array(out)

players = [(wander((10 + 13 * (i % 4) + 4 * (i // 4), 8 + 11 * (i % 5)), rng.uniform(2.5, 6.0), N), i % 2 if i < 22 else 2) for i in range(22)]
truth = [(t, np.array(tr)) for tr, t in players]
ball = wander((52, 34), 14.0, N)
COL = {0: (40, 40, 220), 1: (220, 90, 30), 2: (20, 20, 20)}

def render(f):
    img = np.full((H, W, 3), (60, 130, 60), np.uint8)
    cv2.fillConvexPoly(img, dst.astype(np.int32), (70, 150, 70))
    for a, b in (((52.5, 0), (52.5, 68)),):
        p = apply_homography(H_TRUE, np.array([a, b]))
        cv2.line(img, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), (255, 255, 255), 2)
    for team, tr in truth:
        fx, fy = apply_homography(H_TRUE, tr[f:f + 1])[0]
        hgt = 14 + 40 * (fy - 150) / 330
        cv2.rectangle(img, (int(fx - hgt / 4), int(fy - hgt)), (int(fx + hgt / 4), int(fy)), COL[team], -1)
    bx, by = apply_homography(H_TRUE, ball[f:f + 1])[0]
    cv2.circle(img, (int(bx), int(by)), 3, (255, 255, 255), -1)
    return img

class OracleDetector:
    def __init__(self): self.f = -1
    def __call__(self, frame):
        self.f += 1
        boxes = []
        for team, tr in truth:
            if rng.random() < 0.08:
                continue
            fx, fy = apply_homography(H_TRUE, tr[self.f:self.f + 1])[0]
            hgt = 14 + 40 * (fy - 150) / 330
            j = rng.normal(0, 1.0, 4)
            boxes.append([fx - hgt / 4 + j[0], fy - hgt + j[1], fx + hgt / 4 + j[2], fy + j[3]])
        b = np.array(boxes).reshape(-1, 4)
        players_d = sv.Detections(xyxy=b, confidence=np.full(len(b), 0.9), class_id=np.zeros(len(b), int))
        bx, by = apply_homography(H_TRUE, ball[self.f:self.f + 1])[0]
        ball_d = sv.Detections(xyxy=np.array([[bx - 3, by - 3, bx + 3, by + 3]]), confidence=np.array([0.4]), class_id=np.array([32]))
        return FrameDetections(players_d, ball_d if rng.random() > 0.3 else ball_d[[]])

out = Path("output/synthetic"); out.mkdir(parents=True, exist_ok=True)
vid = out / "synthetic_source.mp4"
vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for f in range(N):
    vw.write(render(f))
vw.release()

cfg = Config()
cfg.output.out_dir = str(out)
cfg.teams.warmup_samples = 40
names = ["corner_tl", "corner_tr", "corner_bl", "corner_br", "halfway_t", "halfway_b"]
pp = landmark_array(names)
res = run(vid, cfg, detector=OracleDetector(), keypoint_source=StaticCalibration(apply_homography(H_TRUE, pp), pp))

# ground truth distance vs pipeline distance (per track, matched by nearest start)
from footballvision.stats.distance import distance_table  # noqa: E402
import csv  # noqa: E402
rows = [{**r, "frame": int(r["frame"]), "track_id": int(r["track_id"]), "team": int(r["team"]),
         "pitch_x": float(r["pitch_x"] or "nan"), "pitch_y": float(r["pitch_y"] or "nan")} for r in csv.DictReader(open(res["csv"]))]
tab = distance_table(rows, FPS)
true_d = [float(np.linalg.norm(np.diff(tr, axis=0), axis=1).sum()) for _, tr in truth]
print(f"ground truth: {len(truth)} players, total distance {sum(true_d):.0f} m (mean {np.mean(true_d):.0f} m)")
print(f"pipeline    : {len(tab)} tracks,  total distance {sum(t['distance_m'] for t in tab):.0f} m")
pos_err = []
for r in rows:
    if r["cls"] == "player" and not np.isnan(r["pitch_x"]):
        d = [np.linalg.norm(tr[r["frame"]] - [r["pitch_x"], r["pitch_y"]]) for _, tr in truth]
        pos_err.append(min(d))
print(f"median position error {np.median(pos_err):.2f} m, p90 {np.percentile(pos_err, 90):.2f} m")
(out / "ground_truth.json").write_text(json.dumps({"total_distance_m": sum(true_d), "n_players": len(truth),
                                                    "pipeline_tracks": len(tab), "pipeline_total_m": sum(t['distance_m'] for t in tab),
                                                    "median_pos_err_m": float(np.median(pos_err)), "p90_pos_err_m": float(np.percentile(pos_err, 90))}))
