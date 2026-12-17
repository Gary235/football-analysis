"""End-to-end test on a synthetic video with a fake detector (no model, no network)."""
import csv
import json

import cv2
import numpy as np
import supervision as sv

from footballvision.config import Config
from footballvision.detection import FrameDetections
from footballvision.geometry import apply_homography
from footballvision.keypoints import StaticCalibration
from footballvision.pipeline import run

W, H_PX, N = 640, 360, 20
# pitch(m) -> image(px): simple scale + offset (affine) so everything stays in frame
H_TRUE = np.array([[5.5, 0.0, 30.0], [0.0, 4.5, 20.0], [0.0, 0.0, 1.0]])


def _players_pitch(f):
    # team A (red) runs left to right, team B (blue) stands still
    return [(20 + f, 20, (0, 0, 220)), (30 + f, 40, (0, 0, 220)), (70, 20, (220, 40, 0)), (80, 45, (220, 40, 0))]


def make_video(path):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H_PX))
    for f in range(N):
        img = np.full((H_PX, W, 3), (60, 140, 60), np.uint8)
        for x, y, col in _players_pitch(f):
            fx, fy = apply_homography(H_TRUE, np.array([[x, y]]))[0]
            cv2.rectangle(img, (int(fx) - 8, int(fy) - 40), (int(fx) + 8, int(fy)), col, -1)
        vw.write(img)
    vw.release()


class FakeDetector:
    def __init__(self):
        self.f = -1

    def __call__(self, frame):
        self.f += 1
        boxes = []
        for x, y, _ in _players_pitch(self.f):
            fx, fy = apply_homography(H_TRUE, np.array([[x, y]]))[0]
            boxes.append([fx - 8, fy - 40, fx + 8, fy])
        players = sv.Detections(xyxy=np.array(boxes), confidence=np.full(4, 0.9), class_id=np.zeros(4, int))
        bx, by = apply_homography(H_TRUE, np.array([[50.0 - 1.5 * self.f, 34.0]]))[0]  # moves: a static ball is filtered as a false positive
        ball = sv.Detections(xyxy=np.array([[bx - 3, by - 3, bx + 3, by + 3]]), confidence=np.array([0.5]),
                             class_id=np.array([32]))
        return FrameDetections(players, ball)


def test_pipeline_end_to_end(tmp_path):
    vid = tmp_path / "synthetic.mp4"
    make_video(vid)
    cfg = Config()
    cfg.output.out_dir = str(tmp_path / "out")
    cfg.output.render_px_per_m = 4
    cfg.teams.warmup_samples = 8
    cfg.video.max_frames = N
    # calibration: 4 landmarks whose image positions follow from H_TRUE
    from footballvision.pitch import landmark_array
    names = ["corner_tl", "corner_tr", "corner_bl", "corner_br", "center"]
    pitch_pts = landmark_array(names)
    src = StaticCalibration(apply_homography(H_TRUE, pitch_pts), pitch_pts)

    out = run(vid, cfg, detector=FakeDetector(), keypoint_source=src)
    assert {"csv", "json", "video"} <= set(out)

    rows = list(csv.DictReader(open(out["csv"])))
    players = [r for r in rows if r["cls"] == "player"]
    balls = [r for r in rows if r["cls"] == "ball"]
    assert len(balls) == N and len(players) >= 4 * (N - 2)
    # pitch positions recovered: ball sits at (50, 34)
    assert abs(float(balls[0]["pitch_x"]) - 50) < 0.1 and abs(float(balls[0]["pitch_y"]) - 34) < 0.1
    # the moving red player's pitch_x increases ~1 m per frame
    by_track = {}
    for r in players:
        by_track.setdefault(r["track_id"], []).append(r)
    movers = [v for v in by_track.values() if len(v) > 10 and float(v[-1]["pitch_x"]) - float(v[0]["pitch_x"]) > 5]
    assert len(movers) == 2
    # teams: two distinct labels, 2 players each
    teams = {r["team"] for r in players if r["team"] != "-1"}
    assert len(teams) == 2

    data = json.load(open(out["json"]))
    assert data["meta"]["calibrated"] and len(data["frames"]) == N
    cap = cv2.VideoCapture(str(out["video"]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N
