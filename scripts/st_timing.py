"""Seconds per processed frame with LIVE detection (no cache), configs back to back under the same machine load.

    python scripts/st_timing.py MATCH N CONFIG [CONFIG ...]     # first N processed frames of the mot clip
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from footballvision.config import load_config
from footballvision.detection import YoloDetector
from footballvision.pipeline import process_video
from footballvision.soccertrack import FisheyeHomography

match, n, configs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
fh = FisheyeHomography(f"data/soccertrack/raw/{match}", match)
for c in configs:
    cfg = load_config(c, {"video": {"max_frames": n}, "output": {"render_overlay": False, "render_topdown": False}})
    det = YoloDetector(cfg.detection)
    det(__import__("numpy").zeros((1080, 4096, 3), "uint8"))  # warm-up (model load, first inference) not counted
    t = time.perf_counter()
    _rows, meta = process_video(f"data/soccertrack/mot/clips/{match}.mp4", cfg, detector=det, point_mapper=fh.to_pitch)
    wall = time.perf_counter() - t
    tm = meta["timing_s"]
    print(f"{c}: {wall / meta['n_frames_processed']:.3f} s/frame total over {meta['n_frames_processed']} frames "
          f"(detect {tm['detect_s'] / meta['n_frames_processed']:.3f}, decode {tm['decode_s'] / meta['n_frames_processed']:.3f}, "
          f"track {tm['track_s'] / meta['n_frames_processed']:.3f}, teams {tm['teams_s'] / meta['n_frames_processed']:.3f}, "
          f"other incl. ball candidates {tm['other_s'] / meta['n_frames_processed']:.3f}, end-of-clip ball path {tm.get('ball_path_s', 0):.1f} s)", flush=True)
