"""Run the pipeline on a SoccerTrack v2 mot clip with the dataset's fisheye+homography camera model and write a full run (overlay, tracks).

    python scripts/run_soccertrack.py [MATCH] [--config configs/soccertrack_tracked.yaml] [--out output/soccertrack_<match>]

Detections are replayed from output/st_cache/<match>_coco_s5.pkl (scripts/st_cache_dets.py) when present, else computed (0.35 s/frame at
3840 px). Writes <out>/eval.json (footballvision.st_eval) used by scripts/build_soccertrack_viewer.py for the page notes.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from footballvision.config import load_config
from footballvision.pipeline import run
from footballvision.st_eval import STMatch, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("match", nargs="?", default="118575"); ap.add_argument("--config", default="configs/soccertrack_tracked.yaml"); ap.add_argument("--out")
a = ap.parse_args()
out = a.out or f"output/soccertrack_{a.match}"
cfg = load_config(a.config, {"output": {"out_dir": out}})
M = STMatch(a.match)
cache = Path(f"output/st_cache/{a.match}_coco_s{cfg.video.stride}.pkl")
det = None
if cache.exists():
    from st_experiment import CachedDetector
    det = CachedDetector(pickle.loads(cache.read_bytes()), cfg.detection)
t = time.perf_counter()
written = run(f"data/soccertrack/mot/clips/{a.match}.mp4", cfg, point_mapper=M.fh.to_pitch, detector=det)
import csv

with open(Path(out) / "tracks.csv") as fh:
    rows = list(csv.DictReader(fh))
res = evaluate(rows, M, range(0, M.n, cfg.video.stride))
res["config"] = a.config
Path(out, "eval.json").write_text(json.dumps(res, indent=1))
print("done in", round(time.perf_counter() - t, 1), "s", json.dumps({k: res[k] for k in ("mota", "idf1", "id_switches", "det_recall", "det_precision")}), res["ball"]["measured_anchored"])
