"""One tracking/ball experiment on a SoccerTrack v2 mot clip, from cached detections (scripts/st_cache_dets.py).

    python scripts/st_experiment.py MATCH NAME [--config configs/soccertrack.yaml] [--set tracking.stitch=true ...]
                                     [--cache coco] [--frames START:END] [--write DIR]

Runs the real pipeline (footballvision.pipeline.process_video, dataset camera model as point mapper) with the detector replaced by the
cache, evaluates with footballvision.st_eval and appends one JSON line to output/st_exp/results.jsonl. Seconds per frame = cached
detection time + measured pipeline time (decode + tracking + teams + post-processing).
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import supervision as sv
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from footballvision.config import load_config
from footballvision.detection import FrameDetections
from footballvision.pipeline import process_video
from footballvision.st_eval import STMatch, evaluate


def _val(s):
    return yaml.safe_load(s)


class CachedDetector:
    """Replays st_cache detections with the config's thresholds. Ball: candidates >= ball_conf, top `ball_candidates` (default 1)."""

    def __init__(self, cache, det_cfg):
        self.c, self.cfg, self.i = cache, det_cfg, 0
        self.pos = {f: k for k, f in enumerate(cache["frames"])}

    def __call__(self, frame):
        k = self.i; self.i += 1
        p = self.c["persons"][k]; p = p[p[:, 4] >= self.cfg.person_conf]
        b = self.c["balls"][k]; b = b[b[:, 4] >= self.cfg.ball_conf][: max(1, self.cfg.ball_candidates)]
        mk = lambda a, cls: sv.Detections(xyxy=a[:, :4].astype(float), confidence=a[:, 4].astype(float), class_id=np.full(len(a), cls, int)) if len(a) else sv.Detections.empty()
        return FrameDetections(mk(p, 0), mk(b, 32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("match"); ap.add_argument("name"); ap.add_argument("--config", default="configs/soccertrack.yaml")
    ap.add_argument("--set", action="append", default=[], help="dotted.key=value (YAML value)")
    ap.add_argument("--cache", default="coco"); ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--frames", help="START:END clip frames to SCORE (tracking always runs on the whole clip)")
    ap.add_argument("--write", help="also write tracks.csv/json here")
    ap.add_argument("--cache-file", help="explicit cache pkl (e.g. a stride-1 slice)")
    ap.add_argument("--score-stride", type=int, default=5, help="score every Nth clip frame (5 = the baseline's frames, also when tracking at stride 1)")
    a = ap.parse_args()
    over: dict = {"output": {"render_overlay": False, "render_topdown": False, "write_csv": False, "write_json": False}}
    for kv in a.set:
        k, v = kv.split("=", 1); d = over; parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = _val(v)
    cfg = load_config(a.config, over)
    cache = pickle.loads(Path(a.cache_file or f"output/st_cache/{a.match}_{a.cache}_s{a.stride}.pkl").read_bytes())
    if cfg.video.stride != a.stride:
        raise SystemExit(f"config video.stride {cfg.video.stride} != --stride {a.stride}")
    M = STMatch(a.match)
    t = time.perf_counter()
    rows, meta = process_video(f"data/soccertrack/mot/clips/{a.match}.mp4", cfg, detector=CachedDetector(cache, cfg.detection), point_mapper=M.fh.to_pitch)
    wall = time.perf_counter() - t
    n = meta["n_frames_processed"]
    frames = range(0, M.n, a.score_stride)
    if a.frames:
        lo, hi = (int(x) for x in a.frames.split(":")); frames = range(lo - lo % a.score_stride, hi, a.score_stride)
    res = evaluate(rows, M, frames)
    det_s = cache["timing_s"]["detect_per_frame"]
    res.update(name=a.name, sets=a.set, config=a.config, cache=a.cache, scored_frames=f"{frames.start}:{frames.stop}",
               s_per_frame={"detect": det_s, "pipeline": round(wall / n, 3), "total": round(det_s + wall / n, 3)}, stitching=meta.get("stitching"))
    if a.write:
        from footballvision import export
        Path(a.write).mkdir(parents=True, exist_ok=True)
        meta.pop("_frame_ids", None)
        export.write_csv(rows, Path(a.write) / "tracks.csv"); export.write_json(rows, meta, Path(a.write) / "tracks.json")
    Path("output/st_exp").mkdir(parents=True, exist_ok=True)
    with open("output/st_exp/results.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")
    b = res["ball"]
    print(f"{a.name:28s} MOTA {res['mota']:.3f} IDF1 {res['idf1']:.3f} IDsw {res['id_switches']:4d} tracks {res['tracks']:4d} recall {res['det_recall']:.3f} "
          f"prec {res['det_precision']:.3f} | ball anchored R {b['measured_anchored']['recall']:.2f} P {b['measured_anchored']['precision']:.2f} "
          f"all-gt R {b['all_all_gt']['recall']:.2f} P {b['all_all_gt']['precision']:.2f} frames {b['frames_with_ball_pct']}% | {res['s_per_frame']['total']} s/f "
          f"| sw {res['switch_causes']}")


if __name__ == "__main__":
    main()
