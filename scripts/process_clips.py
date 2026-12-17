"""Run the pipeline on every clip in a folder: cut detection -> wide shots only -> track -> metrics -> viewer.

    python scripts/process_clips.py data/kaggle [--max-shot-s 30] [--stride 3]

Per clip it writes output/<prefix>_<name>/ (+ viewer/) and appends to output/<prefix>_results.json.
Close-up shots are skipped. Calibration usability is a heuristic (see `calibration_hint`), not a proof.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from footballvision.config import load_config  # noqa: E402
from footballvision.pipeline import run  # noqa: E402
from footballvision.shots import classify_shot, detect_cuts  # noqa: E402
from footballvision.viewer import build_viewer  # noqa: E402
from flicker_metrics import metrics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("folder"); ap.add_argument("--prefix"); ap.add_argument("--max-shot-s", type=float, default=30)
ap.add_argument("--stride", type=int, default=3); ap.add_argument("--min-shot-s", type=float, default=3)
ap.add_argument("--reuse", action="store_true", help="reuse output/<name>/shot.mp4 chosen earlier (skip cut detection)")
ap.add_argument("--calibrate", action="store_true", help="auto-calibrate each shot (PnLCalib keyframes + propagation) and use it")
ap.add_argument("--config", default="configs/broadcast1280.yaml"); ap.add_argument("--license", default="")
a = ap.parse_args()
folder = Path(a.folder); prefix = a.prefix or folder.name
results = []
from footballvision.detection import YoloDetector  # noqa: E402
cfg0 = load_config(a.config)
det = YoloDetector(cfg0.detection)  # also used to reject close-ups (person size) when choosing a shot
prev = {r["clip"]: r for r in json.loads(Path("output").joinpath(f"{prefix}_results.json").read_text())} if Path("output").joinpath(f"{prefix}_results.json").exists() else {}
for vid in sorted(folder.glob("*.mp4"), key=lambda p: (len(p.stem), p.stem)):
    if a.reuse and (Path("output") / f"{prefix}_{vid.stem}" / "shot.mp4").exists() and vid.name in prev:
        rec = prev[vid.name]; best = None
        name = f"{prefix}_{vid.stem}"; out = Path("output") / name; seg = out / "shot.mp4"
        overrides = {"output": {"out_dir": str(out)}, "video": {"stride": a.stride}}
        if a.calibrate:
            from footballvision.calibration.auto import calibrate_video
            cal = calibrate_video(str(seg), out / "calibration.json", stride=a.stride)
            rec["calibration"] = cal["summary"]; overrides["pitch"] = {"auto_calibration": str(out / "calibration.json")}
        cfg = load_config(a.config, overrides)
        t = time.perf_counter(); run(seg, cfg, detector=det); wall = time.perf_counter() - t
        meta = json.loads((out / "tracks.json").read_text())["meta"]; rec["process_fps"] = round(meta["n_frames_processed"] / wall, 2)
        rec["calibrated"] = meta["calibrated"]; rec["calibration_summary"] = meta.get("calibration_summary")
        build_viewer(out, title=f"{prefix}: {vid.name} (shot {rec['shot']['start_s']}s +{rec['shot']['duration_s']}s)", notes=f"Local test clip. Licence: {a.license or 'see manifest'}.", attribution=a.license)
        results.append(rec); print(json.dumps({k: v for k, v in rec.items() if k not in ("metrics", "shot_table")})); continue
    cuts, fps, n = detect_cuts(str(vid))
    shots = [classify_shot(str(vid), s, e, detector=det) for s, e in cuts]
    wide = [s for s in shots if s["wide"] and (s["end"] - s["start"]) / fps >= a.min_shot_s]
    rec = dict(clip=vid.name, shot_table=[dict(start_s=round(x["start"] / fps, 1), end_s=round(x["end"] / fps, 1), grass=x["grass"], people=x.get("people"), person_h=x.get("person_h"), wide=x["wide"]) for x in shots], duration_s=round(n / fps, 1), shots=len(shots), wide_shots=len(wide), skipped_close_up_s=round(sum((s["end"] - s["start"]) for s in shots if not s["wide"]) / fps, 1))
    if not wide:
        rec["status"] = "no usable wide shot"; results.append(rec); print(rec); continue
    best = max(wide, key=lambda s: min(s["end"] - s["start"], a.max_shot_s * fps) * (s.get("people") or 1))
    t0, dur = best["start"] / fps, min((best["end"] - best["start"]) / fps, a.max_shot_s)
    name = f"{prefix}_{vid.stem}"; out = Path("output") / name; out.mkdir(parents=True, exist_ok=True)
    seg = out / "shot.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.2f}", "-i", str(vid), "-t", f"{dur:.2f}", "-an", "-c:v", "libx264", "-crf", "20", str(seg)], check=True)
    cfg = load_config(a.config, {"output": {"out_dir": str(out)}, "video": {"stride": a.stride}})
    t = time.perf_counter(); run(seg, cfg, detector=det); wall = time.perf_counter() - t
    m = metrics(str(out / "tracks.csv")); meta = json.loads((out / "tracks.json").read_text())["meta"]
    import numpy as np
    pf = [r for r in meta.get("_", [])]
    rec.update(status="processed", shot=dict(start_s=round(t0, 1), duration_s=round(dur, 1), grass=best["grass"]),
               players_per_frame=None, tracks=m["tracks"], ball_coverage=meta["ball_coverage"], process_fps=round(meta["n_frames_processed"] / wall, 2),
               scene_cuts_in_shot=len(meta.get('scene_cuts', [])), calibration_hint="manual: inspect with `calibrate frame`", metrics=m)
    import csv, collections
    c = collections.Counter(r["frame"] for r in csv.DictReader(open(out / "tracks.csv")) if r["cls"] == "player")
    rec["players_per_frame"] = round(sum(c.values()) / max(meta["n_frames_processed"], 1), 1)
    build_viewer(out, title=f"{prefix}: {vid.name} (shot {rec['shot']['start_s']}s +{rec['shot']['duration_s']}s)",
                 notes=f"Local test clip. Auto-selected the longest wide shot. Licence: {a.license or 'see manifest'}.", attribution=a.license)
    results.append(rec); print(json.dumps({k: v for k, v in rec.items() if k != "metrics"}))
Path("output").joinpath(f"{prefix}_results.json").write_text(json.dumps(results, indent=1))
