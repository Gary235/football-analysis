"""Static results viewer: H.264 videos + a per-track table, served with `python -m http.server`."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .stats.distance import distance_table
from .stats.player import track_stats

ASSET_DIR = Path(__file__).parent / "viewer_assets"
PAGE = (ASSET_DIR / "page.html").read_text() if (ASSET_DIR / "page.html").exists() else ""


def _h264(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "26", "-preset", "veryfast", "-movflags", "+faststart", str(dst)], check=True)


def build_viewer(out_dir: str | Path, title: str = "FootballVision results", attribution: str = "",
                 notes: str = "", synthetic: bool = False, reencode_overlay: bool = True) -> Path:
    """Write output/<run>/viewer/{overlay.mp4,overlay.webm,wall.json,tracks.csv,...}. The single UI shell
    (viewer_assets/app.html) is served by `footballvision serve`; there is no per-run page.
    reencode_overlay=False keeps existing overlay videos (re-projection changes positions, not the overlay)."""
    out = Path(out_dir)
    v = out / "viewer"
    v.mkdir(exist_ok=True)
    data = json.loads((out / "tracks.json").read_text())
    meta = data["meta"]
    if reencode_overlay or not (v / "overlay.mp4").exists() or not (v / "overlay.webm").exists():
        _h264(out / "overlay_raw.mp4", v / "overlay.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out / "overlay_raw.mp4"), "-an", "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "36",
                        "-deadline", "realtime", "-cpu-used", "8", str(v / "overlay.webm")], check=True)  # where H.264 is unavailable
    has_td = (out / "topdown.mp4").exists()
    if has_td:
        _h264(out / "topdown.mp4", v / "topdown.mp4")
    elif (v / "topdown.mp4").exists():
        (v / "topdown.mp4").unlink()  # stale render from an earlier calibration
    nan = float("nan")
    rows = []
    for f in data["frames"]:
        for o in f["objects"]:
            rows.append({**o, "frame": f["frame"],
                         "pitch_x": o["pitch_x"] if o["pitch_x"] is not None else nan,
                         "pitch_y": o["pitch_y"] if o["pitch_y"] is not None else nan})
    fps, stride, cal = meta["fps"], max(meta["stride"], 1), bool(meta.get("calibrated"))
    table_rows = distance_table(rows, fps) if cal else []
    (v / "distance.json").write_text(json.dumps(table_rows, indent=1))
    shutil.copy(out / "tracks.csv", v / "tracks.csv")

    # compact per-frame plot data: [track_id, team (-9 = ball), x, y]
    frames: dict[int, list] = {}
    for r in rows:
        x, y = (r["pitch_x"], r["pitch_y"]) if cal else (r["x_px"], r["y_px"])
        if x is None or y is None or x != x or y != y:
            continue
        frames.setdefault(r["frame"] // stride, []).append(
            [-1 if r["cls"] == "ball" else r["track_id"], -9 if r["cls"] == "ball" else r["team"], round(x, 2), round(y, 2)])
    n = meta["n_frames_processed"]
    stats = track_stats(rows, fps, meta["pitch_length_m"], meta["pitch_width_m"], cal)
    wall = dict(stride=stride, title=title, notes=notes, attribution=attribution, synthetic=synthetic,
                fps=fps / stride, n=n, calibrated=cal, length_m=meta["pitch_length_m"], width_m=meta["pitch_width_m"],
                w=meta["width"], h=meta["height"], frames=[frames.get(i, []) for i in range(n)],
                tracks=len({r["track_id"] for r in rows if r["cls"] == "player"}),
                ball_cov=meta.get("ball_coverage", 0), total_m=sum(t["distance_m"] for t in table_rows) if cal else None,
                table=table_rows, players={str(k): st for k, st in stats.items()}, has_topdown=has_td,
                run_info={k: meta.get(k) for k in ("n_frames_processed", "stride", "ball_coverage", "process_wall_s")})
    if meta.get("calibration_frames"):
        cf = meta["calibration_frames"]
        wall["cal"] = dict(gate=(meta.get("calibration_summary") or {}).get("gate", 0.5), conf=[c[0] for c in cf], H=[c[1] for c in cf],
                           summary=meta.get("calibration_summary"))
    tmp = v / "wall.json.tmp"
    tmp.write_text(json.dumps(wall, separators=(",", ":")))
    tmp.replace(v / "wall.json")  # atomic: the server may be reading it while a re-projection rewrites it
    return v / "wall.json"
