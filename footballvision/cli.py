"""Command line interface: python -m footballvision track video.mp4"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .config import load_config
from .pitch import draw_pitch


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="footballvision", description="Football video analysis (Phase 1)")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("track", help="Detect, track, map to pitch, export tracks + top-down video")
    t.add_argument("video")
    t.add_argument("-c", "--config", help="YAML config file")
    t.add_argument("-o", "--out-dir", help="Output directory (default: output)")
    t.add_argument("--weights", help="YOLO weights path or name")
    t.add_argument("--calibration", help="Pitch calibration JSON (image <-> landmark points)")
    t.add_argument("--stride", type=int, help="Process every Nth frame")
    t.add_argument("--max-frames", type=int)
    t.add_argument("--device", help="e.g. cpu, cuda:0")
    t.add_argument("--compensate-motion", action="store_true", help="hand-held camera: track camera motion vs frame 0")

    c = sub.add_parser("calibrate", help="Calibration helpers: grid frame, solve homography from landmarks")
    cs = c.add_subparsers(dest="calibrate_command", required=True)
    cf = cs.add_parser("frame", help="Write a frame with a labelled pixel grid")
    cf.add_argument("video"); cf.add_argument("-o", "--out", default="calib_frame.png")
    cf.add_argument("--frame", type=int, default=0); cf.add_argument("--step", type=int, default=100)
    cf.add_argument("--crop", help="x0,y0,x1,y1 in original pixels"); cf.add_argument("--zoom", type=float, default=1.0)
    csv_ = cs.add_parser("solve", help="landmark=x,y ... -> calibration JSON + error report + preview")
    csv_.add_argument("video"); csv_.add_argument("points", nargs="+", help="e.g. corner_tl=120,300")
    csv_.add_argument("-o", "--out", default="configs/calibration.json"); csv_.add_argument("--preview")
    csv_.add_argument("--frame", type=int, default=0)
    csv_.add_argument("--length", type=float, default=105.0); csv_.add_argument("--width", type=float, default=68.0)

    v = sub.add_parser("viewer", help="Build a static web viewer (H.264 videos + stats) from a track output dir")
    v.add_argument("out_dir"); v.add_argument("--title", default="FootballVision results")
    v.add_argument("--attribution", default=""); v.add_argument("--notes", default=""); v.add_argument("--synthetic", action="store_true")

    sv = sub.add_parser("serve", help="serve the viewer (public = allowlist only, local = everything)")
    sv.add_argument("--mode", choices=["public", "local"], required=True); sv.add_argument("--port", type=int, required=True)
    sv.add_argument("--output", default="output"); sv.add_argument("--allowlist", default="configs/public_allowlist.txt")
    sv.add_argument("--max-upload-mb", type=float, default=float(os.environ.get("FV_MAX_UPLOAD_MB", "2048")),
                    help="local mode: upload size limit in MB (default 2048, env FV_MAX_UPLOAD_MB)")

    jr = sub.add_parser("job-run", help="(internal) run one upload/re-projection job; started by the local server")
    jr.add_argument("job_dir"); jr.add_argument("--output", default="output")

    ca = sub.add_parser("calibrate-auto", help="automatic per-frame calibration with confidence (keyframes + camera-motion propagation)")
    ca.add_argument("video"); ca.add_argument("-o", "--out", required=True); ca.add_argument("--stride", type=int, default=3)
    ca.add_argument("--key-every", type=float, default=2.0, help="keyframe interval in seconds"); ca.add_argument("--device", default="cpu")
    ca.add_argument("--max-frames", type=int); ca.add_argument("--manual", help="calibration_manual.json from the viewer: use the clicked keyframes instead of the detector")

    d = sub.add_parser("draw-pitch", help="Write a blank top-down pitch image")
    d.add_argument("out", nargs="?", default="pitch.png")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "draw-pitch":
        import cv2
        cv2.imwrite(args.out, draw_pitch())
        print(f"Wrote {args.out}")
        return 0

    if args.command == "calibrate":
        from . import calibrate as cal
        return cal.cmd_frame(args) if args.calibrate_command == "frame" else cal.cmd_solve(args)
    if args.command == "calibrate-auto":
        from .calibration.auto import calibrate_video
        man = json.loads(open(args.manual).read())["keyframes"] if args.manual else None
        d = calibrate_video(args.video, args.out, args.stride, args.key_every, args.device, args.max_frames, manual_keyframes=man)
        print(json.dumps(d["summary"]))
        return 0
    if args.command == "serve":
        from .server import serve
        serve(args.mode, args.port, args.output, args.allowlist, max_upload_bytes=int(args.max_upload_mb * 1024 * 1024))
        return 0
    if args.command == "job-run":
        from .jobs import run_job
        return run_job(args.job_dir, args.output)
    if args.command == "viewer":
        from .viewer import build_viewer
        print(build_viewer(args.out_dir, args.title, args.attribution, args.notes, args.synthetic))
        return 0

    over: dict = {}
    if args.out_dir: over.setdefault("output", {})["out_dir"] = args.out_dir
    if args.weights: over.setdefault("detection", {})["weights"] = args.weights
    if args.device: over.setdefault("detection", {})["device"] = args.device
    if args.calibration: over.setdefault("pitch", {})["calibration"] = args.calibration
    if args.compensate_motion: over.setdefault("pitch", {})["compensate_motion"] = True
    if args.stride: over.setdefault("video", {})["stride"] = args.stride
    if args.max_frames: over.setdefault("video", {})["max_frames"] = args.max_frames
    cfg = load_config(args.config, over)

    from .pipeline import run
    if not cfg.pitch.calibration:
        print("warning: no pitch calibration; pitch coordinates will be empty and no top-down video rendered.",
              file=sys.stderr)
    written = run(args.video, cfg, progress=lambda i: i % 100 == 0 and print(f"frame {i}", file=sys.stderr))
    for k, v in written.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
