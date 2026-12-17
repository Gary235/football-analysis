"""Phase 1 pipeline: video -> detections -> tracks -> teams -> pitch coordinates."""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import export
from .config import Config
from .detection import Detector, YoloDetector
from .geometry import apply_homography, bbox_foot_points, bbox_centers, warp_boxes
from .calibration.io import FrameCalibration
from .keypoints import KeypointSource, PitchMapper, StaticCalibration, load_calibration
from .ball import clean_ball_rows, interpolate_ball
from .fieldmask import grass_lab, near_pitch, on_pitch, pitch_mask
from .motion import CameraMotion
from .smooth import fill_gaps, smooth_tracks
from .render import render_overlay, render_topdown
from .teams import TeamClassifier
from .tracking import PitchTracker, PlayerTracker
from .video import iter_frames, probe

NAN = float("nan")


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def build_mapper(cfg: Config, source: KeypointSource | None = None) -> PitchMapper:
    if source is None and cfg.pitch.calibration:
        img, pitch = load_calibration(cfg.pitch.calibration, cfg.pitch.length_m, cfg.pitch.width_m)
        source = StaticCalibration(img, pitch)
    return PitchMapper(source, cfg.pitch.smoothing_alpha, cfg.pitch.ransac_threshold_px)


def process_video(
    video_path: str | Path,
    cfg: Config,
    detector: Detector | None = None,
    keypoint_source: KeypointSource | None = None,
    progress: Callable[[int], None] | None = None,
    point_mapper: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[list[dict], dict]:
    """Run the full Phase 1 pipeline; returns (rows, meta). Detector and
    keypoint source are injectable so the pipeline can be tested without models."""
    info = probe(video_path)
    detector = detector or YoloDetector(cfg.detection)
    use_pitch = cfg.tracking.method == "pitch" and point_mapper is not None
    new_tracker = (lambda: PitchTracker(cfg.tracking, space=cfg.teams.color_space)) if use_pitch else (lambda: PlayerTracker(cfg.tracking))
    tracker = new_tracker()
    teams = TeamClassifier(cfg.teams.n_teams, cfg.teams.warmup_samples, cfg.teams.color_space)
    mapper = build_mapper(cfg, keypoint_source)
    rows: list[dict] = []
    frame_ids: list[int] = []
    track_colors: dict[int, list] = defaultdict(list)
    id_base, max_id, prev_sig, cuts, skipped_closeup = 0, -1, None, [], 0
    closeup_frames: list[int] = []
    auto_cal = FrameCalibration.load(cfg.pitch.auto_calibration) if cfg.pitch.auto_calibration else None
    cal_frames: list = []  # per processed frame: [confidence, H_pitch2img (9 floats) or None]
    motion = CameraMotion() if cfg.pitch.compensate_motion else None
    ball_track = None
    if cfg.detection.ball_filter == "viterbi":
        from .balltrack import BallTracker
        ball_track = BallTracker(cfg.detection.ball_motion, cfg.detection.ball_classifier, cfg.detection.ball_max_speed_ms, cfg.detection.ball_max_gap_s,
                                 cfg.detection.ball_min_logodds)
    timing = dict(decode_s=0.0, detect_s=0.0, track_s=0.0, teams_s=0.0, other_s=0.0)
    t_last = time.perf_counter()

    def lap(key: str) -> None:
        nonlocal t_last
        now = time.perf_counter()
        timing[key] += now - t_last
        t_last = now

    for idx, frame, scale in iter_frames(video_path, cfg.video.stride, cfg.video.max_frames, cfg.video.resize_width):
        lap("decode_s")
        frame_ids.append(idx)
        dets = detector(frame)
        lap("detect_s")
        players, g_lab, ball_d = dets.players, None, dets.ball
        if cfg.pitch.require_grass and len(players):
            mask = pitch_mask(frame)
            g_lab = grass_lab(frame, mask)
            players = players[on_pitch(mask, bbox_foot_points(players.xyxy))]
            if len(ball_d):
                ball_d = ball_d[near_pitch(mask, bbox_centers(ball_d.xyxy))]
        sig = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_sig is not None and float(np.abs(sig - prev_sig).mean()) > cfg.tracking.cut_threshold:
            tracker = new_tracker()  # scene cut: old tracks are meaningless, ids stay unique via id_base
            id_base = max_id + 1
            cuts.append(idx)
            if motion is not None:
                motion = CameraMotion()
        prev_sig = sig
        # Close-up frames (zoom-ins, replays): players are not 'small figures on a pitch'. Treat as a cut, emit nothing.
        if len(players) and float(np.median((players.xyxy[:, 3] - players.xyxy[:, 1]) / frame.shape[0])) > cfg.tracking.closeup_person_h:
            tracker = new_tracker()
            id_base = max_id + 1
            skipped_closeup += 1
            closeup_frames.append(idx)
            prev_sig = sig
            if motion is not None:
                motion = CameraMotion()
            if auto_cal is not None:
                cal_frames.append([0.0, None])  # close-up: keep per-frame arrays aligned, never calibrated
            lap("track_s")
            continue
        M = None
        if motion is not None:
            M = motion.update(frame, players.xyxy if len(players) else None)  # this frame -> frame 0
            if motion.lost:  # tracking in stabilised coordinates is unreliable now: restart both
                tracker = new_tracker()
                id_base = max_id + 1
                motion = CameraMotion()
                M = None
        if M is not None and cfg.tracking.stabilise and len(players):
            # associate in frame-0 coordinates so a pan/zoom does not break IoU matching; map boxes back afterwards
            fixed = players[:]
            fixed.xyxy = warp_boxes(M, players.xyxy)
            tracked = tracker.update(fixed)
            if len(tracked):
                back = warp_boxes(np.linalg.inv(M), tracked.xyxy)
                ious = _iou(tracked.xyxy, fixed.xyxy)  # snap to the real detection when one matches, else keep the unwarped prediction
                j = ious.argmax(axis=1) if ious.shape[1] else np.zeros(len(tracked), int)
                ok = ious.max(axis=1) > 0.5 if ious.shape[1] else np.zeros(len(tracked), bool)
                back[ok] = players.xyxy[j[ok]]
                tracked.xyxy = back
        elif use_pitch:
            det_cols = teams.colors_for(frame, players.xyxy, g_lab) if len(players) and (cfg.tracking.pitch_colour_w > 0 or cfg.tracking.pitch_colour_max < 1e5) else None
            tracked = tracker.update(players, point_mapper(bbox_foot_points(players.xyxy / scale)) if len(players) else np.zeros((0, 2)), det_cols)
        else:
            tracked = tracker.update(players)
        if len(tracked):
            tracked.tracker_id = tracked.tracker_id + id_base
            max_id = max(max_id, int(tracked.tracker_id.max()))
        lap("track_s")
        colors = teams.colors_for(frame, tracked.xyxy, g_lab) if len(tracked) else np.zeros((0, 3))
        if len(colors):
            for tid, c in zip(tracked.tracker_id, colors):
                if not np.isnan(c).any() and len(track_colors[int(tid)]) < 300:
                    track_colors[int(tid)].append(c)
        lap("teams_s")
        H = mapper.homography(frame)
        if auto_cal is not None:  # per-frame calibration with a quality gate: below the gate H is None -> positions are NaN (n/a)
            H = auto_cal.H_img2pitch(idx)
            Hp = auto_cal.H_pitch2img(idx)
            cal_frames.append([round(auto_cal.confidence(idx), 3), None if Hp is None else [round(float(v), 7) for v in Hp.ravel()]])
        if auto_cal is None and H is not None and M is not None:
            # H maps frame-0 pixels -> pitch; M maps this frame -> frame 0 (both in resized px)
            D = np.diag([scale, scale, 1.0])
            H = H @ np.linalg.inv(D) @ M @ D

        # back to original pixel coordinates (calibration lives there)
        p_xyxy = tracked.xyxy / scale if len(tracked) else np.zeros((0, 4))
        p_xy = bbox_foot_points(p_xyxy) if len(tracked) else np.zeros((0, 2))
        if point_mapper is not None and len(tracked):  # non-linear camera model (e.g. fisheye panorama): maps raw foot points directly
            p_pitch = point_mapper(p_xy)
        else:
            p_pitch = apply_homography(H, p_xy) if (H is not None and len(tracked)) else np.full((len(tracked), 2), NAN)
        t_ids = tracked.tracker_id if len(tracked) else np.zeros(0, int)
        team = np.full(len(tracked), -1, int)  # filled in offline from per-track colours below
        t = idx / info.fps
        for i in range(len(tracked)):
            rows.append(dict(
                frame=idx, time_s=round(t, 3), track_id=int(t_ids[i]), cls="player", team=int(team[i]),
                x_px=float(p_xy[i, 0]), y_px=float(p_xy[i, 1]),
                pitch_x=float(p_pitch[i, 0]), pitch_y=float(p_pitch[i, 1]),
                conf=float(tracked.confidence[i]) if tracked.confidence is not None else NAN,
                x1=float(p_xyxy[i, 0]), y1=float(p_xyxy[i, 1]), x2=float(p_xyxy[i, 2]), y2=float(p_xyxy[i, 3]),
                interp=0,
            ))
        if ball_track is not None:
            def to_pitch(xy, H=H):
                if point_mapper is not None:
                    return point_mapper(xy)
                return apply_homography(H, xy) if H is not None else np.full((len(xy), 2), NAN)
            ball_track.add(idx, t, frame, scale, ball_d.xyxy if len(ball_d) else np.zeros((0, 4)),
                           ball_d.confidence if len(ball_d) else np.zeros(0), players.xyxy if len(players) else None, to_pitch)
        elif len(ball_d):
            b_xy = bbox_centers(ball_d.xyxy / scale)
            b_pitch = point_mapper(b_xy) if point_mapper is not None else (apply_homography(H, b_xy) if H is not None else np.full((1, 2), NAN))
            rows.append(dict(
                frame=idx, time_s=round(t, 3), track_id=-1, cls="ball", team=-1,
                x_px=float(b_xy[0, 0]), y_px=float(b_xy[0, 1]),
                pitch_x=float(b_pitch[0, 0]), pitch_y=float(b_pitch[0, 1]),
                conf=float(ball_d.confidence[0]),
                x1=float(ball_d.xyxy[0, 0] / scale), y1=float(ball_d.xyxy[0, 1] / scale),
                x2=float(ball_d.xyxy[0, 2] / scale), y2=float(ball_d.xyxy[0, 3] / scale), interp=0,
            ))
        lap("other_s")
        if progress:
            progress(idx)

    stitch_info = None
    if cfg.tracking.stitch:  # join fragments across detection gaps before gap-fill, smoothing and the final team vote
        from .stitch import StitchParams, apply_mapping, stitch_tracks
        t_st = time.perf_counter()
        prov = teams.assign_tracks(track_colors)
        n_before = len({r["track_id"] for r in rows})
        mapping = stitch_tracks(rows, track_colors, dict(prov), StitchParams(
            max_gap_s=cfg.tracking.stitch_max_gap_s, max_speed_ms=cfg.tracking.stitch_max_speed_ms, slack_m=cfg.tracking.stitch_slack_m,
            w_app=cfg.tracking.stitch_w_app, max_cost=cfg.tracking.stitch_max_cost), use_pitch=None, cuts=cuts + closeup_frames)
        apply_mapping(rows, mapping)
        merged: dict[int, list] = defaultdict(list)
        for tid, cs in track_colors.items():
            merged[mapping.get(tid, tid)].extend(cs)
        track_colors = merged
        stitch_info = {"tracks_before": n_before, "tracks_after": len({r["track_id"] for r in rows}), "seconds": round(time.perf_counter() - t_st, 2)}
    if cfg.tracking.min_track_frames > 1:
        n_meas = defaultdict(int)
        for r in rows:
            if r["cls"] == "player":
                n_meas[r["track_id"]] += 1
        rows = [r for r in rows if r["cls"] != "player" or n_meas[r["track_id"]] >= cfg.tracking.min_track_frames]
    if cfg.pitch.drop_outside_m is not None:
        m = cfg.pitch.drop_outside_m
        def inside(r):
            x, y = r["pitch_x"], r["pitch_y"]
            return r["cls"] != "player" or x != x or (-m <= x <= cfg.pitch.length_m + m and -m <= y <= cfg.pitch.width_m + m)
        rows = [r for r in rows if inside(r)]
    rows = fill_gaps(rows, frame_ids, cfg.tracking.fill_gap_frames)
    smooth_tracks(rows, frame_ids, cfg.tracking.smooth_window)
    # Teams are assigned offline from the median colour of each track (far more robust
    # than per-frame colour on 10-px-wide crops); -2 = colour outlier (referee/goalkeeper).
    team_of = teams.assign_tracks(track_colors)
    for r in rows:
        if r["cls"] == "player":
            r["team"] = team_of.get(r["track_id"], -1)
    # ball: drop static false positives / impossible jumps, then interpolate short gaps
    ball_raw = [r for r in rows if r["cls"] == "ball"]
    rows = [r for r in rows if r["cls"] != "ball"]
    if ball_track is not None:
        t_b = time.perf_counter()
        ball = ball_track.finish()
        ball_raw = [r for r in ball if not r["interp"]]
        timing["ball_path_s"] = time.perf_counter() - t_b
    else:
        ball = interpolate_ball(clean_ball_rows(ball_raw, static_pitch=cfg.detection.ball_static_pitch), frame_ids, info.fps, cfg.detection.ball_max_gap_s)
    rows.extend(ball)
    rows.sort(key=lambda r: (r["frame"], r["cls"] != "player", r["track_id"]))
    n_proc = max(len(frame_ids), 1)
    meta = dict(
        source=str(video_path), fps=info.fps, stride=cfg.video.stride, width=info.width, height=info.height,
        pitch_length_m=cfg.pitch.length_m, pitch_width_m=cfg.pitch.width_m,
        calibrated=mapper.smoother.H is not None or point_mapper is not None or (auto_cal is not None and any(c[1] is not None for c in cal_frames)),
        calibration_frames=cal_frames if auto_cal is not None else None,
        calibration_summary=auto_cal.summary() if auto_cal is not None else None, n_frames_processed=len(frame_ids),
        n_ball_detected=len(ball_raw), n_ball_kept=sum(1 for r in ball if not r["interp"]),
        n_ball_interpolated=sum(1 for r in ball if r["interp"]),
        ball_coverage=round(len({r["frame"] for r in ball}) / n_proc, 3),
        scene_cuts=cuts, closeup_frames_skipped=skipped_closeup, stitching=stitch_info, motion_compensated=motion is not None, timing_s={k: round(v, 2) for k, v in timing.items()},
    )
    meta["_frame_ids"] = frame_ids
    return rows, meta


def run(video_path: str | Path, cfg: Config, **kw) -> dict[str, Path]:
    t0 = time.perf_counter()
    rows, meta = process_video(video_path, cfg, **kw)
    meta["process_wall_s"] = round(time.perf_counter() - t0, 2)
    out = Path(cfg.output.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame_ids = meta.pop("_frame_ids")
    written: dict[str, Path] = {}
    if cfg.output.write_csv:
        written["csv"] = out / "tracks.csv"
        export.write_csv(rows, written["csv"])
    if cfg.output.write_json:
        written["json"] = out / "tracks.json"
        export.write_json(rows, meta, written["json"])
    if cfg.output.render_overlay:
        written["overlay"] = out / "overlay_raw.mp4"
        render_overlay(video_path, rows, written["overlay"], cfg.video.stride,
                       cfg.output.fps or meta["fps"] / max(cfg.video.stride, 1), frame_ids, cfg.output.overlay_width)
    if cfg.output.render_topdown and meta["calibrated"]:
        fps = cfg.output.fps or meta["fps"] / max(cfg.video.stride, 1)
        written["video"] = out / "topdown.mp4"
        render_topdown(rows, written["video"], fps, cfg.pitch.length_m, cfg.pitch.width_m,
                       cfg.output.render_px_per_m, frames=frame_ids)
    return written
