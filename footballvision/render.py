"""Render a top-down overlay video from track rows."""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .pitch import draw_pitch, to_canvas

TEAM_COLORS = {0: (60, 60, 230), 1: (230, 120, 40), -1: (160, 160, 160), -2: (0, 215, 255)}  # BGR
BALL_COLOR = (0, 230, 255)


def render_topdown(
    rows: list[dict], out_path: str | Path, fps: float, length: float = 105.0, width: float = 68.0,
    px_per_m: int = 8, frames: list[int] | None = None,
) -> int:
    """Write an mp4 of mapped positions. Returns number of frames written."""
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_frame[r["frame"]].append(r)
    frame_ids = frames if frames is not None else sorted(by_frame)
    if not frame_ids:
        return 0
    base = draw_pitch(length, width, px_per_m)
    h, w = base.shape[:2]
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"Cannot open video writer for {out_path}")
    try:
        for fid in frame_ids:
            img = base.copy()
            for r in by_frame.get(fid, []):
                px, py = r.get("pitch_x"), r.get("pitch_y")
                if px is None or py is None or math.isnan(px) or math.isnan(py):
                    continue
                cx, cy = (int(v) for v in to_canvas((px, py), px_per_m))
                if not (0 <= cx < w and 0 <= cy < h):
                    continue
                if r["cls"] == "ball":
                    cv2.circle(img, (cx, cy), max(3, px_per_m // 2), BALL_COLOR, -1, cv2.LINE_AA)
                    cv2.circle(img, (cx, cy), max(3, px_per_m // 2), (0, 0, 0), 1, cv2.LINE_AA)
                else:
                    col = TEAM_COLORS.get(r.get("team", -1), TEAM_COLORS[-1])
                    cv2.circle(img, (cx, cy), px_per_m, col, -1, cv2.LINE_AA)
                    cv2.circle(img, (cx, cy), px_per_m, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(img, str(r["track_id"]), (cx - px_per_m, cy - px_per_m - 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            vw.write(img)
    finally:
        vw.release()
    return len(frame_ids)


def render_overlay(
    video_path: str | Path, rows: list[dict], out_path: str | Path, stride: int, fps: float,
    frame_ids: list[int], max_width: int = 1280,
) -> int:
    """Source video with boxes, track ids, team colours (yellow = referee/GK/unknown role) and ball."""
    from .video import iter_frames

    by_frame: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_frame[r["frame"]].append(r)
    vw = None
    n = 0
    trail: list[tuple[int, int]] = []
    for idx, frame, _ in iter_frames(video_path, stride):
        k = max_width / frame.shape[1] if frame.shape[1] > max_width else 1.0
        if k != 1.0:
            frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        if vw is None:
            vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
            if not vw.isOpened():
                raise RuntimeError(f"Cannot open video writer for {out_path}")
        for r in by_frame.get(idx, []):
            if r["cls"] == "ball":
                cx, cy = int((r["x1"] + r["x2"]) / 2 * k), int((r["y1"] + r["y2"]) / 2 * k)
                col = (0, 165, 255) if r.get("interp") else (0, 255, 255)
                cv2.circle(frame, (cx, cy), 9, col, 2, cv2.LINE_AA)
                trail = (trail + [(cx, cy)])[-12:]
                continue
            x1, y1, x2, y2 = (int(r[c] * k) for c in ("x1", "y1", "x2", "y2"))
            col = TEAM_COLORS.get(r["team"], TEAM_COLORS[-1])
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            cv2.putText(frame, str(r["track_id"]), (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        for a, b in zip(trail, trail[1:]):
            cv2.line(frame, a, b, (0, 255, 255), 1, cv2.LINE_AA)
        vw.write(frame)
        n += 1
    if vw is not None:
        vw.release()
    return n
