"""Calibration helpers (no GUI needed; works over SSH / headless).

Workflow for a fixed (or first-frame) camera view:
  1. python -m footballvision calibrate frame match.mp4 -o frame.png     # grid-annotated still
  2. open frame.png, read pixel coordinates of >= 4 known pitch landmarks off the grid
  3. python -m footballvision calibrate solve match.mp4 \
        corner_tl=120,300 pa_l_tr=400,420 ... -o configs/my_calibration.json --preview preview.png
  4. check preview.png: the drawn pitch model must sit on the real lines; fix landmarks and repeat.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import apply_homography, compute_homography
from .pitch import landmark_array, landmarks


def grid_frame(video: str | Path, frame_idx: int = 0, step: int = 100, crop: tuple[int, int, int, int] | None = None,
               zoom: float = 1.0) -> np.ndarray:
    """Return frame `frame_idx` with a labelled pixel grid (labels are ORIGINAL pixel coords)."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read frame {frame_idx} of {video}")
    x0, y0, x1, y1 = crop or (0, 0, img.shape[1], img.shape[0])
    out = cv2.resize(img[y0:y1, x0:x1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    for x in range((x0 // step + 1) * step, x1, step):
        X = int((x - x0) * zoom)
        cv2.line(out, (X, 0), (X, out.shape[0]), (255, 255, 0), 1)
        cv2.putText(out, str(x), (X + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    for y in range((y0 // step + 1) * step, y1, step):
        Y = int((y - y0) * zoom)
        cv2.line(out, (0, Y), (out.shape[1], Y), (255, 255, 0), 1)
        cv2.putText(out, str(y), (2, Y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def parse_points(items: list[str]) -> tuple[list[str], np.ndarray]:
    names, pts = [], []
    for it in items:
        name, xy = it.split("=")
        x, y = (float(v) for v in xy.split(","))
        names.append(name.strip())
        pts.append((x, y))
    return names, np.array(pts)


def solve(names: list[str], image_pts: np.ndarray, length: float = 105.0, width: float = 68.0):
    """Returns (H image->pitch, per-point error in metres, inlier mask)."""
    pitch_pts = landmark_array(names, length, width)
    H, inl = compute_homography(image_pts, pitch_pts, ransac_threshold=1.5)
    err = np.linalg.norm(apply_homography(H, image_pts) - pitch_pts, axis=1)
    return H, err, inl


def draw_model(img: np.ndarray, H: np.ndarray, length: float = 105.0, width: float = 68.0) -> np.ndarray:
    """Project the pitch lines through inv(H) onto the image for visual verification."""
    Hi = np.linalg.inv(H)
    L, W, cy = length, width, width / 2

    def poly(pts, closed=False):
        p = apply_homography(Hi, np.array(pts, float)).astype(np.int32)
        cv2.polylines(img, [p.reshape(-1, 1, 2)], closed, (0, 0, 255), 2, cv2.LINE_AA)

    def seg(a, b, n=40):
        return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]

    poly(seg((0, 0), (L, 0)) + seg((L, 0), (L, W)) + seg((L, W), (0, W)) + seg((0, W), (0, 0)))
    poly(seg((L / 2, 0), (L / 2, W)))
    for sx, sgn in ((0, 1), (L, -1)):
        for d, span in ((16.5, 40.32), (5.5, 18.32)):
            poly(seg((sx, cy - span / 2), (sx + sgn * d, cy - span / 2)) + seg((sx + sgn * d, cy - span / 2), (sx + sgn * d, cy + span / 2))
                 + seg((sx + sgn * d, cy + span / 2), (sx, cy + span / 2)))
    t = np.linspace(0, 2 * np.pi, 90)
    poly([(L / 2 + 9.15 * np.cos(a), cy + 9.15 * np.sin(a)) for a in t], True)
    return img


def write_calibration(path: str | Path, names: list[str], image_pts: np.ndarray, video: str, frame_idx: int) -> None:
    Path(path).write_text(json.dumps({
        "_comment": f"landmarks clicked on frame {frame_idx} of {video}; pixel coords in original resolution",
        "frame": frame_idx,
        "points": [{"name": n, "image": [float(x), float(y)]} for n, (x, y) in zip(names, image_pts)],
    }, indent=2))


def cmd_frame(args) -> int:
    crop = tuple(int(v) for v in args.crop.split(",")) if args.crop else None
    cv2.imwrite(args.out, grid_frame(args.video, args.frame, args.step, crop, args.zoom))
    print(f"wrote {args.out}; landmark names: {', '.join(landmarks())}")
    return 0


def cmd_solve(args) -> int:
    names, pts = parse_points(args.points)
    H, err, inl = solve(names, pts, args.length, args.width)
    for n, e, i in zip(names, err, inl):
        print(f"  {n:10s} error {e:5.2f} m {'(outlier)' if not i else ''}")
    print(f"mean error {err.mean():.2f} m, max {err.max():.2f} m  (>2 m means a mis-clicked landmark)")
    write_calibration(args.out, names, pts, args.video, args.frame)
    print(f"wrote {args.out}")
    if args.preview:
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ok, img = cap.read()
        cap.release()
        cv2.imwrite(args.preview, draw_model(img, H, args.length, args.width))
        print(f"wrote preview {args.preview}")
    return 0
