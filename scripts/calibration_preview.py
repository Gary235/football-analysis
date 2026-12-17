"""Montage of reprojected pitch lines over frames of a calibrated clip: scripts/calibration_preview.py VIDEO CALIB.json OUT.jpg [n]"""
import sys
sys.path.insert(0, ".")
import cv2, numpy as np
from footballvision.calibration.io import FrameCalibration
from footballvision.calibration.pitchmodel import draw_pitch_lines
video, calp, out = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
cal = FrameCalibration.load(calp); fr = cal.frames; pick = [fr[int(i)] for i in np.linspace(0, len(fr) - 1, n)]
cap = cv2.VideoCapture(video); tiles = []
for f in pick:
    cap.set(1, f); ok, im = cap.read()
    if not ok: continue
    H = cal.H_pitch2img(f); c = cal.confidence(f)
    if H is not None: draw_pitch_lines(im, H, (0, 0, 255), 2)
    cv2.putText(im, f"f{f} conf {c:.2f} {'CALIBRATED' if H is not None else 'n/a (gated)'}", (12, 34), 0, 1.0, (0, 255, 255) if H is not None else (0, 0, 255), 2)
    tiles.append(cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1]))))
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
