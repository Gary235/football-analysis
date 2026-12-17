import json

import cv2
import numpy as np
import pytest

from footballvision.calibration.auto import _smooth_homographies
from footballvision.calibration.gate import CONF_THRESHOLD, combine_confidence, plausibility
from footballvision.calibration.io import FrameCalibration, manual_keyframe, save
from footballvision.calibration.lines import line_mask, line_support
from footballvision.calibration.pitchmodel import draw_pitch_lines, pitch_polylines, project, sample_line_points
from footballvision.geometry import apply_homography
from footballvision.pitch import landmark_array

W, H = 1280, 720
SRC = np.float32([[0, 0], [105, 0], [105, 68], [0, 68]])
DST = np.float32([[300, 250], [980, 250], [1250, 690], [30, 690]])
H_P2I = cv2.getPerspectiveTransform(SRC, DST).astype(float)  # a camera looking at the whole pitch


def synthetic_frame(Hp2i=H_P2I):
    img = np.full((H, W, 3), (50, 120, 50), np.uint8)
    draw_pitch_lines(img, Hp2i, color=(235, 235, 235), thickness=3)
    return img


def test_project_and_polylines():
    pts = sample_line_points(pitch_polylines(), 0.5)
    assert 600 < len(pts) < 2000 and pts[:, 0].min() >= -1e-6 and pts[:, 0].max() <= 105 + 1e-6
    q = project(H_P2I, np.array([[0.0, 0.0], [105.0, 68.0]]))
    assert np.allclose(q, DST[[0, 2]], atol=1e-3)
    assert np.isnan(project(np.array([[1, 0, 0], [0, 1, 0], [0, 0.1, -1.0]]), np.array([[1.0, 1.0]]))).all()  # behind the horizon


def test_plausibility_accepts_real_geometry_and_rejects_bad():
    ok = plausibility(np.linalg.inv(H_P2I), W, H)
    assert ok["ok"] and 500 < ok["area_m2"] < 12000
    # horizon inside the frame (extreme tilt): perspective row large
    bad = np.linalg.inv(H_P2I) @ np.array([[1, 0, 0], [0, 1, 0], [0, 0.0045, 1.0]])
    assert not plausibility(bad, W, H)["ok"]
    assert not plausibility(np.eye(3) * 1e-3 + 1e-9 * np.ones((3, 3)), W, H)["ok"]  # nonsense scale
    tiny = np.linalg.inv(H_P2I) @ np.diag([1000.0, 1000.0, 1.0])
    assert not plausibility(tiny, W, H)["ok"]


def test_confidence_gate_behaviour():
    good = combine_confidence(0.7, 120.0, 1.5, 10, True)
    assert good > CONF_THRESHOLD
    assert combine_confidence(0.7, 120.0, 1.5, 10, False) == 0.0          # implausible geometry -> hard zero
    assert combine_confidence(0.7, 10.0, 1.5, 10, True) == 0.0            # too little visible line to verify
    assert combine_confidence(0.7, 120.0, 1.5, 10, True, motion_ok=False) == 0.0
    assert combine_confidence(0.2, 120.0, 1.5, 10, True) < CONF_THRESHOLD  # lines not found where predicted
    assert combine_confidence(0.7, 120.0, 1.5, 10, True, age_frames=60, max_age=150) < good  # propagation decays


def test_line_support_discriminates_true_from_shifted_homography():
    img = synthetic_frame()
    mask = line_mask(img)
    true = line_support(mask, H_P2I)
    shifted = line_support(mask, np.array([[1, 0, 25], [0, 1, 15], [0, 0, 1.0]]) @ H_P2I)
    assert true["support"] > 0.8 and true["visible_m"] > 200
    assert shifted["support"] < 0.4 and true["support"] - shifted["support"] > 0.4


def test_file_roundtrip_and_gate(tmp_path):
    frames = [dict(frame=f, conf=c, H_pitch2img=H_P2I.ravel().tolist() if c > 0 else None, src="prop") for f, c in [(0, 0.9), (3, 0.4), (6, 0.0), (9, 0.8)]]
    data = dict(version=1, width=W, height=H, fps=25.0, stride=3, frames=frames, keyframes=[])
    p = tmp_path / "c.json"; save(data, p)
    c = FrameCalibration.load(p)
    assert c.H_pitch2img(0) is not None and c.H_pitch2img(3) is None and c.H_pitch2img(6) is None   # 0.4 < gate, 0.0 -> no H
    assert np.allclose(c.H_img2pitch(0) @ H_P2I, np.eye(3), atol=1e-9)
    assert c.H_pitch2img(10) is not None  # stride tolerance: nearest processed frame within one stride
    assert c.H_pitch2img(40) is None and c.confidence(40) == 0.0  # outside the calibrated range
    s = c.summary(); assert s["frames"] == 4 and s["calibrated_fraction"] == 0.5


def test_manual_keyframe_exact_and_rejects_clustered_clicks():
    names = ["corner_tl", "corner_tr", "corner_bl", "corner_br", "halfway_t"]
    img = project(H_P2I, landmark_array(names))
    kf = manual_keyframe(0, [{"name": n, "image": p.tolist()} for n, p in zip(names, img)], W, H)
    assert kf["landmark_error_m"]["max"] < 1e-3 and kf["source"] == "manual"
    assert np.allclose(np.array(kf["H_pitch2img"]).reshape(3, 3) / kf["H_pitch2img"][8], H_P2I / H_P2I[2, 2], atol=1e-3)
    near = [{"name": n, "image": [600 + i * 3, 400 + i * 2]} for i, n in enumerate(names)]
    with pytest.raises(ValueError):
        manual_keyframe(0, near, W, H)
    with pytest.raises(ValueError):
        manual_keyframe(0, near[:3], W, H)


def test_smoothing_reduces_homography_jitter_without_bias():
    rng = np.random.default_rng(3)
    frames, truth = [], []
    for i in range(40):
        shift = np.array([[1, 0, 2.0 * i], [0, 1, 0], [0, 0, 1.0]])  # a steady pan to the right
        Ht = shift @ H_P2I
        Hn = np.array([[1, 0, rng.normal(0, 4)], [0, 1, rng.normal(0, 4)], [0, 0, 1.0]]) @ Ht
        frames.append(dict(frame=i, conf=0.9, H_pitch2img=(Hn / Hn[2, 2]).ravel().tolist())); truth.append(Ht)
    raw = [np.array(f["H_pitch2img"]).reshape(3, 3) for f in frames]
    _smooth_homographies(frames, [0] * 40, W, H)
    sm = [np.array(f["H_pitch2img"]).reshape(3, 3) for f in frames]
    probe = np.array([[52.5, 34.0]])
    err = lambda Hs: np.mean([np.linalg.norm(apply_homography(h, probe) - apply_homography(t, probe)) for h, t in zip(Hs[3:-3], truth[3:-3])])  # noqa: E731
    assert err(sm) < 0.7 * err(raw)
