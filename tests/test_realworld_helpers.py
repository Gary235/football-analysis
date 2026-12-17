import cv2
import numpy as np

from footballvision.ball import clean_ball_rows, interpolate_ball
from footballvision.calibrate import parse_points, solve
from footballvision.fieldmask import on_pitch, pitch_mask
from footballvision.geometry import apply_homography
from footballvision.motion import CameraMotion
from footballvision.pitch import landmark_array
from footballvision.stats.distance import distance_table
from footballvision.teams import TeamClassifier


def _textured(seed=0, w=640, h=360):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), (0, 0), 2).astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min()) * 255  # stretch contrast
    return img.astype(np.uint8)


def test_camera_motion_recovers_translation():
    base = _textured()
    shifted = np.roll(base, (6, 15), axis=(0, 1))  # content moves +15 px x, +6 px y
    m = CameraMotion(work_width=640)
    m.update(base)
    M = m.update(shifted)
    p = apply_homography(M, np.array([[300.0, 200.0]]))[0]  # current -> first frame
    assert abs(p[0] - 285) < 1.5 and abs(p[1] - 194) < 1.5


def test_pitch_mask_and_foot_filter():
    img = np.full((400, 800, 3), (40, 40, 40), np.uint8)
    img[200:, :] = (60, 150, 60)  # grass below y=200
    m = pitch_mask(img)
    ok = on_pitch(m, np.array([[400.0, 300.0], [400.0, 100.0]]))
    assert ok.tolist() == [True, False]


def test_calibrate_solve_exact():
    names = ["corner_tl", "corner_tr", "corner_bl", "corner_br", "center"]
    H = np.array([[5.0, 0.2, 40.0], [0.0, 4.0, 30.0], [0.0, 0.0005, 1.0]])
    img = apply_homography(H, landmark_array(names))
    n, pts = parse_points([f"{k}={x},{y}" for k, (x, y) in zip(names, img)])
    _, err, inl = solve(n, pts)
    assert err.max() < 1e-3 and inl.all()


def test_distance_smoothing_ignores_jitter():
    rng = np.random.default_rng(1)
    rows = [dict(frame=f, track_id=1, cls="player", team=0, pitch_x=10 + 0.1 * f + rng.normal(0, 0.3),
                 pitch_y=20 + rng.normal(0, 0.3)) for f in range(250)]
    d = distance_table(rows, 25.0)[0]["distance_m"]
    assert 22 < d < 32  # truth 24.9 m; raw jitter would integrate to well over 100 m


def test_ball_static_fp_removed_and_gap_interpolated():
    fp = [dict(frame=i, time_s=i / 25, x_px=500.0, y_px=300.0, pitch_x=1.0, pitch_y=1.0) for i in range(10)]
    mv = [dict(frame=20 + 3 * i, time_s=(20 + 3 * i) / 25, x_px=100.0 + 40 * i, y_px=200.0,
               pitch_x=float(i), pitch_y=0.0) for i in (0, 1, 3, 4)]
    kept = clean_ball_rows(fp + mv)
    assert {r["x_px"] for r in kept} == {r["x_px"] for r in mv}
    out = interpolate_ball(kept, list(range(0, 40)), 25.0)
    assert any(r["interp"] for r in out)


def test_outlier_track_flagged_other():
    rng = np.random.default_rng(0)
    tc = {}
    for i in range(8):
        tc[i] = [np.array([240, 120, 140]) + rng.normal(0, 2, 3) for _ in range(5)]
    for i in range(8, 16):
        tc[i] = [np.array([60, 125, 135]) + rng.normal(0, 2, 3) for _ in range(5)]
    tc[99] = [np.array([120, 175, 170]) + rng.normal(0, 2, 3) for _ in range(5)]  # orange keeper
    t = TeamClassifier().assign_tracks(tc)
    assert t[99] == TeamClassifier.OTHER and len({t[i] for i in range(16)}) == 2


def _rows(frames, tid=1, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for f in frames:
        x = 100 + 5 * f + rng.normal(0, jitter)
        out.append(dict(frame=f, time_s=f / 10, track_id=tid, cls="player", team=0, x_px=x, y_px=500 + rng.normal(0, jitter),
                        pitch_x=x / 10, pitch_y=50.0, conf=0.9, x1=x - 10, y1=440 + rng.normal(0, jitter), x2=x + 10, y2=500, interp=0))
    return out


def test_fill_gaps_bridges_short_but_not_long_gaps():
    from footballvision.smooth import fill_gaps
    ids = list(range(30))
    rows = _rows([0, 1, 2, 6, 7, 8, 9, 10, 25, 26])  # gap of 3 (bridged), gap of 14 (kept)
    out = fill_gaps(rows, ids, max_gap=8)
    fr = sorted(r["frame"] for r in out)
    assert {3, 4, 5} <= set(fr) and not ({15, 20} & set(fr))
    assert all(r["interp"] == 1 for r in out if r["frame"] in (3, 4, 5))


def test_smoothing_cuts_jitter_without_lag():
    from footballvision.smooth import smooth_tracks
    ids = list(range(60))
    rows = _rows(ids, jitter=2.0)
    raw = np.array([r["x_px"] for r in rows])
    smooth_tracks(rows, ids, window=5)
    sm = np.array([r["x_px"] for r in rows])
    truth = 100 + 5 * np.arange(60)
    assert np.abs(np.diff(sm, 2)).mean() < 0.5 * np.abs(np.diff(raw, 2)).mean()  # 2nd difference = jitter
    assert np.abs(sm - truth)[3:-3].mean() < np.abs(raw - truth)[3:-3].mean()  # closer to truth, no lag


def test_shot_classifier_and_cuts(tmp_path):
    from footballvision.shots import detect_cuts
    p = tmp_path / "cuts.mp4"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for i in range(60):
        img = np.full((180, 320, 3), (60, 150, 60) if i < 30 else (200, 40, 40), np.uint8)
        vw.write(img)
    vw.release()
    cuts, fps, n = detect_cuts(str(p))
    assert len(cuts) == 2 and abs(cuts[0][1] - 30) <= 2


def test_motion_plausibility_rejects_wild_homographies():
    ok = np.array([[1.02, 0.01, 12.0], [0.0, 1.02, -4.0], [0, 0, 1.0]])
    zoom = np.array([[3.0, 0, 0], [0, 3.0, 0], [0, 0, 1.0]])
    persp = np.array([[1, 0, 0], [0, 1, 0], [0.01, 0, 1.0]])
    assert CameraMotion._plausible(ok) and not CameraMotion._plausible(zoom) and not CameraMotion._plausible(persp)


def test_iou_and_warp_boxes():
    from footballvision.geometry import warp_boxes
    from footballvision.pipeline import _iou
    a = np.array([[0, 0, 10, 10.0]]); b = np.array([[5, 0, 15, 10.0], [100, 100, 110, 110.0]])
    iou = _iou(a, b)
    assert abs(iou[0, 0] - 1 / 3) < 1e-6 and iou[0, 1] == 0
    M = np.array([[1, 0, 5.0], [0, 1, 7.0], [0, 0, 1]])
    assert np.allclose(warp_boxes(M, a), [[5, 7, 15, 17]])


def test_pitch_tracker_survives_gaps_and_keeps_ids():
    import supervision as sv
    from footballvision.config import TrackingConfig
    from footballvision.tracking import PitchTracker
    tr = PitchTracker(TrackingConfig())
    ids = {}
    for f in range(30):
        pos = np.array([[10 + 0.8 * f, 20.0], [60 - 0.5 * f, 40.0]])
        keep = [True, f not in (10, 11, 12, 13, 14)]  # second player undetected for 5 frames
        d = sv.Detections(xyxy=np.array([[0, 0, 5, 5.0]] * 2)[keep], confidence=np.ones(sum(keep)), class_id=np.zeros(sum(keep), int))
        out = tr.update(d, pos[keep])
        for tid, p in zip(out.tracker_id, pos[keep]):
            ids.setdefault(int(round(p[1])), set()).add(int(tid))
    assert all(len(v) == 1 for v in ids.values()) and len({t for v in ids.values() for t in v}) == 2
