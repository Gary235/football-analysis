"""Ball candidate filtering: static false positives, the offline Viterbi path, gap interpolation."""
import numpy as np

from footballvision.balltrack import (
    BallTrackParams,
    interpolate,
    static_masks,
    viterbi_path,
)


def _clip(n=40, fps=5.0, seed=0):
    """A ball rolling at 10 m/s plus a static false positive on the 'penalty spot' (94, 34) in every frame and random clutter."""
    rng = np.random.default_rng(seed)
    times = [i / fps for i in range(n)]
    cands, truth = [], []
    for i, t in enumerate(times):
        ball = np.array([20 + 10 * t, 30.0])
        truth.append(ball)
        rows = [[94.0, 34.0, 0.9]]                                       # confident static FP
        if i % 7 != 3:                                                   # the ball is missed now and then
            rows.append([*(ball + rng.normal(0, 0.3, 2)), 0.6])
        rows += [[*rng.uniform([0, 0], [105, 68]), 0.4] for _ in range(3)]  # clutter, jumping around
        cands.append(np.array(rows))
    return cands, times, truth


def test_static_spot_is_removed():
    cands, _, _ = _clip()
    keep = static_masks([c[:, :2] for c in cands], 1.0, 0.2)
    assert all(not k[0] for k in keep)                                  # the penalty-spot candidate is gone in every frame
    assert sum(k[1:].sum() for k in keep) > 0.9 * sum(len(c) - 1 for c in cands)


def test_viterbi_follows_the_plausible_path_not_the_clutter():
    cands, times, truth = _clip()
    keep = static_masks([c[:, :2] for c in cands], 1.0, 0.2)
    sel = [c[k] for c, k in zip(cands, keep)]
    ch = viterbi_path(sel, times, BallTrackParams(max_speed=35.0))
    picked = {i: sel[i][j, :2] for i, j in enumerate(ch) if j >= 0}
    err = [np.linalg.norm(p - truth[i]) for i, p in picked.items()]
    assert len(picked) >= 30 and np.median(err) < 1.0 and np.mean(np.array(err) < 2.0) > 0.9


def test_interpolation_fills_short_gaps_only():
    frames, times = list(range(10)), [i * 0.2 for i in range(10)]
    out = interpolate({0: (0.0, 0.0), 3: (3.0, 0.0), 9: (9.0, 0.0)}, frames, times, max_gap_s=1.0)
    assert out[1][2] == 1 and abs(out[1][0] - 1.0) < 1e-9 and out[2][0] == 2.0   # 0.6 s gap filled
    assert 5 not in out                                                         # 1.2 s gap is not filled


def test_basic_filter_drops_a_pitch_fixed_spot_on_a_panning_camera():
    from footballvision.ball import clean_ball_rows
    rows = []
    for f in range(40):  # the camera pans: the spot moves in pixels but stays at (94, 34) on the pitch in half of the detections
        if f % 2:
            rows.append({"frame": f, "time_s": f / 8, "x_px": 100.0 + 10 * f, "y_px": 300.0, "pitch_x": 94.2, "pitch_y": 33.9, "conf": 0.6})
        else:
            rows.append({"frame": f, "time_s": f / 8, "x_px": 400.0 + 3 * f, "y_px": 320.0, "pitch_x": 40.0 + 0.8 * f, "pitch_y": 30.0, "conf": 0.3})
    kept = clean_ball_rows(rows, static_pitch=True)
    assert all(abs(r["pitch_x"] - 94.2) > 1 for r in kept) and len(kept) >= 15
    assert any(abs(r["pitch_x"] - 94.2) < 0.5 for r in clean_ball_rows(rows))  # off by default (old behaviour)


def test_static_spot_straddling_cell_corners_is_still_removed():
    from footballvision.ball import clean_ball_rows
    rows = [{"frame": f, "time_s": f / 8, "x_px": 10.0 * f, "y_px": 300.0, "pitch_x": 94.0 + (0.02 if f % 2 else -0.02), "pitch_y": 34.0 + (0.02 if f % 3 else -0.02),
                 "conf": 0.6} for f in range(0, 40, 2)] + \
           [{"frame": f, "time_s": f / 8, "x_px": 400.0, "y_px": 320.0, "pitch_x": 20.0 + f, "pitch_y": 30.0, "conf": 0.3} for f in range(1, 40, 2)]
    kept = clean_ball_rows(rows, static_pitch=True)
    assert not any(abs(r["pitch_x"] - 94) < 1 for r in kept)


def test_static_spot_with_a_small_share_but_a_long_stay_is_removed():
    from footballvision.ball import clean_ball_rows
    spot = [{"frame": f, "time_s": f / 8, "x_px": 5.0 * f, "y_px": 300.0, "pitch_x": 94.3, "pitch_y": 33.7, "conf": 0.2} for f in range(0, 32, 4)]   # 8 rows over 3.5 s
    play = [{"frame": f, "time_s": f / 8, "x_px": 400.0 + 4 * f, "y_px": 320.0, "pitch_x": 20.0 + 0.4 * f, "pitch_y": 30.0, "conf": 0.4} for f in range(1, 80)]  # a moving ball
    kept = clean_ball_rows(spot + play, static_pitch=True)
    assert not any(abs(r["pitch_x"] - 94.3) < 0.5 for r in kept) and len(kept) > 60   # 8 / 87 = 9 % share, but it sat there 3.5 s
