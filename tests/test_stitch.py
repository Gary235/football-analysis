"""Offline tracklet stitching (footballvision/stitch.py)."""
import math

from footballvision.stitch import StitchParams, apply_mapping, stitch_tracks

NAN = float("nan")


def frag(tid, t0, t1, x0, y0, vx, vy=0.0, fps=5.0, pitch=True, h=40.0):
    rows = []
    n = round((t1 - t0) * fps) + 1
    for k in range(n):
        t = t0 + k / fps
        x, y = x0 + vx * (t - t0), y0 + vy * (t - t0)
        rows.append({"frame": round(t * 25), "time_s": t, "track_id": tid, "cls": "player", "team": -1, "interp": 0,
                         "pitch_x": x if pitch else NAN, "pitch_y": y if pitch else NAN, "x_px": x * 20, "y_px": y * 20, "x1": 0, "y1": 0, "x2": 10, "y2": h})
    return rows


def test_joins_fragments_across_a_detection_gap():
    rows = frag(1, 0, 4, 10, 30, 5.0) + frag(2, 5.5, 9, 10 + 5 * 5.5, 30, 5.0)  # 1.5 s gap, same straight run
    m = stitch_tracks(rows)
    assert m[2] == m[1] == 1


def test_rejects_impossible_jump_team_conflict_and_overlap():
    far = frag(1, 0, 4, 10, 30, 0.0) + frag(2, 5, 8, 60, 30, 0.0)        # 50 m in 1 s
    assert stitch_tracks(far)[2] == 2
    teams = frag(1, 0, 4, 10, 30, 0.0) + frag(2, 4.6, 8, 10.5, 30, 0.0)
    assert stitch_tracks(teams, team_of={1: 0, 2: 1})[2] == 2            # same place, other kit: not the same player
    assert stitch_tracks(teams, team_of={1: 0, 2: 0})[2] == 1
    overlap = frag(1, 0, 4, 10, 30, 0.0) + frag(2, 3, 8, 11, 30, 0.0)    # both visible at once: two people
    assert stitch_tracks(overlap)[2] == 2


def test_two_players_resume_with_the_right_identity():
    # A runs +x along y=10, B runs +x along y=16; both lost for 1 s; the new fragments start in the other order of creation
    rows = frag(1, 0, 3, 10, 10, 4.0) + frag(2, 0, 3, 10, 16, 4.0) + frag(4, 4, 7, 26, 16, 4.0) + frag(3, 4, 7, 26, 10, 4.0)
    m = stitch_tracks(rows)
    assert m[3] == m[1] and m[4] == m[2] and m[1] != m[2]


def test_colour_breaks_ties_and_chains_collapse():
    rows = frag(1, 0, 2, 10, 10, 0.0) + frag(2, 3, 5, 10.5, 10, 0.0) + frag(3, 6, 8, 11, 10, 0.0)
    m = stitch_tracks(rows, track_colors={1: [[100, 50, 50]], 2: [[102, 50, 50]], 3: [[101, 50, 50]]})
    assert m[1] == m[2] == m[3] == 1                                       # 1 -> 2 -> 3 is one chain
    m = stitch_tracks(rows, track_colors={1: [[100, 50, 50]], 2: [[20, 200, 200]], 3: [[101, 50, 50]]},
                      params=StitchParams(w_app=1.5))
    assert m[2] == 2                                                       # a very different colour is not joined


def test_pixel_fallback_without_calibration_and_apply_mapping():
    rows = frag(1, 0, 3, 10, 10, 2.0, pitch=False) + frag(2, 4, 6, 10 + 2 * 4, 10, 2.0, pitch=False)
    m = stitch_tracks(rows)
    assert m[2] == 1
    apply_mapping(rows, m)
    assert {r["track_id"] for r in rows} == {1}
    assert not math.isnan(rows[0]["x_px"])


def test_no_pixel_join_across_a_shot_cut():
    rows = frag(1, 0, 3, 10, 10, 2.0, pitch=False) + frag(2, 4, 6, 10 + 2 * 4, 10, 2.0, pitch=False)
    assert stitch_tracks(rows, cuts=[int(3.5 * 25)])[2] == 2          # a cut between the fragments: not joined
    assert stitch_tracks(rows, cuts=[(8 * 25)])[2] == 1            # a cut elsewhere does not matter
    rows = frag(1, 0, 3, 10, 10, 2.0) + frag(2, 4, 6, 18, 10, 2.0)     # calibrated: a physically possible join may cross a cut
    assert stitch_tracks(rows, cuts=[int(3.5 * 25)])[2] == 1
