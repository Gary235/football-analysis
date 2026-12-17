import json
import threading
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from footballvision.server import Handler, load_allowlist, visible_runs
from footballvision.stats.player import heat_grid, track_stats


def _mk(tmp_path):
    out = tmp_path / "output"
    for name in ("real", "synthetic", "kaggle_10"):
        v = out / name / "viewer"
        v.mkdir(parents=True)
        (v / "wall.json").write_text(json.dumps({"title": name}))
        (v / "overlay.mp4").write_bytes(b"0123456789" * 100)
        (v / "secret.csv").write_text("x")
    (out / "stray").mkdir()  # no viewer -> never listed
    (tmp_path / "allow.txt").write_text("# comment\nreal\nsynthetic\n")
    return out


def _serve(out, mode, allow):
    h = partial(Handler, output=out, mode=mode, allow=allow)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _get(url, headers=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, b"", e.headers


def test_public_mode_enforces_allowlist_server_side(tmp_path):
    out = _mk(tmp_path)
    srv, base = _serve(out, "public", load_allowlist(tmp_path / "allow.txt"))
    try:
        assert [r["name"] for r in json.loads(_get(base + "/runs.json")[1])] == ["real", "synthetic"]
        assert _get(base + "/real/wall.json")[0] == 200
        for bad in ("/kaggle_10/wall.json", "/kaggle_10/overlay.mp4", "/kaggle_10/secret.csv", "/stray/wall.json",
                    "/real/../kaggle_10/wall.json", "/%2e%2e/etc/passwd", "/real/%2e%2e/kaggle_10/wall.json",
                    "/kaggle_10", "/..%2f..%2fetc/passwd", "/output/kaggle_10/viewer/wall.json", "/real/nonexistent"):
            assert _get(base + bad)[0] == 404, bad
        assert _get(base + "/")[0] == 200 and _get(base + "/scene3d.js")[0] == 200
    finally:
        srv.shutdown()


def test_local_mode_lists_everything_and_range_works(tmp_path):
    out = _mk(tmp_path)
    srv, base = _serve(out, "local", set())
    try:
        assert {r["name"] for r in json.loads(_get(base + "/runs.json")[1])} == {"real", "synthetic", "kaggle_10"}
        s, body, h = _get(base + "/kaggle_10/overlay.mp4", {"Range": "bytes=10-19"})
        assert s == 206 and body == b"0123456789" and h["Content-Range"] == "bytes 10-999/1000".replace("999", "19")
    finally:
        srv.shutdown()


def test_visible_runs_ignores_dirs_without_viewer(tmp_path):
    out = _mk(tmp_path)
    assert "stray" not in [r["name"] for r in visible_runs(out, "local", set())]


def _rows(fps=10.0):
    rows = []
    for f in range(0, 50):
        rows.append(dict(frame=f, track_id=1, cls="player", team=0, pitch_x=10 + 0.5 * f, pitch_y=20.0, interp=0))
        rows.append(dict(frame=f, track_id=-1, cls="ball", team=-1, pitch_x=50.0, pitch_y=34.0 + f * 0.1, interp=int(f % 2)))
    return rows


def test_track_stats_calibrated():
    st = track_stats(_rows(), 10.0, 105.0, 68.0, True)
    p = st[1]
    assert p["kind"] == "player" and p["team"] == 0 and p["first_s"] == 0 and abs(p["last_s"] - 4.9) < 1e-6
    assert 20 < p["distance_m"] < 28 and 4.0 < p["avg_speed_ms"] < 5.5  # 0.5 m per 0.1 s = 5 m/s over 49 steps
    assert sum(map(sum, p["heat"])) == 50
    assert st[-1]["kind"] == "ball" and abs(st[-1]["measured_fraction"] - 0.5) < 0.02


def test_track_stats_uncalibrated_has_no_metrics():
    p = track_stats(_rows(), 10.0, 105.0, 68.0, False)[1]
    assert p["distance_m"] is None and p["heat"] is None and p["avg_speed_ms"] is None


def test_heat_grid_drops_outside_points():
    g = heat_grid([(1, 1), (200, 5), (-3, 2), (104.9, 67.9)], 105.0, 68.0)
    assert sum(map(sum, g)) == 2 and g[0][0] == 1 and g[-1][-1] == 1


def test_allowlist_inline_comments_and_fail_closed(tmp_path):
    p = tmp_path / "a.txt"; p.write_text("# header\nreal   # CC BY-SA\n\nsynthetic\n")
    assert load_allowlist(p) == {"real", "synthetic"}
    assert load_allowlist(tmp_path / "missing.txt") == set()  # no file -> nothing public


def _post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_click_calibration_post_local_only(tmp_path):
    import cv2
    from footballvision.calibration.pitchmodel import project
    from footballvision.pitch import landmark_array
    out = _mk(tmp_path)
    (out / "real" / "viewer" / "wall.json").write_text(json.dumps({"title": "real", "w": 1280, "h": 720}))
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [105, 0], [105, 68], [0, 68]]), np.float32([[300, 250], [980, 250], [1250, 690], [30, 690]]))
    names = ["corner_tl", "corner_tr", "corner_bl", "corner_br", "halfway_t"]
    pts = [{"name": n, "image": p.tolist()} for n, p in zip(names, project(H, landmark_array(names)))]
    pub, pub_url = _serve(out, "public", {"real"})
    loc, loc_url = _serve(out, "local", set())
    try:
        assert _post(pub_url + "/api/calibration/real", {"frame": 0, "points": pts})[0] == 404            # public never accepts writes
        assert not (out / "real" / "viewer" / "calibration_manual.json").exists()
        s, r = _post(loc_url + "/api/calibration/real", {"frame": 0, "points": pts})
        assert s == 200 and r["landmark_error_m"]["max"] < 1e-3
        assert json.loads((out / "real" / "viewer" / "calibration_manual.json").read_text())["keyframes"][0]["source"] == "manual"
        assert _post(loc_url + "/api/calibration/real", {"frame": 0, "points": pts[:3]})[0] == 400        # too few landmarks
        assert _post(loc_url + "/api/calibration/nope", {"frame": 0, "points": pts})[0] == 404
        assert json.loads(_get(pub_url + "/mode.json")[1])["calibration_editing"] is False
        assert json.loads(_get(loc_url + "/mode.json")[1])["calibration_editing"] is True
        assert "corner_tl" in json.loads(_get(pub_url + "/landmarks.json")[1])
    finally:
        pub.shutdown(); loc.shutdown()
