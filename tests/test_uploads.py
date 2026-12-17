"""Upload endpoint, job queue, job runner and the click-calibration round trip (local viewer only; public mode must 404)."""
import csv
import http.client
import json
import os
import sys
import threading
import time
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
from test_pipeline import H_TRUE, FakeDetector, make_video

from footballvision.config import Config
from footballvision.detection import FrameDetections
from footballvision.geometry import apply_homography
from footballvision.jobs import (
    JobManager,
    estimate,
    read_json,
    run_process_job,
    run_reproject_job,
    sniff_video,
)
from footballvision.pipeline import run
from footballvision.pitch import landmark_array
from footballvision.reproject import project_run
from footballvision.server import Handler, make_server, visible_runs

FAKE_MP4 = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 4000
W, H_PX, N = 640, 360, 30


def _csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _serve(out, mode, allow=frozenset(), jobs=None):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, output=out, mode=mode, allow=set(allow), jobs=jobs))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def _req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Content-Type": "application/json"} if body is not None and not isinstance(body, bytes) else {}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None and not isinstance(body, bytes) else body
    if method == "POST" and data is None and "Content-Type" not in h:
        h["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    c.close()
    try:
        return r.status, json.loads(raw)
    except ValueError:
        return r.status, raw


def _upload(port, data, name="match.mp4", ctype="video/mp4", query=""):
    return _req(port, "POST", f"/api/upload?filename={name}{query}", data, {"Content-Type": ctype})


@pytest.fixture
def local(tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    jm = JobManager(tmp_path / "uploads", out, max_bytes=100_000, autostart=False)
    srv, port = _serve(out, "local", jobs=jm)
    yield {"out": out, "jm": jm, "port": port, "root": tmp_path / "uploads"}
    srv.shutdown()


# ------------------------------------------------------------------ endpoint tests
def test_upload_streams_to_generated_name(local):
    s, job = _upload(local["port"], FAKE_MP4, name="..%2F..%2Fetc%2Fevil%20clip.MP4", query="&max_seconds=12&stride=5")
    assert s == 202, job
    d = local["root"] / job["id"]
    assert (d / "source.mp4").read_bytes() == FAKE_MP4  # stored under a generated name, never the client's
    assert sorted(p.name for p in d.iterdir()) == ["job.json", "source.mp4"]
    assert "/" not in job["upload"]["display_name"] and job["upload"]["display_name"].endswith(".MP4")
    assert job["status"] == "queued" and job["options"] == {"max_seconds": 12.0, "stride": 5, "profile": "improved", "config": "configs/broadcast1280_tracked.yaml"}
    assert job["run"].startswith("upload_") and job["kind"] == "process"


def test_upload_rejects_bad_type(local):
    p = local["port"]
    assert _upload(p, FAKE_MP4, name="clip.avi")[0] == 415                       # extension not allowed
    assert _upload(p, b"<html>not a video</html>" * 10, name="clip.mp4")[0] == 415  # magic bytes say: not a video
    assert _upload(p, FAKE_MP4, ctype="text/plain")[0] == 415                     # CORS-simple content type (cross-site form) refused
    assert _upload(p, FAKE_MP4, ctype="application/x-www-form-urlencoded")[0] == 415
    assert list(local["root"].iterdir()) == []                                    # nothing left behind


def test_upload_rejects_oversize_without_reading_body(local):
    c = http.client.HTTPConnection("127.0.0.1", local["port"], timeout=10)
    c.putrequest("POST", "/api/upload?filename=big.mp4")
    c.putheader("Content-Type", "video/mp4"); c.putheader("Content-Length", str(5_000_000)); c.endheaders()  # body never sent
    r = c.getresponse()
    assert r.status == 413 and "limit" in json.loads(r.read())["error"]
    c.close()
    assert list(local["root"].iterdir()) == []


def test_status_and_cancel_queued(local):
    p = local["port"]
    _s, job = _upload(p, FAKE_MP4)
    s, st = _req(p, "GET", f"/api/jobs/{job['id']}")
    assert s == 200 and st["status"] == "queued" and "log_tail" in st and "percent" in st and "eta_s" in st and "stage_label" in st
    s, lst = _req(p, "GET", "/api/jobs")
    assert s == 200 and [j["id"] for j in lst["jobs"]] == [job["id"]] and lst["info"]["max_bytes"] == 100_000
    s, c = _req(p, "POST", f"/api/jobs/{job['id']}/cancel", {})
    assert s == 200 and c["status"] == "cancelled"
    assert _req(p, "GET", "/api/jobs/20000101-000000-abcdef")[0] == 404
    assert _req(p, "GET", "/api/jobs/..%2F..%2Fetc")[0] == 404
    assert _req(p, "GET", "/api/jobs", headers={"Host": "evil.example:80"})[0] == 403  # DNS-rebinding guard


def test_estimate_endpoint(local):
    s, e = _req(local["port"], "GET", "/api/estimate?duration=60&fps=25&stride=3")
    assert s == 200 and e["processed_frames"] == 500 and e["total_s"] > 0.36 * 500
    s, e2 = _req(local["port"], "GET", "/api/estimate?duration=600&fps=25&stride=3&max_seconds=30")
    assert e2["duration_s"] == 30 and e2["total_s"] < e["total_s"]
    assert estimate(120)["total_s"] > estimate(60)["total_s"]


def test_cancel_running_job_kills_process_group(tmp_path):
    out = tmp_path / "output"; out.mkdir()
    marker = tmp_path / "child.pid"
    child = f"import os,time,subprocess,sys; subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); open({str(marker)!r},'w').write(str(os.getpid())); time.sleep(120)"
    jm = JobManager(tmp_path / "uploads", out, max_bytes=100_000, command=lambda d: [sys.executable, "-c", child])
    srv, port = _serve(out, "local", jobs=jm)
    try:
        _s, job = _upload(port, FAKE_MP4)
        for _ in range(100):
            if marker.exists() and _req(port, "GET", f"/api/jobs/{job['id']}")[1]["status"] == "running":
                break
            time.sleep(0.1)
        pid = int(marker.read_text())
        s, c = _req(port, "POST", f"/api/jobs/{job['id']}/cancel", {})
        assert s == 200 and c["status"] == "cancelled"
        for _ in range(50):
            try:
                os.kill(pid, 0); time.sleep(0.1)
            except ProcessLookupError:
                break
        else:
            pytest.fail("job process still alive after cancel")
    finally:
        srv.shutdown()


def test_public_mode_has_no_upload_endpoint(tmp_path):
    out = tmp_path / "output"
    (out / "real" / "viewer").mkdir(parents=True)
    (out / "real" / "viewer" / "wall.json").write_text(json.dumps({"title": "real"}))
    (tmp_path / "allow.txt").write_text("real\n")
    srv = make_server("public", 0, str(out), str(tmp_path / "allow.txt"), uploads=str(tmp_path / "uploads"))
    assert srv.jobs is None and not (tmp_path / "uploads").exists()  # public mode never creates the job queue
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    p = srv.server_address[1]
    try:
        assert _upload(p, FAKE_MP4)[0] == 404
        for path in ("/api/jobs", "/api/jobs/20000101-000000-abcdef", "/api/estimate?duration=10", "/api/frame/real/0.jpg", "/api/runs/real/shots"):
            assert _req(p, "GET", path)[0] == 404, path
        for path in ("/api/runs/real/hint/0",):
            assert _req(p, "GET", path)[0] == 404, path
        for path in ("/api/jobs/20000101-000000-abcdef/cancel", "/api/runs/real/apply-calibration", "/api/calibration/real/solve",
                     "/api/runs/real/skip-stretch"):
            assert _req(p, "POST", path, {})[0] == 404, path
        m = _req(p, "GET", "/mode.json")[1]
        assert m["uploads"] is False and "upload" not in m and m["calibration_editing"] is False
        assert [r["name"] for r in _req(p, "GET", "/runs.json")[1]] == ["real"]  # allowlist behaviour unchanged
    finally:
        srv.shutdown()
    with pytest.raises(ValueError):
        make_server("local", 0, str(out), host="0.0.0.0", uploads=str(tmp_path / "uploads"))


# ------------------------------------------------------------------ job runner + manual calibration round trip
def _players(f):
    return [(20 + 0.8 * f, 20), (30 + 0.8 * f, 40), (70, 20), (80, 45)]


def _make_textured_video(path, n=N):
    """Static camera, textured grass (camera-motion estimation needs features), 4 players (2 red, 2 blue)."""
    rng = np.random.default_rng(0)
    bg = np.clip(np.full((H_PX, W, 3), (60, 140, 60), np.int16) + rng.integers(-25, 25, (H_PX, W, 1)), 0, 255).astype(np.uint8)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H_PX))
    for f in range(n):
        img = bg.copy()
        for i, (x, y) in enumerate(_players(f)):
            fx, fy = apply_homography(H_TRUE, np.array([[x, y]]))[0]
            cv2.rectangle(img, (int(fx) - 8, int(fy) - 40), (int(fx) + 8, int(fy)), (0, 0, 220) if i < 2 else (220, 40, 0), -1)
        vw.write(img)
    vw.release()


class ColourDetector:
    """Stateless stand-in for YOLO: finds the saturated red/blue player rectangles (works for seeks during shot classification)."""

    def __call__(self, frame):
        m = ((frame[..., 2] > 180) & (frame[..., 1] < 90)) | ((frame[..., 0] > 180) & (frame[..., 1] < 90))
        _n, _lab, stats, _c = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        boxes = [[x, y, x + w, y + h] for x, y, w, h, a in stats[1:] if a > 200]
        b = np.array(boxes, float).reshape(-1, 4)
        players = sv.Detections(xyxy=b, confidence=np.full(len(b), 0.9), class_id=np.zeros(len(b), int))
        return FrameDetections(players, sv.Detections.empty())


def _failing_calibration(video, out_path, stride=3, progress=None, key_progress=None, **kw):
    """Auto-calibration that never passes the gate (what PnLCalib gives on stand-view / panorama footage)."""
    cap = cv2.VideoCapture(str(video)); n = int(cap.get(7)); cap.release()
    frames = [{"frame": f, "conf": 0.1, "H_pitch2img": H_TRUE.ravel().tolist(), "src": "prop"} for f in range(0, n, stride)]
    d = {"version": 1, "width": W, "height": H_PX, "fps": 25.0, "stride": stride, "gate": 0.5, "frames": frames, "keyframes": [],
             "summary": {"calibrated_fraction": 0.0}}
    Path(out_path).write_text(json.dumps(d))
    return d


def _new_upload_job(tmp_path, jm):
    vid = tmp_path / "clip.mp4"; _make_textured_video(vid)
    with open(vid, "rb") as fh:
        return jm.create_upload(fh, vid.stat().st_size, "My clip.mp4", None, 2)


def test_job_runner_completes_uncalibrated_and_offers_click_calibration(tmp_path):
    out = tmp_path / "output"; out.mkdir()
    jm = JobManager(tmp_path / "uploads", out, max_bytes=50_000_000, autostart=False)
    job = _new_upload_job(tmp_path, jm)
    res = run_process_job(tmp_path / "uploads" / job["id"], out, detector=ColourDetector(), calibrate=_failing_calibration)
    st = jm.get(job["id"])
    assert st["status"] == "done" and st["percent"] == 100.0 and st["error"] is None and st["estimate"]["frames"] == N
    assert [s["name"] for s in st["stages"] if s["finished"]] == ["probe", "prepare", "shots", "tracking", "calibration", "projection", "viewer"]
    run_dir = out / job["run"]
    assert job["run"] in [r["name"] for r in visible_runs(out, "local", set())]          # appears in the clip selector
    assert job["run"] not in [r["name"] for r in visible_runs(out, "public", set())]     # never public
    wall = read_json(run_dir / "viewer" / "wall.json")
    assert wall["calibrated"] is False and wall["tracks"] >= 4 and wall["title"].startswith("Upload: My clip.mp4")
    shots = read_json(run_dir / "viewer" / "shots.json")
    assert shots["needs_calibration"] and shots["shots"][0]["wide"] and shots["shots"][0]["suggest_frame"] % 2 == 0
    assert res["shots_needing_calibration"] == 1
    rows = list(_csv(run_dir / "tracks.csv"))
    assert rows and all(r["pitch_x"] == "" for r in rows) and all(r["x_px"] != "" for r in rows)  # image space only


def test_manual_calibration_round_trip(tmp_path):
    out = tmp_path / "output"; out.mkdir()
    jm = JobManager(tmp_path / "uploads", out, max_bytes=50_000_000, autostart=False)
    job = _new_upload_job(tmp_path, jm)
    run_process_job(tmp_path / "uploads" / job["id"], out, detector=ColourDetector(), calibrate=_failing_calibration)
    runname = job["run"]
    srv, port = _serve(out, "local", jobs=jm)
    try:
        s, img = _req(port, "GET", f"/api/frame/{runname}/4.jpg")
        assert s == 200 and img[:2] == b"\xff\xd8"  # clean JPEG frame to click on
        names = ["corner_tl", "corner_tr", "corner_bl", "corner_br", "halfway_t", "halfway_b", "pa_l_tr", "pa_r_bl"]
        rng = np.random.default_rng(1)
        pts = [{"name": n, "image": (p + rng.normal(0, 1.0, 2)).tolist()} for n, p in zip(names, apply_homography(H_TRUE, landmark_array(names)))]
        s, sol = _req(port, "POST", f"/api/calibration/{runname}/solve", {"frame": 4, "points": pts})
        assert s == 200 and sol["landmark_error_m"]["max"] < 1.0 and sol["warnings"] == []
        Hs = np.array(sol["H_pitch2img"]).reshape(3, 3)
        assert np.abs(apply_homography(Hs, np.array([[52.5, 34.0]])) - apply_homography(H_TRUE, np.array([[52.5, 34.0]]))).max() < 2.0
        assert not (out / runname / "viewer" / "calibration_manual.json").exists()  # solve is a dry run
        assert _req(port, "POST", f"/api/calibration/{runname}/solve", {"frame": 4, "points": pts[:3]})[0] == 400
        assert _req(port, "POST", f"/api/calibration/{runname}", {"frame": 4, "points": pts})[0] == 200  # ACCEPT: persisted with the run
        s, rj = _req(port, "POST", f"/api/runs/{runname}/apply-calibration", {})
        assert s == 202 and rj["kind"] == "reproject"
        assert _req(port, "POST", f"/api/runs/{runname}/apply-calibration", {})[0] == 409  # one at a time per run
    finally:
        srv.shutdown()
    before = (out / runname / "viewer" / "overlay.mp4").stat().st_mtime
    run_reproject_job(tmp_path / "uploads" / rj["id"], out)
    assert jm.get(rj["id"])["status"] == "done"
    assert (out / runname / "viewer" / "overlay.mp4").stat().st_mtime == before  # projection only: overlay not re-encoded
    wall = read_json(out / runname / "viewer" / "wall.json")
    assert wall["calibrated"] and wall["cal"]["summary"]["calibrated_fraction"] > 0.9 and wall["has_topdown"]
    assert read_json(out / runname / "viewer" / "calibration_manual.json")["keyframes"][0]["source"] == "manual"
    assert read_json(out / runname / "viewer" / "shots.json")["needs_calibration"] is False
    rows = [r for r in _csv(out / runname / "tracks.csv") if r["cls"] == "player" and r["pitch_x"] != ""]
    truth = {(round(x), round(y)) for f in range(N) for x, y in _players(f)}
    err = [min(np.hypot(float(r["pitch_x"]) - x, float(r["pitch_y"]) - y) for x, y in truth) for r in rows]
    assert len(rows) > 20 and np.median(err) < 1.5  # metres, with 1 px click noise


def test_projection_step_matches_inline_pipeline_projection(tmp_path):
    """Tracking first and projecting afterwards (what uploads do) gives the same pitch coordinates as projecting inline, except within
    the smoothing half-window before a gated frame: inline smoothing there only sees one side (NaN neighbours are skipped), which biases
    the position (measured 0.25 m here); projecting the smoothed pixel position does not have that bias."""
    vid = tmp_path / "v.mp4"; make_video(vid)
    frames = [{"frame": f, "conf": 0.9 if f < 12 else 0.2, "H_pitch2img": H_TRUE.ravel().tolist(), "src": "prop"} for f in range(20)]
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"version": 1, "width": 640, "height": 360, "fps": 25.0, "stride": 1, "frames": frames, "keyframes": []}))

    def cfg_for(d, with_cal):
        c = Config(); c.output.out_dir = str(tmp_path / d); c.output.render_overlay = False; c.teams.warmup_samples = 8
        c.pitch.auto_calibration = str(cal) if with_cal else None
        return c
    run(vid, cfg_for("inline", True), detector=FakeDetector())
    run(vid, cfg_for("later", False), detector=FakeDetector())
    project_run(tmp_path / "later", cal)
    a = {(r["frame"], r["track_id"], r["cls"]): r for r in _csv(tmp_path / "inline" / "tracks.csv")}
    b = {(r["frame"], r["track_id"], r["cls"]): r for r in _csv(tmp_path / "later" / "tracks.csv")}
    assert a.keys() == b.keys()
    for k in a:
        assert (a[k]["pitch_x"] == "") == (b[k]["pitch_x"] == ""), k
        if a[k]["pitch_x"] and int(k[0]) not in (10, 11):  # frames 12+ are gated, smoothing half-window is 2
            assert abs(float(a[k]["pitch_x"]) - float(b[k]["pitch_x"])) < 1e-4 and abs(float(a[k]["pitch_y"]) - float(b[k]["pitch_y"])) < 1e-4
    ma, mb = (read_json(tmp_path / d / "tracks.json")["meta"] for d in ("inline", "later"))
    assert ma["calibration_frames"] == mb["calibration_frames"] and ma["calibrated"] == mb["calibrated"]


def test_sniff_video():
    assert sniff_video(FAKE_MP4[:64]) == "isobmff" and sniff_video(b"\x1a\x45\xdf\xa3" + b"\0" * 8) == "matroska"
    assert sniff_video(b"GIF89a....") is None


def test_calibration_status_hint_and_skip_api(tmp_path):
    out = tmp_path / "output"; out.mkdir()
    jm = JobManager(tmp_path / "uploads", out, max_bytes=50_000_000, autostart=False)
    job = _new_upload_job(tmp_path, jm)
    run_process_job(tmp_path / "uploads" / job["id"], out, detector=ColourDetector(), calibrate=_failing_calibration)
    rn = job["run"]
    srv, port = _serve(out, "local", jobs=jm)
    try:
        s, st = _req(port, "GET", f"/api/runs/{rn}/shots")
        assert s == 200 and st["calibrated_fraction"] == 0.0 and st["has_video"] and st["manual_reach_s"] == 2.3
        assert st["open_stretches"] == 1 and st["stretches"][0]["players_median"] >= 4 and not st["stretches"][0]["likely_closeup"]
        a, b = st["stretches"][0]["from_s"], st["stretches"][0]["to_s"]
        s, h = _req(port, "GET", f"/api/runs/{rn}/hint/4")   # below-gate automatic H, only for suggesting visible landmarks
        assert s == 200 and np.allclose(np.array(h["H_pitch2img"]).reshape(3, 3), H_TRUE / H_TRUE[2, 2]) and h["conf"] == 0.1
        assert _req(port, "POST", f"/api/runs/{rn}/skip-stretch", {"from_s": a, "to_s": b})[0] == 200
        s, st = _req(port, "GET", f"/api/runs/{rn}/shots")
        assert st["open_stretches"] == 0 and st["stretches"][0]["skipped"] and (out / rn / "viewer" / "calibration_skips.json").exists()
        assert _req(port, "POST", f"/api/runs/{rn}/skip-stretch", {"from_s": a, "to_s": b, "skip": False})[0] == 200
        assert _req(port, "GET", f"/api/runs/{rn}/shots")[1]["open_stretches"] == 1
        assert _req(port, "POST", f"/api/runs/{rn}/skip-stretch", {"from_s": 3, "to_s": 1})[0] == 400
        assert _req(port, "POST", f"/api/runs/{rn}/skip-stretch", {"from_s": 0, "to_s": 1}, {"Content-Type": "text/plain"})[0] == 415
        assert _req(port, "GET", "/api/runs/nope/shots")[0] == 404
    finally:
        srv.shutdown()


def test_calibration_status_flags_closeups_and_static_calibration(tmp_path):
    from footballvision.calstatus import status
    out = tmp_path / "run"; out.mkdir()
    frames = [{"frame": f, "objects": ([{"cls": "player", "interp": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 30}] * 6 if f < 30 else [])} for f in range(60)]
    meta = {"fps": 10.0, "stride": 1, "n_frames_processed": 60, "height": 300, "calibrated": False, "calibration_frames": None}
    (out / "tracks.json").write_text(json.dumps({"meta": meta, "frames": frames}))
    (out / "viewer").mkdir()
    st = status(out)
    assert st["calibrated_fraction"] == 0.0 and len(st["shots"]) == 1  # no shots.json: the whole run is one shot
    (out / "shots.json").write_text(json.dumps({"shots": [{"start": 0, "end": 30, "wide": True}, {"start": 30, "end": 60, "wide": True}]}))
    st = status(out)
    assert [(x["open"], x["likely_closeup"]) for x in st["stretches"]] == [(True, False), (False, True)]  # nobody tracked -> close-up
    meta["calibrated"] = True  # a static calibration (no per-frame confidence) covers everything
    (out / "tracks.json").write_text(json.dumps({"meta": meta, "frames": frames}))
    st = status(out)
    assert st["calibrated_fraction"] == 1.0 and st["stretches"] == []
