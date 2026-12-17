"""Static viewer server with a SERVER-SIDE run allowlist.

    python -m footballvision serve --mode public --port 8765     # only runs listed in configs/public_allowlist.txt
    python -m footballvision serve --mode local  --port 8766     # every run in output/ (127.0.0.1 only)

URL space:  /               UI shell (viewer_assets)      /runs.json    runs visible in this mode
            /<run>/<file>   files from output/<run>/viewer (404 unless the run is visible in this mode)
Everything else 404s; path traversal is rejected. Supports HTTP Range (needed for video seeking).
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ASSETS = Path(__file__).parent / "viewer_assets"
SHELL = {"/": "app.html", "/cassette.css": "cassette.css", "/cassette.js": "cassette.js", "/scene3d.js": "scene3d.js"}
RUN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("video/webm", ".webm")


def load_allowlist(path: str | Path) -> set[str]:
    p = Path(path)
    if not p.exists():
        return set()
    names = (ln.split("#", 1)[0].strip() for ln in p.read_text().splitlines())  # inline comments allowed
    return {n for n in names if n}


def visible_runs(output: Path, mode: str, allow: set[str]) -> list[dict]:
    runs = []
    for d in sorted(output.iterdir()) if output.exists() else []:
        w = d / "viewer" / "wall.json"
        if not (d.is_dir() and RUN_RE.match(d.name) and w.exists()):
            continue
        if mode == "public" and d.name not in allow:
            continue
        runs.append({"name": d.name, "title": json.loads(w.read_text()).get("title", d.name)})
    return runs


class Handler(BaseHTTPRequestHandler):
    server_version = "fv-viewer"

    def __init__(self, *a, output: Path, mode: str, allow: set[str], jobs=None, **kw):
        # jobs: a footballvision.jobs.JobManager, only ever given in LOCAL mode; without it every upload/job URL is a 404
        self.output, self.mode, self.allow = output, mode, allow
        self.jobs = jobs if mode == "local" else None
        super().__init__(*a, **kw)

    def log_message(self, fmt, *args):  # noqa: D102
        pass

    def _resolve(self, path: str) -> Path | bytes | None:
        path = unquote(urlsplit(path).path)
        if "\x00" in path or ".." in path.split("/"):
            return None
        if path == "/mode.json":
            m = {"mode": self.mode, "calibration_editing": self.mode == "local", "uploads": self.jobs is not None}
            if self.jobs is not None:
                m["upload"] = self.jobs.info()
            return json.dumps(m).encode()
        if path == "/landmarks.json":
            from .pitch import landmarks
            return json.dumps({k: list(v) for k, v in landmarks().items()}).encode()
        if path == "/runs.json":
            return json.dumps(visible_runs(self.output, self.mode, self.allow)).encode()
        if path in SHELL:
            return ASSETS / SHELL[path]
        if path.startswith("/vendor/three/"):
            f = ASSETS / path.lstrip("/")
            return f if f.is_file() and f.resolve().is_relative_to((ASSETS / "vendor").resolve()) else None
        parts = path.strip("/").split("/")
        if len(parts) == 2 and RUN_RE.match(parts[0]) and RUN_RE.match(parts[1]):
            if parts[0] not in {r["name"] for r in visible_runs(self.output, self.mode, self.allow)}:
                return None
            f = self.output / parts[0] / "viewer" / parts[1]
            if f.is_file() and f.resolve().is_relative_to((self.output / parts[0] / "viewer").resolve()):
                return f
        return None

    def _run_known(self, run: str) -> bool:
        return run in {r["name"] for r in visible_runs(self.output, self.mode, self.allow)}

    def _local_api_ok(self, post: bool) -> str | None:
        """Extra guards for the local write API (the server is bound to 127.0.0.1 anyway): loopback peer only, a Host header that
        names this machine (DNS rebinding), and for POSTs a non-"simple" Content-Type so another web page open in the same browser
        cannot submit to it cross-origin without a CORS preflight (which this server never grants)."""
        if self.client_address[0] not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            return "loopback only"
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in ("127.0.0.1", "localhost", "::1"):
            return "bad Host header"
        if post:
            ct = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ct in ("", "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
                return "send Content-Type: application/json (API) or application/octet-stream / video/* (upload)"
        return None

    def do_POST(self):  # noqa: N802
        """LOCAL MODE ONLY (the public instance never accepts writes, every POST is a 404):
        POST /api/calibration/<run>           save a click calibration keyframe (JSON {frame, points})
        POST /api/calibration/<run>/solve     same input, solve only (least squares), returns H for the reprojected-lines preview
        POST /api/runs/<run>/apply-calibration  queue the re-projection job (click keyframes -> pitch coordinates)
        POST /api/upload?filename=&max_seconds=&stride=   raw body = the video file (streamed to data/uploads/)
        POST /api/jobs/<id>/cancel"""
        path = unquote(urlsplit(self.path).path)
        if self.mode != "local":
            return self._json(404, {"error": "not found"})
        m = re.fullmatch(r"/api/calibration/([A-Za-z0-9_.-]+)", path)
        if m:
            return self._save_calibration(m.group(1))
        if self.jobs is None or not path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        bad = self._local_api_ok(post=True)
        if bad:
            self.close_connection = True
            return self._json(403 if "Content-Type" not in bad else 415, {"error": bad})
        from .jobs import UploadError
        try:
            if path == "/api/upload":
                return self._upload()
            m = re.fullmatch(r"/api/calibration/([A-Za-z0-9_.-]+)/solve", path)
            if m:
                return self._solve(m.group(1))
            m = re.fullmatch(r"/api/runs/([A-Za-z0-9_.-]+)/apply-calibration", path)
            if m:
                if not self._run_known(m.group(1)):
                    return self._json(404, {"error": "unknown run"})
                return self._json(202, self.jobs.create_reproject(m.group(1)))
            m = re.fullmatch(r"/api/runs/([A-Za-z0-9_.-]+)/skip-stretch", path)
            if m:
                if not self._run_known(m.group(1)):
                    return self._json(404, {"error": "unknown run"})
                from .calstatus import set_skip
                try:
                    b = self._body_json()
                    skips = set_skip(self.output / m.group(1), float(b["from_s"]), float(b["to_s"]), bool(b.get("skip", True)))
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                    return self._json(400, {"error": str(e)})
                return self._json(200, {"skips": skips})
            m = re.fullmatch(r"/api/jobs/([0-9a-f-]+)/cancel", path)
            if m:
                return self._json(200, self.jobs.cancel(m.group(1)))
        except UploadError as e:
            return self._json(e.status, {"error": str(e)})
        except KeyError:
            return self._json(404, {"error": "unknown job"})
        return self._json(404, {"error": "not found"})

    def _body_json(self, limit: int = 200_000) -> dict:
        n = int(self.headers.get("Content-Length", "0") or 0)
        if n <= 0 or n > limit:
            raise ValueError("bad body size")
        return json.loads(self.rfile.read(n))

    def _solve_points(self, run: str) -> tuple[dict, dict]:
        body = self._body_json()
        wall = json.loads((self.output / run / "viewer" / "wall.json").read_text())
        from .calibration.io import manual_keyframe
        return body, manual_keyframe(int(body["frame"]), body["points"], int(wall["w"]), int(wall["h"]))

    def _save_calibration(self, run: str):
        if not self._run_known(run):
            return self._json(404, {"error": "unknown run"})
        try:
            _body, kf = self._solve_points(run)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e)})
        out = self.output / run / "viewer" / "calibration_manual.json"
        prev = json.loads(out.read_text())["keyframes"] if out.exists() else []
        keyframes = [k for k in prev if k["frame"] != kf["frame"]] + [kf]
        out.write_text(json.dumps({"version": 1, "run": run, "keyframes": keyframes}))
        self._json(200, {"saved": f"output/{run}/viewer/calibration_manual.json", "landmark_error_m": kf["landmark_error_m"], "keyframes": len(keyframes), "warnings": kf.get("warnings", [])})

    def _solve(self, run: str):
        """Dry run of the server's least-squares solver: nothing is saved. H is normalised (H[8] = 1) for the canvas overlay."""
        if not self._run_known(run):
            return self._json(404, {"error": "unknown run"})
        try:
            _body, kf = self._solve_points(run)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e)})
        import numpy as np

        from .geometry import apply_homography
        from .pitch import landmark_array
        H = np.array(kf["H_pitch2img"], float).reshape(3, 3)
        H = H / H[2, 2]
        names = [p["name"] for p in kf["points"]]
        img = np.array([p["image"] for p in kf["points"]], float)
        px_err = np.linalg.norm(apply_homography(H, landmark_array(names)) - img, axis=1)
        self._json(200, {"H_pitch2img": H.ravel().tolist(), "landmark_error_m": kf["landmark_error_m"], "inliers": kf["inliers"],
                         "n_points": kf["n_points"], "px_error": {"mean": float(px_err.mean()), "max": float(px_err.max())},
                         "warnings": kf.get("warnings", [])})

    def _upload(self):
        from urllib.parse import parse_qs
        q = {k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()}
        try:
            ms = float(q["max_seconds"]) if q.get("max_seconds") not in (None, "", "0") else None
            stride = int(q.get("stride") or 3)
        except ValueError:
            return self._json(400, {"error": "max_seconds / stride must be numbers"})
        if (self.headers.get("Transfer-Encoding") or "").lower() == "chunked":
            self.close_connection = True
            return self._json(411, {"error": "chunked uploads are not supported: send Content-Length"})
        length = self.headers.get("Content-Length")
        from .jobs import UploadError
        try:
            job = self.jobs.create_upload(self.rfile, int(length) if length else None, q.get("filename", ""), ms, stride, q.get("profile") or "improved")
        except UploadError:
            self.close_connection = True  # the rest of the body (possibly GBs) is never read
            raise
        return self._json(202, job)

    def _api_get(self, path: str):
        if path == "/api/jobs":
            return self._json(200, {"jobs": self.jobs.jobs(), "info": self.jobs.info()})
        m = re.fullmatch(r"/api/jobs/([0-9a-f-]+)", path)
        if m:
            try:
                return self._json(200, self.jobs.get(m.group(1)))
            except KeyError:
                return self._json(404, {"error": "unknown job"})
        if path == "/api/estimate":
            from urllib.parse import parse_qs

            from .jobs import estimate
            q = {k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()}
            try:
                dur, fps, stride = float(q["duration"]), float(q.get("fps") or 25), int(q.get("stride") or 3)
                if q.get("max_seconds"):
                    dur = min(dur, float(q["max_seconds"]))
                if not (0 < dur < 24 * 3600 and 1 <= fps <= 240 and 1 <= stride <= 10):
                    raise ValueError
            except (KeyError, ValueError):
                return self._json(400, {"error": "duration (s), fps, stride, max_seconds"})
            return self._json(200, estimate(dur, fps, stride))
        m = re.fullmatch(r"/api/runs/([A-Za-z0-9_.-]+)/shots", path)
        if m and self._run_known(m.group(1)):
            from .calstatus import status
            from .jobs import run_video
            out = self.output / m.group(1)
            if not (out / "tracks.json").exists():
                return self._json(200, {"shots": [], "stretches": [], "open_stretches": 0, "has_video": False})
            st = dict(status(out))
            st["has_video"] = run_video(out) is not None
            return self._json(200, st)
        m = re.fullmatch(r"/api/runs/([A-Za-z0-9_.-]+)/hint/(\d+)", path)
        if m and self._run_known(m.group(1)):
            from .calstatus import hint
            return self._json(200, hint(self.output / m.group(1), int(m.group(2))))
        m = re.fullmatch(r"/api/frame/([A-Za-z0-9_.-]+)/(\d+)\.jpg", path)
        if m and self._run_known(m.group(1)):
            return self._frame(m.group(1), int(m.group(2)))
        return self._json(404, {"error": "not found"})

    def _frame(self, run: str, frame: int):
        """A clean source frame (no overlay boxes) for click-to-calibrate, in the original resolution."""
        import cv2

        from .jobs import run_video
        v = run_video(self.output / run)
        if v is None:
            return self._json(404, {"error": "video not available"})
        cap = cv2.VideoCapture(str(v))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        cap.release()
        if not ok:
            return self._json(404, {"error": "frame not found"})
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        b = buf.tobytes()
        self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-cache"); self.end_headers()
        self.wfile.write(b)

    def _json(self, code: int, obj: dict):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-cache")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b)

    def do_HEAD(self):  # noqa: N802
        self._serve(head=True)

    def do_GET(self):  # noqa: N802
        path = unquote(urlsplit(self.path).path)
        if path.startswith("/api/"):
            if self.jobs is None:  # public mode (or local without uploads): the API does not exist
                return self._serve()  # -> 404 via _resolve
            bad = self._local_api_ok(post=False)
            if bad:
                return self._json(403, {"error": bad})
            return self._api_get(path)
        self._serve()

    def _serve(self, head: bool = False):
        target = self._resolve(self.path)
        if target is None:
            body = b"not found"
            self.send_response(404); self.send_header("Content-Type", "text/plain"); self.send_header("Content-Length", str(len(body))); self.end_headers()
            if not head:
                self.wfile.write(body)
            return
        if isinstance(target, bytes):
            data, ctype, size = target, "application/json", len(target)
            start, end, status = 0, size - 1, 200
        else:
            size = target.stat().st_size
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            start, end, status = 0, size - 1, 200
            m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1)); end = min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
                else:
                    start = max(size - int(m.group(2)), 0)
                if start > end or start >= size:
                    self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.end_headers(); return
                status = 206
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if head:
            return
        try:
            if isinstance(target, bytes):
                self.wfile.write(data)
            else:
                with open(target, "rb") as fh:
                    fh.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = fh.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk); left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def make_server(mode: str, port: int, output: str = "output", allowlist: str = "configs/public_allowlist.txt", host: str = "127.0.0.1",
                uploads: str | None = "data/uploads", max_upload_bytes: int | None = None, start_jobs: bool = True) -> ThreadingHTTPServer:
    """Uploads (and the job queue) exist only in LOCAL mode bound to a loopback address; public mode never creates a JobManager."""
    if mode not in ("public", "local"):
        raise ValueError("mode must be public or local")
    jobs = None
    if mode == "local":
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError("local mode serves every run and accepts uploads: bind it to 127.0.0.1 only")
        if uploads:
            from .jobs import DEFAULT_MAX_BYTES, JobManager
            jobs = JobManager(uploads, output, max_upload_bytes or DEFAULT_MAX_BYTES, autostart=start_jobs)
    h = partial(Handler, output=Path(output), mode=mode, allow=load_allowlist(allowlist), jobs=jobs)
    srv = ThreadingHTTPServer((host, port), h)
    srv.jobs = jobs
    return srv


def serve(mode: str, port: int, output: str = "output", allowlist: str = "configs/public_allowlist.txt", host: str = "127.0.0.1",
          max_upload_bytes: int | None = None):
    srv = make_server(mode, port, output, allowlist, host, max_upload_bytes=max_upload_bytes)
    print(f"serving {mode} viewer on http://{host}:{port}/" + (f" (uploads on, limit {srv.jobs.max_bytes / 1048576:.0f} MB)" if srv.jobs else ""), flush=True)
    srv.serve_forever()
