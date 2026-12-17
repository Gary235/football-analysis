"""Upload processing jobs for the LOCAL viewer (never the public one).

Layout: data/uploads/<job_id>/{job.json, job.log, source.<ext>}. The server (`JobManager`) runs ONE job at a time, each in its own
process (`python -m footballvision job-run <job_dir>`, own process group) so that cancel can kill everything it started, including
the PnLCalib worker, and a crash cannot take the server down. The child writes its progress into job.json (atomic replace); the
server only writes job.json while no child is running (queue, launch, finish, cancel), so the two never race.
Jobs outlive a page reload (state is on disk) and a server restart (a still-running child is adopted, a dead one is marked failed).

Process job:   probe -> prepare (ffmpeg: optional trim, H.264) -> shots (cut detection) -> tracking -> calibration (auto, gated)
               -> projection -> viewer.  Result: output/upload_<job_id>/ which the clip selector lists as soon as wall.json exists.
Reproject job: click keyframes (viewer/calibration_manual.json) -> camera-motion propagation -> merge with the automatic calibration
               -> projection -> viewer (overlay videos are kept). Detection/tracking are not re-run.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_EXTS = {".mp4": "mp4", ".mov": "mov", ".mkv": "mkv", ".webm": "webm"}
DEFAULT_MAX_BYTES = 2 * 1024 ** 3
DEFAULT_CONFIG = "configs/broadcast1280_tracked.yaml"
PROFILES = {"improved": "configs/broadcast1280_tracked.yaml", "baseline": "configs/broadcast1280.yaml"}  # upload tracking profiles
JOB_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
FREE_SPACE_MARGIN = 1024 ** 3
MAX_WIDTH = 1920  # larger inputs (4K phones) are scaled down during the prepare step: decode cost, not accuracy, dominates above this

# Rough CPU costs in seconds (10 cores, 720p, broadcast1280 config), measured on the end-to-end upload of Kaggle clip 126 (first 60 s,
# 500 processed frames, see PLAN.md): tracking 0.10 s/frame, PnLCalib 9.2 s per keyframe incl. model load, camera motion + line check
# 0.10 s/frame. Rounded up a little. They ARE estimates: other resolutions/machines differ; the job ETA rescales from measured stages.
COST = {"prepare_per_frame": 0.004, "shots_per_frame": 0.006, "track_per_frame": 0.12, "cal_per_frame": 0.12, "cal_per_key": 9.0,
        "cal_load": 10.0, "project_per_frame": 0.002, "viewer_per_frame": 0.01, "fixed": 5.0}
STAGES = [("probe", "Probe video"), ("prepare", "Trim + re-encode (ffmpeg)"), ("shots", "Cut / shot detection"),
          ("tracking", "Detect + track players (YOLO + ByteTrack)"), ("calibration", "Auto-calibration (PnLCalib keyframes + camera motion)"),
          ("projection", "Pitch projection"), ("viewer", "Build viewer videos")]
REPROJECT_STAGES = [("calibration", "Propagate click calibration (camera motion)"), ("projection", "Pitch projection"),
                    ("viewer", "Rebuild viewer data")]
TERMINAL = ("done", "failed", "cancelled")


class UploadError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


def estimate(duration_s: float, fps: float = 25.0, stride: int = 3, key_every_s: float = 2.0) -> dict:
    """Seconds per stage on CPU for a clip of `duration_s`. Shown to the user before and during processing."""
    n = max(round(duration_s * fps), 1)
    n_proc = (n + stride - 1) // max(stride, 1)
    n_keys = max(1, int(duration_s / key_every_s) + 1)
    c = COST
    st = {"probe": 1.0, "prepare": n * c["prepare_per_frame"], "shots": n * c["shots_per_frame"], "tracking": n_proc * c["track_per_frame"],
              "calibration": c["cal_load"] + n_keys * c["cal_per_key"] + n_proc * c["cal_per_frame"],
              "projection": n_proc * c["project_per_frame"] + 2, "viewer": n_proc * c["viewer_per_frame"] + c["fixed"]}
    return {"frames": n, "processed_frames": n_proc, "keyframes": n_keys, "stride": stride, "fps": fps, "duration_s": round(duration_s, 2),
                "stages_s": {k: round(v, 1) for k, v in st.items()}, "total_s": round(sum(st.values()), 1),
                "per_processed_frame_s": round(sum(st.values()) / n_proc, 2)}


def sniff_video(head: bytes) -> str | None:
    """Container family from magic bytes (the client's file name and Content-Type are not trusted)."""
    if len(head) >= 12 and head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
        return "isobmff"  # mp4 / mov
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "matroska"  # mkv / webm
    return None


def safe_display_name(name: str) -> str:
    """For display only (titles). Never used to build a path."""
    base = os.path.basename(name or "").strip()
    base = re.sub(r"[^A-Za-z0-9 ._()+-]", "_", base)[:80]
    return base or "upload"


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def log_tail(path: Path, n: int = 25, max_bytes: int = 16384) -> list[str]:
    if not path.exists():
        return []
    with open(path, "rb") as fh:
        fh.seek(max(0, path.stat().st_size - max_bytes))
        txt = fh.read().decode("utf-8", "replace")
    lines = [ln for ln in txt.replace("\r", "\n").splitlines() if ln.strip()]
    return lines[-n:]


def new_job_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def _pid_alive(pid: int | None, job_id: str) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    try:  # guard against pid reuse and zombies
        stat = Path(f"/proc/{pid}/stat").read_text()
        if stat.rsplit(")", 1)[1].split()[0] == "Z":
            return False
        return job_id in Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except OSError:
        return False


# ======================================================================================= server side
class JobManager:
    def __init__(self, root: str | Path, output: str | Path, max_bytes: int = DEFAULT_MAX_BYTES, command=None,
                 autostart: bool = True, config: str = DEFAULT_CONFIG):
        self.root, self.output = Path(root), Path(output)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes, self.config = int(max_bytes), config
        self.command = command or (lambda job_dir: [sys.executable, "-m", "footballvision", "job-run", str(job_dir),
                                                    "--output", str(self.output)])
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._cancel: set[str] = set()
        self._current: str | None = None
        self._proc: subprocess.Popen | None = None
        self._adopted_pid: int | None = None
        self._recover()
        if autostart:
            threading.Thread(target=self._loop, name="fv-jobs", daemon=True).start()

    # ---------- queries
    def _dir(self, job_id: str) -> Path:
        if not JOB_RE.match(job_id or ""):
            raise KeyError(job_id)
        return self.root / job_id

    def get(self, job_id: str, tail: int = 25) -> dict:
        d = self._dir(job_id)
        if not (d / "job.json").exists():
            raise KeyError(job_id)
        job = read_json(d / "job.json")
        job["log_tail"] = log_tail(d / "job.log", tail)
        return job

    def jobs(self, limit: int = 20) -> list[dict]:
        out = []
        for d in sorted((p for p in self.root.iterdir() if JOB_RE.match(p.name) and (p / "job.json").exists()), reverse=True)[:limit]:
            try:
                out.append(self.get(d.name, tail=6))
            except (OSError, ValueError):
                continue
        return out

    def info(self) -> dict:
        return {"max_bytes": self.max_bytes, "exts": sorted(UPLOAD_EXTS), "cost": COST, "config": self.config, "profiles": PROFILES}

    # ---------- creation
    def _new(self, kind: str, run: str, stages, **extra) -> dict:
        jid = new_job_id()
        d = self.root / jid
        d.mkdir()
        job = dict(id=jid, kind=kind, run=run, status="queued", created=time.time(), started=None, finished=None, stage=None,
                   stage_label="queued", percent=0.0, eta_s=None, error=None, result=None, pid=None,
                   stages=[{"name": n, "label": lb, "est_s": None, "started": None, "finished": None, "fraction": 0.0} for n, lb in stages], **extra)
        return job

    def create_upload(self, stream, length: int | None, filename: str, max_seconds: float | None = None, stride: int = 3,
                      profile: str = "improved") -> dict:
        ext = Path((filename or "").lower()).suffix
        if ext not in UPLOAD_EXTS:
            raise UploadError(415, f"unsupported file type {ext or '(none)'}: allowed {', '.join(sorted(UPLOAD_EXTS))}")
        if length is None:
            raise UploadError(411, "Content-Length required (raw request body = the file)")
        if length <= 0:
            raise UploadError(400, "empty upload")
        if length > self.max_bytes:
            raise UploadError(413, f"file is {length / 1048576:.0f} MB; the limit is {self.max_bytes / 1048576:.0f} MB (serve --max-upload-mb)")
        if shutil.disk_usage(self.root).free < length + FREE_SPACE_MARGIN:
            raise UploadError(507, "not enough free disk space for this upload")
        if not (1 <= int(stride) <= 10):
            raise UploadError(400, "stride must be 1..10")
        if profile not in PROFILES:
            raise UploadError(400, f"profile must be one of {', '.join(PROFILES)}")
        if max_seconds is not None and not (0 < float(max_seconds) <= 6 * 3600):
            raise UploadError(400, "max_seconds must be > 0")
        job = self._new("process", "", STAGES, options={"max_seconds": max_seconds, "stride": int(stride), "profile": profile, "config": PROFILES[profile]},
                        upload={"display_name": safe_display_name(filename), "ext": UPLOAD_EXTS[ext], "bytes": length, "stored_as": None})
        job["run"] = "upload_" + job["id"].replace("-", "_")
        d = self.root / job["id"]
        dest = d / f"source.{UPLOAD_EXTS[ext]}"  # generated name; the client's name is display-only
        part = d / "source.part"
        left, first = length, True
        try:
            with open(part, "wb") as fh:
                while left > 0:
                    chunk = stream.read(min(1 << 20, left))
                    if not chunk:
                        raise UploadError(400, f"upload ended early ({length - left} of {length} bytes)")
                    if first:
                        first = False
                        if sniff_video(chunk[:64]) is None:
                            raise UploadError(415, "not a video container (mp4/mov/mkv/webm) according to its first bytes")
                    fh.write(chunk)
                    left -= len(chunk)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        part.replace(dest)
        job["upload"]["stored_as"] = dest.name
        write_json(d / "job.json", job)
        self._wake.set()
        return job

    def create_reproject(self, run: str) -> dict:
        out = self.output / run
        if not (out / "viewer" / "calibration_manual.json").exists():
            raise UploadError(400, "no click calibration saved for this run yet (ACCEPT one first)")
        if not (out / "tracks.json").exists():
            raise UploadError(400, "run has no tracks.json")
        if run_video(out) is None:
            raise UploadError(400, "the run's video is not available, cannot propagate the calibration")
        with self._lock:
            for j in self.jobs(50):
                if j["run"] == run and j["kind"] == "reproject" and j["status"] in ("queued", "running"):
                    raise UploadError(409, f"a re-projection for {run} is already {j['status']} ({j['id']})")
        job = self._new("reproject", run, REPROJECT_STAGES)
        write_json(self.root / job["id"] / "job.json", job)
        self._wake.set()
        return job

    # ---------- cancel
    def cancel(self, job_id: str) -> dict:
        d = self._dir(job_id)
        with self._lock:
            job = read_json(d / "job.json")
            if job["status"] in TERMINAL:
                return job
            if self._current == job_id:
                self._cancel.add(job_id)
                pid = self._proc.pid if self._proc else self._adopted_pid
                _kill_group(pid)
            else:
                job.update(status="cancelled", finished=time.time(), stage_label="cancelled before start")
                write_json(d / "job.json", job)
        if self._current == job_id:  # wait (briefly) so the caller sees the final state
            for _ in range(100):
                if read_json(d / "job.json")["status"] in TERMINAL:
                    break
                time.sleep(0.1)
        return self.get(job_id)

    # ---------- worker loop
    def _recover(self) -> None:
        for d in sorted(p for p in self.root.iterdir() if JOB_RE.match(p.name) and (p / "job.json").exists()):
            job = read_json(d / "job.json")
            if job["status"] != "running":
                continue
            if _pid_alive(job.get("pid"), job["id"]) and self._current is None:
                self._current, self._adopted_pid = job["id"], job["pid"]  # survived a server restart: keep watching it
            else:
                job.update(status="failed", finished=time.time(), error="interrupted: the job process stopped while the server was down")
                write_json(d / "job.json", job)

    def _next_queued(self) -> str | None:
        q = sorted(p.name for p in self.root.iterdir() if JOB_RE.match(p.name) and (p / "job.json").exists()
                   and read_json(p / "job.json")["status"] == "queued")
        return q[0] if q else None

    def _loop(self) -> None:
        while True:
            try:
                if self._current and self._adopted_pid:
                    if _pid_alive(self._adopted_pid, self._current):
                        time.sleep(1.0)
                        continue
                    self._finish(self._current, None)
                    continue
                jid = self._next_queued()
                if jid is None:
                    self._wake.wait(2.0)
                    self._wake.clear()
                    continue
                self._run(jid)
            except Exception:  # noqa: BLE001  the loop must survive anything
                traceback.print_exc()
                time.sleep(2.0)

    def _run(self, jid: str) -> None:
        d = self.root / jid
        with self._lock:  # cancel() takes the same lock: it sees either "queued" or a started process, never in between
            job = read_json(d / "job.json")
            if job["status"] != "queued":
                return
            job.update(status="running", started=time.time(), stage_label="starting")
            write_json(d / "job.json", job)  # last parent write until the child exits: from here on the child owns job.json
            self._current = jid
            try:
                with open(d / "job.log", "ab") as log:
                    self._proc = subprocess.Popen(self.command(d), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                                  start_new_session=True, cwd=str(ROOT))
            except OSError as e:
                job.update(status="failed", finished=time.time(), error=f"could not start the job process: {e}")
                write_json(d / "job.json", job)
                self._current = None
                return
        rc = self._proc.wait()
        self._finish(jid, rc)

    def _finish(self, jid: str, rc: int | None) -> None:
        d = self.root / jid
        with self._lock:
            job = read_json(d / "job.json")
            if jid in self._cancel:
                self._cancel.discard(jid)
                job.update(status="cancelled", finished=time.time(), eta_s=None, stage_label="cancelled")
                if job["kind"] == "process" and job["run"].startswith("upload_"):
                    out = self.output / job["run"]
                    if out.is_dir() and not (out / "viewer" / "wall.json").exists():
                        shutil.rmtree(out, ignore_errors=True)  # half-built run: nothing usable in it
            elif job["status"] not in TERMINAL:
                tail = log_tail(d / "job.log", 3)
                job.update(status="failed", finished=time.time(), eta_s=None,
                           error=f"job process exited ({'code ' + str(rc) if rc is not None else 'unknown code'}) without finishing: "
                                 + (" | ".join(tail) or "no log"))
            write_json(d / "job.json", job)
            self._current, self._proc, self._adopted_pid = None, None, None


def _kill_group(pid: int | None) -> None:
    if not pid:
        return
    try:
        os.killpg(pid, signal.SIGTERM)  # the child leads its own process group (start_new_session): this reaches PnLCalib/ffmpeg too
    except ProcessLookupError:
        return

    def later():
        time.sleep(5)
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    threading.Thread(target=later, daemon=True).start()


# ======================================================================================= child side
class Progress:
    """Writes stage, percent and a rough ETA into job.json (throttled). ETA = estimate for the remaining stages, rescaled by how
    fast the finished stages actually were, plus the current stage extrapolated from its own rate."""

    def __init__(self, job_dir: Path, job: dict):
        self.dir, self.job = Path(job_dir), job
        self.cur: dict | None = None
        self._last = 0.0
        job.update(status="running", pid=os.getpid(), started=job.get("started") or time.time())  # pid == process group id
        self.flush(force=True)

    def log(self, msg: str) -> None:
        print(time.strftime("%H:%M:%S ") + msg, flush=True)

    def set_estimates(self, est: dict) -> None:
        for s in self.job["stages"]:
            if s["name"] in est["stages_s"]:
                s["est_s"] = est["stages_s"][s["name"]]
        self.job["estimate"] = est
        self.flush(force=True)

    def start(self, name: str) -> None:
        now = time.time()
        if self.cur is not None:
            self.cur.update(finished=now, fraction=1.0)
        self.cur = next(s for s in self.job["stages"] if s["name"] == name)
        self.cur.update(started=now, fraction=0.0)
        self.job.update(stage=name, stage_label=self.cur["label"])
        self.log(f"== {self.cur['label']}")
        self.flush(force=True)

    def update(self, fraction: float) -> None:
        if self.cur is not None:
            self.cur["fraction"] = max(0.0, min(1.0, float(fraction)))
        self.flush()

    def _compute(self) -> None:
        st, now = self.job["stages"], time.time()
        est = [s["est_s"] if s["est_s"] is not None else 1.0 for s in st]
        total = sum(est) or 1.0
        done_w = sum(e * (1.0 if s["finished"] else s["fraction"]) for s, e in zip(st, est))
        self.job["percent"] = round(100.0 * done_w / total, 1)
        fin = [(s["finished"] - s["started"], e) for s, e in zip(st, est) if s["finished"] and s["started"] and e >= 5]
        ratio = min(3.0, max(0.5, sum(a for a, _ in fin) / sum(e for _, e in fin))) if fin else 1.0
        rem = 0.0
        for s, e in zip(st, est):
            if s["finished"]:
                continue
            if s is self.cur and s["started"]:
                el, f = now - s["started"], s["fraction"]
                rem += el * (1 - f) / f if (f > 0.03 and el > 3) else max(e * ratio - el, 0.0)
            else:
                rem += e * ratio
        self.job["eta_s"] = round(rem) if self.job.get("estimate") else None
        self.job["updated"] = now

    def flush(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last < 1.0:
            return
        self._last = now
        self._compute()
        write_json(self.dir / "job.json", self.job)

    def finish(self, status: str, error: str | None = None, result: dict | None = None) -> None:
        if self.cur is not None and status == "done":
            self.cur.update(finished=time.time(), fraction=1.0)
        self.job.update(status=status, error=error, result=result, finished=time.time())
        self._compute()
        if status == "done":
            self.job.update(percent=100.0, eta_s=0, stage_label="done")
        self._last = 0
        write_json(self.dir / "job.json", self.job)


def ffprobe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                       capture_output=True, text=True, check=False)
    try:
        d = json.loads(r.stdout or "{}")
    except json.JSONDecodeError:
        d = {}
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), None)
    if r.returncode != 0 or v is None:
        raise ValueError("not a readable video (ffprobe found no video stream): " + (r.stderr or "").strip()[-300:])

    def rate(s):
        try:
            a, b = (s or "0/1").split("/")
            return float(a) / float(b) if float(b) else 0.0
        except ValueError:
            return 0.0
    fps = rate(v.get("avg_frame_rate")) or rate(v.get("r_frame_rate"))
    dur = float(v.get("duration") or d.get("format", {}).get("duration") or 0.0)
    if dur <= 0:
        raise ValueError("video has no duration")
    return {"codec": v.get("codec_name"), "width": int(v.get("width", 0)), "height": int(v.get("height", 0)), "fps": round(fps, 3),
                "duration_s": round(dur, 3), "container": d.get("format", {}).get("format_name")}


def transcode(src: Path, dst: Path, duration_s: float, max_seconds: float | None, fps: float, on_progress=None) -> None:
    """H.264 constant frame rate, no audio, at most MAX_WIDTH wide; optionally only the first `max_seconds`. Gives every later step
    (OpenCV seeks, frame counts, PnLCalib) one predictable input whatever the container was."""
    target = min(duration_s, max_seconds) if max_seconds else duration_s
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src)]
    if max_seconds:
        cmd += ["-t", f"{float(max_seconds):.3f}"]
    cmd += ["-map", "0:v:0", "-an", "-sn", "-dn", "-vf", f"scale='min({MAX_WIDTH},iw)':-2", "-vsync", "cfr"]
    if not (5 <= fps <= 61):
        cmd += ["-r", "25"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-progress", "pipe:1", "-nostats", str(dst)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
        for line in p.stdout:
            if line.startswith("out_time_ms=") and on_progress and target > 0:
                try:
                    on_progress(int(line.split("=")[1]) / 1e6 / target)  # ffmpeg 4.x: microseconds despite the name
                except ValueError:
                    pass
        err = p.stderr.read()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed: " + err.strip()[-400:])


def run_video(out: Path) -> Path | None:
    """The video a run was tracked on (needed to propagate a click calibration and to show clean frames)."""
    up = out / "upload.json"
    if up.exists():
        p = Path(read_json(up)["video"])
        return p if p.exists() else None
    if (out / "shot.mp4").exists():
        return out / "shot.mp4"
    try:
        src = Path(read_json(out / "tracks.json")["meta"]["source"])
    except (OSError, KeyError, ValueError):
        return None
    src = src if src.is_absolute() else ROOT / src
    return src if src.exists() else None


def _calibration_progress(P: Progress, n_keys: int, n_frames: int, stride: int):
    """Calibration has two sequential parts: keyframes through the networks, then camera motion over every processed frame."""
    n_proc = max((n_frames + stride - 1) // stride, 1)
    wk = COST["cal_load"] + n_keys * COST["cal_per_key"]
    wm = n_proc * COST["cal_per_frame"]

    def keys(done, total):
        P.update(wk * done / max(total, 1) / (wk + wm))

    def motion(idx):  # runs after all keyframes are back
        P.update((wk + wm * idx / max(n_frames, 1)) / (wk + wm))
    return keys, motion


def _config_path(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else ROOT / p


def run_process_job(job_dir: Path, output_root: Path, detector=None, calibrate=None) -> dict:
    from .calibration.auto import calibrate_video
    from .config import load_config
    from .pipeline import run as run_pipeline
    from .reproject import project_run, shot_coverage
    from .shots import classify_shot, detect_cuts
    from .video import probe
    from .viewer import build_viewer

    job_dir, output_root = Path(job_dir), Path(output_root)
    job = read_json(job_dir / "job.json")
    P = Progress(job_dir, job)
    opts, up = job["options"], job["upload"]
    stride = int(opts.get("stride") or 3)
    out = output_root / job["run"]
    calibrate = calibrate or calibrate_video
    try:
        P.start("probe")
        src = job_dir / up["stored_as"]
        info = ffprobe(src)
        P.log(f"source: {info}")
        dur = min(info["duration_s"], float(opts["max_seconds"])) if opts.get("max_seconds") else info["duration_s"]
        P.set_estimates(estimate(dur, info["fps"] or 25.0, stride))
        P.log(f"estimate: {P.job['estimate']['total_s'] / 60:.1f} min for {P.job['estimate']['processed_frames']} processed frames (CPU)")

        P.start("prepare")
        out.mkdir(parents=True, exist_ok=True)
        seg = out / "shot.mp4"
        transcode(src, seg, info["duration_s"], opts.get("max_seconds"), info["fps"], P.update)
        vi = probe(seg)
        P.set_estimates(estimate(vi.n_frames / vi.fps, vi.fps, stride))
        P.log(f"prepared {seg.name}: {vi.width}x{vi.height} {vi.fps:.2f} fps, {vi.n_frames} frames")

        cfg = load_config(_config_path(opts.get("config", DEFAULT_CONFIG)), {"output": {"out_dir": str(out)}, "video": {"stride": stride}})
        P.start("shots")
        if detector is None:
            from .detection import YoloDetector
            detector = YoloDetector(cfg.detection)
        cuts, fps, _n = detect_cuts(str(seg))
        shots = []
        for i, (s, e) in enumerate(cuts):
            shots.append(classify_shot(str(seg), s, e, detector=detector))
            P.update((i + 1) / len(cuts))
        write_json(out / "shots.json", {"shots": shots, "fps": fps})
        P.log(f"{len(shots)} shot(s), {sum(1 for s in shots if s['wide'])} wide")

        P.start("tracking")
        n_frames = max(vi.n_frames, 1)
        run_pipeline(seg, cfg, detector=detector, progress=lambda idx: P.update(idx / n_frames))

        P.start("calibration")
        cal_path, cal_error = out / "calibration.json", None
        kp, mp = _calibration_progress(P, P.job["estimate"]["keyframes"], n_frames, stride)
        try:
            d = calibrate(str(seg), cal_path, stride=stride, progress=mp, key_progress=kp)
            P.log(f"auto-calibration: {d['summary']}")
        except Exception as e:  # noqa: BLE001  the run must still complete (image-space tracking) when calibration is unavailable
            cal_error = f"{type(e).__name__}: {e}"[:400]
            P.log("auto-calibration failed, continuing uncalibrated: " + cal_error)
            cal_path = None

        P.start("projection")
        summary = project_run(out, cal_path, cfg.pitch.length_m, cfg.pitch.width_m, cfg.pitch.drop_outside_m, cfg.output.render_px_per_m,
                              ball_static_pitch=cfg.detection.ball_static_pitch)
        meta = read_json(out / "tracks.json")["meta"]
        cov = shot_coverage(shots, meta, (summary or {}).get("gate", 0.5))
        P.update(1.0)

        P.start("viewer")
        write_json(out / "upload.json", {"job": job["id"], "video": str(seg.resolve()), "source": str(src.resolve()), "stride": stride,
                                             "config": opts.get("config", DEFAULT_CONFIG), "display_name": up["display_name"], "created": job["created"]})
        title = f"Upload: {up['display_name']} ({time.strftime('%Y-%m-%d %H:%M', time.localtime(job['created']))})"
        notes = ("Local upload, local viewer only. " + (f"Auto-calibration: {round(100 * summary['calibrated_fraction'])} % of frames passed the gate."
                 if summary else "Auto-calibration unavailable: " + (cal_error or "")))
        build_viewer(out, title=title, notes=notes)
        write_shots_view(out, cov, summary, cal_error)
        need = [c for c in cov if c["needs_calibration"]]
        res = {"run": job["run"], "calibration": summary or None, "calibration_error": cal_error, "shots": len(cov), "shots_needing_calibration": len(need),
                   "frames": vi.n_frames, "processed_frames": meta["n_frames_processed"], "wall_s": round(time.time() - (job["started"] or job["created"]), 1)}
        P.log(f"done: {res}")
        P.finish("done", result=res)
        return res
    except Exception as e:
        traceback.print_exc()
        P.finish("failed", error=f"{type(e).__name__}: {e}"[:600])
        raise


def write_shots_view(out: Path, cov: list[dict], summary: dict | None, cal_error: str | None) -> None:
    write_json(out / "viewer" / "shots.json", {"shots": cov, "needs_calibration": any(c["needs_calibration"] for c in cov),
                                                   "calibration": summary or None, "calibration_error": cal_error})


def run_reproject_job(job_dir: Path, output_root: Path, calibrate=None) -> dict:
    from .calibration.auto import calibrate_video
    from .calibration.io import merge_calibrations, save
    from .config import load_config
    from .reproject import load_rows, processed_frame_ids, project_run, shot_coverage
    from .viewer import build_viewer

    job_dir, output_root = Path(job_dir), Path(output_root)
    job = read_json(job_dir / "job.json")
    P = Progress(job_dir, job)
    out = output_root / job["run"]
    calibrate = calibrate or calibrate_video
    try:
        _, meta = load_rows(out)
        ids = processed_frame_ids(meta)
        stride = max(int(meta["stride"]), 1)
        video = run_video(out)
        if video is None:
            raise ValueError("the run's video is missing")
        manual = read_json(out / "viewer" / "calibration_manual.json")["keyframes"]
        for k in manual:  # clicks are on a processed frame; snap defensively so propagation finds them
            k["frame"] = min(ids, key=lambda f: abs(f - int(k["frame"])))
        n = len(ids)
        P.set_estimates({"stages_s": {"calibration": n * COST["cal_per_frame"] + 2, "projection": n * COST["project_per_frame"] + 2,
                                           "viewer": n * 0.01 + 3}, "total_s": None, "processed_frames": n})
        P.start("calibration")
        P.log(f"{len(manual)} click keyframe(s) at frames {[k['frame'] for k in manual]}")
        man = calibrate(str(video), out / "calibration_manual_applied.json", stride=stride, max_frames=n, manual_keyframes=manual,
                        progress=lambda idx: P.update(idx / max(ids[-1], 1)))
        auto = out / "calibration.json"
        final = merge_calibrations(read_json(auto), man) if auto.exists() else man
        save(final, out / "calibration_final.json")
        P.log(f"manual: {man['summary']['calibrated_fraction']:.0%} of frames, merged: {final['summary']['calibrated_fraction']:.0%}")

        P.start("projection")
        drop, static_ball = None, False
        if (out / "upload.json").exists():
            ucfg = load_config(_config_path(read_json(out / "upload.json").get("config", DEFAULT_CONFIG)))
            drop, static_ball = ucfg.pitch.drop_outside_m, ucfg.detection.ball_static_pitch
        summary = project_run(out, out / "calibration_final.json", meta["pitch_length_m"], meta["pitch_width_m"], drop, ball_static_pitch=static_ball)
        meta = read_json(out / "tracks.json")["meta"]
        if (out / "shots.json").exists():
            prev = read_json(out / "viewer" / "shots.json") if (out / "viewer" / "shots.json").exists() else {}
            write_shots_view(out, shot_coverage(read_json(out / "shots.json")["shots"], meta, summary.get("gate", 0.5)), summary,
                             prev.get("calibration_error"))

        P.start("viewer")
        w = read_json(out / "viewer" / "wall.json")
        build_viewer(out, title=w.get("title", job["run"]), attribution=w.get("attribution", ""), notes=w.get("notes", ""),
                     synthetic=bool(w.get("synthetic")), reencode_overlay=False)
        res = {"run": job["run"], "calibration": summary, "manual_keyframes": len(manual)}
        P.finish("done", result=res)
        return res
    except Exception as e:
        traceback.print_exc()
        P.finish("failed", error=f"{type(e).__name__}: {e}"[:600])
        raise


def run_job(job_dir: str | Path, output_root: str | Path = "output") -> int:
    job = read_json(Path(job_dir) / "job.json")
    fn = run_process_job if job["kind"] == "process" else run_reproject_job
    try:
        fn(Path(job_dir), Path(output_root))
    except Exception:  # noqa: BLE001  already recorded in job.json
        return 1
    return 0
