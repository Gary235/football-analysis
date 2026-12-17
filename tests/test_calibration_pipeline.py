"""The quality gate end to end: low-confidence frames must yield NO pitch positions (n/a), never wrong ones."""
import csv
import json
import math

from footballvision.config import Config
from footballvision.pipeline import run

from test_pipeline import H_TRUE, N, FakeDetector, make_video


def test_gated_frames_have_no_pitch_coordinates(tmp_path):
    vid = tmp_path / "v.mp4"; make_video(vid)
    frames = [dict(frame=f, conf=0.9 if f < 10 else 0.2, H_pitch2img=H_TRUE.ravel().tolist(), src="prop") for f in range(N)]
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(dict(version=1, width=640, height=360, fps=25.0, stride=1, frames=frames, keyframes=[])))
    cfg = Config(); cfg.output.out_dir = str(tmp_path / "out"); cfg.output.render_overlay = False; cfg.teams.warmup_samples = 8
    cfg.pitch.auto_calibration = str(cal)
    out = run(vid, cfg, detector=FakeDetector())
    rows = list(csv.DictReader(open(out["csv"])))
    players = [r for r in rows if r["cls"] == "player"]
    good = [r for r in players if int(r["frame"]) < 10]; gated = [r for r in players if int(r["frame"]) >= 10]
    assert good and gated
    assert all(r["pitch_x"] != "" for r in good) and all(r["pitch_x"] == "" for r in gated)  # n/a, not a wrong number
    meta = json.loads(open(out["json"]).read())["meta"]
    assert meta["calibrated"] and len(meta["calibration_frames"]) == N
    assert [c[1] is None for c in meta["calibration_frames"]] == [False] * 10 + [True] * (N - 10)
    assert abs(meta["calibration_summary"]["calibrated_fraction"] - 10 / N) < 1e-9
