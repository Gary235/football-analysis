"""Track export: CSV and JSON."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

COLUMNS = [
    "frame", "time_s", "track_id", "cls", "team",
    "x_px", "y_px", "pitch_x", "pitch_y", "conf",
    "x1", "y1", "x2", "y2", "interp",
]


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def write_csv(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if _clean(r.get(k)) is None else r.get(k)) for k in COLUMNS})


def write_json(rows: list[dict], meta: dict, path: str | Path) -> None:
    """Frame-oriented JSON: {"meta": ..., "frames": [{"frame": i, "objects": [...]}]}."""
    frames: dict[int, list[dict]] = {}
    for r in rows:
        frames.setdefault(r["frame"], []).append({k: _clean(r.get(k)) for k in COLUMNS if k != "frame"})
    payload = {"meta": meta, "frames": [{"frame": f, "objects": objs} for f, objs in sorted(frames.items())]}
    Path(path).write_text(json.dumps(payload))
