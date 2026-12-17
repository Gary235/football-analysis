"""SoccerTrack v2 (CC BY 4.0) evaluation of our tracks against the mot ground truth, for ANY match with a mot clip.

    from footballvision.st_eval import STMatch, evaluate
    M = STMatch("118575"); res = evaluate(rows, M, frames=range(0, 6000, 5))

Ground truth:
  * mot/<match>.txt  22 player boxes per frame (no referees, no ball) -> detection (IoU 0.5) and MOT metrics (motmetrics: MOTA, IDF1, switches)
  * gsr npz          pitch positions/teams, used to ALIGN the 4-minute clip to its half and for team accuracy
  * ball npz         reconstructed ball track (anchored at annotated events, straight lines in between), so ball scores use frames
                     within +-2 frames of an event ("anchored") as the reliable reference; all-frame numbers are indicative only
Same metric definitions as the original scripts/eval_soccertrack.py (detections on referees are ignored, gap-fill rows count).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .evaluation import best_permutation_accuracy, iou_matrix, match, match_iou
from .soccertrack import FisheyeHomography, centre_to_topleft, load_mot

ROOT = Path("data/soccertrack")
BALL_R_M = 3.0      # a ball detection within 3 m of the GT counts (GT is a reconstruction; 3 m ~ 15-40 px on this panorama)
ANCHOR_FRAMES = 2   # GT ball frames within +-2 frames of an annotated event


def _f(v) -> float:
    if v is None or v == "":
        return float("nan")
    return float(v)


class STMatch:
    def __init__(self, match_id: str):
        self.id = match_id
        self.mot = load_mot(ROOT / "mot" / f"{match_id}.txt")
        self.n = max(self.mot) + 1
        self.fh = FisheyeHomography(ROOT / "raw" / match_id, match_id)
        self.half, self.g0 = self._align()
        z = np.load(ROOT / f"gsr_{match_id}_{self.half}.npz")
        G = {k: z[k] for k in z.files}
        o = np.argsort(G["frame"], kind="stable")
        self.G = {k: v[o] for k, v in G.items()}
        self.starts = np.searchsorted(self.G["frame"], np.arange(1, int(self.G["frame"].max()) + 2))
        b = np.load(ROOT / "ball" / f"{match_id}_{self.half}_ball.npz")
        self.ball = {int(fr): (float(x), float(y)) for fr, x, y in zip(b["frame"], b["x"], b["y"]) if not (np.isnan(x) or np.isnan(y))}
        ev = json.loads((ROOT / "bas" / match_id / f"{match_id}_12_class_events.json").read_text())["actions"]
        hnum = "1" if self.half == "1st" else "2"
        self.events = np.array(sorted(int(e["frame"]) for e in ev if str(e.get("gameTime", "")).startswith(hnum)))

    # ---- alignment of mot frame 0 to a GSR frame (cached: the coarse search over a whole half takes about a minute)
    def _align(self) -> tuple[str, int]:
        cache = ROOT / f"align_{self.id}.json"
        if cache.exists():
            d = json.loads(cache.read_text())
            return d["half"], int(d["g0"])
        from scipy.optimize import linear_sum_assignment
        best = None
        for half in ("1st", "2nd"):
            p = ROOT / f"gsr_{self.id}_{half}.npz"
            if not p.exists():
                continue
            z = np.load(p); fs = z["frame"]; o = np.argsort(fs, kind="stable"); fs = fs[o]
            pitch = centre_to_topleft(z["pitch"][o]); role = z["role"][o]
            st = np.searchsorted(fs, np.arange(1, int(fs.max()) + 2))

            def cost(f, g, st=st, pitch=pitch, role=role):
                P = self.foot_pitch(self.mot[f]); sl = slice(st[g - 1], st[g]); Gp = pitch[sl][role[sl] <= 1]
                if len(Gp) < 10:
                    return 1e9
                C = np.linalg.norm(P[:, None] - Gp[None], axis=2); r, c = linear_sum_assignment(C)
                return float(C[r, c].mean())
            coarse = min((cost(0, g), g) for g in range(1, int(fs.max()) - self.n, 25))
            fine = min((np.mean([cost(f, g + f) for f in (0, 1500, 3000, 4500)]), g) for g in range(max(1, coarse[1] - 30), coarse[1] + 31))
            if best is None or fine[0] < best[0]:
                best = (fine[0], half, fine[1])
        if best is None:
            raise FileNotFoundError(f"no gsr_{self.id}_<half>.npz: convert the GSR json first (soccertrack.gsr_to_arrays)")
        cache.write_text(json.dumps({"half": best[1], "g0": best[2], "mean_assignment_m": round(best[0], 3)}))
        return best[1], best[2]

    def foot_pitch(self, m: np.ndarray) -> np.ndarray:
        return self.fh.to_pitch(np.stack([m[:, 1] + m[:, 3] / 2, m[:, 2] + m[:, 4]], 1))

    def gsr(self, f: int) -> dict:
        g = self.g0 + f
        sl = slice(self.starts[g - 1], self.starts[g])
        return {k: v[sl] for k, v in self.G.items()} | {"pitch_tl": centre_to_topleft(self.G["pitch"][sl])}

    def ball_gt(self, f: int):
        b = self.ball.get(self.g0 + f)
        return None if b is None else centre_to_topleft(np.array([b]))[0]

    def anchored(self, f: int) -> bool:
        if not len(self.events):
            return False
        g = self.g0 + f
        k = np.searchsorted(self.events, g)
        return any(0 <= i < len(self.events) and abs(int(self.events[i]) - g) <= ANCHOR_FRAMES for i in (k - 1, k))


def _rows_by_frame(rows):
    by = {}
    for r in rows:
        by.setdefault(int(r["frame"]), []).append(r)
    return by


def evaluate(rows: list[dict], M: STMatch, frames, edge_px: int = 60) -> dict:
    """rows: tracks.csv-style dicts (strings or numbers). frames: clip frame ids to score (e.g. range(0, 6000, 5) or a held-out slice)."""
    import motmetrics as mm
    frames = [f for f in frames if f in M.mot]
    by_f = _rows_by_frame(rows)
    acc = mm.MOTAccumulator(auto_id=False)
    det = {"tp": 0, "fp": 0, "fn": 0, "ignored": 0}
    # link mot ids -> GSR tracks (team scoring), as in the original evaluation
    votes = {}
    for f in frames[::5]:
        d = M.gsr(f); m = M.mot[f]; idx = np.where(d["role"] <= 1)[0]
        if len(idx):
            for i, j in match(np.linalg.norm(M.foot_pitch(m)[:, None] - d["pitch_tl"][idx][None], axis=2), 3.0):
                votes.setdefault(int(m[i, 0]), Counter())[int(d["track"][idx][j])] += 1
    link = {mid: c.most_common(1)[0][0] for mid, c in votes.items()}
    team_pairs, team_by_track = [], {}
    crowd_of, edge_of = {}, {}
    W = 4096
    for f in frames:
        d = M.gsr(f)
        objs = [r for r in by_f.get(f, []) if r["cls"] == "player"]
        P = np.array([[_f(r["x1"]), _f(r["y1"]), _f(r["x2"]), _f(r["y2"])] for r in objs]).reshape(-1, 4)
        pp = np.array([[_f(r["pitch_x"]), _f(r["pitch_y"])] for r in objs]).reshape(-1, 2)
        Gb = M.mot[f][:, 1:5].copy(); Gb[:, 2:] += Gb[:, :2]; gid = M.mot[f][:, 0].astype(int)
        pairs = match_iou(P, Gb, 0.5); matched = {i for i, _ in pairs}
        refs = d["pitch_tl"][d["role"] >= 2]
        ign = np.zeros(len(objs), bool)
        if len(refs) and len(objs):
            ign = (np.linalg.norm(pp[:, None] - refs[None], axis=2).min(axis=1) <= 3.0) & ~np.isin(np.arange(len(objs)), list(matched))
        tp = len(pairs)
        det["tp"] += tp; det["fn"] += len(Gb) - tp; det["ignored"] += int(ign.sum())
        det["fp"] += int((~np.isin(np.arange(len(objs)), list(matched)) & ~ign).sum())
        keep = ~ign
        dm = 1.0 - iou_matrix(Gb, P[keep]); dm[dm > 0.5] = np.nan
        acc.update(gid.tolist(), [int(objs[i]["track_id"]) for i in np.where(keep)[0]],
                   dm.tolist() if dm.size else np.empty((len(gid), int(keep.sum()))).tolist(), frameid=f)
        # context for the switch breakdown: nearest other GT player (pitch m) and frame-edge proximity
        gp = M.foot_pitch(M.mot[f])
        dd = np.linalg.norm(gp[:, None] - gp[None], axis=2); np.fill_diagonal(dd, 1e9)
        for k, oid in enumerate(gid):
            crowd_of[(f, int(oid))] = float(dd[k].min())
            edge_of[(f, int(oid))] = bool(Gb[k, 0] < edge_px or Gb[k, 2] > W - edge_px)
        gsr_by_track = {int(t): k for k, t in enumerate(d["track"])}
        for i, jm in pairs:
            gk = gsr_by_track.get(link.get(int(gid[jm])))
            if gk is not None and int(d["team"][gk]) >= 0:
                t = int(_f(objs[i]["team"])); team_pairs.append((t, int(d["team"][gk])))
                team_by_track.setdefault(int(objs[i]["track_id"]), []).append((t, int(d["team"][gk])))
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["mota", "motp", "idf1", "idp", "idr", "num_switches", "num_fragmentations", "mostly_tracked",
                                 "mostly_lost", "num_objects", "num_false_positives", "num_misses", "num_unique_objects"], name="x").iloc[0]
    # ---- where do ID switches happen?
    ev = acc.mot_events.reset_index()
    sw = ev[ev["Type"] == "SWITCH"]
    missed = set(zip(ev[ev["Type"] == "MISS"]["FrameId"], ev[ev["Type"] == "MISS"]["OId"]))
    fpos = {f: i for i, f in enumerate(frames)}
    cats = Counter()
    for fr, oid in zip(sw["FrameId"], sw["OId"]):
        i = fpos[int(fr)]
        prev_missed = any((frames[j], oid) in missed for j in range(max(0, i - 3), i))
        if prev_missed:
            cats["after_detection_gap"] += 1
        elif crowd_of.get((int(fr), int(oid)), 9) < 2.0:
            cats["crowding_lt_2m"] += 1
        elif edge_of.get((int(fr), int(oid))):
            cats["frame_edge"] += 1
        else:
            cats["other"] += 1
    acc_det, _ = best_permutation_accuracy(team_pairs)
    trk = [(Counter(t for t, _ in v).most_common(1)[0][0], Counter(g for _, g in v).most_common(1)[0][0]) for v in team_by_track.values() if len(v) >= 5]
    acc_trk, _ = best_permutation_accuracy(trk)
    n_gt = det["tp"] + det["fn"]
    minutes = len(frames) * (frames[1] - frames[0] if len(frames) > 1 else 1) / 25 / 60
    ntr = len({int(r["track_id"]) for r in rows if r["cls"] == "player" and int(r["frame"]) in fpos})
    res = {"match": M.id, "half": M.half, "gsr_offset": M.g0, "frames": len(frames), "minutes": round(minutes, 2),
               "mota": round(float(s["mota"]), 4), "idf1": round(float(s["idf1"]), 4), "idp": round(float(s["idp"]), 4), "idr": round(float(s["idr"]), 4),
               "id_switches": int(s["num_switches"]), "fragmentations": int(s["num_fragmentations"]), "mostly_tracked": int(s["mostly_tracked"]),
               "tracks": ntr, "gt_ids": int(s["num_unique_objects"]),
               "det_recall": round(det["tp"] / max(n_gt, 1), 4), "det_precision": round(det["tp"] / max(det["tp"] + det["fp"], 1), 4),
               "switch_causes": dict(cats), "team_acc_det": round(acc_det, 4), "team_acc_track": round(acc_trk, 4)}
    res["ball"] = ball_metrics(rows, M, frames)
    return res


def ball_metrics(rows: list[dict], M: STMatch, frames) -> dict:
    """Ball within BALL_R_M of the reconstructed GT. 'anchored' = GT frames within +-2 frames of an annotated event (reliable GT).
    recall = hits / GT frames; precision = hits / frames where we report a ball (on the same frame set)."""
    by_f = _rows_by_frame(rows)
    out = {}
    for kind in ("measured", "all"):
        for subset in ("anchored", "all_gt"):
            gt_n = pred_n = hit = 0
            for f in frames:
                g = M.ball_gt(f)
                if g is None or (subset == "anchored" and not M.anchored(f)):
                    continue
                gt_n += 1
                bb = [r for r in by_f.get(f, []) if r["cls"] == "ball" and (kind == "all" or int(_f(r["interp"]) if r["interp"] not in ("", None) else 0) == 0)]
                bb = [r for r in bb if not np.isnan(_f(r["pitch_x"]))]
                if bb:
                    pred_n += 1
                    hit += int(np.hypot(_f(bb[0]["pitch_x"]) - g[0], _f(bb[0]["pitch_y"]) - g[1]) <= BALL_R_M)
            out[f"{kind}_{subset}"] = {"gt_frames": gt_n, "recall": round(hit / max(gt_n, 1), 3), "precision": round(hit / max(pred_n, 1), 3), "reported": pred_n}
    n = len(frames)
    out["frames_with_ball_pct"] = round(100 * len({f for f in frames for r in by_f.get(f, []) if r["cls"] == "ball"}) / max(n, 1), 1)
    return out
