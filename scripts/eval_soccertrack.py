"""Evaluate our pipeline against SoccerTrack v2 ground truth (match 118575 mot clip).

    python scripts/eval_soccertrack.py [match]        # needs output/soccertrack_<match>/ from scripts/run_soccertrack.py

Ground truth used:
  * mot/<match>.txt  proper player boxes (22 players, no referees, no ball) -> detection and MOT metrics (IoU 0.5)
  * gsr/<half>.json  pitch positions, roles, team sides, jersey numbers (its bbox_image boxes are NOT person boxes:
                     w/h ratios differ from mot by 1.3-1.6x, so they are not used for IoU)
  * ball/*.npz       reconstructed ball track (anchored at events, linearly interpolated between them)
The clip is aligned to GSR by pitch positions (scripts/align_soccertrack_pitch.py).
"""
import csv, json, sys, time
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np
from footballvision.evaluation import best_permutation_accuracy, iou_matrix, match, match_iou, summarise
from footballvision.soccertrack import FisheyeHomography, centre_to_topleft, load_mot

match_id = sys.argv[1] if len(sys.argv) > 1 else "118575"
HALF, G0_GUESS, STRIDE, FPS = "1st", 5994, 5, 25
out = Path(f"output/soccertrack_{match_id}")
fh = FisheyeHomography(f"data/soccertrack/raw/{match_id}", match_id)
mot = load_mot(f"data/soccertrack/mot/{match_id}.txt")
z = np.load(f"data/soccertrack/gsr_{match_id}_{HALF}.npz"); G = {k: z[k] for k in z.files}
order = np.argsort(G["frame"], kind="stable"); G = {k: v[order] for k, v in G.items()}
starts = np.searchsorted(G["frame"], np.arange(1, int(G["frame"].max()) + 2))
def gt_at(g):
    sl = slice(starts[g - 1], starts[g])
    return {k: v[sl] for k, v in G.items()} | {"pitch_tl": centre_to_topleft(G["pitch"][sl])}

rows = list(csv.DictReader(open(out / "tracks.csv")))
fnum = lambda r, k: float(r[k]) if r[k] not in ("", None) else float("nan")  # noqa: E731
by_f = {}
for r in rows:
    by_f.setdefault(int(r["frame"]), []).append(r)
frames = sorted({int(r["frame"]) for r in rows} | set(range(0, 6000, STRIDE)))
frames = [f for f in range(0, 6000, STRIDE)]

# ---- frame offset: pick g0 minimising pitch assignment cost of mot feet vs GSR players over sample frames
def foot_pitch(m):
    return fh.to_pitch(np.stack([m[:, 1] + m[:, 3] / 2, m[:, 2] + m[:, 4]], 1))
def assign_cost(f, g):
    P = foot_pitch(mot[f]); d = gt_at(g); Pg = d["pitch_tl"][d["role"] <= 1]
    c = np.linalg.norm(P[:, None] - Pg[None], axis=2); r, cc = np.unique(np.argmin(c, axis=0), return_counts=True)[0], None
    from scipy.optimize import linear_sum_assignment
    a, b = linear_sum_assignment(c); return c[a, b].mean()
offs = {g0: np.mean([assign_cost(f, g0 + f) for f in range(0, 6000, 600)]) for g0 in range(G0_GUESS - 40, G0_GUESS + 41)}
g0 = min(offs, key=offs.get)
print(f"alignment: mot frame 0 == GSR frame {g0} (mean assignment distance {offs[g0]:.2f} m)")

# ---- link mot ids -> GSR tracks by voting (per-frame Hungarian on pitch distance, over the whole clip). Attributes
# (team, role, jersey) then come from the link, so team/role scoring does not depend on a per-frame 4 m pitch gate.
from collections import Counter
votes = {}
for f in range(0, 6000, 25):
    d = gt_at(g0 + f); m = mot[f]; Pm = foot_pitch(m); idx = np.where(d["role"] <= 1)[0]
    if len(idx) == 0: continue
    for i, j in match(np.linalg.norm(Pm[:, None] - d["pitch_tl"][idx][None], axis=2), 3.0):
        votes.setdefault(int(m[i, 0]), Counter())[int(d["track"][idx][j])] += 1
link = {mid: c.most_common(1)[0][0] for mid, c in votes.items()}
print("mot->gsr links:", len(link), "of 22; vote purity", round(float(np.mean([c.most_common(1)[0][1] / sum(c.values()) for c in votes.values()])), 2))
det = dict(tp=0, fp=0, fn=0, ignored=0, tp_meas=0, fp_meas=0)
pitch_err, floor_err = [], []
team_pairs, team_by_track = [], {}
role_cnt = dict(referee=[0, 0], goalkeeper=[0, 0], player=[0, 0])  # [flagged -2, total]
ref_total = ref_found = 0
import motmetrics as mm
acc = mm.MOTAccumulator(auto_id=False)
ball_err, ball_frames, ball_gt_frames = [], 0, 0
ball = np.load(f"data/soccertrack/ball/{match_id}_{HALF}_ball.npz", allow_pickle=True)
bidx = {int(fr): i for i, fr in enumerate(ball["frame"])}
for f in frames:
    g = g0 + f; d = gt_at(g)
    objs = [r for r in by_f.get(f, []) if r["cls"] == "player"]
    P = np.array([[fnum(r, "x1"), fnum(r, "y1"), fnum(r, "x2"), fnum(r, "y2")] for r in objs]).reshape(-1, 4)
    interp = np.array([int(r["interp"] or 0) for r in objs], bool)
    ppitch = np.array([[fnum(r, "pitch_x"), fnum(r, "pitch_y")] for r in objs]).reshape(-1, 2)
    Gb = mot[f][:, 1:5].copy(); Gb[:, 2:] += Gb[:, :2]; gid = mot[f][:, 0].astype(int)
    # referees / others are real people absent from mot: detections sitting on one are ignored, not false positives
    ign = np.zeros(len(objs), bool)
    refs = d["pitch_tl"][d["role"] >= 2]
    pairs = match_iou(P, Gb, 0.5); matched = {i for i, _ in pairs}
    if len(refs) and len(objs):
        dist = np.linalg.norm(ppitch[:, None] - refs[None], axis=2)
        ign = (dist.min(axis=1) <= 3.0) & ~np.isin(np.arange(len(objs)), list(matched))
    tp = len(pairs); fn = len(Gb) - tp; fp = int((~np.isin(np.arange(len(objs)), list(matched)) & ~ign).sum())
    det["tp"] += tp; det["fn"] += fn; det["fp"] += fp; det["ignored"] += int(ign.sum())
    mpairs = [(i, j) for i, j in pairs if not interp[i]]; det["tp_meas"] += len(mpairs)
    det["fp_meas"] += int((~np.isin(np.arange(len(objs)), list(matched)) & ~ign & ~interp).sum())
    # MOT accumulator (ignored detections removed)
    keep = ~ign
    hyp_ids = [int(objs[i]["track_id"]) for i in np.where(keep)[0]]
    dm = 1.0 - iou_matrix(Gb, P[keep]); dm[dm > 0.5] = np.nan
    acc.update(gid.tolist(), hyp_ids, dm.tolist() if dm.size else np.empty((len(gid), len(hyp_ids))).tolist(), frameid=f)
    # pitch / team / role: TP pairs (IoU match to a mot box) -> linked GSR track at this frame
    gsr_by_track = {int(t): k for k, t in enumerate(d["track"])}
    for i, jm in pairs:
        gk = gsr_by_track.get(link.get(int(gid[jm])))
        if gk is None: continue
        role = int(d["role"][gk]); t = int(objs[i]["team"]); name = {0: "player", 1: "goalkeeper"}.get(role)
        role_cnt[name][1] += 1; role_cnt[name][0] += int(t == -2)
        if int(d["team"][gk]) >= 0:
            team_pairs.append((t, int(d["team"][gk]))); team_by_track.setdefault(int(objs[i]["track_id"]), []).append((t, int(d["team"][gk])))
        if not np.isnan(ppitch[i]).any():
            pitch_err.append(float(np.linalg.norm(ppitch[i] - d["pitch_tl"][gk])))
    refs = d["pitch_tl"][d["role"] >= 2]  # (this dataset half has no referee annotations: see note in the report)
    # calibration floor: mot-box foot mapped through the dataset calibration vs the linked GSR position
    Pm = foot_pitch(mot[f])
    for k, mid in enumerate(gid):
        gk = gsr_by_track.get(link.get(int(mid)))
        if gk is not None: floor_err.append(float(np.linalg.norm(Pm[k] - d["pitch_tl"][gk])))
    # referee recall: a detection within 3 m of each GT referee
    if len(refs):
        ref_total += len(refs)
        if len(objs):
            ref_found += int((np.linalg.norm(ppitch[:, None] - refs[None], axis=2).min(axis=0) <= 3.0).sum())
    # ball
    bi = bidx.get(g)
    if bi is not None and not np.isnan(ball["x"][bi]):
        ball_gt_frames += 1
        bpos = centre_to_topleft(np.array([[ball["x"][bi], ball["y"][bi]]]))[0]
        bb = [r for r in by_f.get(f, []) if r["cls"] == "ball" and r["interp"] in ("0", "")]
        if bb:
            ball_frames += 1; ball_err.append(np.hypot(fnum(bb[0], "pitch_x") - bpos[0], fnum(bb[0], "pitch_y") - bpos[1]))

mh = mm.metrics.create()
s = mh.compute(acc, metrics=["mota", "motp", "idf1", "idp", "idr", "num_switches", "num_fragmentations", "mostly_tracked", "mostly_lost", "num_objects", "num_false_positives", "num_misses"], name="ours").iloc[0]
# team accuracy per detection and per track (track majority)
acc_det, mapping = best_permutation_accuracy(team_pairs)
trk = [(max(set(t for t, _ in v), key=[t for t, _ in v].count), max(set(g for _, g in v), key=[g for _, g in v].count)) for v in team_by_track.values() if len(v) >= 5]
acc_trk, _ = best_permutation_accuracy(trk)
n_gt = det["tp"] + det["fn"]
minutes = len(frames) * STRIDE / FPS / 60
res = dict(
    match=match_id, clip_minutes=round(minutes, 2), processed_frames=len(frames), stride=STRIDE, gsr_frame_offset=g0,
    meta={k: v for k, v in json.load(open(out / "tracks.json"))["meta"].items() if k in ("process_wall_s", "timing_s", "n_frames_processed", "ball_coverage")},
    detection_iou50=dict(recall=round(det["tp"] / n_gt, 4), precision=round(det["tp"] / max(det["tp"] + det["fp"], 1), 4), tp=det["tp"], fp=det["fp"], fn=det["fn"],
                         ignored_on_referees=det["ignored"], recall_measured_only=round(det["tp_meas"] / n_gt, 4),
                         precision_measured_only=round(det["tp_meas"] / max(det["tp_meas"] + det["fp_meas"], 1), 4),
                         note="GT = 22 players per frame (mot). Detections on referees are ignored; interpolated gap-fill rows count as detections in the main numbers."),
    mot={k: (round(float(s[k]), 4) if k in ("mota", "motp", "idf1", "idp", "idr") else int(s[k])) for k in s.index},
    id_switches_per_player_per_5min=round(float(s["num_switches"]) / 22 / (minutes / 5), 2),
    pitch_position_error_m=summarise(pitch_err), calibration_floor_error_m=summarise(floor_err),
    team_accuracy=dict(per_detection=round(acc_det, 4), per_track=round(acc_trk, 4), n_detections=len(team_pairs), n_tracks=len(trk), mapping_ours_to_gt=mapping),
    role_identification=dict(
                             referee_note="GSR for this match half contains only players and goalkeepers (no referee records), so referee identification cannot be scored",
                             goalkeeper_flagged_other=round(role_cnt["goalkeeper"][0] / max(role_cnt["goalkeeper"][1], 1), 3), goalkeeper_n=role_cnt["goalkeeper"][1],
                             outfield_wrongly_flagged_other=round(role_cnt["player"][0] / max(role_cnt["player"][1], 1), 3), outfield_n=role_cnt["player"][1]),
    ball=dict(gt_frames=ball_gt_frames, our_measured_frames=ball_frames, coverage_of_gt_frames=round(ball_frames / max(ball_gt_frames, 1), 3),
              error_m=summarise(ball_err),
              note="GT ball is a reconstruction anchored at events and interpolated in straight lines (dataset README), so ball error is only indicative."),
    jersey_numbers="not attempted (always n/a); GT has jersey numbers for players in the GSR files",
    hota="not computed: the dataset's gs_hota.py evaluates pitch space only through the SoccerNet GS scorer on whole 2.7 GB halves; MOTA/IDF1 (motmetrics) reported instead",
)
Path("output/soccertrack_eval.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
