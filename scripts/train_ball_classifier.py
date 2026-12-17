"""Train the ball-candidate classifier on a SoccerTrack v2 TRAINING-split clip only (default 118575; the held-out evaluation clip is never used).

    python scripts/train_ball_classifier.py [MATCH] [--out weights/ball_clf_soccertrack.joblib]

Candidates: motion blobs (footballvision.ballmotion) at stride 5 from 5 different frame offsets (more samples, same dynamics as the pipeline)
plus the COCO detector's ball boxes (offset 0, from the st_cache). Labels from the dataset's ball track, which is a reconstruction anchored at
events: positive if the candidate centre maps within 1.5 m of it, negative beyond 6 m, ignored in between. Validation: the last minute of the clip
is held back first (reported), then the final model is fit on everything. Model: sklearn HistGradientBoostingClassifier (BSD-3).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from footballvision.ballmotion import MotionBallProposer
from footballvision.balltrack import FEATURES, candidate_features
from footballvision.st_eval import STMatch

ap = argparse.ArgumentParser()
ap.add_argument("match", nargs="?", default="118575"); ap.add_argument("--out", default="weights/ball_clf_soccertrack.joblib")
ap.add_argument("--offsets", default="0,1,2,3,4")
a = ap.parse_args()
M = STMatch(a.match)
cache = pickle.loads(Path(f"output/st_cache/{a.match}_coco_s5.pkl").read_bytes())
persons = {f: p[p[:, 4] >= 0.25, :4] for f, p in zip(cache["frames"], cache["persons"])}
coco = dict(zip(cache["frames"], cache["balls"]))
X, y, T = [], [], []


def label(f, cands):
    g = M.ball_gt(f)
    if g is None or not len(cands):
        return None
    d = np.linalg.norm(M.fh.to_pitch(np.c_[(cands[:, 0] + cands[:, 2]) / 2, (cands[:, 1] + cands[:, 3]) / 2]) - g, axis=1)
    lab = np.full(len(cands), -1); lab[d <= 1.5] = 1; lab[d >= 6.0] = 0
    return lab


for off in [int(v) for v in a.offsets.split(",")]:
    cap = cv2.VideoCapture(f"data/soccertrack/mot/clips/{a.match}.mp4"); prop = MotionBallProposer(); i = 0
    while cap.grab():
        if i % 5 == off:
            _, fr = cap.retrieve(); P = persons.get(i - off)
            for is_motion, cands in ((True, prop(fr, P)), (False, coco.get(i) if off == 0 else None)):
                if cands is None or not len(cands):
                    continue
                lab = label(i, cands)
                if lab is None:
                    continue
                F = candidate_features(fr, cands, P, is_motion)
                m = lab >= 0
                X.append(F[m]); y.append(lab[m]); T.append(np.full(m.sum(), i))
        i += 1
    print("offset", off, "samples so far", sum(len(v) for v in y), "positives", int(sum(v.sum() for v in y)), flush=True)
X, y, T = np.concatenate(X), np.concatenate(y), np.concatenate(T)
val = T >= M.n - 25 * 60  # last minute held back for validation
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, class_weight="balanced", random_state=0)
clf.fit(X[~val], y[~val])
pv = clf.predict_proba(X[val])[:, 1]
rep = {"samples": len(y), "positives": int(y.sum()), "val_samples": int(val.sum()), "val_positives": int(y[val].sum()),
       "val_auc": round(float(roc_auc_score(y[val], pv)), 4), "val_ap": round(float(average_precision_score(y[val], pv)), 4)}
print(json.dumps(rep))
clf.fit(X, y)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
joblib.dump({"model": clf, "features": FEATURES, "trained_on": f"SoccerTrack v2 match {a.match} (train split), mot clip", "report": rep}, a.out)
print("wrote", a.out)
