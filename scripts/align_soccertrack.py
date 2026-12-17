"""Find which GSR frames the 4-minute mot clip covers (mot frame 0 == GSR frame g0)."""
import sys, numpy as np
sys.path.insert(0, ".")
from footballvision.soccertrack import load_mot
match, half = sys.argv[1], sys.argv[2]
z = np.load(f"data/soccertrack/gsr_{match}_{half}.npz"); a = {k: z[k] for k in z.files}
mot = load_mot(f"data/soccertrack/mot/{match}.txt")
def iou(A, B):
    ix = np.clip(np.minimum(A[:, None, 0] + A[:, None, 2], B[None, :, 0] + B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(A[:, None, 1] + A[:, None, 3], B[None, :, 1] + B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    I = ix * iy; return I / (A[:, None, 2] * A[:, None, 3] + B[None, :, 2] * B[None, :, 3] - I)
order = np.argsort(a["frame"], kind="stable"); fs = a["frame"][order]; box = a["box"][order]
nmax = int(fs.max()); starts = np.searchsorted(fs, np.arange(1, nmax + 2))
m0 = mot[0][:, 1:5]; best = []
for g in range(1, nmax + 1):
    B = box[starts[g - 1]:starts[g]]
    if len(B): best.append((int((iou(m0, B).max(axis=1) > 0.5).sum()), g))
best.sort(reverse=True); print("top candidates", best[:5])
g = best[0][1]
for f in (0, 100, 1000, 3000, 5999):
    B = box[starts[g + f - 1]:starts[g + f]]
    print("mot", f, "-> gsr", g + f, "matched", int((iou(mot[f][:, 1:5], B).max(axis=1) > 0.5).sum()), "/", len(mot[f]), "gt objs", len(B))
