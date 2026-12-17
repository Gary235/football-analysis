"""Align the mot clip to GSR by PITCH positions (robust to bbox pixel-space differences)."""
import sys, numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, ".")
from footballvision.soccertrack import FisheyeHomography, load_mot, centre_to_topleft
match, half = sys.argv[1], sys.argv[2]
z = np.load(f"data/soccertrack/gsr_{match}_{half}.npz"); a = {k: z[k] for k in z.files}
fh = FisheyeHomography(f"data/soccertrack/raw/{match}", match); mot = load_mot(f"data/soccertrack/mot/{match}.txt")
order = np.argsort(a["frame"], kind="stable"); fs = a["frame"][order]; pitch = centre_to_topleft(a["pitch"][order]); role = a["role"][order]
nmax = int(fs.max()); starts = np.searchsorted(fs, np.arange(1, nmax + 2))
def cost(f, g):
    m = mot[f]; foot = np.stack([m[:, 1] + m[:, 3] / 2, m[:, 2] + m[:, 4]], 1); P = fh.to_pitch(foot)
    sl = slice(starts[g - 1], starts[g]); G = pitch[sl][role[sl] <= 1]
    if len(G) < 10: return 1e9
    C = np.linalg.norm(P[:, None] - G[None], axis=2); r, c = linear_sum_assignment(C); return C[r, c].mean()
res = [(cost(0, g), g) for g in range(1, nmax + 1, 25)]
res.sort(); print("coarse best", res[:4])
g0 = res[0][1]; fine = sorted((cost(0, g), g) for g in range(max(1, g0 - 30), min(nmax, g0 + 30)))
print("fine best", fine[:3]); g = fine[0][1]
for f in (0, 500, 1500, 3000, 5999):
    print("mot", f, "-> gsr", g + f, "mean assignment dist m", round(cost(f, g + f), 2))
