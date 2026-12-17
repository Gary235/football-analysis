"""Calibration evaluation on SoccerTrack v2 (match 118575): GT pitch positions exist (GSR), the dataset ships its own calibration.

1. Automatic (PnLCalib) calibration of the undistorted panorama: does it find anything?
2. Click-to-calibrate simulated with the dataset's 65 hand-annotated keypoints (8 spread landmarks, Gaussian click noise)
3. Line-based refinement of the noisy click calibrations.
Errors are metres, either vs the GSR ground-truth positions of the 22 players or vs the dataset's own homography."""
import json, subprocess, sys
sys.path.insert(0, ".")
import cv2, numpy as np
from footballvision.calibration.refine import refine_homography
from footballvision.calibration.lines import line_mask, line_support
from footballvision.evaluation import match, summarise
from footballvision.geometry import compute_homography
from footballvision.soccertrack import FisheyeHomography, centre_to_topleft, load_mot

M = "118575"; G0 = 6001
fh = FisheyeHomography(f"data/soccertrack/raw/{M}", M)
R = f"data/soccertrack/raw/{M}/{M}_"; mx, my = np.load(R + "mapx.npy"), np.load(R + "mapy.npy")
mot = load_mot(f"data/soccertrack/mot/{M}.txt"); z = np.load(f"data/soccertrack/gsr_{M}_1st.npz"); G = {k: z[k] for k in z.files}
rng = np.random.default_rng(0)
cap = cv2.VideoCapture(f"data/soccertrack/mot/clips/{M}.mp4")
frames = list(range(0, 6000, 300))
und = {}
for f in frames:
    cap.set(1, f); ok, im = cap.read(); und[f] = cv2.remap(im, mx, my, cv2.INTER_LINEAR)
res = {}
# ---- 1. automatic
vw = cv2.VideoWriter("output/_st_und_eval.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 5, (4096, 1080))
for f in frames[:8]: vw.write(und[f])
vw.release()
n_ok = 0
for crop in (None, "800,120,3300,430"):
    out = subprocess.run([sys.executable, "scripts/pnlcalib_worker.py", "output/_st_und_eval.mp4", "--frames", "0,1,2,3,4,5,6,7", "--refine"] + (["--crop", crop] if crop else []), capture_output=True, text=True).stdout.splitlines()
    recs = [json.loads(l) for l in out if l.startswith("{")]
    res[f"auto_pnlcalib_crop_{crop or 'full'}"] = dict(frames=len(recs), calibrated=sum(r.get("ok", False) for r in recs), keypoints_median=float(np.median([r.get("n_keypoints", 0) for r in recs])))
# ---- ground truth helpers
def gt_pairs(f):
    sl = np.where((G["frame"] == G0 + f) & (G["role"] <= 1))[0]; P = centre_to_topleft(G["pitch"][sl]); m = mot[f]
    foot_raw = np.stack([m[:, 1] + m[:, 3] / 2, m[:, 2] + m[:, 4]], 1)
    u = cv2.fisheye.undistortPoints(foot_raw.reshape(-1, 1, 2).astype(np.float64), fh.K, fh.D, P=fh.Knew).reshape(-1, 2)
    Pds = cv2.perspectiveTransform(u.reshape(-1, 1, 2), fh.Hinv).reshape(-1, 2)
    return u, [(i, j) for i, j in match(np.linalg.norm(Pds[:, None] - P[None], axis=2), 3.0)], P
def metric_error(H_img2pitch):
    e = []
    for f in frames:
        u, pairs, P = gt_pairs(f)
        Q = cv2.perspectiveTransform(u.reshape(-1, 1, 2), H_img2pitch).reshape(-1, 2)
        e += [float(np.linalg.norm(Q[i] - P[j])) for i, j in pairs]
    return summarise(np.array(e))
def vs_dataset(H_img2pitch):
    # image points = dataset projection of a pitch grid; compare where our H puts them
    gx, gy = np.meshgrid(np.linspace(5, 100, 20), np.linspace(5, 63, 12)); pit = np.c_[gx.ravel(), gy.ravel()]
    img = fh.to_image(pit); Q = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H_img2pitch).reshape(-1, 2)
    return summarise(np.linalg.norm(Q - pit, axis=1))
res["dataset_calibration_vs_gt_m"] = metric_error(fh.Hinv)
# ---- 2/3. click simulation
names = list(fh.keypoints); raw = np.array([fh.keypoints[k] for k in names], np.float64); pit = np.array(names, float)
und_kp = cv2.fisheye.undistortPoints(raw.reshape(-1, 1, 2), fh.K, fh.D, P=fh.Knew).reshape(-1, 2)
def spread(k):  # farthest point sampling in the image
    idx = [int(np.argmin(und_kp[:, 0]))]
    while len(idx) < k:
        d = np.min(np.linalg.norm(und_kp[:, None] - und_kp[idx][None], axis=2), axis=1); idx.append(int(np.argmax(d)))
    return idx
sel = spread(8)
mask = line_mask(und[1500], 1920)
for sigma in (0, 2, 5, 10):
    rows = []
    for trial in range(8 if sigma else 1):
        noisy = und_kp[sel] + rng.normal(0, sigma, (len(sel), 2))
        Hi2p, _ = compute_homography(noisy, pit[sel], 0)
        r = dict(vs_gt=metric_error(Hi2p), vs_dataset=vs_dataset(Hi2p))
        Hp2i = np.linalg.inv(Hi2p); r["support_before"] = line_support(mask, Hp2i)["support"]
        if sigma >= 2 and trial < 5:
            Hr, info = refine_homography(mask, Hp2i)
            r["refined_vs_gt"] = metric_error(np.linalg.inv(Hr)); r["refined_vs_dataset"] = vs_dataset(np.linalg.inv(Hr)); r["support_after"] = line_support(mask, Hr)["support"]
        rows.append(r)
    agg = lambda key, f: float(np.mean([r[key][f] for r in rows if key in r]))  # noqa: E731
    res[f"click_8_landmarks_sigma_{sigma}px"] = dict(trials=len(rows), median_err_vs_gt_m=round(agg("vs_gt", "median"), 2), p90_err_vs_gt_m=round(agg("vs_gt", "p90"), 2),
        median_err_vs_dataset_calib_m=round(agg("vs_dataset", "median"), 2), p90_vs_dataset_m=round(agg("vs_dataset", "p90"), 2), line_support=round(float(np.mean([r["support_before"] for r in rows])), 3),
        **({"refined": dict(trials=sum("refined_vs_gt" in r for r in rows), median_err_vs_gt_m=round(agg("refined_vs_gt", "median"), 2), median_err_vs_dataset_calib_m=round(agg("refined_vs_dataset", "median"), 2), line_support_after=round(agg("support_after", "__x__") if False else float(np.mean([r["support_after"] for r in rows if "support_after" in r])), 3))} if sigma >= 2 else {}))
# how many landmarks does a user need? (click noise 3 px)
for K in (4, 8, 16, 32, 65):
    rows = []
    for trial in range(20):
        idx = spread(K) if K < 65 else list(range(65))
        noisy = und_kp[idx] + rng.normal(0, 3.0, (len(idx), 2)); Hi2p, _ = compute_homography(noisy, pit[idx], 0)
        rows.append(metric_error(Hi2p))
    res[f"click_{K}_landmarks_sigma_3px"] = dict(median_err_vs_gt_m=round(float(np.mean([r["median"] for r in rows])), 2), p90_err_vs_gt_m=round(float(np.mean([r["p90"] for r in rows])), 2))
# keypoint reprojection of the dataset's own calibration
res["dataset_keypoint_reprojection_px_median"] = float(np.median(np.linalg.norm(fh.to_image(pit) - und_kp, axis=1)))
json.dump(res, open("output/calibration_eval_soccertrack.json", "w"), indent=1)
print(json.dumps(res, indent=1))
