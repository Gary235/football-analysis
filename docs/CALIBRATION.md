# Pitch calibration across camera angles

Goal: image pixels -> pitch metres for many kinds of footage, with a confidence per frame and a gate: **below the gate there are
NO pitch coordinates, distance or speed (n/a), never wrong ones.** Written 2026-12-17. Every number below was measured here unless marked "claimed".

## 1. Options, licences, evidence

| Option | Code licence | Weights licence / access | Needs an agreement? | Measured speed (10 CPU cores) | Camera types |
|---|---|---|---|---|---|
| **PnLCalib** (Gutierrez-Perez & Agudo; HRNet-W48 keypoint + line nets, then optimisation) | GPL-2.0-or-later (SPDX in README; `cls_hrnet*.py` derived from MIT HRNet code) | **CC BY 4.0, explicitly stated for all released weights**; GitHub release assets (`SV_kp`, `SV_lines`, 265 MB each), no login | **No** for inference. README says the base weights were trained on SoccerNet-Calibration "under a research agreement that has since expired" and carry no further restrictions: have counsel confirm before commercial use | 4.2-5.4 s/frame (both nets) + 0.1 s solve; GPU not measured | Broadcast main camera, pan/zoom, partial pitch (needs >= 4 well-spread keypoints). **Fails (0 keypoints) on the stitched fisheye panorama and found nothing on the 1080p stand-view clip** |
| No Bells, Just Whistles (same author, predecessor) | GPL-2.0-or-later | Same release style; the README does not state a weights licence | No for inference | not run | Broadcast; superseded by PnLCalib |
| TVCalib (MM4SPA) | MIT | Segmentation weights via tib.eu `wget`; licence not stated | Training/eval data (SoccerNet-calibration) needs the SoccerNet NDA form; inference does not | not run | Broadcast; segment-based, slower optimisation |
| SoccerNet `sn-calibration` baseline | no licence file found | Weights on Google Drive | **Yes: SoccerNet data needs the NDA form/password.** Not requested or worked around | not run | Broadcast |
| Roboflow `sports` (MIT code) pitch-keypoint model | MIT | Model hosted on Roboflow Universe (API key); a YOLOv8-pose model, i.e. Ultralytics AGPL terms apply to such weights | Needs a Roboflow account/key. Not used | not run | Broadcast |
| Classical: white-line mask + template fitting | ours (permissive) | none | No | 20-40 ms/frame for the mask + score | Needs a good initial guess; as a *verifier* it works on broadcast frames, as a standalone solver it is weak (see below) |
| Manual landmarks (click) | ours | none | No | instant | Any camera where >= 8 landmarks can be recognised |

Claimed accuracy of the learned methods comes from their papers on SoccerNet/WorldCup14/TS-WorldCup (broadcast footage); we did not
reproduce those benchmarks. What we measured is below.

## 2. Decision (what was built)

1. **Keyframes by PnLCalib** (CC BY 4.0 weights), executed in a **separate process** (`scripts/pnlcalib_worker.py`): the code is GPL, so it is
   cloned into the gitignored `third_party/` and never imported by our library; we exchange JSON. Our repo stays permissive. If the
   product needs the learned model, either ship that worker as a separate GPL component with source offer, or re-implement the
   (standard HRNet-W48, MIT-derived) inference around the CC BY weights; legal review needed either way.
2. **Camera-motion propagation** between keyframes (our optical-flow homography chain, 14-120 ms/frame) so the networks run on one frame
   per ~2 s instead of every frame: the networks alone would cost 5.3 s x 27,000 frames = about 40 h of CPU for a 90-minute match at stride 5;
   keyframes every 2 s (2,700 of them) cost about 4 h (a GPU would make this minutes; not measured).
3. **Independent verification** (`calibration/lines.py`): a white-line mask and the share of projected pitch-line samples that land within 3 px of
   a detected line (`support`). The detector's own reprojection error is not trusted alone: on clip 10 it produced 28 m reprojection
   errors on wide frames, correctly gated.
4. **Plausibility** (`calibration/gate.py`): points behind the horizon, non-convex footprint, area 40-15,000 m2 of the lower 60 % of the frame, view centre
   within 30 m of the pitch, perspective ratio < 40.
5. **Confidence** = 0.75 x min(support/0.6, 1) + 0.15 x (1 - rep_err/6) + 0.10 x min(keypoints/8, 1), times a linear decay with distance
   to the nearest keyframe (6 s), hard zero for implausible geometry, < 25 m of visible line, or lost motion tracking. **Gate: 0.5.**
6. **Temporal smoothing**: footprint corners in pitch metres smoothed with a 5-frame triangular window inside a motion segment, H re-solved.
7. **Close-ups / cuts**: motion estimation restarts at scene cuts and implausible zooms (`CameraMotion.lost`), and frames with no keyframe in the same segment and
   range are `none`. Close-ups also fail the support/visible-line tests.
8. **Click-to-calibrate fallback** in the local viewer (since the 2026-12-17 UI round: a guided CALIBRATE view, frame click + pitch-diagram click, live server-side fit and APPLY; see README "Calibrating by hand"). Originally (CAL button): click a landmark on the frame, choose its name from 37 landmarks, SOLVE (JS DLT) draws the
   reprojected pitch, ACCEPT POSTs to `/api/calibration/<run>` (**local server only; the public server answers 404 to every POST**, tested) which
   validates (>= 4 landmarks, hull covers >= 3 % of the frame, least squares with one-by-one removal of gross mis-clicks) and saves
   `output/<run>/viewer/calibration_manual.json`; then `python -m footballvision calibrate-auto VIDEO --manual FILE -o calibration.json`.
   Manual keyframes are trusted: confidence is not capped by line support, and for a fixed camera (no motion) the keyframe never ages.
9. **Pipeline/viewer integration**: `pitch.auto_calibration: calibration.json`; per frame `H` is None below the gate -> pitch coords NaN -> rows blank,
   gap-fill/smoothing keep NaN (bug found and fixed while testing: smoothing used to leak neighbours' numbers into gated rows), distance/speed skip them.
   The viewer shows `CALIBRATED xx % OF FRAMES`, a live `FRAME CONF` lamp, "N/A LOW CALIBRATION CONFIDENCE" on the plot, and a LINES toggle drawing the reprojected
   pitch on the video. `docs`: file format in `footballvision/calibration/io.py`.

## 3. Measurements

### 3a. SoccerTrack v2 (ground-truth pitch positions; stitched fisheye panorama 4096 x 1080, match 118575)
* Automatic PnLCalib on the dataset-undistorted panorama: **0 of 8 frames calibrated (median 0 keypoints), also on a 2500 x 310 crop.** The networks were trained on broadcast
  views; this camera (very wide, lines 1-2 px thin at distance, strong foreshortening) is out of domain. So the *automatic* path does NOT work for fixed panoramas.
* The dataset's own calibration (fisheye model + homography from 65 hand-annotated keypoints; keypoint reprojection median 3.9 px): median error
  1.08 m, p90 2.37 m vs ground-truth player positions (n = 359). This is the floor.
* **Simulated click calibration with the dataset's keypoints** (undistorted panorama, least squares, errors vs ground truth, median / p90):

| Landmarks clicked | click noise | median error | p90 |
|---|---|---|---|
| 4 | 3 px | 46.33 m | 184.93 m (unusable) |
| 8 | 0 px | 1.1 m | 3.74 m |
| 8 | 2 px | 1.49 m | 5.32 m |
| 8 | 3 px | 1.66 m | 5.14 m |
| 8 | 5 px | 2.12 m | 5.58 m |
| 8 | 10 px | 3.75 m | 10.99 m |
| 16 | 3 px | 1.43 m | 3.84 m |
| 32 | 3 px | 1.64 m | 4.12 m |
| 65 | 3 px | 1.53 m | 3.2 m |

  Reading: with 8-16 well-spread landmarks a human could reach about 1.4-2 m median (floor 1.1 m); 4 landmarks are hopeless on wide cameras (hence the UI warning below 8),
  and error grows quickly with sloppy clicks (10 px: 3.8 m). A first version of the solver used RANSAC with a 1 px threshold and gave 5-14 m with noisy clicks: it threw away
  good clicks; it now uses least squares + removal of gross outliers. Line-based refinement did not help consistently (median 3.2 -> 2.9 m at 2 px noise, worse at 5 px):
  it is kept as an experimental module (`calibration/refine.py`), not used.
* The line-support verifier is weak on this camera: 0.24 for the true homography vs 0.02 for an 8 px shift at 4096 px mask width, 0.03 at 960 px. Lines are too thin. So panoramas
  need a trusted (manual) calibration; the gate cannot verify them by lines.

### 3b. Kaggle clips and the CC BY-SA clip (no ground truth)
Settings: shots chosen earlier (10-30 s), stride 3 (8.3 processed fps), keyframe every 2 s, gate 0.5. `scripts/eval_calibration_clips.py` -> `output/calibration_eval_clips.json`.

| Clip | Frames calibrated | Median conf | Keyframes passing | Jitter (2nd difference of view position, median / p90) | Median visible footprint m2 | Player speed p99 / max (m/s) | Samples > 11 m/s |
|---|---|---|---|---|---|---|---|
| 10 | 20 % | 0.18 | 3/10 | 0.051 m / 0.118 m | 631 | 14.85 / 22.49 | 2.5 % |
| 108 | 17 % | 0.17 | 3/8 | 0.097 m / 0.269 m | 1268 | 16.71 / 24.59 | 4.4 % |
| 112 | 76 % | 0.74 | 6/8 | 0.044 m / 0.124 m | 978 | 9.84 / 19.69 | 0.8 % |
| 118 | 40 % | 0.34 | 5/8 | 0.052 m / 0.243 m | 806 | 8.59 / 16.66 | 0.3 % |
| 122 | 14 % | 0.34 | 1/6 | 0.06 m / 0.169 m | 1064 | 8.61 / 14.76 | 0.5 % |
| 125 | 32 % | 0.36 | 5/14 | 0.068 m / 0.228 m | 1251 | 22.3 / 93.39 | 1.5 % |
| 126 | 87 % | 0.79 | 4/5 | 0.052 m / 0.152 m | 1305 | 11.8 / 18.7 | 1.1 % |
| CC BY-SA stand-view | 0 % | 0 | 0/0 | n/a | n/a | n/a | n/a |

* Jitter of 0.04-0.10 m median (0.12-0.27 m p90) per frame step shows the smoothing works; steady pans give about zero.
* Footprint areas of 600-1,300 m2 are sensible for broadcast shots of part of a pitch (a pitch is 7,140 m2).
* Player speeds: p99 8-12 m/s on the four best clips; clips 10, 108 and 125 have heavy tails (p99 15-22 m/s, max 93 m/s on clip 125 = wrong calibration on a few accepted
  frames and ID swaps between far-apart players). Raising the gate to 0.6/0.7 lowers coverage (e.g. clip 126 87 -> 81 -> 73 %) without removing the 125 outliers, so the gate stays at 0.5 and speed
  samples above 11 m/s are discarded in `distance_table` anyway. Visual check (`scripts/calibration_preview.py`): clips 126, 112 and 125 frames at conf 0.7-0.85 align on box lines,
  arcs and centre circle; two accepted frames of clip 125 (conf 0.54 and 0.62) are visibly off. Expect a small share of accepted-but-wrong frames: this is the honest limit of the gate.
* Why frames are rejected (clip 10): about 10 % are close-ups the pipeline already skips, a third have no usable keyframe in range (replays, title cards, cuts), the rest are wide frames where the detector produced inconsistent keypoints (reprojection error 22-32 m) or the
  lines were not found where predicted. Coverage is high for clips with long steady wide shots (126: 87 %, 112: 76 %) and low for highlight reels with many cuts (10, 108, 122: 14-20 %).
* Not ground-truth accuracy: there is none for these clips. Metric error on broadcast footage was not measured; the paper-claimed numbers were not reproduced.

### 3c. Runtime
PnLCalib keyframe: 4.2-5.4 s (10 CPU cores, 960 x 540 input) + 0.1 s solve. Motion tracking 0.1-0.4 s/frame as run here (decode-dominated, includes video seeks), verification (line mask + support) about
0.1-0.2 s/frame. Whole calibration 0.2-0.3 s per processed frame on a 30 s shot. For a 90-minute match at stride 5 on CPU: about 4 h of network time (2,700 keyframes) plus about 2 h of motion/verification (27,000 frames x 0.25 s) = roughly 6 h, far over the 15-minute product budget; a GPU is required and the motion/verification code needs to get faster (decode with seeks dominates).

## 4. Which clips fail and why
* Fixed panoramas (SoccerTrack): learned detector finds nothing. Use manual landmarks (8-16, well spread) or the dataset's calibration.
* High stand-view phone footage (CC BY-SA clip): 0 keypoints; lines too small/oblique. Manual only, and even by eye it was ambiguous.
* Highlight reels: coverage limited by cuts, replays, close-ups: correct to gate.
* Wide shots with few visible lines (centre of the pitch, only grass stripes): not enough keypoints.
* Heavy zoom pans: the motion chain can fail; it restarts at the next keyframe.
* Non-standard pitch sizes: the model assumes 105 x 68 m; youth pitches need landmarks scaled (the pitch size config exists but the networks do not know it).

## 5. What the owner must do
Nothing is required to run what is built: PnLCalib weights are public and need no login. Decisions/actions:
1. Legal review of using GPL-2.0+ PnLCalib code (separate process now) and of the CC BY 4.0 weights' provenance note (trained under an expired SoccerNet research agreement).
2. SoccerNet-based training/evaluation data (`downloadDataTask("calibration-2023")`) needs the SoccerNet NDA form: not requested, not needed for inference. Needed only if we want to
   train our own permissively licensed keypoint model (recommended before productising).
3. For fixed panoramas or youth footage: plan a per-camera one-off click calibration (the viewer CALIBRATE button) and ship it with the camera profile.
