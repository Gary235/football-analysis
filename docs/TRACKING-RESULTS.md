# Player IDs and ball: measured against SoccerTrack v2 (2026-12-17)

Data: SoccerTrack v2 (Scott et al. 2025, arXiv:2508.01802, CC BY 4.0; https://huggingface.co/datasets/atomscott/soccertrack-v2). mot ground truth =
22 player boxes in every frame of a 4-minute 4096x1080 panorama clip; the ball "ground truth" is a reconstruction anchored at annotated events and
interpolated in straight lines, so ball scores use the 88-105 frames within +-2 frames of an event ("anchored") as the reliable reference.

* **Dev (tuning) = match 118575** (train split of the benchmark). Everything was tuned here, including the ball classifier (trained only on this clip).
* **Held out = match 117093** (M2, the benchmark's validation split): downloaded for this round (mot txt + clip + calibration + ball + events + GSR 1st half
  for alignment; same CC BY 4.0 licence). Nothing was tuned on it; each configuration below was run on it once, after it had been fixed on dev.
* Both clips scored on every 5th frame (1200 frames, 26,400 GT boxes), pipeline at stride 5 (5 fps) unless stated. Metrics: motmetrics MOTA / IDF1 / ID
  switches at IoU 0.5 (`footballvision/st_eval.py`, which reproduces the old `scripts/eval_soccertrack.py` numbers exactly: MOTA 0.690, IDF1 0.2838,
  430 switches). Ball: a reported ball counts if it is within 3 m of the reconstructed GT; recall = hits / GT frames, precision = hits / frames where we
  report a ball. "frames with ball" = share of processed frames with a ball position (measured or interpolated).
* Reproduce: `scripts/st_cache_dets.py MATCH` (detections once, low thresholds), `scripts/st_experiment.py MATCH NAME --set key=value ...`
  (pipeline from the cache + evaluation, appends to `output/st_exp/results.jsonl`), `scripts/st_results_table.py MATCH [NAMES]` (these tables).

## Final result on the held-out match (117093)

| Experiment | MOTA | IDF1 | ID switches | tracks (GT 22) | det. recall / precision | ball anchored R / P (3 m) | ball all-frames R / P | frames with ball | s/frame (detect + rest) |
|---|---|---|---|---|---|---|---|---|---|
| H0_baseline | 0.578 | 0.285 | 529 | 282 | 0.927 / 0.739 | 0.02 / 0.13 (n=105) | 0.04 / 0.20 | 18.8 % | 0.57 (0.50 + 0.07) |
| H1_iou | 0.600 | 0.309 | 455 | 272 | 0.929 / 0.749 | 0.02 / 0.13 (n=105) | 0.04 / 0.20 | 18.8 % | 0.57 (0.50 + 0.07) |
| H2_iou_m30 | 0.600 | 0.310 | 467 | 181 | 0.929 / 0.750 | 0.02 / 0.13 (n=105) | 0.04 / 0.20 | 18.8 % | 0.57 (0.50 + 0.07) |
| H3_iou_m30_stitch_min5 | 0.601 | 0.310 | 462 | 159 | 0.928 / 0.750 | 0.02 / 0.13 (n=105) | 0.04 / 0.20 | 18.8 % | 0.59 (0.50 + 0.08) |
| H4_tracking_final | 0.608 | 0.348 | 425 | 156 | 0.930 / 0.752 | 0.02 / 0.13 (n=105) | 0.04 / 0.20 | 18.8 % | 0.59 (0.50 + 0.09) |
| HB1_ball_viterbi_coco | 0.578 | 0.285 | 529 | 282 | 0.927 / 0.739 | 0.14 / 0.62 (n=105) | 0.16 / 0.65 | 25.2 % | 0.59 (0.50 + 0.09) |
| HB2_ball_viterbi_coco_motion_clf | 0.578 | 0.285 | 529 | 282 | 0.927 / 0.739 | 0.17 / 0.35 (n=105) | 0.23 / 0.24 | 94.9 % | 1.00 (0.50 + 0.49) |
| HF_final | 0.608 | 0.348 | 425 | 156 | 0.930 / 0.752 | 0.17 / 0.35 (n=105) | 0.23 / 0.24 | 94.9 % | 1.02 (0.50 + 0.51) |

`H4_tracking_final` / `HF_final` = `configs/soccertrack_tracked.yaml`: pitch-metres tracker + image-space box-overlap term (`pitch_iou_w: 2`) + 6 s track
memory (`pitch_max_missed: 30`) + soft kit-colour term (`pitch_colour_w: 0.3`) + stitching + tracks shorter than 5 processed frames dropped; ball = offline
Viterbi path over COCO candidates + motion-blob candidates scored by the classifier (`ball_min_logodds: 1.0`).

**Held out, baseline -> final: MOTA 0.578 -> 0.608, IDF1 0.285 -> 0.348 (+22 %), ID switches 529 -> 425 (-20 %), tracks 282 -> 156 (GT: 22);
ball recall at event frames 0.02 -> 0.17, ball precision 0.13 -> 0.35, frames with a ball 18.8 % -> 94.9 %.** IDF1 is still far below the 0.7 target.
The s/frame column of these held-out rows is inflated by other jobs running at the same time (detection 0.50 s/frame here vs 0.33 s/frame measured alone
on the dev clip); see "Runtime" for a clean comparison.

Two ball operating points, both measured once on the held-out match:
* **Viterbi over COCO candidates only** (`ball_filter: viterbi`, no motion, no classifier): precision 0.13 -> 0.62, recall 0.02 -> 0.14, frames with a ball
  18.8 % -> 25.2 %, almost no extra time. This is what the broadcast upload profile uses.
* **+ motion proposals + classifier** (the final SoccerTrack config): recall 0.17 (anchored) / 0.23 (all frames), a position in 95 % of frames, but precision
  only 0.35 / 0.24 on the unseen match (on the dev clip, where the classifier was trained, 0.46 / 0.31). Chosen on dev, not changed after seeing held-out.

## All experiments on the dev match (118575)

| Experiment | MOTA | IDF1 | ID switches | tracks (GT 22) | det. recall / precision | ball anchored R / P (3 m) | ball all-frames R / P | frames with ball | s/frame (detect + rest) |
|---|---|---|---|---|---|---|---|---|---|
| E0_baseline_cfg | 0.690 | 0.284 | 430 | 247 | 0.886 / 0.832 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.38 (0.33 + 0.05) |
| E1_stitch | 0.690 | 0.297 | 425 | 236 | 0.886 / 0.832 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.38 (0.33 + 0.05) |
| E2a_missed30 | 0.691 | 0.292 | 409 | 157 | 0.886 / 0.833 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.38 (0.33 + 0.05) |
| E2b_gate3 | 0.696 | 0.287 | 385 | 204 | 0.884 / 0.837 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.38 (0.33 + 0.05) |
| E3_bytetrack | 0.641 | 0.252 | 510 | 392 | 0.785 / 0.863 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.39 (0.33 + 0.06) |
| E9_iou_w1.0 | 0.708 | 0.315 | 359 | 239 | 0.888 / 0.843 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.40 (0.33 + 0.07) |
| E9_iou_w2.0 | 0.710 | 0.322 | 359 | 237 | 0.889 / 0.844 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.40 (0.33 + 0.07) |
| E10_iou_stitch | 0.711 | 0.334 | 351 | 225 | 0.889 / 0.844 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.42 (0.33 + 0.09) |
| E11_iou_gate3.5 | 0.710 | 0.325 | 337 | 198 | 0.887 / 0.844 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.42 (0.33 + 0.09) |
| E12_iou_missed30 | 0.711 | 0.353 | 345 | 144 | 0.889 / 0.844 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.42 (0.33 + 0.09) |
| E13_iou_colour0.5 | 0.712 | 0.319 | 322 | 234 | 0.889 / 0.844 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.44 (0.33 + 0.11) |
| E14_iou_two_stage | 0.706 | 0.289 | 394 | 235 | 0.887 / 0.843 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.44 (0.33 + 0.10) |
| E16_iou_m30_stitch | 0.712 | 0.353 | 344 | 142 | 0.889 / 0.845 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.43 (0.33 + 0.10) |
| E17_iou_m30_stitch_min5 | 0.714 | 0.353 | 335 | 124 | 0.889 / 0.846 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.42 (0.33 + 0.08) |
| E18_iou_m60_stitch | 0.713 | 0.353 | 336 | 109 | 0.889 / 0.845 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.42 (0.33 + 0.09) |
| E19_iou_m30_stitch_col0.3 | 0.713 | 0.348 | 309 | 140 | 0.889 / 0.845 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.42 (0.33 + 0.09) |
| E21_iou_m30_stitch_min5_col0.3 | 0.714 | 0.349 | 298 | 124 | 0.888 / 0.846 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.40 (0.33 + 0.07) |
| B1_viterbi_coco | 0.690 | 0.284 | 430 | 247 | 0.886 / 0.832 | 0.01 / 1.00 (n=88) | 0.01 / 0.65 | 2.2 % | 0.37 (0.33 + 0.03) |
| B2_viterbi_coco_motion | 0.690 | 0.284 | 430 | 247 | 0.886 / 0.832 | 0.01 / 0.50 (n=88) | 0.02 / 0.66 | 2.4 % | 0.40 (0.33 + 0.07) |
| B3_viterbi_coco_motion_clf_INSAMPLE | 0.690 | 0.284 | 430 | 247 | 0.886 / 0.832 | 0.28 / 0.29 (n=88) | 0.25 / 0.26 | 96.7 % | 0.41 (0.33 + 0.07) |
| B4_clf_lo1.0 | 0.690 | 0.284 | 430 | 247 | 0.886 / 0.832 | 0.28 / 0.46 (n=88) | 0.29 / 0.31 | 92.4 % | 0.53 (0.33 + 0.20) |

Not comparable (ran with a cost bug found afterwards: association cost was distance divided by gate instead of metres; `E0_recheck` confirms the fix
reproduces the baseline exactly; two-stage and colour were re-run on the fixed cost as E13/E14):

| Experiment | MOTA | IDF1 | ID switches | tracks (GT 22) | det. recall / precision | ball anchored R / P (3 m) | ball all-frames R / P | frames with ball | s/frame (detect + rest) |
|---|---|---|---|---|---|---|---|---|---|
| E4_two_stage | 0.684 | 0.259 | 478 | 255 | 0.882 / 0.831 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.40 (0.33 + 0.07) |
| E5_colour_w0.5 | 0.649 | 0.334 | 417 | 224 | 0.891 / 0.798 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.40 (0.33 + 0.07) |
| E6_colour_max1 | 0.400 | 0.169 | 924 | 888 | 0.887 / 0.662 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.36 (0.33 + 0.03) |
| E7_two_colour | 0.500 | 0.180 | 932 | 949 | 0.877 / 0.719 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.36 (0.33 + 0.03) |
| E8a_cons_m3_stitch | 0.696 | 0.282 | 465 | 443 | 0.875 / 0.844 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.36 (0.33 + 0.03) |
| E8d_m3_nostitch | 0.681 | 0.237 | 577 | 636 | 0.859 / 0.847 | 0.00 / 0.00 (n=88) | 0.00 / 0.03 | 8.1 % | 0.36 (0.33 + 0.03) |

## Tracking at 25 fps (stride 1) vs 5 fps: dev clip, first minute only (frames 0-1500, both scored on every 5th frame)

| Experiment | MOTA | IDF1 | ID switches | tracks (GT 22) | det. recall / precision | ball anchored R / P (3 m) | ball all-frames R / P | frames with ball | s/frame (detect + rest) |
|---|---|---|---|---|---|---|---|---|---|
| S5_slice_final_tracking | 0.687 | 0.585 | 94 | 51 | 0.858 / 0.846 | 0.00 / 0.00 (n=14) | 0.00 / 0.00 | 0.0 % | 0.39 (0.33 + 0.06) |
| S1_slice_final_tracking | 0.675 | 0.416 | 128 | 88 | 0.864 / 0.837 | 0.00 / 0.00 (n=14) | 0.00 / 0.00 | 0.0 % | 1.88 (1.83 + 0.05) |

Stride 1 used `configs/soccertrack_tracked_s1.yaml` (5 fps parameters scaled x5 in frames, gate growth /5), not re-tuned. Worse on every identity metric at about
5x the detection time (the s/frame column is inflated by concurrent jobs). Short windows give higher IDF1 than the 4-minute clip; compare the two rows only.

## Where ID switches come from (motmetrics SWITCH events, classified in order: after a detection gap of the GT player in the previous 3 scored frames,
## another GT player within 2 m, near the left/right frame edge, other)

| Run | after detection gap | crowding < 2 m | frame edge | other | total |
|---|---|---|---|---|---|
| dev baseline (E0) | 317 | 33 | 0 | 80 | 430 |
| dev final (E21) | 245 | 13 | 0 | 40 | 298 |
| held-out baseline (H0) | 387 | 65 | 0 | 77 | 529 |
| held-out final (HF) | 325 | 39 | 0 | 61 | 425 |

Dev baseline, by what the tracker did at the switch (scratch analysis of E0): 222 an existing track took another player's detection, 143 a new id was born,
65 a dormant or false-positive track matched. No shot cuts exist in this fixed-camera footage, so cut handling (`stitch` refuses pixel-mode joins across
cuts; the pipeline restarts tracking at cuts and close-ups) is covered by a unit test only.

## What worked, what did not

Worked (held out): image-space box overlap in the pitch-metres association (+0.024 IDF1, -14 % switches alone), soft colour term on top of a 6 s memory
(+0.038 IDF1), offline ball path (precision 0.13 -> 0.62 with detector candidates; recall up 6-8x with motion candidates + classifier (anchored 0.02 -> 0.17, all frames 0.04 -> 0.23)).
Little or no effect: offline stitching once the track memory is long (merges 1-2 fragments per clip), minimum track length, gate size.
Worse: two-stage association, colour as a hard gate, ByteTrack in pixels, conservative short-memory tracker + stitching (fragments are impure: mean
purity 0.67 even with a 3-frame memory, because swaps happen frame to frame), tracking at 25 fps with scaled 5 fps parameters.
Side effect: team accuracy per track fell slightly (held out 0.897 -> 0.884, dev 0.910 -> 0.885): longer tracks mix more people.

## Licences of what is new
* SoccerTrack v2 match 117093 files (mot txt + clip, calibration, ball, events, GSR 1st half): CC BY 4.0, same as 118575. Attribution: Scott, Uchida, Kuroda,
  Kim, Fujii (2025), arXiv:2508.01802.
* `weights/ball_clf_soccertrack.joblib`: our model (scikit-learn HistGradientBoosting, BSD-3 library) trained on CC BY 4.0 data of match 118575; redistribution
  needs the attribution above. No new pretrained weights were downloaded (the detector is still COCO yolo11n, AGPL-3.0, see PLAN.md).

## Runtime (seconds per processed frame, live detection, first 100 processed frames of 117093, configs back to back)

| Config | total | detection | decode | tracking | teams | ball candidates (motion + classifier) |
|---|---|---|---|---|---|---|
| `configs/soccertrack.yaml` (baseline), before | 0.457 | 0.421 | 0.005 | 0.028 | 0.002 | 0.000 |
| `configs/soccertrack_tracked.yaml` (final) | 0.613 | 0.433 | 0.011 | 0.031 | 0.002 | 0.133 |
| `configs/soccertrack.yaml` (baseline), after | 0.466 | 0.430 | 0.005 | 0.028 | 0.002 | 0.000 |

Final = about +0.15 s/frame (+33 %), all of it the motion proposals and the classifier; the tracking changes cost < 0.005 s/frame and the offline
steps (stitching 0.4-0.5 s, ball path < 0.1 s) are per clip. `scripts/st_timing.py`. The machine was slower than at the start of the session
(detection 0.42-0.43 s/frame here vs 0.33 s/frame in the first cache run), so compare rows within this table only.

## Variants tried after the held-out runs, and why they were not adopted

* 3 x 3-cell neighbourhood counting in the Viterbi path's static-spot removal (motivated by the broadcast penalty spot, see below). On dev it removed too
  many motion candidates (anchored ball recall 0.28 -> 0.16, coverage 92 % -> 72 %), so the Viterbi path keeps the per-cell rule it was tuned with. (It
  happened to raise held-out COCO-only precision 0.62 -> 0.75; not adopted, because that would be choosing on held-out data.)

## Broadcast clips (Kaggle, no ground truth: counts and visual checks only)

`configs/broadcast1280_tracked.yaml` through the normal upload job, same clip and settings as the earlier baseline uploads:
* Clip 122, first 30 s, same click calibration applied to both runs: player tracks 71 -> 50; ball positions on the pitch 113 -> 53; positions on the
  right penalty spot (the false positive seen in the previous round) **49 -> 0**. That needed a second static rule (a neighbourhood whose detections span
  >= 2 s), because the spot was only 11 % of this run's ball detections; a dead ball at a set piece is removed by the same rule.
* Clip 126, first 60 s, with an earlier version of the profile that used the Viterbi ball path: player tracks 95 -> 66, median track length 27 -> 62
  frames, but the ball was shown in 24 % instead of 44 % of frames, and in a 4-moment visual check it was visible in 1 moment instead of 3 (at least 2 of
  the 3 old markers sat on the ball). That is why the broadcast profile keeps the basic ball filter. Screenshots: `output/screenshots/kaggle_compare.png`.
* Clip 126, first 60 s, FINAL broadcast profile (basic ball filter + pitch static rule): player tracks 95 -> 66, median track length 27 -> 62 processed
  frames, ball coverage unchanged (43.8 %). Visual check at 9/11/13/15 s: ball shown at 11 and 13 s (old: 11, 13, 15 s). Whether the longer tracks are
  the same people throughout cannot be measured without ground truth. Screenshots: `output/screenshots/kaggle_compare.png` (final profile) and
  `output/screenshots/viterbi_profile_kaggle_compare.png` (the abandoned Viterbi variant).
* SoccerTrack crowd check (corner-area set piece at 84-93 s, 10 m around (16, 37.7)): 15 distinct track ids passed through the area in both the old and
  the new run (8 vs 7 people there per frame): no visible gain in that crowd. The ball is shown in the goal-mouth crowd at 84-87 s and leaves with play at
  90-93 s in the new run; the old run showed no ball in any of the four moments. `output/screenshots/track_compare.png`.
