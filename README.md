# FootballVision

Video analysis for amateur and youth football clubs: upload match or training
footage, track players and ball, get a top-down tactical view, stats, and
eventually recommendations on where the team breaks down as a unit.

**Status: Phase 1 technical experiment.** See [PLAN.md](PLAN.md) for the four
phases, tech stack, risks and the coach-validation approach.

| Phase | Scope | Code |
|---|---|---|
| 1 | Tracking + 2D pitch mapping | `footballvision/` (implemented skeleton) |
| 2 | Stats: heatmaps, pass maps, distance, shape/spacing | `footballvision/stats` (stub) |
| 3 | Insights: broken lines, spacing, transitions, key moments | `footballvision/insights` (stub) |
| 4 | Recommendations via scoring-threat model | `footballvision/recommend` (stub) |

## Try it in 5 minutes (no GPU, no models, no footage)

Requires Python 3.11+ and ffmpeg (the viewer re-encodes video to H.264).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
python scripts/make_synthetic_demo.py                       # synthetic match with known ground truth -> output/synthetic
python -m footballvision viewer output/synthetic --title "Synthetic demo"
scripts/start-local-viewer.sh                               # open http://127.0.0.1:8766/
scripts/stop-local-viewer.sh
```

For real footage (YOLO detection, needs PyTorch) follow [Setup](#setup) and [Usage](#usage) below.

**Hosting:** this is not deployable on Vercel or other serverless hosts: it runs long CPU/GPU video jobs, stores multi-GB
videos and model weights on disk, and the viewer server must stay running. Run it locally, or on a VM/container with
persistent disk (a GPU is recommended for real footage). To show it online, use `scripts/start-viewer.sh` (public viewer
behind a cloudflared tunnel, restricted to the runs in `configs/public_allowlist.txt`), or publish screenshots and a short
clip of the viewer instead.

## Phase 1 pipeline

```
video -> OpenCV frames -> YOLO detect (players, ball) -> ByteTrack ids
      -> jersey-colour KMeans (teams) -> homography (image -> pitch metres)
      -> tracks.csv / tracks.json / topdown.mp4
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt       # core + pytest (no PyTorch needed)
pip install -e .
pytest                                    # synthetic tests, no models required

# For real detection (pulls PyTorch, large). CPU-only box? install the small wheel first:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-detection.txt
```

### Fetching weights (nothing is bundled or auto-fetched in setup)

- Quick start: Ultralytics downloads a COCO model by name the first time it is
  used, e.g. `--weights yolo11n.pt` (about 6 MB). COCO has `person` (0) and
  `sports ball` (32), which is what the default config uses. Expect weak ball
  recall and no referee/goalkeeper classes.
- Better: fine-tune on a football dataset (players/ball/referee/goalkeeper)
  and put the file in `weights/`; set `detection.person_class_ids` and
  `ball_class_ids` in the config to match its classes. Check dataset and model
  licences (Ultralytics is AGPL-3.0 unless you hold an enterprise licence).
- Pitch keypoints: a learned keypoint model is not included
  (`LearnedKeypointDetector` is a stub). Use manual calibration instead.
- **Licensing:** Ultralytics YOLO code and weights are AGPL-3.0 (or a paid
  Enterprise licence). Fine for this experiment; offering the analysis as a
  network service means the AGPL source-offer obligations apply to the whole
  service. Before productising, either buy the Enterprise licence or switch to a
  permissive detector behind the `Detector` protocol in `detection.py`: RT-DETR
  as released by Baidu/PaddleDetection or `lyuwenyu/RT-DETR` (Apache-2.0),
  RF-DETR (Apache-2.0 for the base sizes), YOLOX (Apache-2.0), YOLO-NAS code
  (Apache-2.0, but its pretrained weights carry a non-commercial licence, check),
  or torchvision's Faster R-CNN / RetinaNet / SSDlite (BSD-3). Check each
  checkpoint's licence and training-data terms separately, not just the code.
  `supervision` (MIT) and `trackers` (Apache-2.0) are fine.

### Pitch calibration (fixed camera)

Copy `configs/calibration.example.json`, and for >= 4 visible, non-collinear
landmarks write the pixel position (in the original video resolution) next to
the landmark name (names in `footballvision/pitch.py`, e.g. `corner_tl`,
`halfway_t`, `pa_l_tr`). Without a calibration the pipeline still writes tracks
(pixel coordinates only) but no pitch coordinates or top-down video.

### Calibration helper (headless, no GUI)

```bash
python -m footballvision calibrate frame match.mp4 -o frame.png          # still with a labelled pixel grid
#   --crop x0,y0,x1,y1 --zoom 2 helps to read small features; landmark names are printed
python -m footballvision calibrate solve match.mp4 \
    corner_tl=120,300 pa_l_tr=400,420 ga_l_tr=300,410 cc_l=900,700 \
    -o configs/my_calibration.json --preview preview.png
```
`solve` prints the per-landmark error in metres (a mis-clicked landmark shows up
as an outlier) and writes `preview.png` with the pitch model projected onto the
frame: it must sit on the real lines before you trust any metre-based number.
Landmarks include corners, halfway line ends, penalty/goal-area corners,
penalty spots and the centre circle (`cc_l/cc_r/cc_t/cc_b`). Calibrate on the
first processed frame (frame 0).

For hand-held or panning cameras add `--compensate-motion`: optical-flow
homographies are chained so frame 0's calibration applies to later frames
(measured: 14 ms/frame; blended frames 5 and 16 s apart line up on pitch lines,
see PLAN.md). Drift accumulates on long clips; a learned keypoint model is the
real fix.

## Usage

```bash
python -m footballvision track match.mp4 \
    --weights weights/yolo11n.pt --calibration configs/my_calibration.json \
    --stride 5 -o output/match1
python -m footballvision draw-pitch pitch.png
python -m footballvision viewer output/match1 --title "Match 1"   # H.264 videos + distance table -> output/match1/viewer/
scripts/start-viewer.sh      # serves output/*/viewer on a free port + cloudflared quick tunnel (URL in logs/viewer.url)
scripts/stop-viewer.sh      # also stops the watchdog
python scripts/make_synthetic_demo.py   # synthetic ground-truth run -> output/synthetic
```

Real-footage configs used for the measurements: `configs/clip1920.yaml`
(best recall, ~5.5 fps on 10 CPU cores) and `configs/clip1280.yaml`.

Outputs in the output dir:
- `tracks.csv`: `frame,time_s,track_id,cls,team,x_px,y_px,pitch_x,pitch_y,conf,x1,y1,x2,y2,interp`
  (`cls` is `player` or `ball`; ball `track_id` is -1; `team` 0/1 = the two kit
  colours, -1 unknown, -2 colour outlier = referee/goalkeeper/odd; `interp`=1 for
  interpolated ball rows (conf 0); boxes in original pixels; pitch coordinates in
  metres, origin top-left, 105 x 68 by default).
- `tracks.json`: same data grouped per frame, plus metadata (incl. timing, ball coverage).
- `overlay_raw.mp4`: boxes/ids/teams on the source video (not browser-playable; `viewer` re-encodes to H.264).
- `topdown.mp4`: tracked positions on a drawn pitch (needs calibration).

Configuration: `configs/default.yaml` (all keys in `footballvision/config.py`).

## Layout

```
footballvision/
  cli.py        entrypoint (python -m footballvision)
  config.py     dataclass config + YAML loading
  video.py      OpenCV ingestion
  detection.py  YOLO wrapper (lazy import)
  tracking.py   ByteTrack
  teams.py      jersey colour clustering
  pitch.py      landmarks + top-down drawing
  geometry.py   homography, foot points, smoothing
  keypoints.py  calibration / keypoint sources -> homography
  pipeline.py   glue; detector and keypoint source are injectable
  reproject.py  pitch-projection step on its own (new calibration -> pitch coords, no re-tracking)
  jobs.py       upload job queue (local server) + job runner process
  server.py     viewer server, public (allowlist) / local (all runs + upload API)
  export.py, render.py
  stats/ insights/ recommend/   Phase 2-4 stubs
tests/          synthetic geometry, teams, end-to-end with a fake detector
```

## Test footage

`data/` is gitignored. The clip measured in PLAN.md is "Match de football
France-Allemagne - 16 octobre 2018 - Phase de jeu (1)" by *Like tears in rain*,
Wikimedia Commons, CC BY-SA 4.0 (hand-held, from the stands, 1080p30, 17 s). Fetch:
`curl -L -o data/phase_de_jeu.ogv 'https://upload.wikimedia.org/wikipedia/commons/b/ba/Match_de_football_France-Allemagne_-_16_octobre_2018_-_Phase_de_jeu_%281%29.ogv'`
then `ffmpeg -i data/phase_de_jeu.ogv -an -c:v libx264 -crf 20 data/clip.mp4`.
Derived overlays may be shared with attribution and under the same licence.

## Known Phase 1 limitations (measured on that clip, see PLAN.md)

- Pitch mapping: manual calibration of the real clip was NOT achieved (too few
  unambiguous landmarks, hand-held, occluded touchline). Top-down/distance are
  validated only on synthetic data.
- Referee/goalkeeper: only a colour-outlier heuristic (team -2); goalkeeper was
  flagged inconsistently, referee not at all in the final 1920 px run.
- Team clustering is unreliable for far players (crops 8-15 px wide).
- Ball: COCO yolo11n finds it in about 10 % of frames at 1920 px; interpolation
  only bridges short gaps.
- Track fragmentation: 40 tracks for about 22 people in 17 s.
- Foot point = bottom-centre of the box; position error grows with distance.
- Pure CPU is 3-5x too slow for the 15 min target.

## Viewer (one UI, two servers)

`python -m footballvision viewer output/<run> --title ...` writes `output/<run>/viewer/` (H.264 + WebM overlay, `wall.json`
with per-frame positions, per-track stats and heatmaps, `tracks.csv`). There is ONE UI (`viewer_assets/app.html`, Cassette
Futurism, static, no build) served by `python -m footballvision serve --mode public|local`:

- `scripts/start-viewer.sh` = PUBLIC: serves only runs listed in `configs/public_allowlist.txt` (CC BY-SA clip + synthetic),
  behind a cloudflared quick tunnel with `scripts/watchdog.sh` (a restarted quick tunnel gets a NEW URL: read `logs/viewer.url`).
  The allowlist is enforced by the server (`footballvision/server.py`): other runs are not listed in `/runs.json` and every
  path under them returns 404 (tests: `tests/test_viewer_server.py`). Only add a run when its licence permits redistribution.
- `scripts/start-local-viewer.sh` = LOCAL: same UI, every run in `output/`, bound to 127.0.0.1:8766, no tunnel. Only this
  instance accepts uploads (see "Upload a video" below).
- UI (simplified 2026-12-17): clip select, the video with its NATIVE controls (the plot follows it: seek, play, pause, speed), the
  2D/3D plot in a fixed 16:10 box, and a fixed-size SELECTED panel below them (track id, team, time on screen, estimated distance/speed
  only when calibrated, heat + path, current position/speed, jersey always `n/a`). Selecting or clearing a track never moves the video
  or plot (checked). No table, no custom transport. Local viewer only: UPLOAD (modal, badge = active jobs) and CALIBRATE (badge =
  uncalibrated stretches). URL hash: `#run=<name>&view=3d&sel=<id>&t=<s>` (`ft=<s>` freezes the plot clock for screenshots).
- Batch: `python scripts/process_clips.py data/kaggle --prefix kaggle` (cut detection, wide-shot choice, pipeline, viewer).

## Upload a video (local viewer only)

`scripts/start-local-viewer.sh`, open http://127.0.0.1:8766/, press **UPLOAD** next to CLIP SELECT (a modal; its badge counts active jobs). Pick an mp4/mov/mkv/webm
(limit 2048 MB; change with `FV_MAX_UPLOAD_MB=4096 scripts/start-local-viewer.sh` or `serve --max-upload-mb`), optionally
"process only first N seconds" and a frame stride, then UPLOAD + PROCESS. The page shows an estimate computed from the clip length
before you upload, an upload transfer bar, and per job: stage, percent, a rough ETA, the log tail, errors and CANCEL. When a job is
done the clip appears in CLIP SELECT (no server restart) and OPEN CLIP jumps to it. Jobs keep running if you close or reload the page.

**CPU is slow.** Measured here (10 cores, 720p): detection/tracking 0.10 s per processed frame, auto-calibration about 9 s per
PnLCalib keyframe (one every 2 s of video) plus 0.10 s per frame for camera motion and the line check. A 60 s clip at stride 3
(500 processed frames) took 6.8 minutes end to end, i.e. about 0.8 s per processed frame overall; a 90-minute match would take
roughly 10 hours (the estimator says 10.3 h; 2,700 keyframes alone are about 7 h). The UI estimate uses these constants (`COST` in `jobs.py`); use "first N seconds" to try a short piece first.

What a job does (`footballvision/jobs.py`, one job at a time, each in its own process so CANCEL also stops ffmpeg/PnLCalib):
probe (ffprobe) -> prepare (ffmpeg: trim to N s, H.264, CFR, at most 1920 px wide) -> cut/shot detection (`shots.py`) ->
detection + tracking (`pipeline.run`, `configs/broadcast1280.yaml`) -> auto-calibration (`calibration/auto.py`, gated) ->
pitch projection (`reproject.py`) -> viewer videos (`viewer.py`). Result: `output/upload_<job id>/`. The upload itself is stored as
`data/uploads/<job id>/source.<ext>` (generated name; the client's file name is only used as a display title), with `job.json`
(state, survives reloads and server restarts) and `job.log`. Delete those folders yourself when you no longer need the footage.

Same thing with curl (raw body, not multipart; a non-form Content-Type is required):
```bash
curl -X POST -H 'Content-Type: video/mp4' --data-binary @data/kaggle/126.mp4 \
     'http://127.0.0.1:8766/api/upload?filename=126.mp4&max_seconds=60&stride=3'      # -> 202 {"id": ..., "run": ...}
curl http://127.0.0.1:8766/api/jobs/<id>                                              # status, percent, eta_s, log_tail, error
curl -X POST -H 'Content-Type: application/json' http://127.0.0.1:8766/api/jobs/<id>/cancel
```
API (local only; the public server answers 404 to all of it and its page never shows the upload UI): `GET /api/jobs`,
`GET /api/jobs/<id>`, `GET /api/estimate?duration=&fps=&stride=&max_seconds=`, `POST /api/upload`, `POST /api/jobs/<id>/cancel`,
`GET /api/runs/<run>/shots`, `GET /api/frame/<run>/<frame>.jpg`, `POST /api/calibration/<run>/solve`, `POST /api/calibration/<run>`,
`POST /api/runs/<run>/apply-calibration`. Requests must come from loopback with a `Host` of 127.0.0.1/localhost, and POSTs need a
non-form Content-Type, so another web page open in the same browser cannot post to it.

### Calibrating by hand (guided)

Pause where the pitch lines are visible and press **CALIBRATE** on the video (its badge counts the uncalibrated stretches left).
The calibration view opens on that frame and says which stretch it is in and how much one calibration covers: on a moving camera
about +-2.3 s (the click is propagated by camera-motion estimation and its confidence decays), on a static camera the whole stretch.
1. Click a point on the frame you can identify, then click the matching landmark on the pitch diagram (or the other way round).
   Amber rings on the diagram are landmarks that are probably visible (from the automatic guess for that frame, then from your fit).
   A magnifier follows the pointer for precise clicks.
2. From 4 pairs on, the server's least-squares solver fits the pitch after every change and draws the lines on the frame; the fit
   error is shown in metres with GOOD / OK / POOR (4 points always fit exactly, so they read UNCHECKED: add more, 8+ well spread).
   Red lines show how far each click is from its fitted landmark. Drag points to adjust; UNDO / CLEAR; Ctrl+Z.
3. APPLY saves the keyframe with the run (`viewer/calibration_manual.json`), re-runs only the pitch projection (no new tracking; merged per
   frame with the automatic calibration, whichever is more confident) and reports the coverage change for the clip and the stretch.
4. STRETCH > / < jumps to the next / previous uncalibrated stretch. Stretches where almost no players were tracked (close-ups,
   replays) are not offered; anything else without usable lines can be marked NOT CALIBRATABLE (`viewer/calibration_skips.json`).
This works for any local run whose video is available, not only uploads.

Headless checks (Playwright, cached Chromium; screenshots to `output/screenshots/`):
`python scripts/browser/check_layout.py` (layout stability on select/clear in 2D, 3D and on a phone, no table or custom controls, plot follows
the native video, public page has no upload/calibrate UI), `python scripts/browser/check_calibration_flow.py` (the whole guided flow on a scratch
copy of the uploaded clip 122 with known correspondences, including APPLY and the coverage change), `python scripts/browser/check_upload_ui.py
http://127.0.0.1:8766/ http://127.0.0.1:8765/ VIDEO` (upload with "first 5 s" and cancel it from the UI), `scripts/browser/check_pick_3d.py`.

## SoccerTrack v2 ground-truth evaluation (CC BY 4.0)

Dataset: SoccerTrack v2 (Scott, Uchida, Kuroda, Kim, Fujii, 2025, arXiv:2508.01802), https://huggingface.co/datasets/atomscott/soccertrack-v2
(gated: accept the terms, then `HF_TOKEN` or `~/.cache/huggingface/token`). Only match 118575 is downloaded (about 3.2 GB: annotations,
calibration, one 4-minute clip, GSR 1st half) into `data/soccertrack/` with `manifest.json` (licence + citation).
Code: `footballvision/soccertrack.py` (streaming loader for the documented schema quirks, fisheye+homography camera model),
`footballvision/evaluation.py`, `scripts/run_soccertrack.py` (pipeline on the clip), `scripts/eval_soccertrack.py` (writes
`output/soccertrack_eval.json`), `scripts/build_soccertrack_viewer.py` (viewer run with a GT toggle). Results and caveats: PLAN.md.
Attribution (shown on the viewer page): SoccerTrack v2, CC BY 4.0; changes: re-encoded, detections and tracks overlaid.

## Player IDs and ball: options and measured effect (see docs/TRACKING-RESULTS.md)

All off by default (old behaviour); measured on SoccerTrack v2 with a held-out match (117093) never used for tuning.

| Config key | What it does | Held-out effect |
|---|---|---|
| `tracking.pitch_iou_w: 2.0` | pitch-metres tracker also uses image-space overlap of the track's last box (shifted by its pixel velocity) | MOTA 0.578 -> 0.600, IDF1 0.285 -> 0.309, switches 529 -> 455 |
| `tracking.pitch_max_missed: 30` | a lost track survives 6 s at 5 fps instead of 3 s | fewer fragments (272 -> 181 tracks) |
| `tracking.pitch_colour_w: 0.3` | soft jersey-colour term in the association cost (a hard colour gate was much worse: noisy crops) | with the rest: IDF1 0.348, switches 425 |
| `tracking.stitch: true` | offline joining of fragments across detection gaps (speed / team / colour plausibility, no time overlap, not across shot cuts in pixel mode) | almost nothing once the track memory is 6 s; kept as an option |
| `tracking.min_track_frames: 5` | drop flickering tracks shorter than 5 processed frames | small precision gain |
| `detection.ball_filter: viterbi` (+ `ball_candidates: 20`, `ball_conf: 0.02`) | scores every ball candidate, removes static spots (penalty spot, lights), picks the most plausible path over the whole clip | ball precision 0.13 -> 0.62, recall 0.02 -> 0.14 |
| `detection.ball_motion: true` + `ball_classifier: weights/ball_clf_soccertrack.joblib` | FIXED cameras only: motion-blob candidates scored by a classifier trained on SoccerTrack match 118575 | recall 0.17 / 0.23, ball shown in 95 % of frames, precision 0.35 / 0.24 |
| `detection.ball_static_pitch: true` | basic ball filter: drop detections stuck on one pitch spot (> 20 % of calibrated detections in a 3 x 3 m neighbourhood) | removes the penalty spot that was 45 % of the "ball" positions of uploaded clip 122 |

Profiles: `configs/soccertrack_tracked.yaml` (all of the above except `ball_static_pitch`, panorama) and `configs/broadcast1280_tracked.yaml` (stitching,
short-track removal, `ball_static_pitch`; NOT the viterbi ball path, which halved the ball coverage on broadcast clip 126 and cannot be tuned without
ground truth, and no motion candidates or classifier, which assume a fixed camera). The upload job uses the broadcast "improved" profile by default
(TRACKING selector in the upload modal, `profile=baseline` in the API for the old behaviour). Experiment tooling: `scripts/st_cache_dets.py`,
`scripts/st_experiment.py`, `scripts/st_results_table.py`, `scripts/train_ball_classifier.py`, `scripts/st_timing.py`; evaluation `footballvision/st_eval.py`.
The ball classifier is ours (scikit-learn, BSD-3), trained on CC BY 4.0 SoccerTrack v2 data: keep the attribution if it is redistributed.

## Automatic calibration (see docs/CALIBRATION.md)

```bash
git clone --depth 1 https://github.com/mguti97/PnLCalib third_party/PnLCalib      # GPL-2.0+ code, kept OUT of our tree and run in its own process
curl -L -o weights/pnlcalib/SV_kp    https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp      # CC BY 4.0 weights, no login
curl -L -o weights/pnlcalib/SV_lines https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines
python -m footballvision calibrate-auto shot.mp4 -o output/run/calibration.json           # keyframes + camera-motion propagation + confidence gate
python -m footballvision track shot.mp4 -c configs/broadcast1280.yaml -o output/run       # with pitch.auto_calibration: output/run/calibration.json in the config
python scripts/calibration_preview.py shot.mp4 output/run/calibration.json preview.jpg    # reprojected lines + confidence on 8 frames
```
Frames below the confidence gate (0.5) get NO pitch coordinates: positions, distance and speed are n/a there. The viewer shows a
frame-confidence lamp, a LINES toggle that draws the reprojected pitch on the video, and (local viewer only) a CALIBRATE button for
the guided click calibration (see "Calibrating by hand"; by hand on the command line: `calibrate-auto --manual calibration_manual.json`).
