# FootballVision - Project Plan

Video analysis for amateur and youth clubs. A coach uploads match or training
footage; the system tracks players and ball, builds a top-down tactical view,
produces per-player and team stats, and finally recommends where the team
breaks down as a unit and which passing/positioning options were better.

Status: Phase 1 is a **technical experiment** (skeleton in this repo). The
point of Phase 1 is to find out whether tracking + pitch mapping is good enough
on real, messy amateur footage to build anything on top of it.

## Guiding constraints

- Footage is bad: phone on a tripod or hand-held, a parent filming from the
  touchline, sometimes a fixed wide camera, rarely broadcast quality.
- Users are volunteer coaches: no ML knowledge, little time, no GPU.
- Turnaround target: **report ready < 15 minutes after upload** (for a
  ~90 min match, see "Latency budget" below).
- Privacy: youth footage means children. Consent, retention limits and
  EU/UK-style data handling are product requirements, not afterthoughts.

## Phases

### Phase 1 - Tracking and 2D mapping (current)

Goal: from a video, produce per-frame player/ball positions on a 105x68 m pitch.

- Ingest video (OpenCV), optional frame stride and resize.
- Detect players, referees and ball (Ultralytics YOLO).
- Multi-object tracking (ByteTrack through `supervision`), stable track ids.
- Team assignment by jersey colour clustering (KMeans, per-track majority vote).
- Pitch registration: image -> pitch homography from keypoints (manual
  calibration first; learned keypoint model second), with temporal smoothing.
- Outputs: `tracks.csv`, `tracks.json`, top-down overlay video.

Exit criteria (measured on 10-20 labelled clips from partner clubs):
- Player detection recall >= 85 % within the calibrated pitch area.
- Track identity switches <= 1 per player per 5 min (IDF1 >= 0.7).
- Median pitch-position error <= 2.5 m (checked against hand-annotated points).
- Ball found in >= 60 % of frames (it is hard; interpolation fills gaps).
- Team assignment accuracy >= 90 % per track.

Coach validation (3-5 amateur/youth coaches):
- Recruit 3-5 coaches (mix of youth, grassroots adult; at least one with a
  fixed camera and one phone-on-touchline).
- Each supplies 1-2 clips. We show the top-down replay side by side with the
  original video in a 30-45 min session.
- Questions: "Do the dots match what you saw?" "What looks wrong first?"
  "Would you trust a stat derived from this?" Record every mismatch with a
  timestamp; this becomes the labelled failure set.
- Go/no-go: at least 3 of 5 coaches say the replay is recognisably their game
  and the failure rate is within exit criteria.

### Phase 2 - Stats

Modules: `footballvision.stats` (stubs).
- Heatmaps per player and team.
- Distance covered, speed zones, sprint counts (needs metre-accurate mapping).
- Possession estimation and pass detection (ball-to-player attribution) -> pass maps.
- Team shape: centroid, width, depth, line heights, compactness, spacing.

Validation (3-5 coaches): present a one-page stat sheet per player and team.
Check against what coaches know (who covers most ground, where the winger
operates). Ask which 3 numbers they would actually use. Cross-check distance
against a GPS vest where a club has one.

### Phase 3 - Insights

Modules: `footballvision.insights` (stubs).
- Line detection (defence/midfield/attack) and gaps between lines.
- Spacing violations (too far apart, too narrow, isolated players).
- Transition detection (possession change) and time-to-reorganise.
- Key moment detection (turnovers in dangerous zones, long ball losses,
  chances) with video timestamps so coaches can jump to the clip.

Validation: coaches watch the top 10 flagged moments per match and rate each
"useful / obvious / wrong". Target >= 60 % useful, <= 15 % wrong. Compare with
moments the coach picked unaided (recall of coach-chosen moments).

### Phase 4 - Recommendations

Modules: `footballvision.recommend` (stubs).
- Scoring-threat model: expected threat (xT-style grid) learned from open
  event data, adapted to youth/amateur pitch sizes and pace.
- For each possession moment, rank passing and positioning options by
  threat gain times completion probability.
- "Where does the team break down as a unit": aggregate insights into a few
  ranked, plain-language findings with clips.

Validation: coaches run one real training week using the recommendations
and report whether they changed a session plan. Blind comparison: coach ranks
options first, then see model ranking; measure agreement and usefulness of
disagreements. Be explicit that this is advice, not ground truth.

## Phase 1 measured results (first real footage, 2026-12-17)

Test input: one 17 s hand-held clip from the stands (1080p30, CC BY-SA 4.0,
Wikimedia Commons; see README "Test footage"), plus a synthetic ground-truth
clip. Hardware: 10 CPU cores (WSL2), no GPU. Detector: yolo11n COCO weights,
every 3rd frame (170 frames). One clip is an anecdote, not a benchmark; there
are no labels, so recall/IDF1 below are visual judgements from overlay frames.

| Item | Result |
|---|---|
| Speed, imgsz 1920 | 0.18 s/frame end to end (5.5 fps), detection 0.163 s of it |
| Speed, imgsz 1280 | 0.115 s/frame (8.7 fps) |
| Speed, imgsz 960 | about 0.06 s/frame (detector benchmark 0.048 s; not run end to end) |
| Projected 90 min match, 25 fps, stride 5 (27k frames), CPU | 1920: about 81 min; 1280: about 52 min; 960: about 27 min. Goal is 15 min, so CPU misses by 2-5x |
| GPU | not available here, not measured. Needs roughly 30 frames/s at 1920 px for stride 5 in 15 min; a mid-range GPU is plausible but unverified |
| Camera-motion compensation | 14 ms/frame; blending frames 5 s and 16 s apart shows pitch lines, goal and boards aligned (hand-held, about 100 px drift) |
| Players per frame | 10 at 1280 px vs 16 at 1920 px; roughly 22 people are on the pitch, far ones are 25-30 px tall. Recall at 960/1280 is clearly insufficient; at 1920 most near/mid players are found, far ones are missed |
| Non-players | Photographers/stewards on the touchline and spectators were detected as players until a grass-mask foot test was added; after it none remain on the clip's overlay frames |
| Teams | After rework (median kit colour per track, offline KMeans, outlier class) near/mid players are mostly right visually; far dark-kit players (crops 8-15 px wide) are misassigned or left as unknown. No quantified accuracy; do not claim 90 % |
| Referee / goalkeeper | Outlier class (-2) catches them only sometimes; the orange goalkeeper was flagged at 1280 px but not in the final 1920 px run. Unsolved; needs a role-aware detector or crop embeddings |
| Ball | yolo11n finds the ball in about 10 % of processed frames at 1920 px (conf >= 0.1) and effectively never at 1280 px. False positives on boards/crowd are gated by a pitch-proximity test, static-spot removal and a speed gate; remaining detections form two plausible flight paths. Interpolation gap <= 1 s. Target of 60 % is far away |
| Tracks / ID switches | 40 tracks for about 22 people in 17 s: heavy fragmentation (occlusion, small boxes, stride 3). Not meeting the 1 switch / player / 5 min target |
| Pitch mapping on the real clip | NOT achieved. The calibration helper works, but reliable landmarks could not be identified by eye in this wide, oblique, partly occluded view (the solve step flagged my guesses as inconsistent by 12 m). So there is no top-down, no metric error and no distance for the real clip |
| Pitch mapping + distance, synthetic | Oracle detector with 1 px noise and 8 % dropouts: median position error 0.19 m, p90 0.40 m; total distance 563 m vs 561 m truth after 0.6 s smoothing. Unsmoothed it was 1222 m (2.2x too high): jitter integrates. This validates the maths, nothing about real detection |

Conclusions so far:
1. The skeleton runs end to end on real footage and the failure modes are the
   ones predicted in the risk table; none is a surprise, all are still open.
2. Small-object detection dominates: players 25-60 px tall need >= 1920 px input
   or tiling, which makes CPU inference unusable for the SLA. Budget a GPU worker
   (and measure cost per match) before anything else.
3. COCO weights are not enough for ball, referee, goalkeeper. Fine-tuning on
   football data (players/GK/referee/ball) is the highest-value next step.
4. Manual landmark calibration only works when lines are clearly visible; for
   stand-view hand-held footage a learned pitch-keypoint model is required.
5. Per-player stats need track merging (re-identification across occlusions);
   until then "distance per player" is really "distance per track".

Next steps (ordered): (a) get GPU timing and a football-tuned detector with
referee/GK/ball classes; (b) label 3-5 clips (boxes, ids, team, 10 pitch points
every few seconds) to turn the exit criteria into numbers; (c) learned
keypoint model + per-frame homography; (d) tracklet merging by appearance;
(e) decide the detector licence (below) before building on it.

## Flicker diagnosis and fix (measured with `scripts/flicker_metrics.py`)

Evidence on the real clip (169 processed frames) and the synthetic clip, before the fix:

| Suspect | Finding |
|---|---|
| Track ID churn | Real: 40 tracks for about 22 people (3 tracks of <= 5 frames). Contributes, but is not the main blinker |
| Boxes blinking off/on (MAIN CAUSE) | The tracker emits nothing for a frame when the detector misses a player: real clip had 95 gaps in 26 of 40 tracks; synthetic 795 gaps in 22 of 22 tracks (8 % dropouts). Visible player count changed by 0.9 (real) / 1.4 (synthetic) per frame |
| Position/box jitter | Foot position second difference (a jitter measure that ignores steady motion): median 0.050, p90 0.139 body heights (real); 0.089 / 0.203 (synthetic). Box height changed by 2.6 % median, 9.7 % p90 between frames |
| Team/class flips | 0 per track: teams are assigned once per track offline, so this is not a cause |
| Ball dropping in and out | Real: ball on screen in 10 % of frames in 4 separate appearances. Genuine flicker, but a detector limit; interpolation already bridges gaps up to 1 s |
| Viewer: step updates and clock desync | The plot used to step at the processed frame rate (10 fps for stride 3) and read `video.currentTime`, which lags the presented frame. Not measured in a real browser, so this is reasoning plus code inspection, not a number |
| CSS flicker animation | Only the LINK lamp blinks, disabled under reduced motion; scanlines are static. Not a cause |

Fixes: (1) `smooth.fill_gaps` bridges detector misses of up to 8 processed frames by interpolation (rows flagged `interp=1`);
(2) `smooth.smooth_tracks` applies a centred triangular window (5 frames, zero lag) to boxes and positions;
(3) viewer samples are interpolated between processed frames by track id and driven by `requestVideoFrameCallback`
(presented media time) with a `requestAnimationFrame` fallback, redrawing only when the time changed.

After (same clips): real gaps 95 -> 3; foot second-difference median 0.050 -> 0.009, p90 0.139 -> 0.026; box height change
median 2.6 % -> 0.8 %; visible-count change 0.89 -> 0.29 per frame. Synthetic: gaps 795 -> 0, jitter median 0.089 -> 0.010,
p90 0.203 -> 0.022, count change 1.42 -> 0.05; median position error 0.19 m -> 0.10 m; total distance 547 m vs truth 561 m
(-2.5 %; the distance smoothing window was retuned to 0.45 s because the data is now pre-smoothed). Remaining: ID churn and
ball dropouts on real footage. Interpolated rows are invented positions, so `interp=1` rows should be excluded from any
stat that needs measurements; distance currently includes them (bounded: gaps <= 8 frames).

## 3D simulation: investigation and prototype

Prototype: the "3D" tab next to the 2D plot (`scene3d.js`, three.js r160 vendored under `viewer_assets/vendor/three/`, MIT,
no CDN). Players are coloured boxes, the ball a sphere, orbit camera, same video clock and the same interpolated samples as
the 2D plot (play/pause/scrub drive both), OrbitControls damping off under `prefers-reduced-motion`. Checked: renders in
headless Chromium (software GL) on the synthetic clip with 22 blocks at t = 8 s. Unchecked: real GPU frame rate, touch orbit,
Safari, the 3D view on a real calibrated clip (none exists yet).

Options: three.js (chosen: no build step, tiny API, vendored 670 kB min, OrbitControls included); Babylon.js (heavier, nicer
tooling, 3 MB+); raw WebGL/regl (more code for nothing); Unity/Unreal WebGL export (heavy, wrong for a static page);
PlayCanvas (good editor, hosted-flavoured). Move to three.js + glTF models only when player models/animation matter.
From calibrated pitch coordinates to 3D: pitch metres map directly to world x (length) and z (width), y up; 105 x 68 m plane.
Player body height 1.8 m (drawn about 1.8x too big on purpose so it reads at pitch scale). Uncalibrated clips: no metres
exist; the prototype lays pixel coordinates on a plane scaled to 105 m wide, flagged "not metres", which is a debug view,
not a simulation. Real support needs the learned pitch-keypoint homography (also fixes 2D). Ball height: not estimated;
the ball sits on the ground. Options for later: parabolic fit between the ball detections when apparent size/speed
imply flight, use monocular ball-size cue plus a physics prior (gravity), or multi-camera triangulation (not available
for amateur footage); treat height as decorative until validated. Performance: 22 boxes + 1 sphere + about 100 line segments,
meshes reused per track id (no per-frame allocation), render only on the video clock, 2x pixel-ratio cap; trivially
cheap on phones, the cost will be models/shadows. Camera presets (tactical high view, broadcast side view, follow-ball)
are the obvious next step.

## Kaggle clips (7 local broadcast highlight clips, 720p25) - measured findings

Source: owner-supplied files in `data/kaggle/` (`manifest.json`: names, codec, resolution, duration, size). Dataset
`shreyamainkar/football-soccer-videos-dataset`; the licence is NOT documented here, so everything is LOCAL ONLY: the runs are
`output/kaggle_*`, they are not in `configs/public_allowlist.txt`, and the public server returns 404 for them (tested).
They are highlight reels (23-41 shots per clip, many replays, close-ups, graphic wipes), not continuous matches.
Pipeline for them: `configs/broadcast1280.yaml` (imgsz 1280, stride 3, camera-motion compensation, tracking in stabilised
coordinates), speed on 10 CPU cores 6.0-6.4 fps end to end (including detection of 5 sample frames per candidate shot not counted).
Per-clip results: `output/kaggle_results.json`. The processed window is the longest (up to 30 s) "wide" shot:

| Clip | Length | Shots / wide | Window | Players/frame | Tracks (median len, frames) | Ball in frames | Close-up frames skipped | Calibration potential |
|---|---|---|---|---|---|---|---|---|
| 10 | 207 s | 23 / 11 | 69.4 s +30 s | 10.3 | 87 (20) | 83 % | 24 of 250 | partial: box + 6-yard lines in the first seconds, then replay/close-up/title card inside the window |
| 108 | 256 s | 25 / 8 | 58.7 s +30 s | 11.9 | 93 (17) | 88 % | 42 of 250 | poor: starts as a close-up, strong pan and zoom |
| 112 | 199 s | 29 / 10 | 36.7 s +14.6 s | 17.4 | 37 (43) | 93 % | 0 of 122 | good: penalty area lines visible, mild pan |
| 118 | 128 s | 3 / 1 | 5 s +30 s | 11.5 | 82 (30) | 90 % | 0 of 250 | poor: first part is a stand/touchline view, later a goalmouth melee; ball figure is not trustworthy |
| 122 | 202 s | 29 / 10 | 107.1 s +20.2 s | 11.6 | 35 (49) | 67 % | 18 of 169 | partial: starts with a close-up and a graphic wipe, then a usable wide shot |
| 125 | 356 s | 41 / 11 | 20.5 s +30 s | 12.2 | 115 (19) | 80 % | 0 of 250 | best: full-width pitch with centre circle and halfway line, camera pans/zooms so needs per-frame calibration |
| 126 | 211 s | 34 / 12 | 7.0 s +10.1 s | 16.8 | 26 (65.5) | 60 % | 0 of 84 | good: box lines visible, slow pan |

Notes on the numbers. "Players/frame" counts everything on the pitch the detector calls a person (players, referee, goalkeepers,
sometimes a coach at the line); a full pitch holds about 23, so counts of 10-12 mean far-side and edge-of-frame players are
missed or the shot is a mid-range view. "Ball in frames" includes up to 1 s interpolation; a manual check of 24 detections
on clip 108 found about 20 true balls (roughly 80 % precision at conf >= 0.1; the false ones were boot/sock blobs at conf < 0.3).
Recall is unknown (no labels). "Tracks" are far above the real number of people (about 22-25 in the window): fragmentation
remains 1.5-4x. Calibration potential is a human judgement from overlay frames; no clip has been calibrated.

What was fixed because of these clips (all measured/verified on them):
1. Close-up and replay rejection: grass fraction alone passed player close-ups and stands views. `classify_shot` now needs
   several people standing ON the pitch (grass test at the feet) with median height <= 40 % of the frame. The pipeline also
   skips frames whose median person height exceeds 35 % of the frame (`tracking.closeup_person_h`) and resets the tracker.
   Cut detection uses histogram < 0.4 OR gray difference > 60 (the first setting, > 28, produced 145 "cuts" in a 256 s clip because
   fast pans look like cuts). It still misses dissolves, wipes and gradual zooms, which is why windows still contain non-wide frames.
2. ID fragmentation under camera motion: ByteTrack's IoU matching breaks when the camera pans. Tracking now runs in frame-0
   coordinates (boxes warped by the optical-flow homography, boxes snapped back to the real detection by IoU). Same 30 s shot,
   same detections: clip 108 164 -> 96 tracks (median length 11 -> 20 frames), clip 125 152 -> 96 (12 -> 27). Wild homographies
   (fast zoom, wipes) are rejected and reset the tracker; before that guard a zoom produced huge garbage boxes.
3. Detection at distance on 720p: 1280 px input is enough for the wide shots here (players 40-100 px tall); the 1920 px config used
   for the 1080p stand clip would only upsample, at 2.2x the cost.
4. Referee/goalkeeper: the colour-outlier class catches the referee in many shots (yellow/orange kit) but not reliably, and
   goalkeepers in similar-colour kits are still counted as outfield players. Not solved; it needs a role-aware detector.
5. Ball: usable on broadcast footage (larger ball, more interpolation) unlike the stand clip; still lost under zoom and in crowds of legs.

Unsolved: dissolve/wipe/zoom shot boundaries; missed far-side players; fragmentation; referee/goalkeeper roles; per-frame pitch
calibration (needs a learned keypoint model, see the calibration notes). Clips recommended for the next phase (calibration and
per-frame homography work): **125** (full-width), **112** and **126** (clean mid-range shots). Avoid 108 and 118 until shot
selection is better.

## Selecting players: what the info panel can and cannot say

Click/tap a player or the ball (2D or 3D) or a table row: track id, team cluster, time on screen (first/last second, percent of
samples measured vs interpolated), estimated distance/average/max speed (only when the clip is calibrated; marked ESTIMATE),
position and speed now, heat grid (calibrated) and path trail, highlight ring in both views (shared selection and 2D/3D state,
pointer events so touch works). Browser-checked with Playwright on the synthetic clip: 2D click, 3D click (player and ball), orbit
drag does not change the selection, table row, clip switch, touch tap. Unit tests cover the stats (`tests/test_viewer_server.py`).
A "player" is a track: after an ID switch the same person is a new entry, so distance is per track and a lower bound.

Jersey number: always `n/a`, never guessed. Findings: (1) in these clips a back number is legible only in close shots or when the
player faces away at <= 15 m; in wide shots torsos are 15-40 px wide, digits 4-10 px, which is below what scene-text/digit
classifiers need (roughly >= 16-20 px digit height) and numbers are mostly hidden by pose. Clip 122/10 close-ups show clearly
readable numbers, but those frames are exactly the ones skipped. (2) Realistic approach for later: detect torso with a pose or
person-part model, keep only crops that pass a legibility classifier, run a small digit recogniser (two-digit CNN/transformer
trained on a jersey-number dataset such as SoccerNet's jersey-number task; check its licence and the AGPL status of any pose
model), and aggregate predictions over the whole track with voting, so one confident reading identifies a person across the clip.
(3) Alternative needing no vision model: roster + formation alignment entered by the coach (assign tracks to names manually,
which also solves ID-switch merging). Neither is built; the UI shows `n/a`.


## SoccerTrack v2 ground-truth evaluation (first real numbers)

Dataset: SoccerTrack v2 (Scott, Uchida, Kuroda, Kim, Fujii, 2025, arXiv:2508.01802), CC BY 4.0, code MIT; gated on Hugging Face (auto);
10 university matches filmed by a fixed stitched panorama (4096 x 1080 mot clips, 25 fps). Downloaded for ONE match only: 118575
(M3, train split), 3.2 GB: mot ground truth + the paired 4-minute clip (6000 frames, 22 players boxed every frame), GSR annotations
for the 1st half (2.7 GB JSON: pitch positions, roles, team sides, jersey numbers), ball track, BAS events, raw calibration
(65 hand-annotated keypoints, fisheye intrinsics, homography). Not downloaded: the 20 panorama videos (3.3-6.9 GB each; ranged
download is not possible for a trim without them), other matches. Manifest with licence and citation: `data/soccertrack/manifest.json`.

How the evaluation works (`scripts/run_soccertrack.py`, `scripts/eval_soccertrack.py`, `footballvision/soccertrack.py`, `footballvision/evaluation.py`):
- Camera model: the dataset's own calibration, not manual landmarks. Raw pixel -> `cv2.fisheye.undistortPoints(K, D, P=Knew)` -> inverse of
  `homography.npy` -> pitch metres. A single homography on raw pixels is useless on this panorama (tens of metres of error); with the
  fisheye step the 65 keypoints reproject with a median 3.9 px. The pipeline got a `point_mapper` hook for such non-linear cameras.
- Alignment: the mot clip starts at GSR frame 6001 (found by Hungarian matching of mapped foot points against GSR pitch positions,
  mean distance 1.64 m, 22/22 links with 0.99 vote purity). Box IoU alignment failed because GSR `bbox_image` boxes are NOT person boxes
  (they are 1.3-1.6x wider/0.9x as tall as the mot boxes), so image-space scoring uses mot boxes and pitch/team/role scoring uses GSR.
- GS-HOTA (the dataset's `gs_hota.py`) was NOT run: it needs the SoccerNet GS scorer layout and whole 2.7 GB halves, and scores pitch space only.
  MOTA/IDF1/ID switches come from `motmetrics`. No HOTA number is claimed.
- Loader quirks handled with tests (`tests/test_soccertrack.py`): COCO-object layout, string image ids, nested attributes, string jersey/floats,
  degenerate bbox_pitch triplet (middle point only), wrong declared dimensions, placeholder/pitch/camera records, streaming (ijson, 33 s for a half).

Pipeline settings: yolo11n COCO, imgsz 3840 (the 22 players are 33-66 px tall, median 44 px; recall on 5 sample frames was 0.65 at 1920,
0.76 at 2560, 0.91 at 3840), stride 5, grass filter, pitch-space tracker, HSV kit colours, `pitch.drop_outside_m: 1.5`.
Measured on 1200 processed frames (4 minutes), CPU only: detection 0.34 s/frame at 3840 px, whole pipeline 0.36 s/frame, so a 90-minute match at
stride 5 (27k frames) would take about 2.7 hours on 10 CPU cores, 11x the 15-minute budget; a GPU is mandatory for this camera.

| Metric (vs ground truth) | Result |
|---|---|
| Player detection, IoU 0.5 (all rows incl. gap-fill) | recall **0.886**, precision **0.832** (measured detections only: 0.815 / 0.866) |
| MOTA / MOTP(IoU distance) | **0.69** / 0.217 |
| IDF1 | **0.28** (target in PLAN Phase 1: >= 0.7) |
| ID switches | 430 over 22 players in 4 min = **24 per player per 5 min** (target: <= 1) |
| Mostly tracked / mostly lost | 18 of 22 / 0 |
| Pitch position error (our foot point vs GSR, metres) | median **1.14**, mean 1.75, p90 3.93; 73 % within 2 m, 94 % within 5 m |
| Calibration-only floor (GT box foot through the dataset camera vs GSR) | median 1.26, p90 3.81: our error is at the floor, i.e. the camera model and annotation noise dominate, not our detections |
| Team accuracy | per detection **0.84**, per track **0.91** (blue vs beige kits) |
| Goalkeeper / outfield flagged as "other" | 0 % / 0 %: the outlier class never fired, goalkeepers are not separated |
| Referee identification | not scoreable: this half's GSR has no referee records (only 20 players + 2 goalkeepers per frame) |
| Ball | useless here: 86 measured detections in 1200 frames (7 %), median error 78 m = false positives (ball is about 6 px); reference ball is a reconstruction anyway |
| Jersey numbers | not attempted (n/a) |

What changed because of the ground truth (before/after on this clip):
1. Kit colour feature: the Lab "most unlike grass" feature that was tuned on broadcast white-vs-dark kits scored 0.56 on blue vs beige; plain HSV (median of non-grass pixels) 0.94 in an offline test on 700 crops, and 0.84/0.91 in the pipeline. Choose the colour space per footage or use a learned embedding.
2. Tracking: ByteTrack (IoU, defaults) gave IDF1 0.25 / 500 switches / 290 tracks; a longer buffer made no difference (0.25 / 575). A new constant-velocity tracker that associates in pitch metres (`tracking.method: pitch`) gave recall 0.78 -> 0.89, IDF1 0.27, 433 switches. Switches cluster where players bunch up (corners, set pieces) and after 1-2 s detector gaps; there are 4-6 extra false detections per frame (staff, bench). IDF1 stays far below target: appearance cues and track merging are required.
3. Dropping players mapped more than 1.5 m outside the pitch: precision 0.76 -> 0.83, MOTA 0.59 -> 0.69.
4. Frame offset search had been too narrow (found 6000 vs true 6001); fixed to +-40 frames.

Honest conclusions: (a) the earlier pitch-mapping and team claims now have numbers: with the dataset's calibration, position error is about 1.1 m median (floor 1.26 m); (b) detection recall at 0.89 needs 3840 px input, i.e. GPU; (c) identity is the weak point (IDF1 0.28), not detection or geometry; (d) ball and referee/goalkeeper roles are not solved by COCO yolo11n; (e) one clip of one match is still an anecdote: the 4-minute clip has a corner/set-piece sequence that is hard for tracking.

What SoccerTrack v2 can do for the later phases (not built): Phase 2 stats: exact pitch trajectories and jersey-linked player ids to validate distance/speed/heatmaps (GSR + `player_id` across halves). Phase 3 key moments: 21,428 BAS events (12 classes: passes, shots, ... with acting team and actor ids) to train/score event and key-moment detection. Number recognition: jersey numbers for 22 players per frame in GSR (null when unreadable) as labels for a legibility + digit classifier on crops from the full-resolution panorama videos (needs the 3-7 GB videos). Detector training with a permissive licence: boxes for 22 players on 20 half-matches (mot) plus GSR-derived boxes (check box quality, see above) to fine-tune an Apache-2.0 detector (RT-DETR / RF-DETR) and a goalkeeper class (GSR roles). Ball: only a reconstructed track, so it cannot train a ball detector.

Licensing/attribution: CC BY 4.0 allows sharing and adapting, including commercially, with attribution, a licence link and an indication of changes. The public viewer therefore serves this run (allowlist `soccertrack_118575`) and prints the citation, source and "re-encoded, annotated" on the page. Code in the dataset repo is MIT. The release is pseudonymised (jersey numbers and integer ids only). Check the dataset card again before any commercial training use and cite arXiv:2508.01802.

## Pitch calibration across camera angles (2026-12-17; details and tables in docs/CALIBRATION.md)

Built: `footballvision/calibration/` (keyframes from PnLCalib in a separate process + camera-motion propagation + independent line-support
check + plausibility + confidence gate at 0.5 + temporal smoothing + file format), `calibrate-auto` CLI, pipeline option `pitch.auto_calibration`,
viewer status lamps / reprojected-lines toggle / click-to-calibrate (local server only). Gated frames have NO pitch coordinates, distance or speed.

Chosen option: learned keypoints on keyframes (PnLCalib; code GPL-2.0+, weights CC BY 4.0, public download, no agreement needed for inference;
SoccerNet data needs an NDA form and was not requested), propagated by our motion estimation, verified by our own line check. Alternatives
checked: TVCalib (MIT code, weights licence unstated), SoccerNet baseline (no licence, Google Drive weights), Roboflow pitch keypoints (API key, YOLO-pose AGPL terms).

Measured:
- Share of frames calibrated on the Kaggle shots: 10: 20 %, 108: 17 %, 112: 76 %, 118: 40 %, 122: 14 %, 125: 32 %, 126: 87 %; CC BY-SA stand-view clip 0 % (no keypoints found).
  High coverage only where shots are long and wide (126, 112); highlight reels with replays/close-ups stay low. Frame confidences and jitter (0.04-0.10 m median per step) are in docs/CALIBRATION.md.
- Fixed panorama (SoccerTrack v2): automatic calibration found 0 keypoints in 8/8 frames. With the dataset's 65 keypoints, simulated clicks give 1.4-1.7 m median error vs ground truth with 8-32 landmarks at 3 px noise
  (dataset's own calibration: 1.08 m; 4 landmarks: 46 m; 10 px noise with 8 landmarks: 3.8 m).
- Visual checks: calibrated broadcast frames at conf >= 0.7 align on boxes/arcs/circle; a few accepted frames (conf 0.54-0.62 on clip 125) are off, and player speeds above 11 m/s occur in 0.3-5 % of calibrated samples
  (max 93 m/s on clip 125): the gate is a filter, not a guarantee.
- Cost: 4.2-5.4 s per keyframe on 10 CPU cores; whole calibration 0.2-0.3 s per processed frame; a 90-minute match on CPU would take about 6 h. Needs a GPU for the networks and faster motion code.

Open: a permissive keypoint model trained on our own data (SoccerNet-calibration needs the NDA form; SoccerTrack v2 is CC BY 4.0 but panoramic); youth/small pitch sizes; panoramas need a one-off per-camera click calibration; verifying panoramas by lines is unreliable (thin lines).

## Upload in the local viewer (2026-12-17; how-to in README "Upload a video")

Built: UPLOAD panel in the LOCAL viewer only (127.0.0.1:8766). The file is streamed to `data/uploads/<job>/source.<ext>` (generated name,
type checked by extension AND magic bytes, size limit 2 GB configurable, free-space check) and processed by a one-at-a-time job queue
(`footballvision/jobs.py`): each job is its own process group, so CANCEL also kills ffmpeg/PnLCalib; state in `job.json` survives page reloads
and server restarts (a running child is re-adopted, a dead one marked failed). Steps reuse existing code: ffprobe -> ffmpeg trim/normalise ->
`shots.detect_cuts/classify_shot` -> `pipeline.run` -> `calibration.auto.calibrate_video` -> `reproject.project_run` (new: the pitch-projection
step on its own) -> `viewer.build_viewer`. The finished run is listed in CLIP SELECT without a restart. Public mode has no job queue, no
upload UI and 404s every `/api/*` URL (tested). The local write API also refuses non-loopback peers, foreign `Host` headers and
CORS-"simple" content types (a web page in the same browser cannot post to it).

Calibration fallback: wide shots with < 50 % of frames above the gate are flagged; the viewer offers CLICK TO CALIBRATE on a clean frame in the
middle of each uncalibrated stretch, SOLVE uses the existing least-squares solver on the server and draws the reprojected lines, ACCEPT stores the
keyframe in `viewer/calibration_manual.json`, APPLY TO RUN propagates the clicks (camera motion), merges per frame with the automatic calibration
(more confident wins) and re-runs only projection + viewer data. Projection after tracking equals inline projection except next to gated frames, where
inline smoothing was one-sided (0.25 m bias in the test); projecting the smoothed pixel position avoids that.

Measured end to end (curl uploads of Kaggle clips, 10 CPU cores, 720p25, stride 3, config broadcast1280):
| Clip, first N s | Processed frames | Wall time (estimate) | Tracking | Auto-calibration | Shots (wide) | Frames calibrated | Flagged for clicks |
|---|---|---|---|---|---|---|---|
| 126, 60 s | 500 | 407.6 s (548 s with the first constants) | 51.6 s (0.10 s/frame) | 336.6 s (30 keyframes at ~9.2 s + 0.10 s/frame motion/verify) | 8 (3) | 38.6 % | 1 shot (39.8-56.6 s, 31 %) |
| 122, 30 s | 250 | 212.8 s (296 s) | 27.9 s | 174.2 s | 4 (2) | 48.0 % | 1 shot (3.0-21.7 s, 49.7 %) |
Auto-calibration dominates (82 % of the time). The estimator constants were then set from these numbers (tracking 0.12 s/frame, 9 s per keyframe,
0.12 s/frame motion/verify): ~7.3 min predicted for 60 s vs 6.8 min measured; a 90-minute match would take about 10 h on this CPU.

Fallback, exercised through the API: (1) clicks projected from the run's own best automatic frame in the flagged 122 shot (frame 357, conf 0.96) with
2 px noise: solve 0.13 m mean landmark error, but coverage did not change (48 % -> 48 %) because that stretch was already calibrated and a click on
a panning camera is trusted only about +-2.3 s (propagation-age decay; motion tracking restarted at frames 75 and 213 in that shot). The suggestion was
then changed from "middle of the shot" to "middle of each uncalibrated stretch". (2) Ten landmarks read by eye on frame 501 of that shot (goal line,
posts, all four goal-area corners, penalty spot, near penalty-box corner, D/box intersection): 0.16 m mean / 0.26 m max landmark error, reprojected
lines on the painted lines; APPLY took 22 s; shot coverage 49.7 % -> 68.4 % (no longer flagged), run 48.0 % -> 59.6 %; a detected "ball" that is in
fact the penalty spot maps to (94.2, 33.8) vs (94, 34). The other gap in that shot is a pre-match handshake close-up that the shot classifier called
"wide" (cut detection merged it with the walk-out): nobody can calibrate it, so the button offered there is useless. Classifying sub-shots per gap is open.

Not verified: a human clicking through the page in a real browser (checked headless with Playwright: upload with "first 5 s", UI cancel of the running
job, calibration-needed strip, clean frame in the CAL panel, public page without upload UI), uploads near the 2 GB limit, mkv/webm/mov inputs end to end,
phone footage (VFR, rotation metadata), GPU.

Also fixed: `scripts/watchdog.sh` restarted the quick tunnel every ~2.5 min forever when this machine's DNS could not resolve a NEW trycloudflare name
yet (each restart = another new name); "could not resolve host" no longer counts as a dead tunnel.

### Viewer simplification and guided calibration (2026-12-17, second round)

UI reduced to: clip select, the video with NATIVE controls (the plot follows its seek/play/pause/rate events, requestAnimationFrame while
playing), the 2D/3D plot in a fixed 16:10 box, and a fixed-size SELECTED panel. Removed: transport keys and reels, seven-segment row, the
per-track table, raw top-down video, the CALIBRATION NEEDED strip. Every run has an overlay video (the synthetic clip too), so no extra scrubber
was needed. Upload moved into a modal with an active-job badge. Measured with Playwright (`scripts/browser/check_layout.py`): bounding boxes of
video, plot and panel identical (< 0.5 px) before, during and after selecting a track, in 2D and 3D on desktop, on a real clip, and on a 390 px
phone with touch.

Guided calibration (`CALIBRATE`, local only): opens on the current frame; frame click then pitch-diagram click (no landmark list); suggested
visible landmarks from the automatic guess (`/api/runs/<run>/hint/<frame>`, any confidence, for suggestions only); live fit from 4 pairs (server
least squares, debounced) with lines and per-point residuals drawn on the frame and GOOD/OK/POOR + metres (4 points = UNCHECKED: an exact fit
cannot reveal a wrong click; collinear points are refused with the reason); drag, undo, clear, magnifier; one APPLY = save + re-projection job
+ coverage before/after. Status API (`footballvision/calstatus.py`, `/api/runs/<run>/shots`): uncalibrated stretches per shot, the reach of one
click (+-2.3 s on a moving camera), stretches with a median of < 3 tracked players flagged as likely close-ups and not offered, and a
NOT CALIBRATABLE mark (`/api/runs/<run>/skip-stretch`, stored with the run). Measured on the uploaded clip 122 (first 30 s): the close-up check
flagged 7 of the 8 uncalibrated stretches of the clip-126 run (0 tracked players; one checked by eye: a celebration close-up) but NOT the 122 handshake (background players are tracked there: 6 players, box height 0.11), which
therefore needs the NOT CALIBRATABLE button. End-to-end browser check on a scratch copy with only automatic calibration (`check_calibration_flow.py`,
simulated clicks of the 10 eye-read correspondences of frame 501): fit GOOD 0.16 m mean / 0.26 m worst, APPLY: clip 48 % -> 60 %, stretch
18.5-21.7 s 0 % -> 100 %.

## Player IDs and ball against SoccerTrack v2 ground truth (2026-12-17; tables in docs/TRACKING-RESULTS.md)

Method: tuning only on match 118575; final numbers on a second match, 117093 (benchmark validation split), downloaded for this purpose and never
tuned on. Same metric code for both (`footballvision/st_eval.py`, reproduces the old evaluation exactly).

Held out, baseline -> final (`configs/soccertrack_tracked.yaml`): MOTA 0.578 -> 0.608, IDF1 0.285 -> 0.348, ID switches 529 -> 425, tracks 282 -> 156 (GT 22);
ball within 3 m of the reconstructed ball at event frames: recall 0.02 -> 0.17, precision 0.13 -> 0.35, ball shown in 18.8 % -> 94.9 % of frames.
A precision-first ball setting (offline path over the detector's candidates only) gives precision 0.62 at recall 0.14 for no extra time.
IDF1 0.35 is still half of the 0.7 target: identity is the unsolved part.

What the measurements said:
* Where switches come from (dev): 222 of 430 were an EXISTING track taking over another player when a detection was missed, 143 a new id, 65 dormant/FP
  tracks. So association was the problem, not missing joins: offline stitching alone changed almost nothing (425 switches), and with a 6 s track memory it
  merges only 1-2 fragments. Kept as an option (it also refuses joins across shot cuts in pixel mode).
* What helped: adding image-space box overlap to the pitch-metres association (the foot point has ~1.1 m noise, players are 1-2 m apart at 5 fps); a
  longer track memory; a SOFT kit-colour term. A hard colour gate (888 tracks) and two-stage matching were worse; ByteTrack was worse than the pitch tracker.
* Tracking at 25 fps (stride 1) with the 5 fps parameters scaled was WORSE on a 1-minute slice (IDF1 0.42 vs 0.59) at ~5x detection time: the association
  tuned at 5 fps does not transfer; would need its own tuning. Not pursued.
* Ball: 97 % of the COCO "sports ball" candidates on the panorama are static (30 fixed spots: lights, logos, painted spots) and the real ball is near any
  candidate in only 12 % of frames. Motion blobs (fixed camera) find a candidate near the ball in 30 % of frames at 0.06 s/frame; a classifier
  (scikit-learn gradient boosting on blob features, trained on 118575 only: AUC 0.93 on a held-back minute, 0.86 on the held-out match) plus an offline
  Viterbi path over the clip choose among them. Precision on the unseen match (0.24-0.35) is clearly below the dev clip (0.31-0.46).
* Not done: appearance re-ID with a learned embedding (OSNet etc.; kits are identical within a team, so it would need jersey numbers or a person-level
  embedding trained on this kind of footage), a fine-tuned YOLO for the ball (the dataset has no measured ball boxes; the reconstruction is too coarse
  for box labels), detector fine-tuning on the mot boxes.

Integration: config flags in `TrackingConfig` / `DetectionConfig`; panorama profile `configs/soccertrack_tracked.yaml`; broadcast upload profile
`configs/broadcast1280_tracked.yaml` (default for uploads, "baseline" still selectable). The public SoccerTrack viewer run was rebuilt with the final config.

## Tech stack

| Concern | Choice | Notes |
|---|---|---|
| Language | Python 3.10+ | |
| Video IO | OpenCV | frame streaming, writer |
| Detection | Ultralytics YOLO (v8/11 family), AGPL-3.0 | start from COCO `person`/`sports ball`; fine-tune on football data. Licence: see "Detector licensing" below |
| Tracking | `supervision` ByteTrack | swap to BoT-SORT/Deep-OC-SORT if ID switches dominate |
| Teams | KMeans on torso colour (Lab/HSV), grass masked | upgrade: SigLIP embeddings + UMAP + KMeans |
| Pitch mapping | OpenCV homography (RANSAC) + EMA smoothing | keypoints: manual calibration, then YOLO-pose keypoint model |
| Data | numpy, pandas (Phase 2) | CSV/JSON now, Parquet later |
| Config | YAML + dataclasses | |
| Tests | pytest, synthetic geometry | no models needed in CI |
| Later: serving | FastAPI + job queue (Celery/RQ) + object storage | Phase 2+ |
| Later: UI | Web app with upload, replay, report | after Phase 1 gate |

## Detector licensing (decide before productising)

Ultralytics YOLO (code and weights, including yolo11n used here) is AGPL-3.0, or a
paid Enterprise licence. AGPL is workable for experiments and internal tools; a
hosted service built on it must offer its complete corresponding source to users,
which is usually unacceptable commercially. Options: (1) buy the Ultralytics
Enterprise licence; (2) permissive detectors behind the existing `Detector`
protocol: RT-DETR (Apache-2.0 reference implementation), RF-DETR (Apache-2.0 for
the common sizes), YOLOX (Apache-2.0), torchvision Faster R-CNN/RetinaNet/SSDlite
(BSD-3, slower or weaker on small objects); YOLO-NAS code is Apache-2.0 but its
pretrained weights are restricted, so verify. Also check dataset licences for any
fine-tuning data (many football sets are research-only). Trackers: `supervision`
(MIT) and `trackers` (Apache-2.0) are fine. Not legal advice; get a review.

## Latency budget (report < 15 min)

90 min at 25 fps is about 135k frames. Process at stride 5 (5 fps) -> 27k
frames, which is enough for tactics (not for sprint peaks; interpolate).
At 27k frames in 10 minutes we need ~45 frames/s end to end: feasible with a
single mid-range GPU and a small YOLO model at 960 px; not on CPU.
Plan: GPU worker (cloud, spot) with chunked parallelism (split into
10-min chunks, stitch tracks at boundaries), upload resumable, report
generated incrementally. CPU-only mode (local use) is explicitly slower and is
for experiments only. Budget: upload (5 min, bandwidth bound, the user's
problem; start processing on streamed chunks) + decode/detect/track 7 min +
mapping/stats/report 2 min.

## Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Camera moves/zooms, pitch lines faded or partial | homography wrong | per-frame keypoint model + smoothing + confidence gating; fall back to "uncalibrated" flag; manual 4-point calibration UI |
| Small, occluded players at distance | missed detections, ID switches | higher input res / tiling (SAHI), fine-tune on amateur footage, ByteTrack low-score association |
| Ball is tiny and fast | no passes/possession | dedicated ball model, interpolation, accept lower ball recall; infer possession from players when ball missing |
| Similar kits, goalkeepers, referees | wrong teams | per-track voting, third-cluster for GK/ref, manual team confirmation step |
| Youth pitches differ in size (7v7, 9v9, 11v11) | wrong metres | per-match pitch dimensions config; landmark set scales |
| Multiple games / spectators / adjacent pitches in frame | false players | pitch-polygon mask from homography |
| Compute cost and 15-min SLA | unit economics | stride, small models, chunked GPU; measure cost per match early |
| Children's data, consent, GDPR | legal and trust | club-level consent flow, retention limits, no face recognition, deletion on request, data residency |
| Models trained on pro broadcast data do not transfer | accuracy | collect and label partner-club footage (with consent); budget labelling |
| Coaches do not trust or use output | product failure | validation loops every phase, show uncertainty, always link to video |
| Licence of weights/datasets (AGPL for Ultralytics) | commercial constraints | decide early: Ultralytics enterprise licence vs. permissive detector (RT-DETR/YOLO-NAS alt.) before productising |

## Open questions

- Fixed wide camera guaranteed or must handle hand-held? (Biggest driver of difficulty.)
- 11v11 only or small-sided too?
- Where is processing done: cloud vs. club laptop?
- Licensing decision for detector weights.
