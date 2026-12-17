# FootballVision - Big goals (written 2026-12-17, NOT started)

Three long-range goals with possible paths. Nothing here is built yet. Each path lists what it
depends on, so the order of work follows from the dependencies rather than from the list order.

## Where we start from (measured, see PLAN.md and docs/TRACKING-RESULTS.md)

| Capability | Today | Why it matters for these goals |
|---|---|---|
| Player positions in pitch metres | ~1.1 m median error where calibrated; auto-calibration covers 0-87 % of broadcast frames | Every goal needs positions |
| Team assignment | ~0.88-0.91 per track | Team-level stats and commentary only need this |
| Player identity over time (IDF1) | 0.35 held-out (target 0.7) | A POV that jumps between players is useless; per-player stats need it |
| Ball | found within 3 m in ~17 % of reliable frames, 35 % precision | Possession, passes and commentary all hinge on the ball |
| Ball height | none (ball is on the ground plane) | Needed for POV and for long balls/crosses |
| Speed | ~0.6 s/frame on CPU, offline only | Live commentary needs ~10-50x faster |
| Event ground truth | SoccerTrack v2 ships annotated events for both downloaded matches | Lets us score pass/possession detection honestly |

**Shared prerequisites** (each helps all three goals): better ball tracking, better identity
(jersey-number reading is the most promising next step), a GPU, more labelled matches.

---

## Goal 1 - See a player's point of view in a 3D recreation of the clip

The user picks a player in the viewer and watches the play from roughly their eyes: pitch,
team-mates, opponents and the ball around them, in 3D.

### Path A - First-person camera on what we already have (smallest step)
- Put the three.js camera at the player's tracked position, ~1.7 m high, looking along the
  smoothed direction of movement; field of view ~100-110 degrees.
- Smooth heading heavily, and hold it when the player is standing (velocity is noise then).
- Show a "vision cone" in the top view and mark which players are inside it.
- Show players who are off the broadcast frame as faded "last known" ghosts, never as if seen.
- Depends on: calibration coverage and IDs. Works best on SoccerTrack (whole pitch visible).
- Validation: on SoccerTrack, compare positions in the POV with the ground-truth positions.

### Path B - Real body and head direction from pose estimation
- Run a 2D pose model on each player crop (RTMPose/ViTPose via MMPose, Apache-2.0 - verify
  licence of the weights), and estimate torso/head yaw from shoulders and hips. Then lift to 3D
  (e.g. MotionBERT-style lifting) for the facing direction.
- Use the facing direction for the camera instead of the movement direction (players often look
  where they are not running: checking shoulders, receiving on the half-turn).
- Cost: one pose pass per player per frame. Needs a GPU to be practical.

### Path C - Animated people instead of blocks
- Retarget 3D pose onto a simple rigged mannequin (licence-free asset), coloured by kit.
- Avoid body models with non-commercial licences (SMPL family) unless the project stays research-only.
- Fallback when pose is missing (occlusion, far players): play a generic run/walk cycle at the
  tracked speed.

### Path D - The ball in 3D
- Detect when the ball leaves the ground (jumps in image position vs. ground projection).
- Fit a physics trajectory (parabola plus drag) between ground contacts, so long balls and crosses fly.
- Validation: visual only on broadcast clips; check the SoccerTrack event list for long passes.

### Milestones
1. Path A on the SoccerTrack run, with ghosts and vision cone (no new models).
2. Ball-in-3D for SoccerTrack (Path D).
3. Pose-based facing (Path B) on a GPU, first on a short clip.
4. Mannequins (Path C).

### Risks
- An ID switch teleports the camera into another player. Either show it ("tracking lost") or
  only allow POV on track segments marked confident.
- Broadcast clips show ~1/3 of the pitch, so most of the POV scene is unknown. Show that honestly
  (ghosts or empty), don't invent players.

---

## Goal 2 - Football stats from what is seen

Formation, possession, number and types of passes, playing style - computed from tracking, and
scored against ground truth wherever ground truth exists.

### Path A - Team-level stats first (needs teams and positions, not perfect IDs)
- **Formation:** per team and per time window (e.g. 5 min, in possession vs. out of possession),
  normalise positions to the team's centroid and spread. Assign roles with the Hungarian algorithm
  (role-based formation detection, Bialkowski et al.) and match against templates (4-4-2, 4-3-3,
  3-5-2...). Output: the formation label plus the average-position diagram.
- **Shape metrics:** team width, depth, compactness, defensive-line height, distance between lines.
- **Pressing:** opponents within X m of the ball carrier, and time to close down.
- These work even with poor IDs, because they use the set of positions per team, not who is who.

### Path B - Possession and passes (needs the ball)
- **Possession:** the nearest player within ~1.5-2 m of the ball for several frames owns it; team
  possession is the share of owned time. Keep "contested" and "unknown" (ball not seen) as their own
  categories, never forced into a team.
- **Passes:** the ball leaves player A and arrives at team-mate B. Classify it as completed,
  intercepted, short or long, forward/back/lateral, and progressive.
- **Event spotting from ball motion:** sudden changes in direction or speed are touches; this feeds
  passes, shots, and the start and end of possessions.
- **Ground truth:** SoccerTrack v2 events. Report pass precision/recall and possession % against them.
- **Hard blocker:** ball tracking today (17 % recall). Improving the ball is the first task for this path.

### Path C - Learned event detection (alternative or complement to B)
- Action-spotting models trained on broadcast footage (the SoccerNet action-spotting and
  ball-action-spotting tasks). They detect passes, shots, throw-ins, corners and fouls from the
  video itself, which avoids needing a perfect ball track.
- Licence: SoccerNet data needs an NDA and is research-only - check before using.
- Read the broadcast scoreboard (OCR of score and clock) to tie events to match time.

### Path D - Types of play (needs B or C)
- Sequences of possession, classified by rules first: build-up from the back, counter-attack
  (regain, then fast forward progression within N s), direct long ball, wing play vs. central,
  high press. Later, a clustering or learned classifier over possession sequences.
- Pass networks per team (who passes to whom, average positions). Needs IDs, or at least roles
  from Path A.
- Calibrate the definitions against public event data (StatsBomb open data - free with attribution)
  so "counter-attack" means what analysts mean by it.

### Milestones
1. Formation and shape metrics on SoccerTrack (Path A) - possible now.
2. Possession % against SoccerTrack events (Path B, after ball work).
3. Pass detection scored against SoccerTrack events.
4. A stats panel in the viewer: formation diagram, possession bar, pass map, with confidence and
   "unknown" shares always shown.
5. Types of play and pass networks.

### Risks
- Broadcast clips only show part of the pitch and cut to replays and close-ups. Stats must say
  what fraction of the match they are based on.
- Replays must be detected and excluded, or events get counted twice.

---

## Goal 3 - AI commentator, play by play, from a file or a live stream

A voice that describes what is happening, timed to the play, in Spanish (rioplatense) and English,
in the style of real commentators. Input can be an uploaded file **or a live source: a screen
capture, or a stream URL carrying a match.**

### Building blocks
1. **Event stream:** from Goal 2 (possession changes, passes, shots, attacks), plus the broadcast
   scoreboard via OCR, and replay detection.
2. **Commentary writer:** turns events plus context into short lines.
3. **Voice:** text-to-speech, timed to the video.
4. **Live input and low latency:** the Goal 3 specific part (below).

### Path A - Live input (screen capture or stream URL)
- **Screen capture:** this machine is WSL2, so capture on the Windows side (ffmpeg `ddagrab` or
  `gdigrab`, or OBS) and send it to the pipeline as a local stream (e.g. RTMP or SRT to a local
  ffmpeg listener). Linux-native X11 capture won't see the Windows screen.
- **Stream URL:** HLS/DASH/RTMP via ffmpeg. Pages that need a site-specific extractor (yt-dlp) were
  blocked by the permission system before - a stream URL will need a decision on how it's fetched.
- **Ring buffer:** decode into a few seconds of buffer; process at a reduced rate (e.g. 5 fps
  detection with tracking in between) and drop frames when behind, rather than drifting.
- **Delay by design:** run the commentary a fixed 5-15 s behind live (a "delayed broadcast"), so
  lines can be written about plays that have just finished, like a real commentator. Show the delay.
- **Speed is the main blocker:** today ~0.6 s/frame on CPU means ~1.7 fps. Live at 5 fps needs a GPU,
  plus a lighter or incremental calibration. Auto-calibration costs ~9 s per keyframe today; live it
  must track the camera from keyframe to keyframe instead.
- **Rights:** analysing a stream for personal use is different from re-broadcasting it with our
  commentary. Don't publish a re-stream of a match through the public tunnel.

### Path B - Commentary writer
- **Stage 1, templates:** event to phrase banks per language, with variety and an excitement level
  ("Toca X... abre para la derecha..."). Deterministic, no API key needed, and good for testing timing.
- **Stage 2, LLM:** events plus match context (score, clock, recent sequence, formations) into the
  next line.
  - A local model (via Ollama, any open-weight instruct model that fits the hardware) keeps it free
    and offline.
  - The Claude API is possible once a key is available. There wasn't one for the CV project.
- **Fact guard:** every line may only mention events, players and numbers present in the event
  stream (same idea as the CV generator's fabrication guard). With unknown IDs, say "the number 8"
  only if the jersey was read, otherwise use team and role ("el lateral derecho").
- **Style, not a person:** learn rhythm and phrasing from commentary transcripts. Datasets with
  commentary aligned to matches exist (SoccerNet-Echoes, MatchTime / SoccerNet-Caption) - check
  their licences. Describe the style ("relato rioplatense", the long "gol") rather than imitating a
  named commentator, and never clone a real commentator's voice.
- **Pacing:** play by play (short, frequent lines while the ball moves) vs. colour (longer analysis
  in stoppages and replays). Replay detection decides which mode is active.

### Path C - Voice
- **Local TTS:** Piper (MIT, fast on CPU, Spanish and English voices) for a first version.
- **Higher-quality TTS:** check each model's licence; some popular ones are non-commercial.
- **Paid TTS APIs:** only if the user wants them.
- **Excitement:** speaking rate and pitch follow the excitement level; let a line be cut short when
  the play changes. Mix it over the match audio, muted or lowered.

### Path D - Evaluation
- **Factual accuracy:** what share of lines match ground-truth events, scored on SoccerTrack events.
- **Timing:** lag between event and line.
- **Human rating:** naturalness, in both languages.

### Milestones
1. Template commentary from SoccerTrack ground-truth events (separates writing from detection),
   with text in the viewer, then Piper voice.
2. The same from detected events (needs Goal 2 Path B).
3. An LLM writer with the fact guard, then compare with templates.
4. Offline "near-live": play a file as if it were a stream, with the ring buffer and a fixed delay.
5. Real live input: screen capture from Windows or a stream URL, on a GPU.

### Risks
- Commentary on wrong events (ball tracking errors) sounds worse than silence. Commentate only
  events above a confidence threshold, and fill the gaps with neutral colour lines.
- Real-time on this CPU is not possible. Budget a GPU before milestone 5.
- Rights and licences for streams, commentary datasets and voices (see above).

---

## Suggested order (dependencies)

1. **Ball tracking**, the shared blocker for Goals 2 and 3 (and Goal 1 Path D).
2. **Goal 2 Path A** (formation and shape). Can start now; no ball needed.
3. **Goal 3 Milestone 1** (template commentary from ground-truth events). Can start now; it is
   independent of detection quality.
4. **Goal 1 Path A** (POV camera on the SoccerTrack run). Can start now; small.
5. **Identity** (jersey numbers), then **Goal 2 Path B**, then Goal 3 from detected events.
6. **GPU**, then pose (Goal 1 Path B) and live input (Goal 3 Path A).
