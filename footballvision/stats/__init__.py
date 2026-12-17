"""Phase 2 (STUB): statistics from tracks.

Planned modules / functions (not implemented):

- heatmaps.player_heatmap(tracks, track_id, bins=(21, 14)) -> ndarray
  2D occupancy histogram on the pitch, normalised; team heatmap = sum over players.
- distance.distance_covered(tracks, track_id) -> metres; speed_zones(...) and
  sprint counts. Needs Savitzky-Golay smoothing of positions to avoid inflating
  distance with jitter; gaps in tracks are interpolated, not integrated across.
- passes.detect_passes(tracks) -> list[Pass]; possession attribution = nearest
  player to ball within a radius for >= N frames; pass = change of possessor in
  the same team. Pass map = directed edges with start/end pitch coordinates.
- shape.team_shape(tracks, frame) -> centroid, width, depth, line heights,
  convex-hull area, mean nearest-neighbour spacing.

Input contract: the DataFrame/rows produced by footballvision.export (frame,
time_s, track_id, cls, team, pitch_x, pitch_y, ...).
"""
