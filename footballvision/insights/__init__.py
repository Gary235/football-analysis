"""Phase 3 (STUB): tactical insights.

Planned modules (not implemented):

- lines.detect_lines(frame_positions, team) -> defence/midfield/attack bands by
  1D clustering of the x coordinate (oriented by attacking direction); reports
  inter-line gaps in metres.
- spacing.find_violations(...) -> frames where gaps between lines, width, or
  nearest-teammate distance exceed thresholds (thresholds depend on age group
  and pitch size and live in config).
- transitions.detect_transitions(tracks, possession) -> possession changes with
  time-to-reorganise (time until team shape returns within tolerance).
- moments.key_moments(...) -> ranked list of timestamps (turnovers in
  dangerous zones, lost long balls, shots/chances) with clip start/end for the report.

Each insight carries: type, team, frame range, severity score, and a short
plain-language description for coaches.
"""
