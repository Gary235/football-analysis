"""Phase 4 (STUB): recommendations via a scoring-threat model.

Planned modules (not implemented):

- threat.ExpectedThreatGrid: pitch grid of scoring-threat values (xT style),
  fitted from open event data and rescaled to youth/amateur pitch sizes.
- options.rank_options(frame_state, possessor) -> candidate passes and
  off-ball positions ranked by  P(success) * (threat(dest) - threat(origin)).
  P(success) from distance, defender proximity/lane blocking, pass angle.
- breakdown.summarise(insights, options) -> a small ranked list of "where the
  team breaks down" findings, each backed by example clips.

Output is advice with stated uncertainty, never ground truth.
"""
