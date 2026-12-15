---
name: push
tools: [push]
description: Push a loose tabletop object to a target region. Closed-loop with obstacle clearance and visual re-centering.
when_to_use: "slide or push a tabletop object without lifting: robo.push"
pixel_input: >-
  Pass body_point=[row, col] and goal_point=[row, col] (plus optional
  body='...' object label for robust re-tracking across strokes). Place
  goal_point on the target support region itself (when targeting a region next
  to or in front of another object, click the clear tabletop surface there
  rather than on top of the neighboring object).
semantic_input: Pass body and goal descriptions (or pixel points to override).
---
Push a visible tabletop object to a target region in a closed loop.
Automatically picks a clear wrist yaw, clears nearby obstacles, and re-aims
between strokes using fresh RGB-D observations. If status is needs_continuation
with progress, re-call `robo.push` on the latest frame using the returned
`body_pixel`; if stalled or blocked by geometry, inspect the returned diagnostics
and adapt directly.
