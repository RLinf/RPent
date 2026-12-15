---
name: transfer
tools: [transfer]
required_services: [sam3_client]
description: >-
  Move a tabletop object into an open or recessed receptacle or onto a visible
  flat support surface or clear tabletop spot. Pass relation="on" for placing on
  top of a surface, and relation="in" for placing inside an open container or
  recessed compartment (automatic overhang horizontal entry).
when_to_use: "pick and place into a receptacle or onto a surface/spot: robo.transfer(observation, target=..., target_point=..., destination=..., destination_point=..., relation='in'|'on') (use short noun phrases for target/destination)"
pixel_input: >-
  Pass target_point=[row, col] on the target and destination (plus
  destination_point=[row, col] on the intended support surface or inside the
  receptacle opening). Call robo.transfer directly first since it measures 3D
  surface height, cavities, and grasp geometry internally.
semantic_input: Describe target and destination.
tool_guides:
  transfer:
    body: >-
      Move a tabletop object into an open or recessed receptacle or onto a visible
      flat support surface or clear tabletop spot. Pass target_point=[row, col]
      on the target's visible surface in the supplied calibrated image, name the
      receiving region or object, and supply destination_point=[row, col] directly
      on the intended support surface, clear spot, or cavity interior/opening. The
      skill handles narrow grasps, tall descents, roofed overhang clearance, and
      placement checks internally.

      When log.result reports an error or status == "needs_continuation", inspect
      the returned geometric diagnostics (phase, poses, moves, eef_xyz,
      aperture_m, recovery) together with the latest frame: re-click if a pixel
      coordinate missed or hit an occluder, or adapt directly with depth probes
      or primitives (keep gripper open on approach/descent; if held, keep
      gripper=1 and complete placement).
    semantic_body: >-
      Move a tabletop object into an open or recessed receptacle or onto a visible
      flat support surface or clear tabletop spot. Pass the current RGB-D
      observation and describe target and destination, including appearance or
      spatial context needed to distinguish similar instances. The skill checks
      visual identity and measures the grasp and release using the referenced
      frame before moving. On needs_confirmation, attach candidate_artifact and
      continue with the confirmed target_point or destination_point in [row, col].

      When log.result reports an error or status == "needs_continuation", inspect
      phase, poses, moves, eef_xyz, aperture_m, and recovery to decide whether to
      confirm pixels or adapt directly with primitives.
---
Top-down and overhang-aware pick-and-place skill.
