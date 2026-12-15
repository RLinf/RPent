---
name: hinged_door
tools: [hinged_door]
description: Open or close a side-hinged door using measured RGB-D door radius and closed-loop arc sweep.
when_to_use: "side-hinged doors: robo.hinged_door"
pixel_input: Pass handle_point=[row, col] on the door handle or outer edge (and optional door_point=[row, col] toward the hinge).
semantic_input: Pass target description (or handle_point to override).
---
Open or close a side-hinged door using measured RGB-D door radius and closed-loop arc sweep.
Pass `action='open'` to grasp the handle/edge and sweep outward along an arc around the hinge, or `action='close'` to push the door face inward along its closing arc until stall or task termination. On error or partial sweep, inspect returned diagnostics (`phase`, `radius_m`, `handle_xyz`, `eef_xyz`, `hinge_dir`, `moves`) and adapt.
