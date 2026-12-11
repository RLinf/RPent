---
name: linear_pull
tools: [pull, close_panel]
description: Open or close a sliding drawer or panel along its measured surface normal.
when_to_use: "sliding panels or drawers: robo.pull (open) / robo.close_panel (close)"
pixel_input: Pass handle_point=[row, col] on the requested handle.
semantic_input: Pass handle as a description of the requested handle and panel.
tool_guides:
  pull:
    description: >-
      Open a sliding panel by pulling its visible bar handle using the current
      calibrated RGB-D observation. A horizontal bar in the scene can appear
      slanted in the image.
    pixel_input: Pass handle_point=[row, col] on the requested handle.
    semantic_input: Pass handle as a description of the requested handle and panel.
    body: >-
      Pass handle_point=[row, col] near the midpoint of the requested bar handle
      on the current calibrated frame; the skill measures 3D surface normals and
      pull travel internally. Use the default travel unless a partial pull is
      needed.

      If log.result reports phase == "release" with no error and substantial
      observed_travel_m, the panel is already open -- proceed to the next step
      on the latest frame. If it stops short or mis-localizes, inspect the
      returned diagnostics (phase, stage, handle_xyz, pull_axis, eef_xyz, moves,
      recovery) and either adjust handle_point, close an unintended panel with
      robo.close_panel, or adapt directly with primitives.
    semantic_body: >-
      Describe the handle concisely (e.g. its relative vertical/horizontal
      position). With Molmo connected, handle takes precedence over handle_point;
      if localization is ambiguous or fails, inspect diagnostics and confirm
      handle_point=[row, col] on the current image.
  close_panel:
    description: Close a sliding panel by pushing its handle-bearing front face inward.
    pixel_input: >-
      Pass panel_point=[row, col] directly on the panel's bar handle midpoint or
      flat front face (avoiding fixed outer side frames), omitting face_point on
      the first call.
    semantic_input: Pass panel as a description of the sliding panel.
    body: >-
      Call robo.close_panel with panel_point=[row, col] on the visible bar
      handle midpoint or flat handle-bearing front face of an open sliding panel
      (omitting face_point on the first call). The skill fits the 3D front plane
      and push direction internally.

      If close_panel stalls or fails to align, inspect the returned geometric
      diagnostics (phase, stage, surface_normal, handle_xyz, ready_xyz, eef_xyz,
      moves) to adjust panel_point, pass face_point, or adapt directly with
      primitives.
    semantic_body: >-
      Describe the sliding panel to close. Pass panel_point=[row, col] to
      confirm or override localization if needed.
---
Open or close a sliding drawer or panel using RGB-D front-plane estimation and closed-loop linear travel.
