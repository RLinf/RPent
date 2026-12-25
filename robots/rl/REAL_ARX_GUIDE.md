# ARX5 Calibration, Perception & Motion Recovery

Technical reference for calibrating an ARX5 X5 2023 station and diagnosing perception or motion issues during **RUA-R1** real-robot evaluation. For environment installation and step-by-step launch commands, follow [`real_robot/real_arx/README.md`](real_robot/real_arx/README.md) ([中文指南](real_robot/real_arx/README.zh-CN.md)).

## Coordinate Frames & Modes

Both modes require both arm services and the separate camera service (`robots.arx5.camera_server`). Policy commands specify the grasp TCP in centimetres along table axes (`+X` forward, `+Y` left, `+Z` up) and `orientation_rpy` in radians; confirmation prompts display J6 relative to the arm base in metres.

| Mode | Policy Origin | Views | Default `max_turns` |
| :--- | :--- | :--- | :---: |
| `--arm left` or `--arm right` | Active mount | `third_person`, `wrist` | 100 |
| `--arm dual` | Midpoint of mounts | `overview`, `left_wrist`, `right_wrist` | 100 |

## Calibration

Run offline checks first, then capture all three views with read-only services (no model or SAM3 required):

```bash
arx_eval --arm dual --check
arx_eval --arm right --check
arx_eval --arm dual --capture-only
```

Inspect `station_check.json`, `observation.json`, and captured images under `$RIG/runs` (`max_roundtrip_error_m` validates inverse kinematics consistency; verify physical accuracy separately on table marks):

| Check | What to Verify |
| :--- | :--- |
| **Mounts** | Compare `spacing_m` and `origin_m` against the physical rig (left mount has higher Y; table height is relative to the active origin). |
| **Camera transforms** | Head camera maps to the table frame; each wrist maps to its own J6. Compare `table_from_base @ base_from_j6 @ j6_from_camera` with saved wrist extrinsics. |
| **Grasp TCP** | Treat `j6_to_tcp_m` as the fixed station reference. Measure inner contact-pad midpoint along tool `+Z` into `motion.pad_shift_open_m` (and `pad_shift_closed_m` if it shifts when closing), and verify against `j6_to_pad_open_m` / `j6_to_pad_closed_m` in `station_check.json`. |
| **Open fingertips** | `motion.open_fingers` defaults to `null`. Measure from the unshifted station reference to outer open fingertip edges (`half_width_m`, `half_depth_m`), tip along `+Z` (`extension_m`), and `table_clearance_m` (all in metres). Keep `extension_m` fixed when adjusting only the pad centre. |
| **Table marks & depth coverage** | Sample >= 3 non-collinear marks in `<camera>_world.npz/00.npz`, convert via `100 * (point_m - origin_m)`, and check `depth_valid_ratio` in `<camera>_calibration.json/00.json` (< 15% triggers up to 4 captures; < 5% stops). A constant XY offset indicates head extrinsic drift; a wrist-rotating offset indicates wrist transform/J6 mismatch. |

## End of Episode & Homing

Mark trial outcome with `s` (success) or `f` (failure) at the operator prompt and check `outcome.json`. Returning to the starting TCP pose can leave different joint angles; preview joint homing first (`arx_edge robots.arx5.reset --config "$RIG/station.yaml" --arm both`) and add `--execute` only after verifying both trajectories (opens grippers first; home timeout requires joints within 2°, open jaws, 5 mm TCP/J6, and 3° orientation).

---

<details>
<summary>Shallow-Grasp Fingertip Clearance & Perception Troubleshooting</summary>

- **Fingertip clearance & shallow-grasp overlap**: During a near-vertical open-jaw descent, the head and active wrist measure support height and may shorten descent (`fingertip_support_limit`). Setting `motion.open_fingers.min_overlap_m` (default off, max `8 mm`) enables shallow-grasp correction for a descent immediately followed by a close in the same batch when both cameras agree on target height (`fingertip_grasp_overlap` logs adjustments without confirming contact).
- **Read-only perception check**: Run `arx_eval --observe-only` and compare masks, `world_xyz`, `top_z_cm`, and proposed TCP in `conversation.json` against `states.json`.

| Symptom | Interpretation & Action |
| :--- | :--- |
| **Object centre shifts toward head camera** | Oblique front-face bias; ARX5/Franka trim distant XY outliers and take the 5th–95th percentile midpoint for >= 20 points at >= 20 mm above the table (Z stays median). Cross-check partial masks from another view. |
| **`geometry_warning`** | Triggered by a clipped mask (`mask_edges`, e.g. `right`) or < 50% valid depth ratio. |
| **Cropped dish appears off-centre** | `center_method: circular_rim` fits XY from the visible rim when arc and floor support it; otherwise falls back to visible median. |
| **Fingers stop early above table (`fingertip_table_limit`)** | Motion service checks all four tip corners along trajectory samples; lift before turning near the table. Restart both motion services after upgrading. |
| **Load placed too low** | Placement uses requested TCP height without a fresh depth capture; account for receiving surface and TCP-to-load-bottom offset. |

</details>

<details>
<summary>Motion Diagnostics & Recovery Reference (<code>motion_id</code>, IK, Contact, Timeout)</summary>

Inspect `motion_id` and `timing_ms` in `run.log` (or query read-only `env.get_motion_progress`). IK previews do not check obstacles or cable clearance.

| Result | Behavior & Next Action |
| :--- | :--- |
| **`ik_rejected` on approach** | Previews lower hovers at 7, 6, and 5 cm above the object and returns the first reachable hover as an `execute_actions` suggestion. Verify clearance before retrying. |
| **`hover_orientation_restored`** | XYZ-only retry near the suggested hover reuses the previewed orientation; if `approach_orientation_missing` appears, pass full pose. |
| **`transport_tilt`** | Retries 5°, 8°, 10°, 12° tilts (>= 3° joint margin) during lift/carry IK failures; set `motion.transport_tilts_deg: []` for level loads. |
| **`parallel_jaw_flip`** | Open jaws retry the 180°-equivalent orientation on IK rejection; disable `parallel_jaw_symmetry` for orientation-sensitive loads. |
| **`start_orientation_restored`** | Open-jaw XYZ return >= 10 cm high moving closer to start restores start orientation directly (<= 4 cm) or as an IK fallback (4–8 cm). |
| **`closed_unconfirmed`** | Jaws reached closed endpoint without confirmed grasp; batch continues, inspect latest image before retrying. |
| **`opening_differs` + `stationary_contact`** | Batch continues to lift; verify the object moves with the gripper. |
| **`blocked`** | Arm stopped short; batch halts and repeated identical-token commands along the path are suppressed. Replan from measured pose. |
| **`max_steps`, `gripper_timeout`, `contact_changed`** | Batch stops and episode may continue; inspect measured pose, opening, and images. |
| **Lift after release fails IK** | Returns a half- or quarter-height retreat suggestion and waits for the next command. |
| **`execution_unknown`** | Motion is disabled; inspect arm, controller, and load physically before recovery — do not replay the command. |
| **`not_reached` / `hold_sent=True`** | Compare `initial`, `before_ack`, `after_ack` in `run.log` (recheck limits: 8 mm TCP, 5 mm J6, 3° rotation). `hold_sent=True` replaced a pending goal with measured joints. |

</details>
