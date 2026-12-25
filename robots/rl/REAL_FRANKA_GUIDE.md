# Real Franka Calibration, Kinematics & Troubleshooting

Technical reference for deploying **RUA-R1** checkpoints onto physical single-arm (`real_franka`) or dual-arm (`real_dual_franka`) Franka Research 3 / Panda stations with Robotiq 2F-85 grippers and Intel RealSense D435i cameras. For step-by-step service startup and trial launch commands, follow [`real_robot/real_franka/README.md`](real_robot/real_franka/README.md).

## Hardware Configurations

- For two FR3s, copy [the dual rig template](../dual_franka/config/rig.example.yaml). The hardware service owns both arms. Choose `--arm left` or `--arm right` to expose only one arm to the planner. Choose `--arm dual` for ordered actions on both arms.
- For a standalone FR3, copy [the single rig template](../franka/config/example.yaml) and export `RPENT_ENV_SERVER_MODULE=robots.franka.env_server` before starting the hardware service. To use both controllers, set `robot.backend` to `rpent_franky` and `robot.end_effector.type` to `rpent_robotiq`. Set the serial connection for an already active Robotiq 2F-85. A stock Franka Hand or a different arm backend can still use the existing impedance path. Three-camera recording requires the dual service.
- On the dual rig, the `rpent_robotiq_2f85` driver reads each activated gripper and its saved stroke at startup. Each arm host stores gripper strokes by serial adapter ID in `~/.local/state/rpent/robotiq/`. Before calibrating a new adapter, keep both arms stationary, hands clear and the jaws empty. The dual RPC method `env.reactivate_gripper` with `arm` and `confirmed=true` cycles the selected gripper closed and open and stores the stroke.
- For manual worker startup, prepend `$PWD/build/waypoint-sdk` to `PYTHONPATH` on the arm hosts. The extension adds a commanded-state correction for missed cycles and keeps the standard Franky controllers available.

## Sim-to-Real Interface Contract

`robots/rl/real_robot/run_real_franka.py` and `robots/rl/envs/real_franka_rpc.py` connect `RLToolkit` directly to `robots.franka.env_server` and `robots.dual_franka.env_server` (single-node or two-node Ray `RealWorldEnv`):

| Layer | Single-Arm (`real_franka`) | Dual-Arm (`real_dual_franka`) | Simulation Counterpart |
| :--- | :--- | :--- | :--- |
| **Policy Frame** | Active arm `panda_link0` (`+X` forward, `+Y` left, `+Z` up) | Midpoint of left & right `panda_link0` (`+X` forward, `+Y` toward left arm, `+Z` up) | `robolab` / `libero` / `robotwin` / `robouniverse` |
| **RPC Frame Bridge** | `panda_link0` (or `left_base` / `right_base` on a dual rig via `--mode single --active-arm`) | `DualFrankaEnvServer` internal `right_base` shifted by `-0.5 * T_right_from_left.xyz` | Centimetre policy coordinates |
| **`F_T_EE` & Pad TCP** | Unwraps Franka Desk `F_T_EE` (`[0, 0, 0.1034 m, Rz(-45°)]`) to `panda_link8`, then applies dynamic inner-pad midpoint (`0.145–0.165 m`) | Same per arm; wrist eye-on-hand YAMLs auto-bind to `O_T_EE` or `link8` | Matches RoboLab & ManiSkill TCP |
| **Impedance & `q7` Folding** | Single-pass 6-DoF Slerp `move_pose` (`<= 1.5 cm / 0.055 rad` per step, `>= 80 ms` pacing), `rot_tol=0.15 rad`, commanded pitch-hold, and FR3 `q7` (`±2.8973 rad`) 180° parallel-jaw symmetry folding | Same per arm; idle arm untouched | Prevents soft-impedance stall & `joint_velocity_violation` |
| **Cameras (RGB-D)** | `third_person` (eye-on-base) + `wrist` (eye-on-hand) | `overview` (eye-on-base) + `left_wrist` + `right_wrist` (eye-on-hand) | `640×480` → `512×384` display |
| **Tools & Budgets** | `view_env`, `segment`, `back_project` (`real_robot_filter()` MAD `3.5σ` + 1 px erosion), `execute_actions` (`max_actions=4`, `max_parallel_read_calls=1`, `max_turns=100`, no `finish` tool) | Same with `arm: "left" \| "right"` | Same 4-tool RL schema & 128K evaluation protocol |

Set the table height relative to the active base for single-arm tasks. Supply the measured left-to-right base transform in `perception.base_frames.T_right_base_left_base`. The example assumes parallel bases 575 mm apart. The dual impedance server accepts poses in the right base. The waypoint worker accepts the pad position and optional EE orientation in the selected arm's own base. Omitting orientation holds the measured orientation in waypoint mode.

The impedance path retains the force and torque checks in the shared adapter. The example configurations use 35 N and 8 N·m. Waypoint motion uses the native driver’s motion result. Review the configured workspace, collision thresholds and payload on each rig before moving.

## Calibration Verification Checklist

Before enabling physical motion after any camera mount, gripper, or rig YAML change, run the read-only verification script (`reset_on_connect=False`, zero robot motion):

```bash
python3 -m robots.rl.real_robot.verify_real_franka_calib \
  --config /path/to/verified_rig.yaml \
  --mode dual \
  --live-env-endpoint http://127.0.0.1:18081
```

For a single-arm check, use `--mode single --active-arm left` or `--mode single --active-arm right`. Omit `--live-env-endpoint` to check geometry offline.

Check the following items.

1. All camera extrinsics (`overview` / `third_person` and wrist `O_T_EE` or `link8` transforms) pass SE(3) round-trip checks without 180° Z-flip errors.
2. Live RealSense depth maps contain valid metre values (no unscaled `65.535 m` sentinels) and tabletop marks project within expected millimetre tolerances.
3. A read-only `--observe-only` run produces accurate SAM3 masks and `world_xyz` targets before enabling motion.

---

<details>
<summary>Hardware Troubleshooting Reference</summary>

| Symptom / Failure | Root Cause | Resolution |
| :--- | :--- | :--- |
| **SGLang crashes on A100 during CUDA graph capture (`FileNotFoundError: 'ninja'`)** | Invoking venv Python without adding venv `bin/` and `/usr/local/cuda/bin` to `PATH` breaks FlashInfer JIT on SM80. | Use `real_robot/real_franka/launch_sglang_tp4.sh`, which prepends both directories automatically. |
| **Base model truncates mid-`<think>` with zero tool calls** | Base `Qwen3.8-27B` can exceed the default `8192`-token per-turn budget during long reasoning. | Keep `--max-response-tokens 8192` for comparable evaluation; for exploratory Base runs, raise `--max-response-tokens 16384`. |
| **`libfranka: motion aborted by reflex! ["joint_velocity_violation"]` at `yaw ≈ +90°`** | Right FR3 home sits near `q7 ≈ +1.56 rad` (limit `±2.8973 rad`), and unthrottled `move_pose` steps trip reflex limits. | Handled by `resolve_parallel_jaw_orientation` in `real_franka_common.py` (180° symmetry folding) and `env_server.py` (`<= 1.5 cm / 0.055 rad`, `>= 80 ms` pacing). If reflex trips, clear the fault in Franka Desk and restart `start_env_server.sh`. |
| **Hover stalls and aborts descend (`partial: max_steps`)** | Soft rotational impedance (`40 Nm/rad`) under Robotiq + D435i payload causes `0.075–0.11 rad` gravity sag. | Handled by single-pass 6-DoF Slerp, `position_tolerance_m=0.012`, `rotation_tolerance_rad=0.15`, and persistent `_commanded_rot_gen` pitch-hold in `real_franka_rpc.py`. |
| **`back_project` or `segment` shifts toward the front face of a cube** | Oblique views over-sample the front face relative to the top/back. | For >= 20 points with median height >= 20 mm above the table, `back_project`/`segment` trim XY outliers and take the 5th–95th percentile midpoint per axis while keeping median Z. Re-check cropped or background-contaminated masks from another view. |
| **Wrist camera 3D projection off by `17.5 cm` or shifts `4 cm` on yaw rotation** | Outdated wrist YAML rotated 180° around optical Z, or multiplying `O_T_EE` extrinsics by `link8` / fingertip TCP. | Re-verify all cameras with `verify_real_franka_calib.py --live-env-endpoint ...` and ensure wrist extrinsics match the exported `O_T_EE` frame. |
| **RealSense depth reports `65.535 m` or `0.065 m` invalid values** | Raw `0xFFFF` invalid sentinels double-scaled by `depth_scale=0.001`. | Filtered automatically by `normalize_realsense_depth_m` in `real_franka_common.py`. |
| **`env.reset()` leaves Robotiq gripper closed on the object** | Resetting from `ResetNeeded` state does not reopen the RS-485 gripper. | On a clear dual rig, `reset_robot.sh` opens the selected grippers before resetting both arms. |
| **SAM3 returns `not_found` for a tabletop object** | Prompt wording does not match object color/shape, or object lies outside `ee_pose_limit_min` (`X < 30 cm`). | Match `--task` object descriptions to actual tabletop objects and keep objects within `X ∈ [32, 58] cm`. |
| **`pkill -f env_server` terminates the SSH session (`exit 255`)** | Remote `bash -c "... pkill -f ..."` matches its own command line. | Use `start_env_server.sh`, which filters explicit PIDs via `ps -eo pid,args`. |

</details>
