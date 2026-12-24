# Franka control and calibration

See [the launcher guide](../../../tools/rl/real_franka/README.md) for installation, services and evaluation commands.

## Hardware configurations

- For two FR3s, copy [the dual rig template](../../dual_franka/config/rig.example.yaml). The hardware service owns both arms. Choose `--arm left` or `--arm right` to expose only one arm to the planner. Choose `--arm dual` for ordered actions on both arms.
- For a standalone FR3, copy [the single rig template](../config/example.yaml) and export `RPENT_ENV_SERVER_MODULE=robots.franka.env_server` before starting the hardware service. To use both controllers, set `robot.backend` to `rpent_franky` and `robot.end_effector.type` to `rpent_robotiq`. Set the serial connection for an already active Robotiq 2F-85. A stock Franka Hand or a different arm backend can still use the existing impedance path. Three-camera recording requires the dual service.
- On the dual rig, the `rpent_robotiq_2f85` driver reads each activated gripper and its saved stroke at startup. Stroke records live under `~/.local/state/rpent/robotiq/` on the owner host and use the serial adapter identity. For a new adapter, the operator must calibrate that empty gripper. The dual RPC method `env.reactivate_gripper` with `arm` and `confirmed=true` cycles the selected gripper closed and open and stores the stroke. Keep both arms stationary, hands clear and the jaws empty throughout this operation.
- The SDK build script installs the extension into a local build directory. The launcher puts it on the RPC process's Python path. For manual worker startup, prepend `$PWD/build/waypoint-sdk` to `PYTHONPATH` on the arm hosts. The extension adds a commanded-state correction for missed cycles and keeps the standard Franky controllers available.

## Coordinate frames

The planner uses centimetres for position and radians for roll, pitch and yaw. The hardware bridge uses metres. Its TCP is the midpoint of the inner gripper pads. Check the Desk flange-to-EE transform, gripper mounting axes and opening-dependent pad offsets against the hardware.

A single-arm command uses the active base and table height. A dual-arm command uses the midpoint of the bases, with +Y toward the left arm and +Z up. Supply the measured left-to-right base transform in `perception.base_frames.T_right_base_left_base`. The example assumes parallel bases 575 mm apart. The dual impedance server accepts poses in the right base. The waypoint worker accepts the pad position and optional EE orientation in the selected arm's own base. Omitting orientation holds the measured orientation in waypoint mode.

Calibrate the overview camera relative to the right base for the dual rig. Supply a separate eye-in-hand transform for each wrist with its correct effector frame. Check the configuration and live depth streams while the hardware service is idle.

```bash
"$RPENT_PYTHON_BIN" -m tools.rl.verify_real_franka_calib \
  --config "$RPENT_RIG_YAML" --mode dual \
  --live-env-endpoint http://127.0.0.1:18081
```

For a single-arm check use `--mode single --active-arm left` or `--mode single --active-arm right`. Offline geometry validation omits `--live-env-endpoint`. An offline check cannot validate camera placement.

## Evaluation settings

Both model presets default to 100 turns, 8192 response tokens, temperature 0.6, top-p 0.90, top-k 20, thinking enabled and no fixed seed. The context window is 131072 tokens. Dynamic compaction uses a 115000-token budget and retains 10 messages, 4 recent images, 4 recent reasoning entries and the opening images. The planner can submit up to four actions per batch and one read call per turn.

For direct Python use, pass `--controller impedance` or `--controller waypoint` to `python -m tools.rl.run_real_franka`. The RL configuration key is `hardware.controller`. The shell launcher defaults to impedance. The robot, camera and gripper services stay connected when the evaluation client exits. Inspect any controller fault before starting another task.
