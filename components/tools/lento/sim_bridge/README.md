# Lento External Simulator Bridge (`MetaWorld`, `ManiSkill 3`, `RoboPaint`, `RoboUniverse`)

`components.tools.lento.sim_bridge` connects Lento's native `StatelessCodeLoop` (`nono` Python sandbox, `Molmo2-8B` surface grounder, and `FastSAM-x + SigLIP2` `SemanticMap`) to four external simulation benchmarks running in isolated virtual environments over a NumPy-version-agnostic Unix-domain socket protocol.

## Module Layout

| File | Process / Venv | Role |
| :--- | :--- | :--- |
| `client.py` | Both (`lento` & simulator venvs) | Version-neutral binary ndarray codec (`pack_obj` / `unpack_obj`) and persistent `SimBridgeClient` Unix-socket RPC client. |
| `worker.py` | Target simulator venv (`metaworld`, `maniskill`, `robopaint`, `robolab`) | Warm simulator session daemon wrapping `robots.rl` `_WorkerSessionHost` + `RLPrimitives` (`open`, `observe`, `state`, `move_to`, `move_trajectory`, `set_gripper`, `finalize`, `close_episode`). |
| `helpers.py` | `lento` planner venv | Resolves simulator virtualenvs and sets isolated EGL, Vulkan, headless Xorg (`ROBOPAINT_GPU_DISPLAYS`), and Isaac Sim 5.0 portable shader/extension cache environment variables. |
| `perception_server.py` | `lento` / `RUAInfer` venv | Standalone `Molmo2-8B` (`max_crops=6`) and `FastSAM-x + SigLIP2` RPC gateway with startup 2D `<im_col>` token assertions (`151939 == 23`, `151940 == 1`), `< 5.0 px` GPU grounding self-tests, and `h100_8gpu.yaml` filter parity. |
| `toolkit.py` | `lento` planner venv | `LentoBridgeToolkit`, `build_lento_system_prompt`, and `run_lento_episode` implementing bidirectional TCP frame transforms, honest ACT motion receipts, and per-benchmark prompt/API contracts. |
| `runner.py` | `lento` planner venv | Multi-GPU strict single-pass `Pass@1` shard runner spawning perception gateways and warm simulator workers. |

## Benchmark-Specific Adaptations

1. **TCP Frame & Gripper Alignment (`toolkit.py`)**:
   - External gripper backends define tool `+X` as jaw closing and `+Z` as approach, whereas Lento's canonical TCP convention defines `+Z` toward fingertips and `+/-Y` along jaw opening/closing (`[0, 1, 0, 0]` top-down). `_ours_rotmat_to_lento` and `_lento_quat_to_ours` apply an exact local-Z `+90°` orthogonal transform for all gripper robots (`has_gripper=True`), while world-frame `move_delta(rotation_vector_world=...)` left-multiplies directly without distortion.
   - Lento gripper values (`-1` open, `+1` close, `0` / `"hold"` preserve) map to `[0.0, 1.0]` physical opening.
2. **Honest ACT Receipts & Live-Verdict Gating (`toolkit.py`)**:
   - Partial or IK-rejected motions return `status="execution_failed"` (never masked as `"completed"`) with `final_dist_m`, `orientation_error_rad`, `steps_used`, and `stop_reason`.
   - On live-verdict benchmarks (`metaworld`, `maniskill`), premature `robo.finish(status="success")` while `native_success()` is false returns `status="task_not_complete"` instead of terminating the episode.
3. **Per-Benchmark Tool & Prompt Modes**:
   - **`metaworld`**: Single-arm XYZ translation (`has_orientation=False`), disabling 3D rotation instructions while keeping Molmo RGB-D surface grounding and `SemanticMap`.
   - **`maniskill`**: Dynamically detects single-arm vs. dual-arm tasks (`TwoRobot*`), exposing `robo.parallel(actions=[...])` with `inject_parallel_composition_schema` on dual-arm episodes.
   - **`robouniverse`**: Supports single-arm Franka and tilted 6-DoF dual-arm AgileX in Isaac Sim 5.0, hiding mid-episode `task_success` (`None`), enforcing 1800s verification timeouts, and instructing 6-DoF arms to read `eef_quaternion_xyzw` before commanding absolute orientations.
   - **`robopaint` (Unity `AgentArk`)**: Native-RoboPainter-aligned 2-camera (`overhead`, `side`, resized to `512×512` before the original-resolution `target` reference) RGB-only calibrated mode (`pointing_mode="none"`, no practice sheet, no fake depth), exposing clean no-gripper numeric `robo.move_pose(xyz=...)` / `robo.move_trajectory(waypoints=[...])` (up to 16 waypoints per native action) / `robo.move_delta(dxyz=...)` / `robo.finish(...)` under a 96-action budget (`max_act_calls=32`), registering `robopaint:target` and per-camera `observation_id` entries for `data.read(...)`, and submitting the final canvas to the `DINOv2 + SigLIP2` reward server.
