# Real Franka Deployment Quickstart (`real_franka`)

Launch and run zero-shot evaluation of **RUA-R1** checkpoints (or the base `Qwen3.8-27B` model) on physical single-arm (`real_franka`) or dual-arm (`real_dual_franka`) Franka Research 3 / Panda stations with Robotiq 2F-85 grippers and Intel RealSense D435i RGB-D cameras. All wrapper scripts default to the unified 128K evaluation protocol (`T=0.6`, `top_p=0.90`, `top_k=20`, `max_tokens=8192`, `context_window=131072`, `compaction_max_tokens=115000`, `keep=10/4/4`, `max_turns=100`, `max_parallel_read_calls=1`).

> For coordinate frames, `F_T_EE` / TCP calibration, and hardware troubleshooting, see [`REAL_FRANKA_GUIDE.md`](../../REAL_FRANKA_GUIDE.md).

## Prerequisites

1. **GPU server**: 4×80 GB A100 / A800 / H100 GPUs with SGLang installed (`0.5.12.post1` or `0.5.22+`) and your target checkpoint weights.
2. **Robot control PC**: Franka Research 3 / Panda arms unlocked with FCI enabled on the wired control NIC, workspace clear, emergency stop accessible, and `RPent:reproduce/rua-r1` checked out with a SAM3 checkpoint or access to a SAM3 service.
3. **Verified rig YAML**: Pass the verified station file directly or use a per-mode template from `robots/rl/configs/` with the calibrated camera paths and base transform.

## Prepare the Controller PC

```bash
./rpent-install.sh install robot-dual_franka --venv .venv-dual-franka-real
source .venv-dual-franka-real/bin/activate
export RPENT_PYTHON_BIN="$VIRTUAL_ENV/bin/python"
export RPENT_RIG_YAML=/path/to/verified_rig.yaml
```

Start with a local copy of [rig.example.yaml](../../../dual_franka/config/rig.example.yaml). Replace the device addresses, adapter paths, camera serials and calibration paths. Verify the mount transform, workspace, TCP geometry and reset poses on your rig. The example contains no camera extrinsics.

For waypoint control, build the Franky extension on each arm host before starting Ray. Impedance control works with the standard wheel. The build needs Git, uv, CMake, a C++17 compiler, Eigen and the Franky wheel from the installation above. It uses pinned Franky and libfranka sources, links against the wheel's libfranka 0.19.0 and places the result in `build/waypoint-sdk`. It leaves the installed wheel intact.

```bash
bash robots/franka/native/sdk/build.sh
```

## Model Presets

| Preset | Served name | Default endpoint |
|---|---|---|
| `--model rua-r1` | `Qwen3.8-27B-Stage2-Step200` | `http://127.0.0.1:30122/v1` |
| `--model base` | `Qwen3.8-27B-Base` | `http://127.0.0.1:30100/v1` |

Set `RPENT_VLM_V2_URL`, `RPENT_VLM_BASE_URL` or `RPENT_SAM3_ENDPOINT` to use remote services. The launcher skips local SAM3 startup if you supply its endpoint.

## Launch the Services

### 1. Serve the Checkpoint via SGLang (`TP=4`, GPU Server)

```bash
bash robots/rl/real_robot/real_franka/launch_sglang_tp4.sh \
  --python /opt/venv/reason/bin/python \
  --model-path /path/to/rua_r1_checkpoint \
  --model-name Qwen3.8-27B-Stage2-Step200 \
  --gpus 4,5,6,7 --port 30122 --dist-port 31122
```

Forward the model port from the robot control PC over SSH:

```bash
ssh -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -N -L 127.0.0.1:30122:127.0.0.1:30122 <GPU_HOST>
```

### 2. Start Local Services & Run Read-Only Checks (Robot Control PC)

```bash
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt

# Start Ray (6379) + SAM3 (44879) if not already listening, then start hardware RPC (18081)
# (For a native single-arm rig, also export RPENT_ENV_SERVER_MODULE=robots.franka.env_server)
bash robots/rl/real_robot/real_franka/start_base_services.sh
bash robots/rl/real_robot/real_franka/start_env_server.sh
bash robots/rl/real_robot/real_franka/check_status.sh
```

On a dual server, `--reset` opens the selected grippers and resets **both arms** before evaluation, even with `--observe-only`. The following commands check the camera transforms and plan without requesting a reset or executing a motion.

```bash
"$RPENT_PYTHON_BIN" -m robots.rl.real_robot.verify_real_franka_calib \
  --config "$RPENT_RIG_YAML" \
  --mode dual \
  --live-env-endpoint http://127.0.0.1:18081

# Read-only perception & first-turn planning check (stops automatically before execute_actions)
bash robots/rl/real_robot/real_franka/run_eval.sh \
  --model rua-r1 \
  --arm right --observe-only \
  --config "$RPENT_RIG_YAML" \
  --task "Pick up the red cube and place it onto the white plate."
```

### 3. Run Real-Robot Trials

The shared runner executes actions in order. Each dual-arm waypoint moves the named arm. Choose one controller per episode.

| Controller | Motion RPC | Supported arms |
| --- | --- | --- |
| `--controller impedance` (default) | `env.move_pose` | left, right, dual |
| `--controller waypoint` | `env.move_native_pose` | left, right, dual |

Check the reported waypoint support on each arm before selecting it. A missing SDK or incompatible RPC stops the trial. For direct use with `python -m robots.rl.real_robot.run_real_franka`, set `hardware.controller` in the RL YAML or pass `--controller` on the command line.

The examples ask for confirmation before each move. The shell launcher runs autonomously if you omit `--confirm`.

```bash
# Single right arm (replace --arm right with --arm left for left arm)
bash robots/rl/real_robot/real_franka/run_eval.sh \
  --model rua-r1 \
  --arm right --controller impedance --confirm \
  --config "$RPENT_RIG_YAML" \
  --task "Pick up the red cube and place it onto the white plate."

# Dual-arm (mount-midpoint frame, 3 cameras)
bash robots/rl/real_robot/real_franka/run_eval.sh \
  --model rua-r1 \
  --arm dual --controller waypoint --confirm --record \
  --config "$RPENT_RIG_YAML" \
  --task "Hand over the cube from the right arm to the left arm."
```

The default output directory is `runs/real_franka/`. Check `model_name` and `rollout_config.controller` in `outcome.json`. On the local dual rig, `--record` saves `overview.mp4`, `left_wrist.mp4` and `right_wrist.mp4` alongside `episode.mp4`. The evaluator and camera workers must share the output directory.

- **Operator controls (`--no-confirm` mode)**: Type `s` + Enter to mark success and stop, `f` + Enter to mark failure and stop, or press `Ctrl+C` / physical E-stop at any time.
- **Safe reset between trials**: Pass `--reset` or run `bash robots/rl/real_robot/real_franka/reset_robot.sh [right|left|both]`, which opens the Robotiq gripper (`85 mm`) before calling `env.reset()`.
- **Base model comparison**: Serve `Qwen3.8-27B-Base` on port `30100` and pass `--model base` (keeps the same `8192`-token per-turn default; override with `--max-response-tokens` if needed).

---

<details>
<summary>Wrapper Scripts Reference</summary>

| Script | Runs On | Responsibility |
| :--- | :--- | :--- |
| `launch_sglang_tp4.sh` | GPU server | Launches SGLang (`TP=4` or auto-TP from `--gpus`) with `bfloat16`, `context-length 131072`, `mamba-full-memory-ratio 1.3`, `qwen3` reasoning parser, `qwen3_coder` tool parser, and `PATH` wiring for FlashInfer JIT. |
| `start_base_services.sh` | Robot control PC | Starts local Ray head (`6379`) and SAM3 (`44879`); skips ports already listening. |
| `start_env_server.sh` | Robot control PC | Restarts `robots.dual_franka.env_server` (or `robots.franka.env_server`) on `$RPENT_ENV_PORT` and waits for `env.get_env_meta`. |
| `check_status.sh` | Robot control PC | Read-only health check for Ray, SAM3, RPC server, VLM endpoints, and per-arm `joint_health`. |
| `reset_robot.sh` | Robot control PC | Opens Robotiq gripper(s) through the hardware RPC before calling `env.reset()`. |
| `run_eval.sh` | Robot control PC | Invokes `robots/rl/real_robot/run_real_franka.py` under the locked 128K evaluation defaults (`--model-url`/`--model-name` or `--model base`). |

</details>
