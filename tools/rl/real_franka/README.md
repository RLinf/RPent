# Franka evaluation with RUA-R1 and Base

Run these commands from the repository root. The same evaluator serves a standalone FR3, either arm of a dual rig, and both arms of a dual rig. For hardware setup, see the [Franka guide](../../../robots/franka/rl/REAL_FRANKA_GUIDE.md).

## Prepare the controller PC

```bash
./rpent-install.sh install robot-dual_franka --venv .venv-dual-franka-real
source .venv-dual-franka-real/bin/activate
export RPENT_PYTHON_BIN="$VIRTUAL_ENV/bin/python"
export RPENT_RIG_YAML=/path/to/verified_rig.yaml
```

Start with a local copy of [rig.example.yaml](../../../robots/dual_franka/config/rig.example.yaml). Replace the device addresses, adapter paths, camera serials and calibration paths. Verify the mount transform, workspace, TCP geometry and reset poses on your rig. The example contains no camera extrinsics.

For waypoint control, build the Franky extension on each arm host before starting Ray. Impedance control works with the standard wheel. The build needs Git, uv, CMake, a C++17 compiler, Eigen and the Franky wheel from the installation above. It uses pinned Franky and libfranka sources, links against the wheel's libfranka 0.19.0 and places the result in `build/waypoint-sdk`. It leaves the installed wheel intact.

```bash
bash robots/franka/native/sdk/build.sh
```

## Connect the services

| Preset | Served name | Default endpoint |
|---|---|---|
| `--model rua-r1` | `Qwen3.8-27B-Stage2-Step200` | `http://127.0.0.1:30122/v1` |
| `--model base` | `Qwen3.8-27B-Base` | `http://127.0.0.1:30100/v1` |

Use `RPENT_VLM_V2_URL`, `RPENT_VLM_BASE_URL` and `RPENT_SAM3_ENDPOINT` for remote services. Alternatively forward the ports to localhost. To serve the model yourself, run this on the GPU host with SGLang installed.

```bash
bash tools/rl/real_franka/launch_sglang_tp4.sh \
  --python /path/to/sglang/bin/python --gpus 0,1,2,3 \
  --model-path /path/to/checkpoint --model-name Qwen3.8-27B-Stage2-Step200 \
  --port 30122 --dist-port 31122 --context-length 131072
```

On the controller PC, `start_base_services.sh` starts Ray and local SAM3 if their ports are free. Set `RPENT_SAM3_ENDPOINT` for a remote SAM3 server to skip local SAM3 startup. The hardware launcher replaces the selected RPC server and reconnects the devices. Stop existing tasks and clear the workspace first.

```bash
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
bash tools/rl/real_franka/start_base_services.sh
bash tools/rl/real_franka/start_env_server.sh
bash tools/rl/real_franka/check_status.sh
```

Check the reported waypoint support for the selected arm or arms. If the extension is unavailable, rebuild it and restart the owning workers. A waypoint request never falls back to impedance.

## Select the controller

| Argument | Motion implementation | Arm selections |
|---|---|---|
| `--controller impedance` (default) | Cartesian impedance tracking through `env.move_pose` | `left`, `right`, `dual` |
| `--controller waypoint` | Franky Cartesian waypoints through `env.move_native_pose` | `left`, `right`, `dual` |

Run a perception and planning check first. The example stops before executing an action batch. Omit `--observe-only` for a physical trial. Use `--confirm` to review each move. The default is autonomous execution.

```bash
bash tools/rl/real_franka/run_eval.sh \
  --model rua-r1 --arm left --controller impedance --observe-only \
  --config "$RPENT_RIG_YAML" --task "Place the yellow block on the green plate."
```

For a dual-arm planning check with the other controller, use the same rig file.

```bash
bash tools/rl/real_franka/run_eval.sh \
  --model base --arm dual --controller waypoint --observe-only \
  --config "$RPENT_RIG_YAML" --task "Use the right arm to move the green block, then the left arm to move the yellow block."
```

The evaluator runs a batch in list order. Only the named arm moves for each waypoint. The controller selection applies to the entire episode. Gripper commands use the same driver in both modes. The optional `--reset` runs before evaluation, including before an observation-only trial. On a dual server it resets **both arms**, even for a single-arm evaluation.

Results go under `runs/real_franka/` by default. Check `outcome.json` for `model_name` and `rollout_config.controller`. On the local dual rig, `--record` (alias `--record-origin`) saves three real-time camera videos alongside `episode.mp4`. It requires the evaluator and camera workers to share the output path.
