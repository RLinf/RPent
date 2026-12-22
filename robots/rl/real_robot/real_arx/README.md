# Real ARX5 Deployment Quickstart (`real_arx`)

Run zero-shot evaluation of **RUA-R1** checkpoints on a dual-arm ARX5 X5 2023 station from a single control PC under the unified 128K evaluation protocol (`T=0.6`, `top_p=0.90`, `top_k=20`, `max_tokens=8192`, `context_window=131072`, `compaction_max_tokens=115000`, `keep=10/4/4`, `max_turns=100`, `max_parallel_read_calls=1`). Both single-arm and dual-arm runs require both SocketCAN arm services and all three RealSense cameras; dual-arm actions execute sequentially without inter-arm collision planning.

[中文指南](README.zh-CN.md) · For calibration checks, depth/mask verification, and motion recovery details, see [`REAL_ARX_GUIDE.md`](../../REAL_ARX_GUIDE.md).

## 1. Install Environments

Requires Ubuntu 24.04 x86_64, `uv`, Python 3.11 (evaluator), and Python 3.12 (hardware edge services; required by the vendor SDK binaries). Run from the **`RPent:reproduce/rua-r1`** checkout root:

```bash
export RIG="$HOME/arx5-station"
mkdir -p "$RIG/locks"

# Paired RLinf checkout and ARX5 vendor SDK
git clone --branch reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RIG/RLinf"
git clone https://github.com/ARXroboticsX/ARX5_beta.git "$RIG/ARX5_beta"
git -C "$RIG/ARX5_beta" checkout --detach 6768e886935c7a8a368e4dc29adfe10a8b7ca473

# Evaluator environment (Python 3.11)
uv venv --python 3.11 "$RIG/eval"
uv pip install --python "$RIG/eval/bin/python" -e '.[test]'

# Hardware edge environment (Python 3.12)
uv venv --python 3.12 "$RIG/edge"
uv pip install --python "$RIG/edge/bin/python" -r robots/rl/real_robot/real_arx/edge-requirements.txt
uv pip install --python "$RIG/edge/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
uv pip check --python "$RIG/edge/bin/python"

cp -n robots/arx5/config/example.yaml "$RIG/station.yaml"
cp -n robots/rl/configs/real_arx.example.yaml "$RIG/eval.yaml"
```

## 2. Configure Station & Run Read-Only Observation Check

Edit `$RIG/station.yaml` and `$RIG/eval.yaml`:
- Set `camera_endpoint` to a free loopback port (e.g. `http://127.0.0.1:59296`), fill in base-to-table 4×4 rigid transforms (metres), six home joint angles per arm (radians), quoted camera serial numbers, and camera resolutions (head optical frame → table, each wrist optical frame → its J6).
- Verify CAN channel assignment, gripper close axis, and J6-to-grasp offset in `eval.yaml`. If enabling fingertip table clearance (`motion.open_fingers`), measure [fingertip geometry](../../REAL_ARX_GUIDE.md#calibration) first.

Run offline checks first (no hardware connection):

```bash
"$RIG/eval/bin/python" -m robots.rl.real_robot.run_real_arx --config "$RIG/eval.yaml" --check
"$RIG/eval/bin/python" -m pytest -q tests/unit_tests/robots/arx5
```

Before starting hardware services, verify the station is unoccupied, CAN interfaces are up, an operator is present, and the emergency stop is within reach. Define the helper functions in each terminal from the `RPent` root:

```bash
export RIG="$HOME/arx5-station"
arx_edge() {
  PYTHONPATH="$PWD:$RIG/RLinf:$RIG/ARX5_beta" "$RIG/edge/bin/python" -m "$@"
}
arx_eval() {
  RPENT_RUNS_DIR="$RIG/runs" "$RIG/eval/bin/python" -m robots.rl.real_robot.run_real_arx --config "$RIG/eval.yaml" "$@"
}
```

Start read-only services in separate terminals and capture one verification snapshot (no model or SAM3 required):

```bash
arx_edge robots.arx5.env_server --arm left --can-port can1 --port 55283 --lock-dir "$RIG/locks"
arx_edge robots.arx5.env_server --arm right --can-port can3 --port 59295 --lock-dir "$RIG/locks"
arx_edge robots.arx5.camera_server --station-config "$RIG/station.yaml"
arx_eval --arm dual --capture-only
```

Inspect the saved images and `observation.json` under `$RIG/runs` to verify back-projection, table height, jaw direction, and home poses.

## 3. Run Evaluation Trials

Start SGLang (`--context-length 131072`) and SAM3 following [`real_franka/README.md`](../real_franka/README.md), then set `arm`, `task`, `inference.model_url`, `inference.model_name` (exact ID from `/v1/models`), and `inference.sam3_endpoint` in `$RIG/eval.yaml`.

```bash
# 1. Offline config check & read-only planning dry run (stops before the first action)
arx_eval --check
arx_eval --observe-only
```

Once verified, restart the active arm services with `--enable-motion` (optional `--path-speed-m-s` in `[0.046, 0.080]`, default `0.046`; add `--enable-joint-home` to permit homing). Preview homing before executing:

```bash
arx_edge robots.arx5.reset --config "$RIG/station.yaml" --arm right
# Add --execute after inspecting the previewed path
```

Run step-confirmed or autonomous trials:

```bash
# Interactive confirmation before each action (Enter = execute, n = stop; s/f at end to record verdict)
arx_eval --confirm

# Autonomous execution
arx_eval --no-confirm
```

To run separate experiment batches, copy `eval.yaml` to `$RIG/eval-b.yaml` (`station` paths resolve relative to the chosen config file; CLI flags override YAML fields). Check `experiment.json`, `outcome.json`, and `conversation.json` under `$RIG/runs`. For IK, contact, and timeout recovery, see [`REAL_ARX_GUIDE.md`](../../REAL_ARX_GUIDE.md).
