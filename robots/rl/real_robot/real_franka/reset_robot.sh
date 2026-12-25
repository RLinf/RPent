#!/usr/bin/env bash
# Open the selected grippers through RPC, then reset the entire rig.
# Opening grippers first avoids ResetNeeded leaving fingers closed around an object.
#
# Usage: ./reset_robot.sh [right|left|both]
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${RPENT_REPO_DIR:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
PYTHON_BIN="${RPENT_PYTHON_BIN:-python3}"
ENV_HOST="${RPENT_ENV_HOST:-127.0.0.1}"
ENV_PORT="${RPENT_ENV_PORT:-18081}"
ARM_TARGET="${1:-right}"

case "${ARM_TARGET}" in
  right|left|both) ;;
  *)
    echo "Usage: $0 [right|left|both]" >&2
    exit 2
    ;;
esac

echo "[reset_robot] Target=${ARM_TARGET} via http://${ENV_HOST}:${ENV_PORT} ..."
PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON_BIN}" - "${ENV_HOST}" "${ENV_PORT}" "${ARM_TARGET}" <<'PY'
import sys
from rpent.utils.rpc.http_rpc import HttpRpcClient
from robots.dual_franka.env_client import DualFrankaEnvClient
from robots.franka.env_client import FrankaEnvClient

host, port, target = sys.argv[1], sys.argv[2], sys.argv[3]
rpc = HttpRpcClient(f"http://{host}:{port}")

meta = rpc.call("env.get_env_meta")
if meta.get("arms") == ["single"]:
    client = FrankaEnvClient(rpc, reset_on_connect=False)
    response = client.set_gripper(open=True)
    if not response["ok"]:
        raise RuntimeError(f"Open failed: {response}")
    client.reset()
    print("  [OK] single-arm reset completed")
    sys.exit(0)

client = DualFrankaEnvClient(rpc, reset_on_connect=False)
arms = ["right", "left"] if target == "both" else [target]
for arm in arms:
    response = client.set_gripper_width(arm, width_m=0.085)
    if not response["ok"]:
        raise RuntimeError(f"Open failed on {arm}: {response}")
    print(f"  [OK] opened {arm} gripper")
print("  Resetting both arms through env.reset()")
client.reset()
print("  [OK] env.reset() completed")

state = client.get_robot_state()
for side in ("left", "right"):
    jh = state["joint_health"][side]
    gp = state[f"{side}_arm"]["gripper_position"]
    print(
        f"  [{side:5s}] status={jh['status']} drift_l2={jh['drift_l2']:.5f} "
        f"gripper={gp * 1000:.1f}mm errors={jh['native']['current_errors']}"
    )
PY
