#!/usr/bin/env bash
# Read-only health check for Ray, SAM3, Real-Franka RPC, VLM SGLang endpoints, and arm joint health.
# Never moves the physical robot.
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${RPENT_REPO_DIR:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
PYTHON_BIN="${RPENT_PYTHON_BIN:-python3}"
ENV_HOST="${RPENT_ENV_HOST:-127.0.0.1}"
ENV_PORT="${RPENT_ENV_PORT:-18081}"
RAY_PORT="${RPENT_RAY_PORT:-6379}"
SAM3_PORT="${RPENT_SAM3_PORT:-44879}"
V2_PORT="${RPENT_VLM_V2_PORT:-30122}"
V2_MODEL="${RPENT_VLM_V2_MODEL:-Qwen3.8-27B-Stage2-Step200}"
BASE_PORT="${RPENT_VLM_BASE_PORT:-30100}"

echo "================ Real-Franka V2 & VLM Service Check ================"

check_tcp() {
  local name="$1" port="$2"
  if ss -tln 2>/dev/null | grep -q ":${port} "; then
    echo "  [OK]   ${name} (port ${port} listening)"
  else
    echo "  [DOWN] ${name} (port ${port} NOT listening)"
  fi
}

check_tcp "Ray Head                  " "${RAY_PORT}"
check_tcp "SAM3 Segmentation Service " "${SAM3_PORT}"
check_tcp "Franka Hardware RPC Server" "${ENV_PORT}"

echo ""
echo "--- VLM OpenAI Endpoints (SGLang / SSH Tunnel) ---"
for item in "${V2_PORT}:${V2_MODEL}" "${BASE_PORT}:Qwen3.8-27B-Base"; do
  port="${item%%:*}"
  expected="${item##*:}"
  resp=$(curl -sS --max-time 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null || true)
  if echo "${resp}" | grep -q "${expected}"; then
    echo "  [OK]   http://127.0.0.1:${port}/v1 -> ${expected}"
  elif echo "${resp}" | grep -q '"data"'; then
    echo "  [WARN] http://127.0.0.1:${port}/v1 reachable, but model != ${expected}"
  else
    echo "  [DOWN] http://127.0.0.1:${port}/v1 (expected ${expected})"
  fi
done

echo ""
echo "--- Arm Joint Health (read-only) ---"
if curl -sS --max-time 3 "http://${ENV_HOST}:${ENV_PORT}/call" \
    -H "Content-Type: application/json" \
    -d '{"method":"env.get_env_meta"}' 2>/dev/null | grep -q '"ok": true'; then
  PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON_BIN}" - "${ENV_HOST}" "${ENV_PORT}" <<'PY'
import sys
from rpent.utils.rpc.http_rpc import HttpRpcClient

host, port = sys.argv[1], sys.argv[2]
try:
    rpc = HttpRpcClient(f"http://{host}:{port}")
    meta = rpc.call("env.get_env_meta")
    print("  Waypoint support:", meta.get("waypoint_arms", meta.get("supports_waypoint", False)))
    st = rpc.call("env.get_robot_state")
    if meta.get("arms") == ["single"]:
        print("  [single] gripper position (m):", st.get("gripper_position"))
        sys.exit(0)
    for side in ("left", "right"):
        jh = st["joint_health"][side]
        gp = st[f"{side}_arm"]["gripper_position"]
        fb = st[f"{side}_arm"].get("gripper_feedback")
        if fb and not fb.get("ok"):
            print(f"  [{side:5s}] gripper fault: {fb['error']}")
            continue
        print(
            f"  [{side:5s}] status={jh['status']} drift_l2={jh['drift_l2']:.5f} "
            f"gripper={gp * 1000:.1f}mm errors={jh['native']['current_errors']} "
            f"reasons={jh.get('reasons', [])}"
        )
        if fb:
            print(f"          stroke={fb['open_raw']}..{fb['closed_raw']} "
                  f"gPO={fb['position']} gOBJ={fb['gOBJ']} contact={fb['contact']}")
except Exception as exc:
    msg = str(exc).splitlines()[0]
    print(f"  [WARN] Cannot read robot state ({msg})")
    if (host, port) == ("127.0.0.1", "18081"):
        print("  Inspect the fault and clear the workspace before running bash robots/rl/real_robot/real_franka/start_env_server.sh.")
PY
else
  echo "  [SKIP] env_server on ${ENV_HOST}:${ENV_PORT} is not running"
fi
echo "===================================================================="
