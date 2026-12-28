#!/usr/bin/env bash
# Safely restart the Franka / Dual-Franka hardware RPC env_server on the robot control PC.
# Never uses broad `pkill -f`; only terminates existing env_server listening on the target port.
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${RPENT_REPO_DIR:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
PYTHON_BIN="${RPENT_PYTHON_BIN:-python3}"
RIG_YAML="${RPENT_RIG_YAML:-${REPO_DIR}/robots/dual_franka/config/rig.yaml}"
SERVER_MODULE="${RPENT_ENV_SERVER_MODULE:-robots.dual_franka.env_server}"
ENV_HOST="${RPENT_ENV_HOST:-127.0.0.1}"
ENV_PORT="${RPENT_ENV_PORT:-18081}"
LOG_DIR="${RPENT_LOG_DIR:-/tmp/rpent_real_franka_logs}"
LOG_FILE="${LOG_DIR}/env_server_${ENV_PORT}.log"
PID_FILE="${LOG_DIR}/env_server_${ENV_PORT}.pid"

mkdir -p "${LOG_DIR}"

if [[ ! -f "${RIG_YAML}" ]]; then
  echo "[start_env_server] Error: rig YAML not found: ${RIG_YAML}" >&2
  echo "[start_env_server] Export RPENT_RIG_YAML=/path/to/rig.yaml and retry." >&2
  exit 1
fi

# Terminate only existing env_server bound to --port ${ENV_PORT}
OLD_PIDS=$(ps -eo pid,args | awk -v mod="${SERVER_MODULE}" -v port="--port ${ENV_PORT}" \
  'index($0, mod) && index($0, port) && !/awk/ {print $1}')
if [[ -n "${OLD_PIDS}" ]]; then
  echo "[start_env_server] Stopping previous ${SERVER_MODULE} on port ${ENV_PORT}: ${OLD_PIDS}"
  kill ${OLD_PIDS} 2>/dev/null || true
  sleep 2
fi

export RLINF_NODE_RANK="${RLINF_NODE_RANK:-0}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV="${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -d "$REPO_DIR/build/waypoint-sdk" ]]; then
  export PYTHONPATH="$REPO_DIR/build/waypoint-sdk:$PYTHONPATH"
fi

echo "[start_env_server] Starting ${SERVER_MODULE} (${ENV_HOST}:${ENV_PORT}) with ${RIG_YAML} ..."
cd "${REPO_DIR}"
nohup "${PYTHON_BIN}" -u -m "${SERVER_MODULE}" \
  --robot-config "${RIG_YAML}" \
  --task-description "real_franka_v2_eval" \
  --transport http --host "${ENV_HOST}" --port "${ENV_PORT}" \
  > "${LOG_FILE}" 2>&1 < /dev/null &
NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"

echo "[start_env_server] Waiting for RPC readiness (pid=${NEW_PID}, log=${LOG_FILE}) ..."
for i in $(seq 1 45); do
  if curl -sS --max-time 2 "http://${ENV_HOST}:${ENV_PORT}/call" \
      -H "Content-Type: application/json" \
      -d '{"method":"env.get_env_meta"}' 2>/dev/null | grep -q '"ok": true'; then
    echo "[start_env_server] Ready in ${i}s: http://${ENV_HOST}:${ENV_PORT}"
    exit 0
  fi
  if ! kill -0 "${NEW_PID}" 2>/dev/null; then
    echo "[start_env_server] Process exited prematurely! Last 30 lines of ${LOG_FILE}:" >&2
    tail -n 30 "${LOG_FILE}" >&2 || true
    exit 1
  fi
  sleep 1
done

echo "[start_env_server] Timed out after 45s waiting for RPC. Tail of ${LOG_FILE}:" >&2
tail -n 30 "${LOG_FILE}" >&2 || true
exit 1
