#!/usr/bin/env bash
# Non-invasively start local Ray Head (6379) and SAM3 segmentation RPC server (44879)
# on the robot control PC (useful after a reboot).
# Safety rule: if a port is already listening, leave the running service untouched.
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${RPENT_REPO_DIR:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
PYTHON_BIN="${RPENT_PYTHON_BIN:-python3}"
RAY_BIN="${RPENT_RAY_BIN:-$(dirname "${PYTHON_BIN}")/ray}"
RAY_PORT="${RPENT_RAY_PORT:-6379}"
SAM3_PORT="${RPENT_SAM3_PORT:-44879}"
SAM3_GPU="${RPENT_SAM3_GPU:-0}"
SAM3_CKPT="${SAM3_CHECKPOINT_PATH:-}"
LOG_DIR="${RPENT_LOG_DIR:-/tmp/rpent_real_franka_logs}"
mkdir -p "${LOG_DIR}"

# Let arm workers inherit the same SDK as the hardware server.
if [[ -d "$REPO_DIR/build/waypoint-sdk" ]]; then
  export PYTHONPATH="$REPO_DIR/build/waypoint-sdk${PYTHONPATH:+:$PYTHONPATH}"
fi

# 1. Ray Head
if ss -tln 2>/dev/null | grep -q ":${RAY_PORT} "; then
  echo "[start_base_services] [SKIP] Ray Head (port ${RAY_PORT}) already listening"
else
  if [[ ! -x "${RAY_BIN}" ]]; then
    RAY_BIN="ray"
  fi
  echo "[start_base_services] Starting Ray Head (port ${RAY_PORT}) ..."
  "${RAY_BIN}" start --head --port="${RAY_PORT}" > "${LOG_DIR}/ray_head_${RAY_PORT}.log" 2>&1
  echo "[start_base_services] [OK] Ray Head listening on :${RAY_PORT}"
fi

# 2. SAM3 HTTP RPC Server
if [[ -n "${RPENT_SAM3_ENDPOINT:-}" ]]; then
  echo "[start_base_services] Using the configured SAM3 endpoint."
  exit 0
fi
if ss -tln 2>/dev/null | grep -q ":${SAM3_PORT} "; then
  echo "[start_base_services] [SKIP] SAM3 (port ${SAM3_PORT}) already listening"
else
  if [[ -z "${SAM3_CKPT}" || ! -f "${SAM3_CKPT}" ]]; then
    echo "[start_base_services] Error: export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt before starting SAM3." >&2
    exit 1
  fi
  echo "[start_base_services] Starting SAM3 server (127.0.0.1:${SAM3_PORT}, gpu=${SAM3_GPU}) ..."
  SAM3_CHECKPOINT_PATH="${SAM3_CKPT}" \
  PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
  nohup "${PYTHON_BIN}" -u -m components.models.sam3.server \
    --transport http --host 127.0.0.1 --port "${SAM3_PORT}" --cuda-device "${SAM3_GPU}" \
    > "${LOG_DIR}/sam3_${SAM3_PORT}.log" 2>&1 < /dev/null &
  SAM3_PID=$!
  echo "${SAM3_PID}" > "${LOG_DIR}/sam3_${SAM3_PORT}.pid"
  echo "[start_base_services] Waiting for SAM3 pid=${SAM3_PID} to listen on :${SAM3_PORT} ..."
  for i in $(seq 1 60); do
    if ss -tln 2>/dev/null | grep -q ":${SAM3_PORT} "; then
      echo "[start_base_services] [OK] SAM3 ready in ${i}s (pid=${SAM3_PID})"
      exit 0
    fi
    if ! kill -0 "${SAM3_PID}" 2>/dev/null; then
      echo "[start_base_services] Error: SAM3 exited prematurely. Last 30 log lines:" >&2
      tail -n 30 "${LOG_DIR}/sam3_${SAM3_PORT}.log" >&2 || true
      exit 1
    fi
    sleep 1
  done
  echo "[start_base_services] Timed out waiting for SAM3 :${SAM3_PORT}. Log: ${LOG_DIR}/sam3_${SAM3_PORT}.log" >&2
  exit 1
fi
