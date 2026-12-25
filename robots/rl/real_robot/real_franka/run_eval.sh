#!/usr/bin/env bash
# Clean CLI runner for Real-Franka zero-shot evaluation under `rua-r1`
# (single-tool protocol default max_parallel_read_calls=1,
# max_turns=100, max_tokens=8192, temperature=0.6, top_p=0.90, top_k=20).
#
# Examples:
#   ./run_eval.sh --model rua-r1 --arm right --observe-only --config /path/to/rl_single_right.yaml \
#     --task "Pick up the red cube and place it onto the white plate."
#   ./run_eval.sh --model base --arm right --observe-only --config /path/to/rl_single_right.yaml \
#     --task "Pick up the red cube and place it onto the white plate."
#   ./run_eval.sh --model rua-r1 --arm dual --confirm --config /path/to/rl_dual.yaml \
#     --task "Hand over the cube from the right arm to the left arm."
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${RPENT_REPO_DIR:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
PYTHON_BIN="${RPENT_PYTHON_BIN:-python3}"
ENV_HOST="${RPENT_ENV_HOST:-127.0.0.1}"
ENV_PORT="${RPENT_ENV_PORT:-18081}"
SAM3_ENDPOINT="${RPENT_SAM3_ENDPOINT:-http://127.0.0.1:44879}"
CONFIG_DIR="${RPENT_RL_CONFIG_DIR:-${REPO_DIR}/robots/rl/configs}"
RUNS_DIR="${RPENT_RUNS_DIR:-${REPO_DIR}/runs/real_franka}"
V2_URL_DEFAULT="${RPENT_VLM_V2_URL:-http://127.0.0.1:30122/v1}"
BASE_URL_DEFAULT="${RPENT_VLM_BASE_URL:-http://127.0.0.1:30100/v1}"

MODEL_PRESET="rua-r1"
MODEL_URL=""
MODEL_NAME=""
CONFIG_YAML="${RPENT_RIG_YAML:-}"
ARM_MODE="right"
TASK="Pick up the red cube and place it onto the white plate."
MAX_TURNS=""
MAX_RESPONSE_TOKENS=""
MAX_PARALLEL_READ_CALLS="1"
TEMPERATURE=""
TOP_P=""
TOP_K=""
SEED=""
CONFIRM_FLAG="--no-confirm"
DO_RESET=0
DRY_RUN=0
CONTROLLER=impedance
RECORD_ORIGIN=0
OUTPUT_DIR=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: run_eval.sh [options]

Model selection:
  --model <rua-r1|v2|v2-s80|base> Preset model (default: rua-r1)
                                    rua-r1, v2 and v2-s80 use $RPENT_VLM_V2_URL and $RPENT_VLM_V2_MODEL
                                    base   -> $RPENT_VLM_BASE_URL (Qwen3.8-27B-Base,             default 8192 tok/turn)
  --model-url <URL>               Custom OpenAI-compatible /v1 endpoint (overrides --model)
  --model-name <NAME>             Custom served-model-name (overrides --model)

Inference & protocol budgets:
  --max-response-tokens <N>       Turn-level max output tokens (alias: --max-tokens, default: 8192)
  --max-turns <N>                 Max conversation turns (default: 100 for single and dual)
  --max-parallel-read-calls <N>   Parallel segment/back_project cap per turn (default: 1, single-tool RL-aligned)
  --temperature <T>               Sampling temperature override (default: 0.6)
  --top-p <P>                     Nucleus sampling top_p override (default: 0.90)
  --top-k <K>                     Top-k sampling override for SGLang (default: 20)
  --seed <S>                      Optional sampling seed (default: unset / None)

Task & robot controls:
  --task "<PROMPT>"               Natural language instruction
  --arm <right|left|dual>         Single right arm / single left arm / dual arm (default: right)
  --controller <impedance|waypoint>  Cartesian controller for one or both arms (default: impedance)
  --config <YAML>                 Explicit RL or rig YAML path (overrides default per-arm example YAML)
  --reset                         Open selected gripper(s), then reset the whole rig (both arms on dual RPC)
  --observe-only                  Run read-only perception/planning turns and stop before execute_actions
  --confirm                       Require interactive Enter confirmation before every move_to
  --no-confirm                    Autonomous motion (default; type s+Enter=success, f+Enter=stop)
  --record, --record-origin       Record overview.mp4, left_wrist.mp4 and right_wrist.mp4
                                  at real-time speed on the local dual rig. Keep episode.mp4.
  --output-dir <DIR>              Artifact directory (default: $RPENT_RUNS_DIR/eval_<model>_<arm>_<ts>)
  -h, --help                      Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)                   MODEL_PRESET="$2"; shift 2 ;;
    --model-url)               MODEL_URL="$2"; shift 2 ;;
    --model-name)              MODEL_NAME="$2"; shift 2 ;;
    --config)                  CONFIG_YAML="$2"; shift 2 ;;
    --arm)                     ARM_MODE="$2"; shift 2 ;;
    --task)                    TASK="$2"; shift 2 ;;
    --max-turns)               MAX_TURNS="$2"; shift 2 ;;
    --max-response-tokens|--max-tokens)
                               MAX_RESPONSE_TOKENS="$2"; shift 2 ;;
    --max-parallel-read-calls) MAX_PARALLEL_READ_CALLS="$2"; shift 2 ;;
    --temperature)             TEMPERATURE="$2"; shift 2 ;;
    --top-p)                   TOP_P="$2"; shift 2 ;;
    --top-k)                   TOP_K="$2"; shift 2 ;;
    --seed)                    SEED="$2"; shift 2 ;;
    --reset)                   DO_RESET=1; shift ;;
    --dry-run-mock)            DRY_RUN=1; EXTRA_ARGS+=("$1"); shift ;;
    --controller)              CONTROLLER="$2"; shift 2 ;;
    --controller=*)            CONTROLLER="${1#*=}"; shift ;;
    --confirm)                 CONFIRM_FLAG="--confirm-before-move"; shift ;;
    --no-confirm)              CONFIRM_FLAG="--no-confirm"; shift ;;
    --record-origin|--record)  RECORD_ORIGIN=1; shift ;;
    --output-dir)              OUTPUT_DIR="$2"; shift 2 ;;
    -h|--help)                 usage; exit 0 ;;
    *)                         EXTRA_ARGS+=("$1"); shift ;;
  esac
done

case "${MODEL_PRESET}" in
  rua-r1|v2-s80|v2)
    [[ -z "${MODEL_URL}" ]]           && MODEL_URL="${V2_URL_DEFAULT}"
    if [[ -z "${MODEL_NAME}" ]]; then
      if [[ "${MODEL_PRESET}" == "rua-r1" ]]; then
        MODEL_NAME="${RPENT_VLM_V2_MODEL:-Qwen3.8-27B-Stage2-Step200}"
      else
        MODEL_NAME="${RPENT_VLM_V2_MODEL:-Qwen3.8-27B-V2-Stage1-Step80}"
      fi
    fi
    [[ -z "${MAX_RESPONSE_TOKENS}" ]] && MAX_RESPONSE_TOKENS="8192"
    ;;
  base)
    [[ -z "${MODEL_URL}" ]]           && MODEL_URL="${BASE_URL_DEFAULT}"
    [[ -z "${MODEL_NAME}" ]]          && MODEL_NAME="Qwen3.8-27B-Base"
    [[ -z "${MAX_RESPONSE_TOKENS}" ]] && MAX_RESPONSE_TOKENS="8192"
    ;;
  *)
    if [[ -z "${MODEL_URL}" || -z "${MODEL_NAME}" ]]; then
      echo "Unknown --model '${MODEL_PRESET}'. Choose rua-r1/base or pass --model-url and --model-name." >&2
      exit 2
    fi
    [[ -z "${MAX_RESPONSE_TOKENS}" ]] && MAX_RESPONSE_TOKENS="8192"
    ;;
esac

MODE_ARGS=()
case "${ARM_MODE}" in
  right)
    RESET_ARG="right"
    MODE_ARGS=(--mode single --active-arm right)
    [[ -z "${CONFIG_YAML}" ]] && CONFIG_YAML="${CONFIG_DIR}/real_franka_single.example.yaml"
    ;;
  left)
    RESET_ARG="left"
    MODE_ARGS=(--mode single --active-arm left)
    [[ -z "${CONFIG_YAML}" ]] && CONFIG_YAML="${CONFIG_DIR}/real_franka_single.example.yaml"
    ;;
  dual)
    RESET_ARG="both"
    MODE_ARGS=(--mode dual)
    [[ -z "${CONFIG_YAML}" ]] && CONFIG_YAML="${CONFIG_DIR}/real_franka_dual.example.yaml"
    ;;
  *)
    echo "Unknown --arm '${ARM_MODE}'. Choose right / left / dual." >&2
    exit 2
    ;;
esac

if [[ ! -f "${CONFIG_YAML}" ]]; then
  echo "[run_eval] Error: config YAML not found: ${CONFIG_YAML}" >&2
  exit 1
fi

case "$CONTROLLER" in
  impedance|waypoint) ;;
  *) echo "Choose --controller impedance or waypoint." >&2; exit 2 ;;
esac

if (( DRY_RUN && (DO_RESET || RECORD_ORIGIN) )); then
  echo "[run_eval] --dry-run-mock cannot reset hardware or record physical cameras." >&2
  exit 2
fi
CONFIG_YAML="$(realpath -- "${CONFIG_YAML}")"
OUTPUT_DIR="${OUTPUT_DIR:+$(realpath -m -- "${OUTPUT_DIR}")}"

# Pre-flight connectivity checks
if ! ENV_META=$(curl -sS --max-time 3 "http://${ENV_HOST}:${ENV_PORT}/call" \
    -H "Content-Type: application/json" \
    -d '{"method":"env.get_env_meta"}' 2>/dev/null) || ! grep -Eq '"ok":[[:space:]]*true' <<< "$ENV_META"; then
  echo "[run_eval] Error: hardware RPC http://${ENV_HOST}:${ENV_PORT} did not return live metadata." >&2
  if [[ "${ENV_HOST}:${ENV_PORT}" == "127.0.0.1:18081" ]]; then
    echo "Check the hardware RPC with robots/rl/real_robot/real_franka/check_status.sh." >&2
  fi
  exit 1
fi

if grep -Eq '"gripper_fault":[[:space:]]*"' <<< "$ENV_META"; then
  echo "[run_eval] Gripper check failed. Inspect both hands before reactivating the affected empty gripper." >&2
  exit 1
fi

if [[ "$ARM_MODE" == dual ]] && grep -Eq '"arms":[[:space:]]*\[[[:space:]]*"single"' <<< "$ENV_META"; then
  echo "[run_eval] --arm dual requires a dual-Franka RPC." >&2
  exit 1
fi

if [[ "$CONTROLLER" == waypoint ]]; then
  "$PYTHON_BIN" -B "$REPO_DIR/robots/franka/native/waypoint_protocol.py" "$ARM_MODE" <<< "$ENV_META"
fi

if grep -Eq '"controller_fault":[[:space:]]*"' <<< "$ENV_META"; then
  echo "[run_eval] Controller stopped. No reset or evaluation started." >&2
  if [[ "${ENV_HOST}:${ENV_PORT}" == "127.0.0.1:18081" ]]; then
    echo "Inspect the fault and clear the workspace before running bash robots/rl/real_robot/real_franka/start_env_server.sh." >&2
  fi
  exit 1
fi

if [[ "${RECORD_ORIGIN}" -eq 1 ]] && ! grep -Eq '"supports_origin_recording":[[:space:]]*true' <<< "$ENV_META"; then
  echo "[run_eval] Error: --record-origin requires the updated local dual-Franka RPC. Restart it before running." >&2
  exit 1
fi

if ! curl -sS --max-time 5 "${MODEL_URL}/models" 2>/dev/null | grep -q "${MODEL_NAME}"; then
  echo "[run_eval] Error: VLM endpoint ${MODEL_URL} unreachable or missing model '${MODEL_NAME}'." >&2
  exit 1
fi

if [[ "${DO_RESET}" -eq 1 ]]; then
  "${SCRIPT_DIR}/reset_robot.sh" "${RESET_ARG}"
fi

if [[ -z "${OUTPUT_DIR}" ]]; then
  TS=$(date +"%Y%m%d_%H%M%S")
  OUTPUT_DIR="${RUNS_DIR}/eval_${MODEL_PRESET}_${ARM_MODE}_${TS}"
fi

CMD=(
  "${PYTHON_BIN}" -u -m robots.rl.real_robot.run_real_franka
  --config "${CONFIG_YAML}"
  "${MODE_ARGS[@]}"
  --env-endpoint "http://${ENV_HOST}:${ENV_PORT}"
  --sam3-endpoint "${SAM3_ENDPOINT}"
  --model-url "${MODEL_URL}"
  --model-name "${MODEL_NAME}"
  --task "${TASK}"
  --max-response-tokens "${MAX_RESPONSE_TOKENS}"
  --max-parallel-read-calls "${MAX_PARALLEL_READ_CALLS}"
  --output-dir "${OUTPUT_DIR}"
)
[[ "${RECORD_ORIGIN}" -eq 1 ]] && CMD+=(--record-origin)
CMD+=(--controller "$CONTROLLER")
[[ -n "${MAX_TURNS}" ]]    && CMD+=(--max-turns "${MAX_TURNS}")
[[ -n "${CONFIRM_FLAG}" ]] && CMD+=("${CONFIRM_FLAG}")
[[ -n "${TEMPERATURE}" ]]  && CMD+=(--temperature "${TEMPERATURE}")
[[ -n "${TOP_P}" ]]        && CMD+=(--top-p "${TOP_P}")
[[ -n "${TOP_K}" ]]        && CMD+=(--top-k "${TOP_K}")
[[ -n "${SEED}" ]]         && CMD+=(--seed "${SEED}")
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "============================================================"
echo "  Repo dir            : ${REPO_DIR}"
echo "  Config YAML         : ${CONFIG_YAML}"
echo "  Controller          : $CONTROLLER"
echo "  Arm mode            : ${ARM_MODE}"
echo "  Model endpoint      : ${MODEL_NAME} @ ${MODEL_URL}"
echo "  Max parallel reads  : ${MAX_PARALLEL_READ_CALLS} / turn"
echo "  Max response tokens : ${MAX_RESPONSE_TOKENS} / turn"
echo "  Max turns           : ${MAX_TURNS:-from config (default 100)}  (s+Enter=success, f+Enter=stop)"
echo "  Sampling overrides  : T=${TEMPERATURE:-config} top_p=${TOP_P:-config} top_k=${TOP_K:-config} seed=${SEED:-config}"
echo "  Task                : ${TASK}"
echo "  Output dir          : ${OUTPUT_DIR}"
if [[ "${RECORD_ORIGIN}" -eq 1 ]]; then
  echo "  Real-time RGB       : overview.mp4, left_wrist.mp4, right_wrist.mp4"
fi
echo "============================================================"

cd "${REPO_DIR}"
exec env PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${CMD[@]}"
