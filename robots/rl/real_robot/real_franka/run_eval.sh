#!/usr/bin/env bash
# Clean CLI runner for Real-Franka zero-shot evaluation under `rua-r1`
# (single-tool protocol default max_parallel_read_calls=1, max_turns=100,
# max_tokens=8192, context_window=131072, compaction_max_tokens=115000, keep=10/4/4,
# temperature=0.6, top_p=0.90, top_k=20).
#
# Examples:
#   ./run_eval.sh --model v2-s80 --arm right --reset --config /path/to/rl_single_right.yaml \
#     --task "Pick up the red cube and place it onto the white plate."
#   ./run_eval.sh --model base --arm right --reset --config /path/to/rl_single_right.yaml \
#     --task "Pick up the red cube and place it onto the white plate."
#   ./run_eval.sh --model v2-s80 --arm dual --confirm --config /path/to/rl_dual.yaml \
#     --task "Hand over the cube from the right arm to the left arm."
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${RPENT_REPO_DIR:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
PYTHON_BIN="${RPENT_PYTHON_BIN:-python3}"
ENV_HOST="${RPENT_ENV_HOST:-127.0.0.1}"
ENV_PORT="${RPENT_ENV_PORT:-18081}"
SAM3_ENDPOINT="${RPENT_SAM3_ENDPOINT:-http://127.0.0.1:44879}"
CONFIG_DIR="${RPENT_RL_CONFIG_DIR:-${REPO_DIR}/robots/rl/configs}"
RUNS_DIR="${RPENT_RUNS_DIR:-${REPO_DIR}/runs/real_franka}"
V2_URL_DEFAULT="${RPENT_VLM_V2_URL:-http://127.0.0.1:30122/v1}"
V2_MODEL_DEFAULT="${RPENT_VLM_V2_MODEL:-Qwen3.8-27B-V2-Stage1-Step80}"
BASE_URL_DEFAULT="${RPENT_VLM_BASE_URL:-http://127.0.0.1:30100/v1}"

MODEL_PRESET="v2-s80"
MODEL_URL=""
MODEL_NAME=""
CONFIG_YAML=""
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
OUTPUT_DIR=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: run_eval.sh [options]

Model selection:
  --model <v2-s80|base>           Preset model (default: v2-s80)
                                    v2-s80 -> $RPENT_VLM_V2_URL   (Qwen3.8-27B-V2-Stage1-Step80, default 8192 tok/turn)
                                    base   -> $RPENT_VLM_BASE_URL (Qwen3.8-27B-Base,             default 8192 tok/turn)
  --model-url <URL>               Custom OpenAI-compatible /v1 endpoint (overrides --model)
  --model-name <NAME>             Custom served-model-name (overrides --model)

Inference & protocol budgets:
  --max-response-tokens <N>       Turn-level max output tokens (alias: --max-tokens, default: 8192)
  --max-turns <N>                 Max conversation turns (default: env registry — 100 single/dual)
  --max-parallel-read-calls <N>   Parallel segment/back_project cap per turn (default: 1, single-tool RL-aligned)
  --temperature <T>               Sampling temperature override (default: 0.6)
  --top-p <P>                     Nucleus sampling top_p override (default: 0.90)
  --top-k <K>                     Top-k sampling override for SGLang (default: 20)
  --seed <S>                      Optional sampling seed (default: unset / None)

Task & robot controls:
  --task "<PROMPT>"               English instruction (match tabletop object color/name for SAM3!)
  --arm <right|left|dual>         Single right arm / single left arm / dual arm (default: right)
  --config <YAML>                 Explicit RL or rig YAML path (overrides default per-arm example YAML)
  --reset                         Open gripper(s) and reset robot to home before running
  --observe-only                  Run read-only perception/planning turns and stop before execute_actions
  --confirm                       Require interactive Enter confirmation before every move_to
  --no-confirm                    Autonomous motion (default; type s+Enter=success, f+Enter=stop)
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
    --confirm)                 CONFIRM_FLAG=""; shift ;;
    --no-confirm)              CONFIRM_FLAG="--no-confirm"; shift ;;
    --output-dir)              OUTPUT_DIR="$2"; shift 2 ;;
    -h|--help)                 usage; exit 0 ;;
    *)                         EXTRA_ARGS+=("$1"); shift ;;
  esac
done

case "${MODEL_PRESET}" in
  rua-r1|v2-s80|v2)
    [[ -z "${MODEL_URL}" ]]           && MODEL_URL="${V2_URL_DEFAULT}"
    [[ -z "${MODEL_NAME}" ]]          && MODEL_NAME="${V2_MODEL_DEFAULT}"
    [[ -z "${MAX_RESPONSE_TOKENS}" ]] && MAX_RESPONSE_TOKENS="8192"
    ;;
  base)
    [[ -z "${MODEL_URL}" ]]           && MODEL_URL="${BASE_URL_DEFAULT}"
    [[ -z "${MODEL_NAME}" ]]          && MODEL_NAME="Qwen3.8-27B-Base"
    [[ -z "${MAX_RESPONSE_TOKENS}" ]] && MAX_RESPONSE_TOKENS="8192"
    ;;
  *)
    if [[ -z "${MODEL_URL}" || -z "${MODEL_NAME}" ]]; then
      echo "Unknown --model '${MODEL_PRESET}'. Choose v2-s80/base or pass --model-url and --model-name." >&2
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

# Pre-flight connectivity checks
if ! curl -sS --max-time 3 "http://${ENV_HOST}:${ENV_PORT}/call" \
    -H "Content-Type: application/json" \
    -d '{"method":"env.get_env_meta"}' 2>/dev/null | grep -q '"ok": true'; then
  echo "[run_eval] Error: hardware RPC http://${ENV_HOST}:${ENV_PORT} is down. Run start_env_server.sh first." >&2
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
  "${PYTHON_BIN}" -u robots/rl/real_robot/run_real_franka.py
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
echo "  Arm mode            : ${ARM_MODE}"
echo "  Model endpoint      : ${MODEL_NAME} @ ${MODEL_URL}"
echo "  Max parallel reads  : ${MAX_PARALLEL_READ_CALLS} / turn"
echo "  Max response tokens : ${MAX_RESPONSE_TOKENS} / turn"
echo "  Max turns           : ${MAX_TURNS:-auto (100 single / 100 dual)}  (s+Enter=success, f+Enter=stop)"
echo "  Sampling overrides  : T=${TEMPERATURE:-0.6} top_p=${TOP_P:-0.90} top_k=${TOP_K:-20} seed=${SEED:-none}"
echo "  Task                : ${TASK}"
echo "  Output dir          : ${OUTPUT_DIR}"
echo "============================================================"

cd "${REPO_DIR}"
exec env PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${CMD[@]}"
