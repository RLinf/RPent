#!/usr/bin/env bash
# Launch TP=4 SGLang (0.5.22+, BF16, FA3, fast image processor, MTP NEXTN,
# mamba_full_memory_ratio=1.3, NCCL_NVLS_ENABLE=0) on GPUs 4,5,6,7 of a dedicated eval node.
#
# Usage:
#   start_sglang_tp4.sh <model_path> <served_model_name> [port] [log_file] [pid_file]
#
# Optional env overrides:
#   SGLANG_GPUS=4,5,6,7
#   SGLANG_PYTHON_BIN=python          # Python executable with sglang installed
#   SGLANG_ENV_SCRIPT=                # Optional env activation script to source before launch
#   USE_MTP=auto                      # auto | on | off
#   DRAFT_MODEL_PATH=                 # Optional draft model path when target mtp_num_hidden_layers=0
#   MEM_FRACTION_STATIC=0.85
#   MAMBA_FULL_MEMORY_RATIO=1.3
#   MAX_RUNNING_REQUESTS=256
#   CUDA_GRAPH_MAX_BS=128
#   ATTENTION_BACKEND=fa3             # Set empty to omit on non-Hopper GPUs
#   MM_ATTENTION_BACKEND=fa3          # Set empty to omit on non-Hopper GPUs
set -euo pipefail

MODEL_PATH="${1:?Usage: start_sglang_tp4.sh <model_path> <served_model_name> [port] [log_file] [pid_file]}"
SERVED_NAME="${2:?Usage: start_sglang_tp4.sh <model_path> <served_model_name> [port] [log_file] [pid_file]}"
PORT="${3:-30000}"
STAGE_DIR="${RPENT_EVAL_STAGE:-/dev/shm/rpent_eval}"
LOG_FILE="${4:-${STAGE_DIR}/logs/sglang_${SERVED_NAME}_${PORT}.log}"
PID_FILE="${5:-${STAGE_DIR}/pids/sglang_${PORT}.pid}"

SGLANG_GPUS="${SGLANG_GPUS:-4,5,6,7}"
SGLANG_ENV_SCRIPT="${SGLANG_ENV_SCRIPT:-}"
USE_MTP="${USE_MTP:-auto}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
MAMBA_FULL_MEMORY_RATIO="${MAMBA_FULL_MEMORY_RATIO:-1.3}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-256}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-128}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-fa3}"
MM_ATTENTION_BACKEND="${MM_ATTENTION_BACKEND:-fa3}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
DIST_PORT="${SGLANG_DIST_PORT:-29510}"

if [[ -n "$SGLANG_ENV_SCRIPT" && -f "$SGLANG_ENV_SCRIPT" ]]; then
  # shellcheck disable=SC1090
  source "$SGLANG_ENV_SCRIPT"
fi
PYTHON_BIN="${SGLANG_PYTHON_BIN:-python}"

unset PYTHONPATH http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export CUDA_VISIBLE_DEVICES="$SGLANG_GPUS"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_NVLS_ENABLE=0
export NCCL_MAX_CTAS=8
export CUDA_DEVICE_MAX_CONNECTIONS=1
export CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13
export PYTORCH_ALLOC_CONF=expandable_segments:False
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_MM_PRECOMPUTE_HASH=1
export SGLANG_MM_BUFFER_SIZE_MB=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR=/tmp
export TRITON_CACHE_DIR=/tmp/triton_eval

mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PID_FILE")" "$TRITON_CACHE_DIR"

# Detect native MTP layers in model config.json
MTP_LAYERS=$("$PYTHON_BIN" - "$MODEL_PATH/config.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
n = cfg.get("mtp_num_hidden_layers")
if n is None and isinstance(cfg.get("text_config"), dict):
    n = cfg["text_config"].get("mtp_num_hidden_layers", 0)
print(int(n or 0))
PY
)

MTP_ARGS=()
if [ "$USE_MTP" != "off" ]; then
  if [ "$MTP_LAYERS" -ge 1 ]; then
    echo "[start_sglang_tp4] Detected native mtp_num_hidden_layers=${MTP_LAYERS}; enabling NEXTN MTP."
    MTP_ARGS=(
      --speculative-algorithm NEXTN
      --speculative-num-steps 3
      --speculative-eagle-topk 1
      --speculative-num-draft-tokens 4
    )
  elif [ "$USE_MTP" = "on" ] || { [ -n "$DRAFT_MODEL_PATH" ] && [ "$DRAFT_MODEL_PATH" != "none" ]; }; then
    echo "[start_sglang_tp4] Target has mtp_num_hidden_layers=0; enabling NEXTN MTP with draft model ${DRAFT_MODEL_PATH}."
    MTP_ARGS=(
      --speculative-algorithm NEXTN
      --speculative-draft-model-path "$DRAFT_MODEL_PATH"
      --speculative-num-steps 3
      --speculative-eagle-topk 1
      --speculative-num-draft-tokens 4
    )
  else
    echo "[start_sglang_tp4] Target has mtp_num_hidden_layers=0 and no draft model; running without MTP."
  fi
else
  echo "[start_sglang_tp4] USE_MTP=off; running without MTP."
fi

ATTN_ARGS=()
[[ -n "$ATTENTION_BACKEND" ]]    && ATTN_ARGS+=(--attention-backend "$ATTENTION_BACKEND")
[[ -n "$MM_ATTENTION_BACKEND" ]] && ATTN_ARGS+=(--mm-attention-backend "$MM_ATTENTION_BACKEND")

CMD=(
  "$PYTHON_BIN" -m sglang.launch_server
  --model-path "$MODEL_PATH"
  --served-model-name "$SERVED_NAME"
  --trust-remote-code
  --dtype bfloat16
  --host 127.0.0.1
  --port "$PORT"
  --nccl-port "$DIST_PORT"
  --tp-size 4
  --context-length "$CONTEXT_LENGTH"
  --mem-fraction-static "$MEM_FRACTION_STATIC"
  --mamba-full-memory-ratio "$MAMBA_FULL_MEMORY_RATIO"
  --mamba-radix-cache-strategy extra_buffer
  --max-running-requests "$MAX_RUNNING_REQUESTS"
  --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS"
  --chunked-prefill-size 16384
  --max-prefill-tokens 32768
  --schedule-conservativeness 0.2
  "${ATTN_ARGS[@]}"
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
  --enable-cache-report
  --decode-log-interval 100
  "${MTP_ARGS[@]}"
)

echo "[start_sglang_tp4] Launching on GPUs=${SGLANG_GPUS} port=${PORT} model=${MODEL_PATH} (${SERVED_NAME})"
echo "[start_sglang_tp4] Log: ${LOG_FILE}"
setsid nohup "${CMD[@]}" </dev/null >"$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "[start_sglang_tp4] Started PID=${PID}"
