#!/usr/bin/env bash
# Launch an OpenAI-compatible SGLang server for Qwen3.8-27B V2 RL checkpoints or Base (default TP=4).
# Automatically prepends the venv bin dir (for `ninja`) and `/usr/local/cuda/bin` (for `nvcc`) to PATH
# so FlashInfer JIT compilation succeeds cleanly on both A100 (SM80) and H100 (SM90) hosts.
#
# Examples:
#   # 1) Serve Qwen3.8-27B-V2-Stage1-Step80 on GPUs 4-7 (port 30122)
#   ./launch_sglang_tp4.sh \
#     --python /opt/venv/reason/bin/python \
#     --model-path /path/to/Qwen3.8-27B-V2-Stage1-Step80 \
#     --model-name Qwen3.8-27B-V2-Stage1-Step80 \
#     --gpus 4,5,6,7 --port 30122 --dist-port 31122
#
#   # 2) Serve Qwen3.8-27B-Base on GPUs 0-3 (port 30100, 96k context)
#   ./launch_sglang_tp4.sh \
#     --python /opt/venv/reason/bin/python \
#     --model-path /path/to/Qwen3.8-27B \
#     --model-name Qwen3.8-27B-Base \
#     --gpus 0,1,2,3 --port 30100 --dist-port 31100
set -euo pipefail

PYTHON_BIN="${SGLANG_PYTHON_BIN:-python3}"
MODEL_PATH=""
MODEL_NAME="Qwen3.8-27B-V2-Stage1-Step80"
GPUS="4,5,6,7"
TP_SIZE=""
HOST="127.0.0.1"
PORT="30122"
DIST_PORT="31122"
CONTEXT_LENGTH="131072"
MEM_FRACTION="0.85"
MAMBA_FULL_MEMORY_RATIO="${MAMBA_FULL_MEMORY_RATIO:-1.3}"
MAMBA_CACHE_STRATEGY="${MAMBA_CACHE_STRATEGY:-extra_buffer}"
MAX_RUNNING_REQ="16"
CUDA_GRAPH_MAX_BS="16"
ATTENTION_BACKEND=""
MM_ATTENTION_BACKEND=""
LOG_FILE=""
FOREGROUND=0

usage() {
  cat <<'EOF'
Usage: launch_sglang_tp4.sh --model-path <DIR> [options]

Options:
  --model-path <DIR>             Path to HF model/checkpoint directory (required)
  --model-name <NAME>            Served model name (default: Qwen3.8-27B-V2-Stage1-Step80)
  --gpus <LIST>                  CUDA_VISIBLE_DEVICES list (default: 4,5,6,7)
  --tp-size <N>                  Tensor parallel size (default: auto-count from --gpus)
  --host <ADDR>                  Bind host (default: 127.0.0.1; use SSH -L tunnel from robot PC)
  --port <PORT>                  HTTP port (default: 30122; convention: 30100=Base, 30122=V2-RL)
  --dist-port <PORT>             Internal SGLang dist-init port (default: 31122)
  --context-length <N>           Max context tokens (default: 131072)
  --mem-fraction <F>             --mem-fraction-static (default: 0.85)
  --mamba-full-memory-ratio <F>  --mamba-full-memory-ratio (default: 1.3)
  --mamba-cache-strategy <STR>   Mamba cache strategy (default: extra_buffer; auto-maps to
                                 --mamba-radix-cache-strategy on SGLang 0.5.22+ or
                                 --mamba-scheduler-strategy on SGLang 0.5.12)
  --attention-backend <NAME>     Optional --attention-backend (omit on A100 SM80; e.g. fa3 on H100)
  --mm-attention-backend <NAME>  Optional --mm-attention-backend (omit on A100 SM80; e.g. fa3 on H100)
  --python <BIN>                 Python executable with sglang installed (or set SGLANG_PYTHON_BIN)
  --log-file <PATH>              Log path when running detached (default: /tmp/sglang_<port>.log)
  --foreground                   Run in foreground instead of background nohup
  -h, --help                     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path)              MODEL_PATH="$2"; shift 2 ;;
    --model-name)              MODEL_NAME="$2"; shift 2 ;;
    --gpus)                    GPUS="$2"; shift 2 ;;
    --tp-size)                 TP_SIZE="$2"; shift 2 ;;
    --host)                    HOST="$2"; shift 2 ;;
    --port)                    PORT="$2"; shift 2 ;;
    --dist-port)               DIST_PORT="$2"; shift 2 ;;
    --context-length)          CONTEXT_LENGTH="$2"; shift 2 ;;
    --mem-fraction)            MEM_FRACTION="$2"; shift 2 ;;
    --mamba-full-memory-ratio) MAMBA_FULL_MEMORY_RATIO="$2"; shift 2 ;;
    --mamba-cache-strategy)    MAMBA_CACHE_STRATEGY="$2"; shift 2 ;;
    --attention-backend)       ATTENTION_BACKEND="$2"; shift 2 ;;
    --mm-attention-backend)    MM_ATTENTION_BACKEND="$2"; shift 2 ;;
    --python)                  PYTHON_BIN="$2"; shift 2 ;;
    --log-file)                LOG_FILE="$2"; shift 2 ;;
    --foreground)              FOREGROUND=1; shift ;;
    -h|--help)                 usage; exit 0 ;;
    *)                         echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${MODEL_PATH}" ]]; then
  echo "[launch_sglang] Error: --model-path is required." >&2
  usage
  exit 2
fi
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "[launch_sglang] Error: model directory not found: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ -z "${TP_SIZE}" ]]; then
  IFS=',' read -ra _GPU_ARR <<< "${GPUS}"
  TP_SIZE="${#_GPU_ARR[@]}"
fi
[[ -z "${LOG_FILE}" ]] && LOG_FILE="/tmp/sglang_${PORT}.log"

# Ensure venv tools (ninja) and CUDA toolkit (nvcc) are discoverable for FlashInfer JIT
_PY_DIR="$(cd "$(dirname "${PYTHON_BIN}")" 2>/dev/null && pwd || true)"
[[ -n "${_PY_DIR}" ]] && export PATH="${_PY_DIR}:${PATH}"
[[ -d /usr/local/cuda/bin ]] && export PATH="/usr/local/cuda/bin:${PATH}"
[[ -d /usr/local/cuda ]] && export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

ulimit -n 1048576 2>/dev/null || ulimit -n 65536 2>/dev/null || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_PROXY="${NO_PROXY:-127.0.0.1,localhost}"
export no_proxy="${NO_PROXY}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

# Auto-detect SGLang CLI flags across versions (e.g. 0.5.12 on A100 vs 0.5.22+ on H100)
_SGL_OPTS="$("${PYTHON_BIN}" -c '
import argparse
from sglang.srt.server_args import ServerArgs
p = argparse.ArgumentParser(add_help=False)
ServerArgs.add_cli_args(p)
print(" ".join(sorted(p._option_string_actions.keys())))
' 2>/dev/null || true)"

COMPAT_ARGS=()
if [[ " ${_SGL_OPTS} " == *" --cuda-graph-max-bs-decode "* ]]; then
  COMPAT_ARGS+=(--cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS}")
else
  COMPAT_ARGS+=(--cuda-graph-max-bs "${CUDA_GRAPH_MAX_BS}")
fi

if [[ -n "${MAMBA_FULL_MEMORY_RATIO}" ]] && { [[ -z "${_SGL_OPTS}" ]] || [[ " ${_SGL_OPTS} " == *" --mamba-full-memory-ratio "* ]]; }; then
  COMPAT_ARGS+=(--mamba-full-memory-ratio "${MAMBA_FULL_MEMORY_RATIO}")
fi

if [[ -n "${MAMBA_CACHE_STRATEGY}" ]]; then
  if [[ " ${_SGL_OPTS} " == *" --mamba-radix-cache-strategy "* ]]; then
    COMPAT_ARGS+=(--mamba-radix-cache-strategy "${MAMBA_CACHE_STRATEGY}")
  elif [[ " ${_SGL_OPTS} " == *" --mamba-scheduler-strategy "* ]]; then
    COMPAT_ARGS+=(--mamba-scheduler-strategy "${MAMBA_CACHE_STRATEGY}")
  fi
fi

[[ -n "${ATTENTION_BACKEND}" ]]    && COMPAT_ARGS+=(--attention-backend "${ATTENTION_BACKEND}")
[[ -n "${MM_ATTENTION_BACKEND}" ]] && COMPAT_ARGS+=(--mm-attention-backend "${MM_ATTENTION_BACKEND}")

CMD=(
  "${PYTHON_BIN}" -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --served-model-name "${MODEL_NAME}"
  --trust-remote-code
  --dtype bfloat16
  --host "${HOST}"
  --port "${PORT}"
  --tp-size "${TP_SIZE}"
  --context-length "${CONTEXT_LENGTH}"
  --mem-fraction-static "${MEM_FRACTION}"
  --max-running-requests "${MAX_RUNNING_REQ}"
  --chunked-prefill-size 16384
  --max-prefill-tokens 32768
  --schedule-conservativeness 0.3
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
  --enable-cache-report
  --dist-init-addr "127.0.0.1:${DIST_PORT}"
  "${COMPAT_ARGS[@]}"
)

echo "[launch_sglang] model=${MODEL_NAME} path=${MODEL_PATH} gpus=${GPUS} tp=${TP_SIZE} port=${PORT} ctx=${CONTEXT_LENGTH}"
if [[ "${FOREGROUND}" -eq 1 ]]; then
  exec env CUDA_VISIBLE_DEVICES="${GPUS}" "${CMD[@]}"
else
  mkdir -p "$(dirname "${LOG_FILE}")"
  CUDA_VISIBLE_DEVICES="${GPUS}" nohup "${CMD[@]}" > "${LOG_FILE}" 2>&1 < /dev/null &
  PID=$!
  echo "${PID}" > "${LOG_FILE%.log}.pid"
  echo "[launch_sglang] started pid=${PID} log=${LOG_FILE}"
  echo "[launch_sglang] readiness probe: curl -s http://${HOST}:${PORT}/v1/models"
fi
