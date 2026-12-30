#!/usr/bin/env bash
# Run the existing evaluation CLI from the same workspace as training.
set -euo pipefail

root="${RPENT_ROOT:?Set RPENT_ROOT to the RUA-R1 workspace}"
cd "$root/repos/RPent"
export RPENT_EVAL_STAGE="$root"
export RPENT_SERVE_PYTHON="$root/envs/libero/bin/python"
export RPENT_SGLANG_PYTHON="$root/envs/rl27/bin/python"
export RPENT_EVAL_TOKENIZER="$root/models/Qwen3.8-27B"
export RPENT_EVAL_OUTPUT_ROOT="$root/runs/eval"
# The rollout client imports RPent from RPENT_ROOT. The simulator reads RPENT_EVAL_STAGE.
export RPENT_ROOT="$PWD"
exec "$RPENT_SGLANG_PYTHON" robots/rl/eval/scripts/run_tier1_eval.py "$@"
