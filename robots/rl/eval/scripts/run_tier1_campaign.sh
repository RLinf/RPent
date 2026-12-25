#!/usr/bin/env bash
# End-to-end 9-Environment Simulation Evaluation Campaign (Base -> RL checkpoint).
# Default sequential order (libero -> liberopro reuse one warm LIBERO SimPool):
#   libero (200) -> liberopro (780) -> metaworld (275) -> maniskill (220) -> robopaint (30)
#   -> robotwin (250) -> robolab (240) -> robodojo (270) -> robouniverse (200)
#
# Required env vars:
#   BASE_MODEL=/path/to/Qwen3.8-27B
#   RL_MODEL=/path/to/checkpoint/actor/hf_checkpoint   (alias: STAGE1_MODEL)
# For the Table 2 Stage 1 checkpoint, pass --robopaint-max-actions-per-call 16.
# Optional env vars:
#   RL_MODEL_TAG           (default: stage2_step200)
#   RPENT_EVAL_WORKTREE    (default: repo root containing this script)
#   RPENT_EVAL_OUTPUT_ROOT (default: ./eval_runs)
#   RPENT_SGLANG_PYTHON    (default: python3)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_ROOT="${RPENT_EVAL_OUTPUT_ROOT:-./eval_runs}"
PY="${RPENT_SGLANG_PYTHON:-python3}"

BASE_MODEL="${BASE_MODEL:?Set BASE_MODEL=/path/to/Qwen3.8-27B}"
RL_MODEL="${RL_MODEL:-${STAGE1_MODEL:?Set RL_MODEL (or STAGE1_MODEL)=/path/to/checkpoint/actor/hf_checkpoint}}"
RL_MODEL_TAG="${RL_MODEL_TAG:-stage2_step200}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Campaign Round 1/2: qwen3.8_27b_base ==="
# The base model used four waypoints even in the Stage 1 comparison.
"$PY" -u "$EVAL_DIR/scripts/run_tier1_eval.py" \
  --model-tag qwen3.8_27b_base \
  --model-path "$BASE_MODEL" \
  --tokenizer "$BASE_MODEL" \
  --output-root "$OUT_ROOT" \
  "$@" --robopaint-max-actions-per-call 4

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Campaign Round 2/2: ${RL_MODEL_TAG} ==="
"$PY" -u "$EVAL_DIR/scripts/run_tier1_eval.py" \
  --model-tag "$RL_MODEL_TAG" \
  --model-path "$RL_MODEL" \
  --tokenizer "$BASE_MODEL" \
  --draft-model-path "$BASE_MODEL" \
  --restart-sglang \
  --output-root "$OUT_ROOT" \
  "$@"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Generating Final Base vs ${RL_MODEL_TAG} 9-Env Comparison ==="
"$PY" -u "$EVAL_DIR/scripts/summarize_eval.py" \
  --runs \
    "qwen3.8_27b_base=$OUT_ROOT/qwen3.8_27b_base" \
    "${RL_MODEL_TAG}=$OUT_ROOT/${RL_MODEL_TAG}" \
  --tokenizer "$BASE_MODEL" \
  --out-json "$OUT_ROOT/eval_9env_base_vs_${RL_MODEL_TAG}.json" \
  --out-md "$OUT_ROOT/eval_9env_base_vs_${RL_MODEL_TAG}.md"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Campaign Finished! ==="
