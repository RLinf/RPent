# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run finalizer writing structured evaluation results for R2."""

from __future__ import annotations

from pathlib import Path

from rpent.evaluation import RunFinalizationContext, write_json_atomic


def finalize_run(context: RunFinalizationContext) -> Path:
    """Persist ``result.json`` keeping native cube-solve status distinct from ``finish``."""
    finish_status = (
        str(context.finish_result.get("status", "")).lower()
        if context.finish_result is not None
        else None
    )
    record = {
        "robot": context.robot_name,
        "task": dict(context.task_desc),
        "eval_success": bool(context.environment_success),
        "environment_success": context.environment_success,
        "planner_finish_status": finish_status,
        "finish_result": dict(context.finish_result)
        if context.finish_result is not None
        else None,
        "agent_error": context.agent_error,
        "stop_reason": context.stop_reason,
        "cancelled_reason": context.cancelled_reason,
        "elapsed_s": round(float(context.elapsed_s), 3),
        "planner": context.planner,
        "model": context.model,
        "reasoning_effort": context.reasoning_effort,
        "max_turns": context.max_turns,
        "stats": dict(context.stats),
        "environment_metrics": dict(context.environment_metrics),
    }
    return write_json_atomic(context.output_dir / "result.json", record)
