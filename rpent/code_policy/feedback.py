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

"""Robot-agnostic feedback projection and syntax pre-checks for code policies."""

from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from typing import Any, Literal

from rpent.code_policy.runtime import MAX_SOURCE_BYTES

FeedbackMode = Literal["default", "structured"]
FEEDBACK_MODES: tuple[FeedbackMode, ...] = ("default", "structured")
STRUCTURED_FEEDBACK_POLICY = "structured_no_process_logs.v1"

# Generic snapshot keys that repeat large environment observations across
# intermediate primitive calls inside one cell. Kept on the final call only.
INTERMEDIATE_STATE_KEYS = frozenset(
    {"state", "robot", "artifacts", "semantic_map", "observation_refs"}
)

DEFAULT_MAX_CALL_RESULTS_BYTES = 40_000
_COMPACT_FIELD_THRESHOLD_BYTES = 2_048


def validate_feedback_mode(mode: str) -> FeedbackMode:
    """Validate and return a supported code-policy feedback mode."""
    if mode not in FEEDBACK_MODES:
        raise ValueError(
            f"unsupported code feedback mode {mode!r}; expected one of {FEEDBACK_MODES}"
        )
    return mode  # type: ignore[return-value]


def validate_python_syntax(code: str) -> dict[str, Any] | None:
    """Compile Python source without executing it, returning structured errors.

    Args:
        code: Candidate Python cell source.

    Returns:
        ``None`` when ``code`` compiles cleanly; otherwise an exception payload
        matching the worker's structured exception format.

    Raises:
        ValueError: If ``code`` is not a string or exceeds ``MAX_SOURCE_BYTES``.
    """
    if not isinstance(code, str) or len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("Python source must be a string no larger than 64 KiB")
    try:
        compile(code, "<python_cell>", "exec")
    except SyntaxError as exc:
        error: dict[str, Any] = {
            "type": type(exc).__name__,
            "message": str(exc)[:8000],
            "traceback": "",
        }
        if exc.lineno is not None:
            error["lineno"] = exc.lineno
        if exc.offset is not None:
            error["offset"] = exc.offset
        return error
    return None


def _json_bytes(value: Any) -> int:
    return len(
        json.dumps(value, ensure_ascii=True, default=str, separators=(",", ":")).encode(
            "utf-8"
        )
    )


def _strip_intermediate_state(result: Any) -> Any:
    if not isinstance(result, dict):
        return deepcopy(result)
    return {
        key: deepcopy(value)
        for key, value in result.items()
        if key not in INTERMEDIATE_STATE_KEYS
    }


def _compact_oversized_mapping(
    value: Any, *, threshold: int = _COMPACT_FIELD_THRESHOLD_BYTES
) -> Any:
    if not isinstance(value, dict):
        size = _json_bytes(value)
        if size > threshold:
            return {"_omitted": True, "bytes": size}
        return value
    compacted: dict[str, Any] = {}
    for key, item in value.items():
        size = _json_bytes(item)
        if size > threshold:
            compacted[key] = {"_omitted": True, "bytes": size}
        else:
            compacted[key] = item
    return compacted


def _build_call_entry(entry: dict[str, Any], *, is_last: bool) -> dict[str, Any]:
    projected: dict[str, Any] = {
        "call": entry.get("call"),
        "tool": entry.get("tool"),
        "arguments": deepcopy(entry.get("arguments", {})),
    }
    if "result" in entry:
        projected["result"] = (
            deepcopy(entry["result"])
            if is_last
            else _strip_intermediate_state(entry["result"])
        )
    if "error" in entry:
        projected["error"] = entry["error"]
    if "elapsed_s" in entry and isinstance(entry["elapsed_s"], (int, float)):
        projected["elapsed_s"] = round(float(entry["elapsed_s"]), 4)
    return projected


def project_call_results(
    calls: Sequence[dict[str, Any]],
    *,
    max_bytes: int = DEFAULT_MAX_CALL_RESULTS_BYTES,
) -> tuple[list[dict[str, Any]], int]:
    """Build a bounded, robot-agnostic receipt list for calls made in one cell.

    Intermediate calls omit bulky repeated observation snapshot keys while
    preserving action logs, errors, and scalar status flags. The final call
    retains its complete result so the model still observes the latest state.

    Returns:
        ``(projected_calls, omitted_count)`` where ``omitted_count`` is the
        number of earliest calls dropped to stay within ``max_bytes``.
    """
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    if not calls:
        return [], 0

    last_index = len(calls) - 1
    projected = [
        _build_call_entry(entry, is_last=(idx == last_index))
        for idx, entry in enumerate(calls)
    ]
    if _json_bytes(projected) <= max_bytes:
        return projected, 0

    # First pass: compact oversized individual fields on intermediate entries.
    if len(projected) > 1:
        for idx in range(len(projected) - 1):
            item = projected[idx]
            if "arguments" in item:
                item["arguments"] = _compact_oversized_mapping(item["arguments"])
            if "result" in item:
                item["result"] = _compact_oversized_mapping(item["result"])
        if _json_bytes(projected) <= max_bytes:
            return projected, 0

    # Second pass: drop earliest intermediate entries, always keeping the final call.
    omitted = 0
    while len(projected) > 1 and _json_bytes(projected) > max_bytes:
        projected.pop(0)
        omitted += 1
    return projected, omitted


def project_cell_feedback(
    raw_result: dict[str, Any],
    *,
    calls: Sequence[dict[str, Any]] = (),
    mode: FeedbackMode = "default",
    max_call_results_bytes: int = DEFAULT_MAX_CALL_RESULTS_BYTES,
    cells_executed: int | None = None,
    max_cells: int | None = None,
) -> dict[str, Any]:
    """Project a raw cell execution archive into model-facing tool feedback.

    Raw execution results (including ``stdout``, ``stderr``, and full calls)
    remain untouched for on-disk audit logs.

    Args:
        raw_result: Complete execution result dictionary for one cell.
        calls: Ordered raw tool call records executed during the cell.
        mode: ``"default"`` returns a shallow copy unchanged; ``"structured"``
            removes process streams (``stdout``/``stderr``) and attaches
            deduplicated per-call receipts in ``call_results``.
        max_call_results_bytes: Soft JSON byte budget for ``call_results``.
        cells_executed: Optional executed-cell counter when ``max_cells`` is set.
        max_cells: Optional task-level executed-cell limit.

    Returns:
        Model-facing dictionary suitable for ``ToolResult.data``.
    """
    validated_mode = validate_feedback_mode(mode)
    if validated_mode == "default":
        payload = dict(raw_result)
        if max_cells is not None and cells_executed is not None:
            payload["cells_executed"] = cells_executed
            payload["cells_remaining"] = max(0, max_cells - cells_executed)
        return payload

    # Structured mode: isolate stdout/stderr to disk audit only and avoid
    # duplicating the latest call under both call_results[-1] and last_tool_result.
    excluded = {"stdout", "stderr", "last_tool_result"}
    payload = {
        key: deepcopy(value) for key, value in raw_result.items() if key not in excluded
    }
    call_results, omitted = project_call_results(
        calls, max_bytes=max_call_results_bytes
    )
    payload["feedback_policy"] = STRUCTURED_FEEDBACK_POLICY
    payload["call_results"] = call_results
    if omitted:
        payload["omitted_call_results"] = omitted
    if max_cells is not None and cells_executed is not None:
        payload["cells_executed"] = cells_executed
        payload["cells_remaining"] = max(0, max_cells - cells_executed)
    return payload
