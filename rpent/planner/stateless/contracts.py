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

"""Contracts, validation, submission gate, and budgets for stateless code policy."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from rpent.code_policy.runtime import MAX_SOURCE_BYTES

if TYPE_CHECKING:
    from rpent.session.env_capture import ToolCallCapture

PYTHON_TOOL_NAME = "python"
DEFAULT_MAX_INPUT_TOKENS = 300_000
DEFAULT_MAX_CELLS = 120
DEFAULT_STATELESS_CODE_TIMEOUT_S = 600.0
DEFAULT_STATELESS_CODE_MAX_CALLS = 32
DEFAULT_MAX_SUBMISSION_RETRIES = 3

PYTHON_TOOL_DESCRIPTION = (
    "Submit exactly one complete Python cell. This only validates and queues "
    "code; accepted is NOT an execution result. The host ends this model turn, "
    "then executes the cell. Results and current images arrive in the next "
    "decision. Do not resubmit accepted code."
)

PYTHON_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_SOURCE_BYTES,
        }
    },
    "required": ["code"],
    "additionalProperties": False,
}


class InputTokenBudgetExceeded(Exception):
    """Raised before a model request when estimated input tokens exceed budget."""

    def __init__(
        self,
        *,
        estimated_tokens: int,
        limit: int,
        partial_result: BackendTurnResult | None = None,
    ) -> None:
        self.estimated_tokens = estimated_tokens
        self.limit = limit
        self.partial_result = partial_result
        super().__init__(
            f"token_window_exceeded: estimated_input_tokens={estimated_tokens} "
            f"limit={limit}"
        )


@dataclass(frozen=True)
class StatelessLimits:
    """Task-level and per-cell execution limits reported in every turn's JSON input."""

    timeout_s: float = DEFAULT_STATELESS_CODE_TIMEOUT_S
    max_act_calls: int = DEFAULT_STATELESS_CODE_MAX_CALLS
    max_cells: int = DEFAULT_MAX_CELLS

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeout_s": float(self.timeout_s),
            "max_act_calls": self.max_act_calls,
            "max_cells": self.max_cells,
        }


def _estimate_text_tokens(*text_parts: str) -> int:
    """Estimate text input tokens as ``sum(len(utf8_bytes)) // 3`` across non-empty parts."""
    return sum(len(part.encode("utf-8")) for part in text_parts if part) // 3


def check_input_budget(max_input_tokens: int, *text_parts: str) -> int:
    """Fail closed when estimated text input tokens exceed ``max_input_tokens``."""
    estimated = _estimate_text_tokens(*text_parts)
    if estimated > max_input_tokens:
        raise InputTokenBudgetExceeded(
            estimated_tokens=estimated,
            limit=max_input_tokens,
        )
    return estimated


def _validate_program(value: Any) -> str:
    """Validate one ``python(code=...)`` submission payload without executing it.

    Checks:
    1. ``value`` is a dict with strictly one key ``"code"`` (no extra fields).
    2. ``code`` is a non-empty ``str`` whose UTF-8 encoding is at most 64 KiB.
    3. ``compile(code, "<python_cell>", "exec")`` succeeds cleanly.
    """
    if not isinstance(value, dict):
        raise ValueError("python tool arguments must be a JSON object")
    keys = set(value.keys())
    if "code" not in keys:
        raise ValueError("missing required field: code")
    extra = sorted(keys - {"code"})
    if extra:
        raise ValueError(f"unexpected argument(s): {', '.join(extra)}")
    code = value["code"]
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    if len(code) < 1:
        raise ValueError("code must be a non-empty string")
    if len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("Python source must be no larger than 64 KiB")
    compile(code, "<python_cell>", "exec")
    return code


class CodeSubmission:
    """Thread-safe single-cell validator and acceptance gate for one model turn."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self._output_dir = Path(output_dir) if output_dir is not None else None
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._open = False
        self._turn = 0
        self._next_cell_index = 1
        self.value: dict[str, Any] | None = None
        self.accepted: dict[str, Any] | None = None
        self.attempts: list[dict[str, Any]] = []

    def begin(self, *, turn: int, next_cell_index: int) -> None:
        with self._lock:
            self._open = True
            self._turn = turn
            self._next_cell_index = next_cell_index
            self.value = None
            self.accepted = None
            self.attempts = []

    def close(self) -> None:
        with self._lock:
            self._open = False

    def submit(self, name: str, value: Any) -> dict[str, Any]:
        """Validate and accept at most one ``python(code=...)`` cell for this turn."""
        with self._lock:
            if name != PYTHON_TOOL_NAME or not self._open or self.accepted is not None:
                return {
                    "accepted": False,
                    "error": "submission closed; only one cell may be accepted per decision",
                    "motion_attempted": False,
                }
            try:
                code = _validate_program(value)
            except (ValueError, TypeError, SyntaxError) as exc:
                receipt = {
                    "accepted": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "motion_attempted": False,
                }
                self.attempts.append(
                    {"arguments": deepcopy(value), "result": deepcopy(receipt)}
                )
                return receipt

            cell_id = f"cell_{self._next_cell_index:06d}"
            accepted = {
                "accepted": True,
                "cell_id": cell_id,
                "planner_turn": self._turn,
                "motion_attempted": False,
                "execution": "pending_host_execution",
            }
            if self._output_dir is not None:
                (self._output_dir / f"turn_{self._turn:04d}.py").write_text(
                    code, encoding="utf-8"
                )
                (self._output_dir / f"turn_{self._turn:04d}.json").write_text(
                    json.dumps(
                        {"arguments": value, "receipt": accepted},
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            self.value = deepcopy(value)
            self.accepted = accepted
            self._open = False
            return deepcopy(accepted)


@dataclass(frozen=True)
class TurnImage:
    """One labeled camera image sent to the model on a stateless turn."""

    label: str
    image_bytes: bytes
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def media_type(self) -> str:
        """Infer MIME media type from image header magic bytes."""
        if self.image_bytes.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        return "image/png"


@dataclass(frozen=True)
class BackendTurnResult:
    """Structured outcome of a single stateless model submission turn."""

    code: str | None
    accepted_cell: dict[str, Any] | None = None
    tool_call_id: str | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    requests: int = 0
    submission_attempts: tuple[dict[str, Any], ...] = ()
    status: str = "completed"
    error: str | None = None
    retryable: bool = False
    assistant_text: str | None = None
    elapsed_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    accepted_tool_capture: ToolCallCapture | None = field(default=None, repr=False)


class StatelessBackend(Protocol):
    """Protocol implemented by model transports driving ``StatelessCodeLoop``."""

    transport_name: str
    model_name: str

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        """Run one fresh model turn and return at most one validated Python cell."""
        ...

    def cancel(self) -> None:
        """Cancel an in-flight model submission turn, if any."""
        ...

    def close(self) -> None:
        """Release any persistent client or transport resources."""
        ...
