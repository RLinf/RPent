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

"""Shared attempt-budget counters and refusal helpers for exploration mode."""

from __future__ import annotations

from collections.abc import Callable

from rpent.tools.base import ToolResult

__all__ = [
    "AttemptBudget",
    "exploration_finish_refusal",
    "exploration_reset_refusal",
]


def _validate_nonnegative_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


class AttemptBudget:
    """Track exploration attempts within a bounded planner session.

    A ``limit`` of ``0`` disables budget enforcement (unlimited attempts).
    ``attempt`` is the current attempt number reported in tool results and
    recordings; ``session_attempt`` counts how many attempts this session has
    opened against ``limit``.
    """

    def __init__(
        self,
        limit: int = 0,
        *,
        initial_attempt: int = 1,
        initial_session_attempt: int | None = None,
    ) -> None:
        self.limit = _validate_nonnegative_int(limit, name="limit")
        self.attempt = _validate_nonnegative_int(
            initial_attempt, name="initial_attempt"
        )
        self.session_attempt = _validate_nonnegative_int(
            initial_attempt
            if initial_session_attempt is None
            else initial_session_attempt,
            name="initial_session_attempt",
        )

    @property
    def remaining(self) -> int:
        """Return unused attempts left under ``limit`` (``0`` when unlimited)."""
        if not self.limit:
            return 0
        return max(0, self.limit - self.session_attempt)

    @property
    def exhausted(self) -> bool:
        """Return whether the session has consumed its configured attempt limit."""
        return bool(self.limit and self.session_attempt >= self.limit)

    @property
    def has_remaining(self) -> bool:
        """Return whether the session still has unused attempts under ``limit``."""
        return bool(self.limit and self.session_attempt < self.limit)

    def advance(self) -> int:
        """Record that a new attempt opened and return the updated ``attempt``."""
        if self.session_attempt > 0 or self.attempt == 0:
            self.attempt += 1
        self.session_attempt += 1
        return self.attempt


def exploration_finish_refusal(
    budget: AttemptBudget,
    *,
    solved: Callable[[], bool],
) -> ToolResult | None:
    """Return a refusal ``ToolResult`` when an unsolved session has attempts left.

    ``solved`` is evaluated only while attempts remain so unlimited or
    exhausted sessions do not trigger environment queries before ``finish``.
    """
    if budget.has_remaining and not solved():
        return ToolResult(
            data={
                "error": "finish refused",
                "reason": (
                    f"This session has {budget.remaining} of its {budget.limit} "
                    "attempts left and the task is not solved. Archive this "
                    "attempt, call `reset`, and try another approach."
                ),
            }
        )
    return None


def exploration_reset_refusal(
    budget: AttemptBudget,
    *,
    solved: Callable[[], bool] | None = None,
) -> ToolResult | None:
    """Return a refusal ``ToolResult`` when the task is solved or budget is spent."""
    if solved is not None and solved():
        return ToolResult(
            data={
                "error": "reset refused",
                "reason": "The task is already solved; save artifacts and finish.",
            }
        )
    if budget.exhausted:
        return ToolResult(
            data={
                "error": "reset refused",
                "reason": (
                    f"This session's attempt budget is spent ({budget.limit} attempts). "
                    "Update the handoff notes and call `finish` so the next session can continue."
                ),
            }
        )
    return None
