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

"""Shared exploration attempt-budget guards and episode video recording."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from rpent.tools.base import ToolResult
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.session import EnvState

__all__ = [
    "AttemptBudget",
    "EpisodeVideoRecorder",
    "FrameRecordingPrimitives",
    "exploration_finish_refusal",
    "exploration_reset_refusal",
]

_logger = get_logger(__name__)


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


class FrameRecordingPrimitives(Protocol):
    """Primitives surface that buffers per-step RGB frames for video export."""

    def start_recording(self) -> None:
        """Start buffering frames from subsequent environment steps."""

    def recorded_frame_count(self) -> int:
        """Return the number of frames currently buffered."""

    def frame_slice(self, start: int) -> list[Any]:
        """Return buffered frames recorded from ``start`` onward."""

    def stop_recording(self) -> list[Any]:
        """Stop buffering and return all recorded frames."""


class EpisodeVideoRecorder:
    """Slice per-action Dashboard clips and flush the episode video.

    Passing ``state=None`` disables recording cleanly so headless runs skip
    frame buffering and video writes without conditional checks at call sites.
    """

    def __init__(
        self,
        primitives: FrameRecordingPrimitives,
        state: EnvState | None,
        *,
        fps: int = 20,
        logger: logging.Logger | None = None,
    ) -> None:
        if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
            raise ValueError(f"fps must be a positive integer, got {fps!r}")
        self._primitives = primitives
        self._state = state
        self._fps = fps
        self._logger = logger or _logger
        self._cursor = 0

    def start(self) -> None:
        """Start buffering frames and reset the action-clip cursor."""
        if self._state is None:
            return
        self._primitives.start_recording()
        self._cursor = self._primitives.recorded_frame_count()

    def take_clip_start(self) -> int:
        """Advance the clip cursor to the current frame count and return the prior mark."""
        if self._state is None:
            return 0
        frame_start = self._cursor
        self._cursor = self._primitives.recorded_frame_count()
        return frame_start

    def save_action_clip(
        self,
        *,
        frame_start: int,
        action: str,
        step_idx: int,
        enabled: bool,
    ) -> None:
        """Save frames captured since ``frame_start`` as ``action_<action>.mp4``."""
        if self._state is None or not enabled:
            return
        try:
            frames = self._primitives.frame_slice(frame_start)
            if frames:
                self._state.save(
                    f"action_{action}.mp4",
                    frames,
                    step=step_idx,
                    fps=self._fps,
                )
        except Exception as exc:
            self._logger.warning(
                "failed to save action clip for step %s: %s",
                step_idx,
                exc,
            )

    def save_episode_video(self, *, filename: str = "episode.mp4") -> None:
        """Stop recording and save buffered frames to ``filename``."""
        if self._state is None:
            return
        try:
            frames = self._primitives.stop_recording()
            if frames:
                self._state.save(filename, frames, step=None, fps=self._fps)
        except Exception as exc:
            self._logger.warning("failed to save episode video: %s", exc)
