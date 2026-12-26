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

"""Session-scoped action-clip and episode video recording via ``EnvState``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from rpent.session.converters import encode_mp4
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.session import EnvState

__all__ = [
    "EpisodeVideoRecorder",
    "FrameRecordingPrimitives",
]

logger = get_logger("episode_video")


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
    """Slice per-action Dashboard clips and flush ``episode.mp4`` via ``EnvState``."""

    def __init__(
        self,
        primitives: FrameRecordingPrimitives,
        state: EnvState,
        *,
        fps: int = 20,
    ) -> None:
        if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
            raise ValueError(f"fps must be a positive integer, got {fps!r}")
        self._primitives = primitives
        self._state = state
        self._fps = fps
        self._cursor = 0

    def start(self) -> None:
        """Start buffering frames and reset the action-clip cursor."""
        self._primitives.start_recording()
        self._cursor = self._primitives.recorded_frame_count()

    def take_clip_start(self) -> int:
        """Advance the clip cursor to the current frame count and return the prior mark."""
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
        if not enabled:
            return
        try:
            frames = self._primitives.frame_slice(frame_start)
            if frames:
                self._state.save(
                    f"action_{action}.mp4",
                    encode_mp4(frames, fps=self._fps),
                    step=step_idx,
                )
        except Exception as exc:
            logger.warning(
                "failed to save action clip for step %s: %s",
                step_idx,
                exc,
            )

    def save_episode_video(self) -> None:
        """Stop recording and save buffered frames as ``episode.mp4``."""
        try:
            frames = self._primitives.stop_recording()
            if frames:
                self._state.save(
                    "episode.mp4",
                    encode_mp4(frames, fps=self._fps),
                    step=None,
                )
        except Exception as exc:
            logger.warning("failed to save episode video: %s", exc)
