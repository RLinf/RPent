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

"""Offline unit tests for shared exploration budget and video recording helpers."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from rpent.session import EnvState
from rpent.tools.lifecycle import (
    AttemptBudget,
    EpisodeVideoRecorder,
    exploration_finish_refusal,
    exploration_reset_refusal,
)


class _FakeRecordingPrimitives:
    def __init__(self) -> None:
        self.started = False
        self.frames: list[np.ndarray] = []

    def start_recording(self) -> None:
        self.started = True
        self.frames = []

    def append_frame(self, value: int) -> None:
        self.frames.append(np.full((4, 4, 3), value, dtype=np.uint8))

    def recorded_frame_count(self) -> int:
        return len(self.frames)

    def frame_slice(self, start: int) -> list[np.ndarray]:
        return list(self.frames[start:])

    def stop_recording(self) -> list[np.ndarray]:
        frames = list(self.frames)
        self.started = False
        self.frames = []
        return frames


@pytest.mark.parametrize("bad_value", [-1, True, False, 1.5, "2"])
def test_attempt_budget_rejects_invalid_limits_and_initial_counts(bad_value) -> None:
    with pytest.raises(ValueError, match="limit must be a nonnegative integer"):
        AttemptBudget(bad_value)
    with pytest.raises(
        ValueError, match="initial_attempt must be a nonnegative integer"
    ):
        AttemptBudget(1, initial_attempt=bad_value)
    with pytest.raises(
        ValueError, match="initial_session_attempt must be a nonnegative integer"
    ):
        AttemptBudget(1, initial_session_attempt=bad_value)


def test_attempt_budget_enforces_finish_and_reset_bounds() -> None:
    budget = AttemptBudget(2)

    assert budget.attempt == 1
    assert budget.session_attempt == 1
    assert budget.remaining == 1
    assert not budget.exhausted
    assert budget.has_remaining

    finish_refusal = exploration_finish_refusal(budget, solved=lambda: False)
    assert finish_refusal is not None
    assert finish_refusal.data["error"] == "finish refused"
    assert "1 of its 2 attempts left" in finish_refusal.data["reason"]
    assert exploration_finish_refusal(budget, solved=lambda: True) is None

    solved_reset_refusal = exploration_reset_refusal(budget, solved=lambda: True)
    assert solved_reset_refusal is not None
    assert solved_reset_refusal.data["error"] == "reset refused"
    assert exploration_reset_refusal(budget, solved=lambda: False) is None

    assert budget.advance() == 2
    assert budget.attempt == 2
    assert budget.session_attempt == 2
    assert budget.remaining == 0
    assert budget.exhausted
    assert not budget.has_remaining
    assert exploration_finish_refusal(budget, solved=lambda: False) is None

    spent_reset_refusal = exploration_reset_refusal(budget, solved=lambda: False)
    assert spent_reset_refusal is not None
    assert spent_reset_refusal.data["error"] == "reset refused"
    assert "2 attempts" in spent_reset_refusal.data["reason"]


def test_exploration_finish_refusal_skips_solved_when_unlimited_or_exhausted() -> None:
    def offline_solved() -> bool:
        raise RuntimeError("environment RPC offline")

    unlimited = AttemptBudget(0)
    assert exploration_finish_refusal(unlimited, solved=offline_solved) is None

    exhausted = AttemptBudget(1)
    assert exhausted.exhausted
    assert exploration_finish_refusal(exhausted, solved=offline_solved) is None


def test_attempt_budget_unlimited_allows_unsolved_reset_only() -> None:
    budget = AttemptBudget(0)

    assert budget.remaining == 0
    assert not budget.exhausted
    assert not budget.has_remaining
    assert exploration_reset_refusal(budget, solved=lambda: False) is None

    solved_refusal = exploration_reset_refusal(budget, solved=lambda: True)
    assert solved_refusal is not None
    assert solved_refusal.data["error"] == "reset refused"

    assert budget.advance() == 2
    assert not budget.exhausted


def test_attempt_budget_supports_deferred_initial_attempt_counters() -> None:
    # Real-robot sessions starting at attempt=0 before the first scene reset.
    zero_based = AttemptBudget(2, initial_attempt=0)
    assert zero_based.attempt == 0
    assert zero_based.session_attempt == 0
    assert zero_based.advance() == 1
    assert (zero_based.attempt, zero_based.session_attempt) == (1, 1)
    assert not zero_based.exhausted
    assert zero_based.advance() == 2
    assert (zero_based.attempt, zero_based.session_attempt) == (2, 2)
    assert zero_based.exhausted

    # Operator-gated sessions whose initial reset opens attempt 1 without bumping it.
    deferred = AttemptBudget(2, initial_attempt=1, initial_session_attempt=0)
    assert deferred.advance() == 1
    assert (deferred.attempt, deferred.session_attempt) == (1, 1)
    assert deferred.has_remaining
    assert deferred.advance() == 2
    assert (deferred.attempt, deferred.session_attempt) == (2, 2)
    assert deferred.exhausted


@pytest.mark.parametrize("bad_fps", [0, -5, True, 12.5])
def test_video_recorder_rejects_invalid_fps(bad_fps, tmp_path) -> None:
    with pytest.raises(ValueError, match="fps must be a positive integer"):
        EpisodeVideoRecorder(
            _FakeRecordingPrimitives(), EnvState(tmp_path), fps=bad_fps
        )


def test_video_recorder_slices_action_clips_and_flushes_episode_video() -> None:
    primitives = _FakeRecordingPrimitives()
    state = Mock()
    recorder = EpisodeVideoRecorder(primitives, state, fps=20)
    recorder.start()
    assert primitives.started

    # Step 0 with Dashboard disabled still advances the clip cursor.
    primitives.append_frame(1)
    frame_start = recorder.take_clip_start()
    recorder.save_action_clip(
        frame_start=frame_start, action="reset", step_idx=0, enabled=False
    )
    state.save.assert_not_called()

    # A failed capture after take_clip_start drops that step's frames from later clips.
    primitives.append_frame(99)
    recorder.take_clip_start()

    # Step 1 with Dashboard enabled saves only frames added after the failed capture.
    primitives.append_frame(2)
    primitives.append_frame(3)
    frame_start = recorder.take_clip_start()
    recorder.save_action_clip(
        frame_start=frame_start, action="move_to", step_idx=1, enabled=True
    )
    assert state.save.call_count == 1
    name, saved_frames = state.save.call_args.args
    assert name == "action_move_to.mp4"
    assert len(saved_frames) == 2
    assert saved_frames[0][0, 0, 0] == 2
    assert saved_frames[1][0, 0, 0] == 3
    assert state.save.call_args.kwargs == {"step": 1, "fps": 20}

    # Step 2 with no new frames does not write an empty clip.
    frame_start = recorder.take_clip_start()
    recorder.save_action_clip(
        frame_start=frame_start, action="render", step_idx=2, enabled=True
    )
    assert state.save.call_count == 1

    # Closing flushes all buffered frames once with an optional custom filename.
    recorder.save_episode_video(filename="episode_001.mp4")
    assert state.save.call_count == 2
    ep_name, ep_frames = state.save.call_args.args
    assert ep_name == "episode_001.mp4"
    assert len(ep_frames) == 4
    assert state.save.call_args.kwargs == {"step": None, "fps": 20}


def test_video_recorder_is_noop_when_state_is_none() -> None:
    primitives = Mock()
    recorder = EpisodeVideoRecorder(primitives, None)

    recorder.start()
    assert recorder.take_clip_start() == 0
    recorder.save_action_clip(frame_start=0, action="move_to", step_idx=0, enabled=True)
    recorder.save_episode_video()

    primitives.start_recording.assert_not_called()
    primitives.recorded_frame_count.assert_not_called()
    primitives.frame_slice.assert_not_called()
    primitives.stop_recording.assert_not_called()


@pytest.mark.parametrize("failure_point", ["clip_slice", "clip_save", "stop", "save"])
def test_video_recorder_logs_warnings_without_aborting_on_errors(failure_point) -> None:
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)]
    primitives = Mock(
        recorded_frame_count=Mock(return_value=1),
        frame_slice=Mock(return_value=frames),
        stop_recording=Mock(return_value=frames),
    )
    state = Mock()
    logger = Mock()
    if failure_point == "clip_slice":
        primitives.frame_slice.side_effect = RuntimeError("slice error")
    elif failure_point == "clip_save":
        state.save.side_effect = RuntimeError("clip encode error")
    elif failure_point == "stop":
        primitives.stop_recording.side_effect = RuntimeError("stop error")
    else:
        state.save.side_effect = RuntimeError("episode encode error")

    recorder = EpisodeVideoRecorder(primitives, state, logger=logger)
    if failure_point.startswith("clip"):
        recorder.save_action_clip(
            frame_start=0, action="move_to", step_idx=3, enabled=True
        )
    else:
        recorder.save_episode_video()

    assert logger.warning.call_count == 1
