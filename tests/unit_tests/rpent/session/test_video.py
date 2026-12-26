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

"""Offline unit tests for session episode and action-clip video recording."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from rpent.session import EnvState
from rpent.session.video import EpisodeVideoRecorder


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


@pytest.mark.parametrize("bad_fps", [0, -5, True, 12.5])
def test_video_recorder_rejects_invalid_fps(bad_fps, tmp_path) -> None:
    with pytest.raises(ValueError, match="fps must be a positive integer"):
        EpisodeVideoRecorder(
            _FakeRecordingPrimitives(), EnvState(tmp_path), fps=bad_fps
        )


def test_video_recorder_slices_action_clips_and_flushes_episode_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.session import video as video_mod

    encoded_calls: list[tuple[list[np.ndarray], int]] = []

    def fake_encode(frames, *, fps):
        frame_list = list(frames)
        encoded_calls.append((frame_list, fps))
        return b"mp4-" + bytes(int(f[0, 0, 0]) for f in frame_list)

    monkeypatch.setattr(video_mod, "encode_mp4", fake_encode)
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
    assert state.save.call_args.args == ("action_move_to.mp4", b"mp4-\x02\x03")
    assert state.save.call_args.kwargs == {"step": 1}
    assert len(encoded_calls) == 1
    assert encoded_calls[0][1] == 20

    # Step 2 with no new frames does not write an empty clip.
    frame_start = recorder.take_clip_start()
    recorder.save_action_clip(
        frame_start=frame_start, action="render", step_idx=2, enabled=True
    )
    assert state.save.call_count == 1

    # Closing flushes all buffered frames once as episode.mp4.
    recorder.save_episode_video()
    assert state.save.call_count == 2
    assert state.save.call_args.args == ("episode.mp4", b"mp4-\x01\x63\x02\x03")
    assert state.save.call_args.kwargs == {"step": None}
    assert len(encoded_calls) == 2
    assert encoded_calls[1][1] == 20


@pytest.mark.parametrize(
    "failure_point",
    ["clip_slice", "clip_encode", "clip_save", "stop", "encode", "save"],
)
def test_video_recorder_logs_warnings_without_aborting_on_errors(
    monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    from rpent.session import video as video_mod

    frames = [np.zeros((2, 2, 3), dtype=np.uint8)]
    primitives = Mock(
        recorded_frame_count=Mock(return_value=1),
        frame_slice=Mock(return_value=frames),
        stop_recording=Mock(return_value=frames),
    )
    state = Mock()
    logger = Mock()
    monkeypatch.setattr(video_mod, "logger", logger)
    monkeypatch.setattr(video_mod, "encode_mp4", Mock(return_value=b"mp4"))
    if failure_point == "clip_slice":
        primitives.frame_slice.side_effect = RuntimeError("slice error")
    elif failure_point == "clip_encode":
        video_mod.encode_mp4.side_effect = RuntimeError("clip encode error")
    elif failure_point == "clip_save":
        state.save.side_effect = RuntimeError("clip save error")
    elif failure_point == "stop":
        primitives.stop_recording.side_effect = RuntimeError("stop error")
    elif failure_point == "encode":
        video_mod.encode_mp4.side_effect = RuntimeError("episode encode error")
    else:
        state.save.side_effect = RuntimeError("episode save error")

    recorder = EpisodeVideoRecorder(primitives, state)
    if failure_point.startswith("clip"):
        recorder.save_action_clip(
            frame_start=0, action="move_to", step_idx=3, enabled=True
        )
    else:
        recorder.save_episode_video()

    assert logger.warning.call_count == 1
