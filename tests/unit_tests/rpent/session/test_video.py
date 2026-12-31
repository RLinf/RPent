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

"""Offline unit tests for async session action-clip and episode video recording."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from rpent.session import EnvState
from rpent.session.video import ActionClipHandle, EpisodeVideoRecorder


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
def test_video_recorder_rejects_invalid_fps(bad_fps: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fps must be a positive integer"):
        EpisodeVideoRecorder(
            _FakeRecordingPrimitives(), EnvState(tmp_path), fps=bad_fps
        )


def test_video_recorder_async_clips_and_episode_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoded_calls: list[tuple[int, int, str]] = []

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        assert os.environ.get("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT") == "1"
        encoded_calls.append((len(frames), fps, codec))
        Path(dest).write_bytes(f"mp4:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    primitives = _FakeRecordingPrimitives()
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(primitives, state, fps=20)
    recorder.start()
    assert primitives.started

    # Disabled clip returns None and does not write.
    primitives.append_frame(1)
    frame_start = recorder.take_clip_start()
    assert (
        recorder.save_action_clip(
            frame_start=frame_start, action="reset", step_idx=0, enabled=False
        )
        is None
    )

    # Dropped step advances cursor.
    primitives.append_frame(99)
    recorder.take_clip_start()

    # Enabled clip returns ActionClipHandle immediately and writes under _dashboard_clips.
    primitives.append_frame(2)
    primitives.append_frame(3)
    frame_start = recorder.take_clip_start()
    handle = recorder.save_action_clip(
        frame_start=frame_start, action="move_to", step_idx=1, enabled=True
    )
    assert isinstance(handle, ActionClipHandle)
    expected_clip = tmp_path / "_dashboard_clips" / "step_01_move_to.mp4"
    assert handle.path == expected_clip
    assert handle.wait(timeout=5.0) == expected_clip
    assert handle.succeeded is True
    assert expected_clip.read_bytes() == b"mp4:2"
    # Action clips must NOT be registered in states.json.
    assert not (tmp_path / "states.json").exists()

    # Empty slice returns None.
    frame_start = recorder.take_clip_start()
    assert (
        recorder.save_action_clip(
            frame_start=frame_start, action="render", step_idx=2, enabled=True
        )
        is None
    )

    # Episode video encodes asynchronously and registers in EnvState on drain().
    recorder.save_episode_video()
    assert state.exists("episode.mp4", step=None)
    assert state.load_bytes("episode.mp4", step=None) == b"mp4:4"
    assert encoded_calls == [(2, 20, "libx264"), (4, 20, "libx264")]
    assert not list(tmp_path.rglob(".*.tmp*"))
    recorder.close()  # idempotent


def test_video_recorder_supports_none_primitives_with_submit_episode_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        assert codec == "libx264"
        assert fps == 15
        Path(dest).write_bytes(f"frames:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state, fps=15)
    assert (
        recorder.save_action_clip(
            frame_start=0, action="move", step_idx=0, enabled=True
        )
        is None
    )
    recorder.submit_episode_video(
        [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(3)],
        name="episode.mp4",
    )
    recorder.drain()
    assert state.load_bytes("episode.mp4", step=None) == b"frames:3"
    assert not list(tmp_path.rglob(".*.tmp*"))


@pytest.mark.parametrize("failure_point", ["clip_slice", "clip_save", "stop", "save"])
def test_video_recorder_logs_warnings_without_aborting_on_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_point: str,
) -> None:
    from rpent.session import video as video_mod

    monkeypatch.setattr(logging.getLogger("rpent"), "propagate", True)
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)]
    primitives = Mock(
        recorded_frame_count=Mock(return_value=1),
        frame_slice=Mock(return_value=frames),
        stop_recording=Mock(return_value=frames),
    )
    state = EnvState(tmp_path)

    if failure_point == "clip_slice":
        primitives.frame_slice.side_effect = RuntimeError("slice error")
    elif failure_point == "clip_save":

        def fail_clip(dest: Path, *_args: object, **_kwargs: object) -> None:
            Path(dest).write_bytes(b"partial")
            raise RuntimeError("clip encode error")

        monkeypatch.setattr(video_mod.imageio, "mimwrite", fail_clip)
    elif failure_point == "stop":
        primitives.stop_recording.side_effect = RuntimeError("stop error")
    else:

        def fail_episode(dest: Path, *_args: object, **_kwargs: object) -> None:
            Path(dest).write_bytes(b"partial")
            raise RuntimeError("episode encode error")

        monkeypatch.setattr(video_mod.imageio, "mimwrite", fail_episode)

    recorder = EpisodeVideoRecorder(primitives, state)
    if failure_point.startswith("clip"):
        handle = recorder.save_action_clip(
            frame_start=0, action="move_to", step_idx=3, enabled=True
        )
        if failure_point == "clip_slice":
            assert handle is None
        else:
            assert handle is not None
            assert handle.wait(timeout=5.0) is None
            assert handle.succeeded is False
        recorder.close()
    else:
        recorder.save_episode_video()

    warnings = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    expected_message = (
        "failed to save action clip"
        if failure_point.startswith("clip")
        else "failed to save episode video"
    )
    assert expected_message in caplog.text
    assert not list(tmp_path.rglob(".*.tmp*"))


def test_video_recorder_sets_env_and_supports_reenqueue_after_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", raising=False)
    encode_started = threading.Event()
    allow_finish = threading.Event()

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        del fps, codec
        encode_started.set()
        assert allow_finish.wait(5.0)
        Path(dest).write_bytes(f"ep:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state, fps=10)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    # Env var must be set synchronously on the calling thread during submit.
    recorder.submit_episode_video([frame], name="first.mp4")
    assert os.environ.get("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT") == "1"
    assert encode_started.wait(5.0)
    allow_finish.set()
    recorder.drain()
    assert state.load_bytes("first.mp4", step=None) == b"ep:1"

    # Re-enqueue after drain() must still encode on a fresh worker.
    recorder.submit_episode_video([frame, frame], name="second.mp4")
    recorder.drain()
    assert state.load_bytes("second.mp4", step=None) == b"ep:2"
    recorder.close()


def test_video_close_waits_for_inflight_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encode_started = threading.Event()
    release_encode = threading.Event()
    close_finished = threading.Event()

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        del fps, codec
        encode_started.set()
        assert release_encode.wait(5.0)
        Path(dest).write_bytes(f"ep:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state, fps=10)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    recorder.submit_episode_video([frame], name="slow.mp4")
    assert encode_started.wait(5.0)

    closer = threading.Thread(target=lambda: (recorder.close(), close_finished.set()))
    closer.start()
    # close() must stay blocked while the encode is still in flight.
    assert not close_finished.wait(0.05)
    release_encode.set()
    closer.join(timeout=5.0)
    assert close_finished.is_set()
    assert state.load_bytes("slow.mp4", step=None) == b"ep:1"


def test_video_recorder_isolates_invalid_frames_and_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(logging.getLogger("rpent"), "propagate", True)
    primitives = Mock(
        recorded_frame_count=Mock(return_value=1),
        frame_slice=Mock(return_value=[object()]),
        stop_recording=Mock(return_value=[object()]),
    )
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(primitives, state)

    assert (
        recorder.save_action_clip(
            frame_start=0, action="move_to", step_idx=3, enabled=True
        )
        is None
    )
    recorder.save_episode_video()
    warnings = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert len(warnings) == 2
    assert "failed to save action clip" in caplog.text
    assert "failed to save episode video" in caplog.text
    assert not list(tmp_path.rglob(".*.tmp*"))

    valid_primitives = _FakeRecordingPrimitives()
    valid_primitives.append_frame(1)
    valid_recorder = EpisodeVideoRecorder(valid_primitives, state)
    with pytest.raises(ValueError, match="base filename"):
        valid_recorder.submit_episode_video(
            [np.zeros((2, 2, 3), dtype=np.uint8)], name="../escape.mp4"
        )
    assert not list(tmp_path.rglob(".*.tmp*"))
    valid_recorder.close()


def test_video_drain_and_concurrent_enqueue_do_not_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_started = threading.Event()
    release_first = threading.Event()

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        del fps, codec
        if "first" in dest.name:
            first_started.set()
            assert release_first.wait(5.0)
        Path(dest).write_bytes(f"ep:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state, fps=10)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    recorder.submit_episode_video([frame], name="first.mp4")
    assert first_started.wait(5.0)

    drainer = threading.Thread(target=recorder.drain)
    drainer.start()
    enqueuer = threading.Thread(
        target=recorder.submit_episode_video,
        args=([frame, frame],),
        kwargs={"name": "second.mp4"},
    )
    enqueuer.start()
    release_first.set()

    drainer.join(timeout=5.0)
    enqueuer.join(timeout=5.0)
    assert not drainer.is_alive()
    assert not enqueuer.is_alive()
    recorder.close()
    assert state.load_bytes("first.mp4", step=None) == b"ep:1"
    assert state.load_bytes("second.mp4", step=None) == b"ep:2"


def test_video_recorder_same_name_submissions_are_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_started = threading.Event()
    release_first = threading.Event()
    order: list[str] = []

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        del fps, codec
        tag = f"{len(frames)}"
        if tag == "1":
            first_started.set()
            assert release_first.wait(5.0)
        order.append(tag)
        Path(dest).write_bytes(f"ep:{tag}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    recorder = EpisodeVideoRecorder(None, state, fps=10)

    # First call goes async and blocks in the encoder.
    recorder.submit_episode_video([frame], name="same.mp4")
    assert first_started.wait(5.0)

    # Second call with the same name must wait for the first encode to finish.
    done_second = threading.Event()

    def submit_second() -> None:
        recorder.submit_episode_video([frame, frame], name="same.mp4")
        done_second.set()

    t = threading.Thread(target=submit_second)
    t.start()
    assert not done_second.wait(timeout=0.05)

    release_first.set()
    t.join(timeout=5.0)
    assert done_second.is_set()
    recorder.drain()
    assert order == ["1", "2"]

    recorder.close()
    assert state.load_bytes("same.mp4", step=None) == b"ep:2"


def test_video_recorder_continues_after_encode_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(logging.getLogger("rpent"), "propagate", True)
    encoded: list[int] = []

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        del fps, codec
        if len(frames) == 1:
            raise RuntimeError("encode failed")
        encoded.append(len(frames))
        Path(dest).write_bytes(f"ep:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state, fps=10)

    recorder.submit_episode_video(
        [np.zeros((2, 2, 3), dtype=np.uint8)], name="failed.mp4"
    )
    recorder.submit_episode_video(
        [np.zeros((2, 2, 3), dtype=np.uint8)] * 2, name="after_failure.mp4"
    )
    recorder.drain()

    assert "failed to save episode video: encode failed" in caplog.text
    assert encoded == [2]
    assert not state.exists("failed.mp4", step=None)
    assert state.load_bytes("after_failure.mp4", step=None) == b"ep:2"
    recorder.close()


def test_video_recorder_post_close_submit_is_sync_and_flushed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller_threads: list[int] = []

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        del fps, codec
        caller_threads.append(threading.get_ident())
        Path(dest).write_bytes(f"ep:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state, fps=10)
    recorder.close()

    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    recorder.submit_episode_video([frame, frame], name="late.mp4")

    assert caller_threads == [threading.get_ident()]
    assert state.exists("late.mp4", step=None)
    assert state.load_bytes("late.mp4", step=None) == b"ep:2"
    assert not list(tmp_path.rglob("*.tmp*"))


def test_video_recorder_copies_action_clip_frames_before_async_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    seen: list[np.ndarray] = []

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        del fps, codec
        started.set()
        assert release.wait(5.0)
        seen.append(frames[0].copy())
        Path(dest).write_bytes(b"mp4")

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    primitives = _FakeRecordingPrimitives()
    recorder = EpisodeVideoRecorder(primitives, EnvState(tmp_path))
    try:
        recorder.start()
        primitives.append_frame(7)
        frame_start = recorder.take_clip_start()
        handle = recorder.save_action_clip(
            frame_start=frame_start, action="move", step_idx=0, enabled=True
        )
        assert handle is not None
        assert started.wait(5.0)
        primitives.frames[0][:] = 99
        release.set()
        assert handle.wait(timeout=5.0) == handle.path
    finally:
        release.set()
        recorder.close()
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], np.full((4, 4, 3), 7, dtype=np.uint8))


def test_video_recorder_copies_episode_frames_before_async_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    seen: list[np.ndarray] = []

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        del fps, codec
        started.set()
        assert release.wait(5.0)
        seen.append(frames[0].copy())
        Path(dest).write_bytes(b"ep")

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    try:
        recorder.submit_episode_video([frame], name="episode.mp4")
        assert started.wait(5.0)
        frame[:] = 5
        release.set()
        recorder.drain()
    finally:
        release.set()
        recorder.close()
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], np.zeros((2, 2, 3), dtype=np.uint8))
    assert state.load_bytes("episode.mp4", step=None) == b"ep"


def test_video_worker_abort_fails_queued_clip_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    encode_calls: list[int] = []

    def fake_mimwrite(
        dest: Path, frames: list[np.ndarray], *, fps: int, codec: str
    ) -> None:
        del fps, codec
        encode_calls.append(len(frames))
        if len(encode_calls) == 1:
            started.set()
            assert release.wait(5.0)
            raise KeyboardInterrupt("worker aborted")
        Path(dest).write_bytes(f"mp4:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    primitives = _FakeRecordingPrimitives()
    recorder = EpisodeVideoRecorder(primitives, EnvState(tmp_path))
    try:
        recorder.start()
        primitives.append_frame(3)
        frame_start = recorder.take_clip_start()
        first_handle = recorder.save_action_clip(
            frame_start=frame_start, action="first", step_idx=0, enabled=True
        )
        assert first_handle is not None
        assert started.wait(5.0)
        primitives.append_frame(4)
        frame_start = recorder.take_clip_start()
        second_handle = recorder.save_action_clip(
            frame_start=frame_start, action="second", step_idx=1, enabled=True
        )
        assert second_handle is not None
        assert second_handle.succeeded is None
        release.set()
        assert first_handle.wait(timeout=5.0) is None
        assert first_handle.succeeded is False
        assert second_handle.wait(timeout=5.0) is None
        assert second_handle.succeeded is False
        assert encode_calls == [1]
    finally:
        release.set()
        recorder.close()
