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

import os
from pathlib import Path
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
def test_video_recorder_rejects_invalid_fps(bad_fps, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fps must be a positive integer"):
        EpisodeVideoRecorder(
            _FakeRecordingPrimitives(), EnvState(tmp_path), fps=bad_fps
        )


def test_video_recorder_async_clips_and_episode_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoded_calls: list[tuple[Path, int, int, str]] = []

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
        assert os.environ.get("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT") == "1"
        encoded_calls.append((Path(dest), len(frames), fps, codec))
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
    assert not list(tmp_path.rglob(".*.tmp*"))
    recorder.close()  # idempotent


def test_video_recorder_supports_none_primitives_with_submit_episode_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    from rpent.session import video as video_mod

    frames = [np.zeros((2, 2, 3), dtype=np.uint8)]
    primitives = Mock(
        recorded_frame_count=Mock(return_value=1),
        frame_slice=Mock(return_value=frames),
        stop_recording=Mock(return_value=frames),
    )
    state = Mock(output_dir=tmp_path)
    logger = Mock()
    monkeypatch.setattr(video_mod, "logger", logger)

    if failure_point == "clip_slice":
        primitives.frame_slice.side_effect = RuntimeError("slice error")
    elif failure_point == "clip_save":

        def fail_clip(dest: Path, *_args, **_kwargs) -> None:
            Path(dest).write_bytes(b"partial")
            raise RuntimeError("clip encode error")

        monkeypatch.setattr(video_mod.imageio, "mimwrite", fail_clip)
    elif failure_point == "stop":
        primitives.stop_recording.side_effect = RuntimeError("stop error")
    else:

        def fail_episode(dest: Path, *_args, **_kwargs) -> None:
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
            assert handle.ready.is_set()
            assert handle.succeeded is False
        recorder.close()
    else:
        recorder.save_episode_video()

    assert logger.warning.call_count == 1
    assert not list(tmp_path.rglob(".*.tmp*"))


def test_video_recorder_sets_env_on_caller_thread_and_supports_reenqueue_and_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", raising=False)
    encode_started = False
    allow_finish = __import__("threading").Event()

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
        nonlocal encode_started
        del fps, codec
        encode_started = True
        assert allow_finish.wait(5.0)
        Path(dest).write_bytes(f"ep:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state, fps=10)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    # Env var must be set synchronously on the calling thread during _enqueue().
    recorder.submit_episode_video([frame], name="first.mp4")
    assert os.environ.get("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT") == "1"
    allow_finish.set()
    recorder.drain()
    assert encode_started
    assert state.load_bytes("first.mp4", step=None) == b"ep:1"

    # Re-enqueue after drain() must still encode on a fresh worker.
    recorder.submit_episode_video([frame, frame], name="second.mp4")
    # Wait briefly for completion by polling the non-blocking flush_completed().
    import time

    deadline = time.monotonic() + 5.0
    while not state.exists("second.mp4", step=None) and time.monotonic() < deadline:
        recorder.flush_completed()
        time.sleep(0.01)
    assert state.load_bytes("second.mp4", step=None) == b"ep:2"
    recorder.close()


def test_video_drain_waits_for_sync_fallback_without_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    sync_started = threading.Event()
    release_sync = threading.Event()

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
        del fps, codec
        if len(frames) == 2:
            sync_started.set()
            assert release_sync.wait(5.0)
        Path(dest).write_bytes(f"ep:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)  # 12 bytes
    recorder = EpisodeVideoRecorder(None, state, fps=10, max_bytes=frame.nbytes)

    submitter = threading.Thread(
        target=recorder.submit_episode_video,
        args=([frame, frame],),
        kwargs={"name": "sync.mp4"},
    )
    submitter.start()
    assert sync_started.wait(5.0)
    assert recorder._worker is None

    drainer = threading.Thread(target=recorder.drain)
    drainer.start()
    deadline = time.monotonic() + 5.0
    while recorder._draining == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert recorder._draining > 0

    enqueuer = threading.Thread(
        target=recorder.submit_episode_video,
        args=([frame],),
        kwargs={"name": "async.mp4"},
    )
    enqueuer.start()
    time.sleep(0.03)
    assert enqueuer.is_alive()
    release_sync.set()

    submitter.join(timeout=5.0)
    drainer.join(timeout=5.0)
    enqueuer.join(timeout=5.0)
    assert not submitter.is_alive()
    assert not drainer.is_alive()
    assert not enqueuer.is_alive()
    recorder.drain()
    recorder.close()
    assert state.load_bytes("sync.mp4", step=None) == b"ep:2"
    assert state.load_bytes("async.mp4", step=None) == b"ep:1"


def test_video_recorder_isolates_invalid_frames_and_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.session import video as video_mod

    logger = Mock()
    monkeypatch.setattr(video_mod, "logger", logger)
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
    assert logger.warning.call_count == 2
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
    import threading
    import time

    first_started = threading.Event()
    release_first = threading.Event()

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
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
    deadline = time.monotonic() + 5.0
    while recorder._draining == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert recorder._draining > 0

    enqueuer = threading.Thread(
        target=recorder.submit_episode_video,
        args=([frame, frame],),
        kwargs={"name": "second.mp4"},
    )
    enqueuer.start()
    time.sleep(0.03)
    release_first.set()

    drainer.join(timeout=5.0)
    enqueuer.join(timeout=5.0)
    assert not drainer.is_alive()
    assert not enqueuer.is_alive()
    recorder.close()
    assert state.load_bytes("first.mp4", step=None) == b"ep:1"
    assert state.load_bytes("second.mp4", step=None) == b"ep:2"


@pytest.mark.parametrize("bad_max_bytes", [0, -1, -1024, True, False, 1.5])
def test_video_recorder_rejects_invalid_max_bytes(
    bad_max_bytes, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="max_bytes must be a positive integer"):
        EpisodeVideoRecorder(
            _FakeRecordingPrimitives(),
            EnvState(tmp_path),
            max_bytes=bad_max_bytes,
        )


def test_video_recorder_sync_fallback_and_same_name_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    first_started = threading.Event()
    release_first = threading.Event()
    order: list[str] = []

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
        del fps, codec
        tag = f"{len(frames)}"
        if tag == "1":
            first_started.set()
            assert release_first.wait(5.0)
        order.append(tag)
        Path(dest).write_bytes(f"ep:{tag}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)  # 12 bytes
    # Allow only 1 frame (12 bytes) in the async queue at a time.
    recorder = EpisodeVideoRecorder(None, state, fps=10, max_bytes=frame.nbytes)

    # First call (12 bytes) goes async.
    recorder.submit_episode_video([frame], name="same.mp4")
    assert first_started.wait(5.0)

    # Second call with the same name must wait for the first to finish,
    # then run synchronously because 2 frames (24 bytes) > max_bytes (12 bytes).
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
    assert order == ["1", "2"]

    recorder.close()
    assert state.load_bytes("same.mp4", step=None) == b"ep:2"


def test_video_recorder_worker_exception_does_not_kill_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.session import video as video_mod

    logger = Mock()
    monkeypatch.setattr(video_mod, "logger", logger)
    encoded: list[int] = []

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
        del fps, codec
        encoded.append(len(frames))
        Path(dest).write_bytes(f"ep:{len(frames)}".encode())

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state, fps=10)

    def boom() -> None:
        raise RuntimeError("boom")

    assert recorder._enqueue(boom, size_bytes=0, key="boom") is False
    recorder.submit_episode_video(
        [np.zeros((2, 2, 3), dtype=np.uint8)], name="after_boom.mp4"
    )
    recorder.drain()

    assert logger.exception.call_count == 1
    assert encoded == [1]
    assert state.load_bytes("after_boom.mp4", step=None) == b"ep:1"
    recorder.close()


def test_video_recorder_post_close_submit_is_sync_and_flushed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    caller_threads: list[int] = []

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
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
    assert recorder._worker is None
    assert state.exists("late.mp4", step=None)
    assert state.load_bytes("late.mp4", step=None) == b"ep:2"
    assert not list(tmp_path.rglob("*.tmp*"))


def test_video_recorder_copies_action_clip_frames_before_async_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    started = threading.Event()
    release = threading.Event()
    seen: list[np.ndarray] = []

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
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
    import threading

    started = threading.Event()
    release = threading.Event()
    seen: list[np.ndarray] = []

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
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


def test_video_recorder_falls_back_to_sync_when_worker_thread_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.session import video as video_mod

    class _FailThread:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(video_mod.threading, "Thread", _FailThread)

    def fake_mimwrite(dest: Path, frames: list[np.ndarray], *, fps: int, codec: str):
        del fps, codec
        Path(dest).write_bytes(f"frames:{len(frames)}".encode())

    monkeypatch.setattr(video_mod.imageio, "mimwrite", fake_mimwrite)
    primitives = _FakeRecordingPrimitives()
    recorder = EpisodeVideoRecorder(primitives, EnvState(tmp_path))
    try:
        recorder.start()
        primitives.append_frame(3)
        frame_start = recorder.take_clip_start()
        handle = recorder.save_action_clip(
            frame_start=frame_start, action="move", step_idx=0, enabled=True
        )
        assert handle is not None
        assert handle.succeeded is True
        assert recorder._worker is None
        assert handle.wait(timeout=5.0) == handle.path
    finally:
        recorder.close()


def test_video_worker_releases_job_while_idle(tmp_path: Path) -> None:
    import gc
    import threading
    import time
    import weakref

    class _Marker:
        pass

    done = threading.Event()
    refs: list[weakref.ReferenceType[_Marker]] = []

    def make_job():
        marker = _Marker()
        refs.append(weakref.ref(marker))

        def job(_marker=marker) -> None:
            del _marker
            done.set()

        return job

    recorder = EpisodeVideoRecorder(None, EnvState(tmp_path))
    try:
        assert recorder._enqueue(make_job(), size_bytes=0, key="marker") is False
        assert done.wait(5.0)
        deadline = time.monotonic() + 5.0
        while refs[0]() is not None and time.monotonic() < deadline:
            gc.collect()
            time.sleep(0.01)
        assert refs[0]() is None
        assert recorder._worker is not None and recorder._worker.is_alive()
    finally:
        recorder.close()


def test_video_recorder_skips_frame_copy_for_oversized_sync_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _TrackedFrame:
        nbytes = 16

        def __init__(self) -> None:
            self.copies = 0

        def copy(self) -> _TrackedFrame:
            self.copies += 1
            return self

    def fake_mimwrite(dest: Path, frames: list[object], *, fps: int, codec: str):
        del frames, fps, codec
        Path(dest).write_bytes(b"ep")

    monkeypatch.setattr("rpent.session.video.imageio.mimwrite", fake_mimwrite)
    state = EnvState(tmp_path)
    recorder = EpisodeVideoRecorder(None, state, max_bytes=8)
    frame = _TrackedFrame()
    recorder.submit_episode_video([frame], name="big.mp4")
    assert frame.copies == 0
    recorder.flush_completed()
    assert state.load_bytes("big.mp4", step=None) == b"ep"
    recorder.close()


def test_video_worker_base_exception_aborts_queued_clip_handle(
    tmp_path: Path,
) -> None:
    import threading

    started = threading.Event()
    release = threading.Event()

    def aborting_job() -> None:
        started.set()
        assert release.wait(5.0)
        raise KeyboardInterrupt("worker aborted")

    primitives = _FakeRecordingPrimitives()
    recorder = EpisodeVideoRecorder(primitives, EnvState(tmp_path))
    try:
        recorder.start()
        assert recorder._enqueue(aborting_job, size_bytes=0, key="first") is False
        assert started.wait(5.0)
        primitives.append_frame(3)
        frame_start = recorder.take_clip_start()
        handle = recorder.save_action_clip(
            frame_start=frame_start, action="move", step_idx=0, enabled=True
        )
        assert handle is not None
        assert handle.succeeded is None
        worker = recorder._worker
        release.set()
        assert handle.wait(timeout=5.0) is None
        assert handle.succeeded is False
        assert not recorder._pending_keys
        assert worker is not None
        worker.join(timeout=5.0)
        assert not worker.is_alive()
    finally:
        release.set()
        recorder.close()


def test_video_worker_abort_clears_worker_before_abort_callbacks(
    tmp_path: Path,
) -> None:
    import threading

    started = threading.Event()
    release = threading.Event()
    follow_done = threading.Event()

    def aborting_job() -> None:
        started.set()
        assert release.wait(5.0)
        raise KeyboardInterrupt("worker aborted")

    recorder = EpisodeVideoRecorder(None, EnvState(tmp_path))

    def on_abort() -> None:
        assert recorder._worker is None
        assert recorder._enqueue(follow_done.set, size_bytes=0, key="follow") is False

    try:
        assert recorder._enqueue(aborting_job, size_bytes=0, key="first") is False
        assert started.wait(5.0)
        assert (
            recorder._enqueue(
                lambda: None,
                size_bytes=0,
                key="queued",
                on_abort=on_abort,
            )
            is False
        )
        release.set()
        assert follow_done.wait(5.0)
        recorder.drain()
        assert not recorder._pending_keys
    finally:
        release.set()
        recorder.close()
