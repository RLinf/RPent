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

import os
import threading
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

import imageio.v2 as imageio

from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.session import EnvState

__all__ = [
    "ActionClipHandle",
    "DEFAULT_MAX_BYTES",
    "EpisodeVideoRecorder",
    "FrameRecordingPrimitives",
]

DEFAULT_MAX_BYTES = 128 * 1024 * 1024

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


class ActionClipHandle:
    """Handle for an action clip encoding asynchronously off the step path.

    Completion must go through ``_finish`` (as ``save_action_clip`` does);
    callers that only set ``ready`` directly retain ``wait()`` compatibility
    but leave ``succeeded`` as ``None``.
    """

    def __init__(self, path: Path, ready: threading.Event) -> None:
        self.path = path
        self.ready = ready
        self._lock = threading.Lock()
        self._succeeded: bool | None = None
        self._callbacks: list[Callable[[ActionClipHandle], None]] = []

    @property
    def succeeded(self) -> bool | None:
        """Return ``True``/``False`` once finished, or ``None`` while pending."""
        with self._lock:
            return self._succeeded

    def add_done_callback(self, callback: Callable[[ActionClipHandle], None]) -> None:
        """Invoke ``callback`` once finished; immediate if already terminal."""
        with self._lock:
            if self._succeeded is None:
                self._callbacks.append(callback)
                return
        callback(self)

    def _finish(self, succeeded: bool) -> None:
        with self._lock:
            if self._succeeded is not None:
                return
            self._succeeded = succeeded
            callbacks = self._callbacks
            self._callbacks = []
        self.ready.set()
        for callback in callbacks:
            try:
                callback(self)
            except Exception:
                logger.exception("action clip completion callback failed")

    def wait(self, timeout: float = 15.0) -> Path | None:
        """Wait for encoding to finish and return ``path`` iff it exists as a file."""
        if not self.ready.wait(timeout=timeout):
            return None
        if self.succeeded is False:
            return None
        return self.path if self.path.is_file() else None


def _frames_nbytes(frames: Sequence[Any]) -> int:
    """Total buffer size of ``frames``; frames are NumPy arrays by contract."""
    total = 0
    for frame in frames:
        total += frame.nbytes
    return total


def _encode_mp4_atomic(destination: Path, frames: list[Any], *, fps: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.stem}.{uuid4().hex}.tmp{destination.suffix}"
    )
    try:
        imageio.mimwrite(temporary, frames, fps=fps, codec="libx264")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


class EpisodeVideoRecorder:
    """Slice per-action Dashboard clips asynchronously and flush ``episode.mp4``."""

    def __init__(
        self,
        primitives: FrameRecordingPrimitives | None,
        state: EnvState,
        *,
        fps: int = 20,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
            raise ValueError(f"fps must be a positive integer, got {fps!r}")
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}")
        self._primitives = primitives
        self._state = state
        self._fps = fps
        self._max_bytes = max_bytes
        self._queued_bytes = 0
        self._sync_in_flight = 0
        self._closed = False
        self._pending_keys: set[str] = set()
        self._flush_lock = threading.Lock()
        self._cursor = 0
        self._cond = threading.Condition()
        self._queue: deque[
            tuple[
                Callable[[], None],
                int,
                str | None,
                Callable[[], None] | None,
            ]
        ] = deque()
        self._completed_episodes: list[tuple[str, Path]] = []
        self._worker: threading.Thread | None = None
        self._draining = 0

    def _enqueue(
        self,
        job: Callable[[], None],
        *,
        size_bytes: int = 0,
        key: str | None = None,
        on_abort: Callable[[], None] | None = None,
    ) -> bool:
        os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")
        with self._cond:
            while (key is not None and key in self._pending_keys) or (
                self._draining > 0 and not self._closed
            ):
                self._cond.wait()
            if (
                self._closed
                or size_bytes > self._max_bytes
                or self._queued_bytes + size_bytes > self._max_bytes
            ):
                sync_fallback = True
            else:
                if self._worker is None:
                    candidate = threading.Thread(
                        target=self._run,
                        name="rpent-video-encoder",
                        daemon=True,
                    )
                    try:
                        candidate.start()
                    except RuntimeError as exc:
                        logger.warning("failed to start video encoder worker: %s", exc)
                    else:
                        self._worker = candidate
                if self._worker is None:
                    sync_fallback = True
                else:
                    if key is not None:
                        self._pending_keys.add(key)
                    self._queued_bytes += size_bytes
                    self._queue.append((job, size_bytes, key, on_abort))
                    self._cond.notify_all()
                    sync_fallback = False
            if sync_fallback:
                if key is not None:
                    self._pending_keys.add(key)
                self._sync_in_flight += 1
        if sync_fallback:
            try:
                job()
            except Exception:
                logger.exception("video encoding job failed")
            finally:
                with self._cond:
                    if key is not None:
                        self._pending_keys.discard(key)
                    self._sync_in_flight -= 1
                    self._cond.notify_all()
            return True
        return False

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._queue and not (self._closed or self._draining > 0):
                        self._cond.wait()
                    if not self._queue and (self._closed or self._draining > 0):
                        self._worker = None
                        self._cond.notify_all()
                        return
                    job, size_bytes, key, _on_abort = self._queue.popleft()
                try:
                    job()
                except Exception:
                    logger.exception("video encoding job failed")
                finally:
                    job = None
                    with self._cond:
                        self._queued_bytes = max(0, self._queued_bytes - size_bytes)
                        if key is not None:
                            self._pending_keys.discard(key)
                        self._cond.notify_all()
        except BaseException as exc:
            with self._cond:
                aborted = list(self._queue)
                for _job, _size_bytes, key, _on_abort in aborted:
                    if key is not None:
                        self._pending_keys.discard(key)
                self._queue.clear()
                self._queued_bytes = 0
                if self._worker is threading.current_thread():
                    self._worker = None
                self._cond.notify_all()
            for _job, _size_bytes, _key, on_abort in aborted:
                if on_abort is not None:
                    try:
                        on_abort()
                    except Exception:
                        logger.exception("video encoding abort cleanup failed")
            logger.warning(
                "video encoder worker aborted: %s: %s",
                type(exc).__name__,
                exc,
            )
        finally:
            with self._cond:
                if self._worker is threading.current_thread():
                    self._worker = None
                self._cond.notify_all()

    def start(self) -> None:
        """Start buffering frames and reset the action-clip cursor."""
        if self._primitives is None:
            return
        self._primitives.start_recording()
        self._cursor = self._primitives.recorded_frame_count()

    def take_clip_start(self) -> int:
        """Advance the clip cursor to the current frame count and return the prior mark."""
        if self._primitives is None:
            return self._cursor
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
    ) -> ActionClipHandle | None:
        """Asynchronously encode frames since ``frame_start`` outside ``EnvState``.

        Frames are copied when ``size_bytes <= max_bytes`` and the recorder is
        open, including when queue backpressure or worker start failure later
        forces a synchronous fallback; oversized or closed submissions encode
        synchronously without the extra copy.
        """
        if not enabled or self._primitives is None:
            return None
        try:
            frames = self._primitives.frame_slice(frame_start)
            if not frames:
                return None
            frame_snapshot = list(frames)
            clip_name = f"step_{step_idx:02d}_{action}.mp4"
            self._state._validate_name(clip_name)
            dest = Path(self._state.output_dir) / "_dashboard_clips" / clip_name
            size_bytes = _frames_nbytes(frame_snapshot)
            if size_bytes <= self._max_bytes and not self._closed:
                frame_snapshot = [frame.copy() for frame in frame_snapshot]
            handle = ActionClipHandle(path=dest, ready=threading.Event())
        except Exception as exc:
            logger.warning(
                "failed to save action clip for step %s: %s",
                step_idx,
                exc,
            )
            return None

        def _encode_clip() -> None:
            try:
                _encode_mp4_atomic(dest, frame_snapshot, fps=self._fps)
            except BaseException as exc:
                logger.warning(
                    "failed to save action clip for step %s: %s",
                    step_idx,
                    exc,
                )
                handle._finish(False)
                if not isinstance(exc, Exception):
                    raise
            else:
                handle._finish(True)

        self._enqueue(
            _encode_clip,
            size_bytes=size_bytes,
            key=str(dest.resolve()),
            on_abort=lambda: handle._finish(False),
        )
        return handle

    def submit_episode_video(
        self,
        frames: Sequence[Any],
        *,
        name: str = "episode.mp4",
    ) -> None:
        """Asynchronously encode ``frames``; register in ``EnvState`` during ``drain()``.

        Frames are copied when ``size_bytes <= max_bytes`` and the recorder is
        open, including when queue backpressure or worker start failure later
        forces a synchronous fallback; oversized or closed submissions encode
        synchronously without the extra copy.
        """
        frame_snapshot = list(frames)
        if not frame_snapshot:
            return
        self._state._validate_name(name)
        episode_path = Path(name)
        temp_dest = (
            Path(self._state.output_dir)
            / f".{episode_path.stem}.{uuid4().hex}.episode.tmp{episode_path.suffix}"
        )
        size_bytes = _frames_nbytes(frame_snapshot)
        if size_bytes <= self._max_bytes and not self._closed:
            frame_snapshot = [frame.copy() for frame in frame_snapshot]

        def _encode_episode() -> None:
            try:
                _encode_mp4_atomic(temp_dest, frame_snapshot, fps=self._fps)
            except BaseException as exc:
                temp_dest.unlink(missing_ok=True)
                logger.warning("failed to save episode video: %s", exc)
                if not isinstance(exc, Exception):
                    raise
                return
            with self._cond:
                self._completed_episodes.append((name, temp_dest))

        was_sync = self._enqueue(
            _encode_episode,
            size_bytes=size_bytes,
            key=f"episode:{name}",
            on_abort=lambda: temp_dest.unlink(missing_ok=True),
        )
        if was_sync and self._closed:
            self.flush_completed()

    def save_episode_video(self, name: str = "episode.mp4") -> None:
        """Stop recording, submit buffered frames for ``name``, and drain."""
        if self._primitives is not None:
            try:
                frames = self._primitives.stop_recording()
            except Exception as exc:
                logger.warning("failed to save episode video: %s", exc)
            else:
                if frames:
                    try:
                        self.submit_episode_video(frames, name=name)
                    except Exception as exc:
                        logger.warning("failed to save episode video: %s", exc)
        self.drain()

    def flush_completed(self) -> None:
        """Register already-encoded episode videos in ``EnvState`` without blocking."""
        with self._flush_lock:
            with self._cond:
                completed = self._completed_episodes
                self._completed_episodes = []
            for name, temp_dest in completed:
                try:
                    self._state._adopt_file(name, temp_dest, step=None)
                except Exception as exc:
                    logger.warning("failed to save episode video: %s", exc)
                finally:
                    temp_dest.unlink(missing_ok=True)

    def drain(self) -> None:
        """Wait for queued encodings, join the worker, and register episode videos."""
        with self._cond:
            self._draining += 1
            worker = self._worker
            self._cond.notify_all()
        try:
            if worker is not None and worker is not threading.current_thread():
                worker.join()
            with self._cond:
                if self._worker is worker:
                    self._worker = None
                self._cond.wait_for(lambda: self._sync_in_flight == 0)
        finally:
            with self._cond:
                self._draining -= 1
                self._cond.notify_all()
        self.flush_completed()

    def close(self) -> None:
        """Drain queued encodings and join the worker thread (idempotent)."""
        with self._cond:
            self._closed = True
        self.drain()
