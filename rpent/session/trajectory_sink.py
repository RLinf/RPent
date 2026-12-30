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

"""Bounded write-once FIFO background writer for trajectory artifacts."""

from __future__ import annotations

import os
import threading
from collections import deque
from pathlib import Path
from uuid import uuid4

import numpy as np

from rpent.utils.logging import get_logger

logger = get_logger("trajectory_sink")

DEFAULT_MAX_BYTES = 128 * 1024 * 1024


def _temporary_file(destination: Path) -> Path:
    return destination.with_name(f".{uuid4().hex}.tmp")


def _write_atomic(destination: Path, value: np.ndarray | bytes) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_file(destination)
    try:
        with temporary.open("wb") as file:
            if isinstance(value, bytes):
                file.write(value)
            else:
                np.save(file, value, allow_pickle=False)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _entry_bytes(value: np.ndarray | bytes) -> int:
    return len(value) if isinstance(value, bytes) else int(value.nbytes)


def _snapshot(value: np.ndarray | bytes) -> np.ndarray | bytes:
    return bytes(value) if isinstance(value, bytes) else value.copy()


class TrajectorySink:
    """Single-thread FIFO background writer with bounded queued memory."""

    def __init__(self, *, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}")
        self._max_bytes = max_bytes
        self._cond = threading.Condition()
        self._queue: deque[tuple[Path, Path, np.ndarray | bytes, int]] = deque()
        self._pending_paths: set[Path] = set()
        self._queued_bytes = 0
        self._failures: dict[Path, str] = {}
        self._draining = 0
        self._closed = False
        self._worker: threading.Thread | None = None

    def _ensure_worker_locked(self) -> bool:
        if self._worker is not None:
            return True
        worker = threading.Thread(
            target=self._run,
            name="rpent-trajectory-sink",
            daemon=True,
        )
        try:
            worker.start()
        except RuntimeError as exc:
            logger.warning("failed to start trajectory sink worker: %s", exc)
            return False
        self._worker = worker
        return True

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
                    key, destination, payload, size = self._queue.popleft()
                error: str | None = None
                fatal: BaseException | None = None
                try:
                    _write_atomic(destination, payload)
                except BaseException as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    if not isinstance(exc, Exception):
                        fatal = exc
                finally:
                    payload = None
                    with self._cond:
                        if error is not None:
                            self._failures[key] = error
                        else:
                            self._failures.pop(key, None)
                        self._pending_paths.discard(key)
                        self._queued_bytes = max(0, self._queued_bytes - size)
                        self._cond.notify_all()
                if error is not None and fatal is None:
                    logger.warning(
                        "failed to write trajectory artifact %s: %s",
                        destination,
                        error,
                    )
                if fatal is not None:
                    raise fatal
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            with self._cond:
                for key, _destination, _payload, _size in self._queue:
                    self._failures[key] = error
                    self._pending_paths.discard(key)
                self._queue.clear()
                self._queued_bytes = 0
                if self._worker is threading.current_thread():
                    self._worker = None
                self._cond.notify_all()
            logger.warning("trajectory sink worker aborted: %s", error)
        finally:
            with self._cond:
                if self._worker is threading.current_thread():
                    self._worker = None
                self._cond.notify_all()

    def _write_sync(
        self, key: Path, destination: Path, value: np.ndarray | bytes
    ) -> None:
        error: str | None = None
        try:
            _write_atomic(destination, value)
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            if not isinstance(exc, Exception):
                raise
        finally:
            with self._cond:
                if error is not None:
                    self._failures[key] = error
                else:
                    self._failures.pop(key, None)
                self._pending_paths.discard(key)
                self._cond.notify_all()
        if error is not None:
            logger.warning(
                "failed to write trajectory artifact %s: %s",
                destination,
                error,
            )

    def enqueue(self, destination: Path, value: np.ndarray | bytes) -> None:
        """Queue an isolated snapshot for atomic write, falling back to sync on pressure."""
        if not isinstance(value, (np.ndarray, bytes)):
            raise TypeError("trajectory artifacts must be numpy arrays or bytes")
        if isinstance(value, np.ndarray) and value.dtype.hasobject:
            raise ValueError("trajectory artifacts must not contain object arrays")
        dest = Path(destination)
        key = dest.resolve()
        size = _entry_bytes(value)
        with self._cond:
            while key in self._pending_paths or (
                self._draining > 0 and not self._closed
            ):
                self._cond.wait()
            if (
                self._closed
                or size > self._max_bytes
                or self._queued_bytes + size > self._max_bytes
            ):
                self._pending_paths.add(key)
                sync_fallback = True
            else:
                payload = _snapshot(value)
                if self._ensure_worker_locked():
                    self._pending_paths.add(key)
                    self._queued_bytes += size
                    self._queue.append((key, dest, payload, size))
                    self._cond.notify_all()
                    sync_fallback = False
                else:
                    self._pending_paths.add(key)
                    sync_fallback = True
        if sync_fallback:
            self._write_sync(key, dest, value)

    def wait(self, path: Path) -> str | None:
        """Block until ``path`` finishes writing; return its error string if it failed."""
        key = Path(path).resolve()
        with self._cond:
            self._cond.wait_for(lambda: key not in self._pending_paths)
            return self._failures.get(key)

    def wait_all(self) -> None:
        """Block until every queued and in-flight write completes."""
        with self._cond:
            self._cond.wait_for(lambda: not self._pending_paths)

    def flush(self) -> None:
        """Drain pending writes and join the worker without closing the sink."""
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
                self._cond.wait_for(lambda: not self._pending_paths)
        finally:
            with self._cond:
                self._draining -= 1
                self._cond.notify_all()

    def close(self) -> None:
        """Drain pending writes and join the worker thread (idempotent)."""
        with self._cond:
            self._closed = True
        self.flush()
