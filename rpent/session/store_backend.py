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

"""Bounded single-worker background storage backend for session files."""

from __future__ import annotations

import copy
import os
import sys
import threading
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rpent.utils.logging import get_logger

logger = get_logger("store_backend")

_UNSET = object()
WAIT_FOR_DISK = object()


class StoreBackend:
    """Write session files asynchronously on one bounded background thread."""

    def __init__(self, max_bytes: int, *, max_items: int = 128) -> None:
        self.max_bytes = max_bytes
        self._max_items = max_items
        self._condition = threading.Condition()
        self._queue: deque[tuple[Path, PendingItem, int]] = deque()
        self._worker: threading.Thread | None = None
        self._pending: dict[Path, PendingItem] = {}
        self._failures: dict[Path, str] = {}
        self._formats: dict[str, _Format] = {}
        self._buffered_bytes = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        """Return ``True`` after :meth:`close` has been called."""
        with self._condition:
            return self._closed

    def register(
        self,
        suffix: str,
        *,
        encode: Callable[[Any], bytes] | None = None,
        decode: Callable[[bytes], Any] | None = None,
        write: Callable[[Path, Any], None] | None = None,
        read: Callable[[Path], Any] | None = None,
    ) -> None:
        """Register a custom format using either ``encode`` or ``write``."""
        key = _normalize_suffix(suffix)
        fmt = build_format(encode=encode, decode=decode, write=write, read=read)
        with self._condition:
            self._formats[key] = fmt

    def submit(
        self,
        path: Path,
        value: Any,
        *,
        encode: Callable[[Any], bytes] | None = None,
        write: Callable[[Path, Any], None] | None = None,
        transform: Callable[[Any], Any] | None = None,
        _fmt: _Format | None = None,
    ) -> bool:
        """Queue a write on the background thread, or write synchronously if oversized."""
        if _fmt is not None:
            fmt = _fmt
        elif encode is not None or write is not None:
            fmt = build_format(encode=encode, write=write)
        else:
            key = _normalize_suffix(path.suffix)
            with self._condition:
                fmt = self._formats.get(key)
            if fmt is None:
                raise KeyError(f"no format registered for {path.suffix!r}")

        detached = fmt.snapshot(value)
        size = fmt.size(detached)
        if size < 0:
            raise ValueError(f"artifact size must be nonnegative, got {size}")
        item = PendingItem(detached, fmt=fmt, transform=transform)
        if size > self.max_bytes:
            with self._condition:
                if self._closed:
                    raise RuntimeError("store backend is closed")
            self.discard(path)
            fmt.write_item(path, item)
            return False

        with self._condition:
            if self._closed:
                raise RuntimeError("store backend is closed")
            self._condition.wait_for(
                lambda: (
                    self._closed
                    or (
                        path not in self._pending
                        and len(self._pending) < self._max_items
                        and self._buffered_bytes + size <= self.max_bytes
                    )
                )
            )
            if self._closed:
                raise RuntimeError("store backend is closed")
            self._queue.append((path, item, size))
            self._pending[path] = item
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._worker_loop, name="store", daemon=True
                )
                self._worker.start()
            self._buffered_bytes += size
            self._failures.pop(path, None)
        return True

    def pending(self, path: Path) -> PendingItem | None:
        """Return the in-flight item for ``path``, or raise if its last write failed."""
        with self._condition:
            self._check(path)
            return self._pending.get(path)

    def wait(self, path: Path) -> None:
        """Block until ``path`` finishes writing and raise if it failed."""
        with self._condition:
            self._condition.wait_for(lambda: path not in self._pending)
            self._check(path)

    def discard(self, path: Path) -> None:
        """Wait for any pending write to ``path`` and clear its recorded failure."""
        with self._condition:
            self._condition.wait_for(lambda: path not in self._pending)
            self._failures.pop(path, None)

    def flush(self) -> None:
        """Wait until all queued writes have finished and the worker exits."""
        with self._condition:
            self._condition.wait_for(lambda: not self._pending and self._worker is None)

    def close(self) -> None:
        """Reject new writes, drain queued work, and join the worker thread."""
        while True:
            with self._condition:
                self._closed = True
                worker = self._worker
                self._condition.notify_all()
            if worker is None:
                break
            worker.join()

    def failures(self) -> dict[str, str]:
        """Return recorded write failures keyed by destination path."""
        with self._condition:
            return {str(path): error for path, error in self._failures.items()}

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                if not self._queue:
                    self._worker = None
                    self._condition.notify_all()
                    return
                path, item, size = self._queue.popleft()
            self._run_write(path, item, size)

    def _run_write(self, path: Path, item: PendingItem, size: int) -> None:
        error = None
        try:
            item.fmt.write_item(path, item)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            logger.warning("failed to write %s: %s", path, error)
        finally:
            with self._condition:
                if error is not None:
                    self._failures[path] = error
                del self._pending[path]
                self._buffered_bytes -= size
                self._condition.notify_all()

    def _check(self, path: Path) -> None:
        if path in self._failures:
            raise FileNotFoundError(
                f"artifact write failed: {path}: {self._failures[path]}"
            )


@dataclass
class PendingItem:
    """In-flight snapshot that caches lazy transforms and encodings once."""

    value: Any
    fmt: _Format
    transform: Callable[[Any], Any] | None = None
    _materialized: Any = _UNSET
    _encoded: bytes | None = None
    _materialize_lock: threading.Lock = field(default_factory=threading.Lock)
    _encode_lock: threading.Lock = field(default_factory=threading.Lock)

    def materialize(self) -> Any:
        if self.transform is None:
            return self.value
        with self._materialize_lock:
            if self._materialized is _UNSET:
                self._materialized = self.transform(self.value)
            return self._materialized

    def encode_bytes(self, encoder: Callable[[Any], bytes]) -> bytes:
        with self._encode_lock:
            if self._encoded is None:
                self._encoded = encoder(self.materialize())
            return self._encoded

    def read(self) -> Any:
        if self.fmt.read_pending is not None:
            return self.fmt.read_pending(self)
        result = self.materialize()
        return _snapshot(result)

    def read_bytes(self) -> bytes | None:
        return (
            self.fmt.read_pending_bytes(self)
            if self.fmt.read_pending_bytes is not None
            else None
        )


@dataclass(frozen=True)
class _Format:
    write_item: Callable[[Path, PendingItem], None]
    snapshot: Callable[[Any], Any] = lambda v: _snapshot(v)
    size: Callable[[Any], int] = lambda v: _estimate_size(v)
    read_pending: Callable[[PendingItem], Any] | None = None
    read_pending_bytes: Callable[[PendingItem], bytes | None] | None = None
    read_disk: Callable[[Path], Any] | None = None


def build_format(
    *,
    encode: Callable[[Any], bytes] | None = None,
    decode: Callable[[bytes], Any] | None = None,
    write: Callable[[Path, Any], None] | None = None,
    read: Callable[[Path], Any] | None = None,
) -> _Format:
    """Build a format spec from either ``encode`` or ``write``."""
    if (encode is None) == (write is None):
        raise ValueError("specify exactly one of encode or write")
    if encode is not None:
        return _Format(
            write_item=lambda path, item: _write_bytes(path, item.encode_bytes(encode)),
            read_pending_bytes=lambda item: item.encode_bytes(encode),
            read_disk=(lambda p: decode(p.read_bytes())) if decode else None,
        )
    assert write is not None
    return _Format(
        write_item=lambda path, item: _write_with(path, item.materialize(), write),
        read_pending=lambda _item: WAIT_FOR_DISK,
        read_disk=read,
    )


def _write_bytes(destination: Path, data: bytes) -> None:
    with _atomic_write(destination) as tmp:
        tmp.write_bytes(data)


def _write_with(
    destination: Path, value: Any, writer: Callable[[Path, Any], None]
) -> None:
    with _atomic_write(destination) as tmp:
        writer(tmp, value)


@contextmanager
def _atomic_write(destination: Path) -> Iterator[Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.parent / (
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        yield tmp
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)


def _snapshot(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, (bytes, str, int, float, bool)) or value is None:
        return value
    if isinstance(value, tuple):
        return tuple(_snapshot(item) for item in value)
    if isinstance(value, list):
        return [_snapshot(item) for item in value]
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    return copy.deepcopy(value)


def _estimate_size(value: Any) -> int:
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, (tuple, list)):
        return sum(_estimate_size(item) for item in value)
    if isinstance(value, dict):
        return sum(_estimate_size(k) + _estimate_size(v) for k, v in value.items())
    return sys.getsizeof(value)


def _normalize_suffix(suffix: str) -> str:
    normalized = suffix.strip().lower()
    if not normalized or normalized == ".":
        raise ValueError(f"invalid suffix: {suffix!r}")
    return normalized if normalized.startswith(".") else f".{normalized}"
