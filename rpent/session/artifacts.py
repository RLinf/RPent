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

"""Lossless archive-on-overwrite artifact storage for one session."""

from __future__ import annotations

import copy
import errno
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Literal

import imageio.v2 as imageio
import numpy as np

from rpent.utils.logging import get_logger

logger = get_logger("artifact_store")

_LINK_UNSUPPORTED_ERRNOS = frozenset(
    {
        errno.EPERM,
        errno.EACCES,
        errno.EXDEV,
        errno.EOPNOTSUPP,
        errno.ENOTSUP,
        errno.ENOSYS,
        errno.EINVAL,
        errno.EMLINK,
    }
)
_NO_SNAPSHOT = object()


class _ArtifactWriteError(Exception):
    """A synchronous artifact write failed after being recorded in the ledger."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


class _SnapshotUnavailable(Exception):
    """An entry no longer holds a readable snapshot."""


def _format_failure(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


@dataclass(eq=False)
class _Entry:
    path: Path
    codec: LosslessCodec
    snapshot: Any
    size: int
    is_async: bool
    on_conflict: str
    archive_dir: Path | None
    encoded: bytes | None = None
    charged_bytes: int = 0
    disk_fingerprint: tuple[int, int, int] | None = None
    cancelled: bool = False
    error: BaseException | None = None
    done: threading.Event = field(default_factory=threading.Event)
    encode_lock: threading.Lock = field(default_factory=threading.Lock)


class LosslessCodec:
    """Lossless codec contract for one canonical artifact value type."""

    is_async: bool = False
    cacheable: bool = False
    passthrough_bytes: bool = False

    def validate(self, value: Any) -> None:
        """Reject values outside this codec's lossless domain."""

    def snapshot(self, value: Any) -> Any:
        """Detach an async write from later caller mutations."""
        return value

    def clone_for_read(self, snapshot: Any) -> Any:
        """Return a value isolated from the cached snapshot."""
        return snapshot

    def estimate_size(self, snapshot: Any) -> int:
        """Estimate buffered bytes for admission control."""
        return 0

    def encode_stream(self, file: BinaryIO, snapshot: Any) -> None:
        file.write(self.encode_bytes(snapshot))

    def encode_bytes(self, snapshot: Any) -> bytes:
        buffer = io.BytesIO()
        self.encode_stream(buffer, snapshot)
        return buffer.getvalue()

    def decode_file(self, path: Path) -> Any:
        raise NotImplementedError

    def write_file(self, tmp_path: Path, snapshot: Any) -> None:
        descriptor = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        try:
            file = os.fdopen(descriptor, "wb")
        except BaseException:
            os.close(descriptor)
            raise
        with file:
            self.encode_stream(file, snapshot)
            file.flush()


def _validate_utf8_text(value: str, where: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{where} is not valid UTF-8 text: {exc}") from exc


def _validate_json_value(value: Any, ancestors: set[int], where: str) -> None:
    value_type = type(value)
    if value is None or value_type is bool or value_type is int or value_type is float:
        return
    if value_type is str:
        _validate_utf8_text(value, where)
        return
    if value_type is list:
        identity = id(value)
        if identity in ancestors:
            raise ValueError(f"{where} contains a circular reference")
        ancestors.add(identity)
        try:
            for index, item in enumerate(value):
                _validate_json_value(item, ancestors, f"{where}[{index}]")
        finally:
            ancestors.remove(identity)
        return
    if value_type is dict:
        identity = id(value)
        if identity in ancestors:
            raise ValueError(f"{where} contains a circular reference")
        ancestors.add(identity)
        try:
            for key, item in value.items():
                if type(key) is not str:
                    raise TypeError(
                        f"{where} keys must be strings, got {type(key).__name__}"
                    )
                _validate_utf8_text(key, f"{where} key")
                _validate_json_value(item, ancestors, f"{where}.{key}")
        finally:
            ancestors.remove(identity)
        return
    raise TypeError(
        f"{where} must contain only strict JSON values, got {value_type.__name__}"
    )


class PngCodec(LosslessCodec):
    is_async = True
    cacheable = True

    def validate(self, value: Any) -> None:
        if not isinstance(value, np.ndarray):
            raise TypeError("PNG artifacts require a numpy ndarray")
        if value.dtype != np.dtype(np.uint8):
            raise ValueError("PNG artifacts require uint8 values")
        shape = value.shape
        valid_shape = (len(shape) == 2 and shape[0] > 0 and shape[1] > 0) or (
            len(shape) == 3 and shape[0] > 0 and shape[1] > 0 and shape[2] in (3, 4)
        )
        if not valid_shape:
            raise ValueError(
                "PNG artifacts require shape (H, W), (H, W, 3), or (H, W, 4)"
            )

    def snapshot(self, value: np.ndarray) -> np.ndarray:
        return value.copy()

    def clone_for_read(self, snapshot: np.ndarray) -> np.ndarray:
        return snapshot.copy()

    def estimate_size(self, snapshot: np.ndarray) -> int:
        return int(snapshot.nbytes)

    def encode_stream(self, file: BinaryIO, snapshot: np.ndarray) -> None:
        imageio.imwrite(file, snapshot, format="PNG")

    def decode_file(self, path: Path) -> Any:
        return imageio.imread(path)


class NpyCodec(LosslessCodec):
    is_async = True
    cacheable = True

    def validate(self, value: Any) -> None:
        if not isinstance(value, np.ndarray):
            raise TypeError("npy artifacts require a numpy ndarray")
        if value.dtype.hasobject:
            raise ValueError("npy artifacts require a non-object array")

    def snapshot(self, value: np.ndarray) -> np.ndarray:
        return value.copy()

    def clone_for_read(self, snapshot: np.ndarray) -> np.ndarray:
        return snapshot.copy()

    def estimate_size(self, snapshot: np.ndarray) -> int:
        return int(snapshot.nbytes)

    def encode_stream(self, file: BinaryIO, snapshot: np.ndarray) -> None:
        np.save(file, snapshot, allow_pickle=False)

    def decode_file(self, path: Path) -> Any:
        return np.load(path, allow_pickle=False)


class NpzCodec(LosslessCodec):
    is_async = True
    cacheable = True

    def validate(self, value: Any) -> None:
        if not isinstance(value, np.ndarray):
            raise TypeError("npz artifacts require a numpy ndarray")
        if value.dtype.hasobject:
            raise ValueError("npz artifacts require a non-object array")

    def snapshot(self, value: np.ndarray) -> np.ndarray:
        return value.copy()

    def clone_for_read(self, snapshot: np.ndarray) -> np.ndarray:
        return snapshot.copy()

    def estimate_size(self, snapshot: np.ndarray) -> int:
        return int(snapshot.nbytes)

    def encode_stream(self, file: BinaryIO, snapshot: np.ndarray) -> None:
        np.savez_compressed(file, array=snapshot)

    def decode_file(self, path: Path) -> Any:
        with np.load(path, allow_pickle=False) as archive:
            return archive["array"]


class BytesCodec(LosslessCodec):
    is_async = True
    cacheable = True
    passthrough_bytes = True

    def validate(self, value: Any) -> None:
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("binary artifacts require bytes-like values")

    def snapshot(self, value: Any) -> bytes:
        return bytes(value)

    def clone_for_read(self, snapshot: bytes) -> bytes:
        return snapshot

    def estimate_size(self, snapshot: bytes) -> int:
        return len(snapshot)

    def encode_stream(self, file: BinaryIO, snapshot: bytes) -> None:
        file.write(snapshot)

    def encode_bytes(self, snapshot: bytes) -> bytes:
        return snapshot

    def decode_file(self, path: Path) -> bytes:
        return path.read_bytes()


class JsonCodec(LosslessCodec):
    is_async = False
    cacheable = False

    def validate(self, value: Any) -> None:
        _validate_json_value(value, set(), "value")

    def encode_stream(self, file: BinaryIO, snapshot: Any) -> None:
        text = json.dumps(snapshot, ensure_ascii=False, allow_nan=True, indent=2)
        file.write(text.encode("utf-8"))

    def encode_bytes(self, snapshot: Any) -> bytes:
        return json.dumps(
            snapshot, ensure_ascii=False, allow_nan=True, indent=2
        ).encode("utf-8")

    def decode_file(self, path: Path) -> Any:
        return json.loads(path.read_bytes().decode("utf-8"))


class JsonlCodec(LosslessCodec):
    is_async = False
    cacheable = False

    def validate(self, value: Any) -> None:
        if type(value) is not list:
            raise TypeError("jsonl artifacts require a list of JSON values")
        for index, item in enumerate(value):
            _validate_json_value(item, set(), f"value[{index}]")

    def encode_stream(self, file: BinaryIO, snapshot: list[Any]) -> None:
        file.write(
            "".join(
                json.dumps(item, ensure_ascii=False, allow_nan=True) + "\n"
                for item in snapshot
            ).encode("utf-8")
        )

    def encode_bytes(self, snapshot: list[Any]) -> bytes:
        return "".join(
            json.dumps(item, ensure_ascii=False, allow_nan=True) + "\n"
            for item in snapshot
        ).encode("utf-8")

    def decode_file(self, path: Path) -> Any:
        text = path.read_bytes().decode("utf-8")
        return [json.loads(line) for line in text.split("\n") if line.strip()]


class TextCodec(LosslessCodec):
    is_async = False
    cacheable = False

    def validate(self, value: Any) -> None:
        if type(value) is not str:
            raise TypeError("text artifacts require a string")
        _validate_utf8_text(value, "value")

    def encode_stream(self, file: BinaryIO, snapshot: str) -> None:
        file.write(snapshot.encode("utf-8"))

    def encode_bytes(self, snapshot: str) -> bytes:
        return snapshot.encode("utf-8")

    def decode_file(self, path: Path) -> str:
        return path.read_bytes().decode("utf-8")


def _snapshot_generic(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, (bytes, str, int, float, bool)) or value is None:
        return value
    if isinstance(value, bytearray):
        return bytearray(value)
    if isinstance(value, memoryview):
        return bytes(value)
    if isinstance(value, tuple):
        return tuple(_snapshot_generic(item) for item in value)
    if isinstance(value, list):
        return [_snapshot_generic(item) for item in value]
    if isinstance(value, dict):
        return {key: _snapshot_generic(item) for key, item in value.items()}
    return copy.deepcopy(value)


def _estimate_generic_size(value: Any, seen: set[int] | None = None) -> int:
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, (tuple, list, dict)):
        if seen is None:
            seen = set()
        identity = id(value)
        if identity in seen:
            return 0
        seen.add(identity)
        try:
            if isinstance(value, dict):
                return sum(
                    _estimate_generic_size(key, seen)
                    + _estimate_generic_size(item, seen)
                    for key, item in value.items()
                )
            return sum(_estimate_generic_size(item, seen) for item in value)
        finally:
            seen.remove(identity)
    return sys.getsizeof(value)


class _EncodeDecodeCodec(LosslessCodec):
    is_async = True

    def __init__(
        self,
        *,
        encode: Callable[[Any], bytes],
        decode: Callable[[bytes], Any],
        cacheable: bool,
    ) -> None:
        self._encode = encode
        self._decode = decode
        self.cacheable = cacheable

    def snapshot(self, value: Any) -> Any:
        return _snapshot_generic(value)

    def clone_for_read(self, snapshot: Any) -> Any:
        return _snapshot_generic(snapshot)

    def estimate_size(self, snapshot: Any) -> int:
        return _estimate_generic_size(snapshot)

    def _encode_bytes(self, snapshot: Any) -> bytes:
        data = self._encode(snapshot)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"encode callback must return bytes-like data, got "
                f"{type(data).__name__}"
            )
        return bytes(data)

    def encode_stream(self, file: BinaryIO, snapshot: Any) -> None:
        file.write(self._encode_bytes(snapshot))

    def encode_bytes(self, snapshot: Any) -> bytes:
        return self._encode_bytes(snapshot)

    def decode_file(self, path: Path) -> Any:
        return self._decode(path.read_bytes())


class _WriteReadCodec(LosslessCodec):
    is_async = True

    def __init__(
        self,
        *,
        suffix: str,
        write: Callable[[Path, Any], None],
        read: Callable[[Path], Any],
        cacheable: bool,
    ) -> None:
        self._suffix = suffix
        self._write = write
        self._read = read
        self.cacheable = cacheable

    def snapshot(self, value: Any) -> Any:
        return _snapshot_generic(value)

    def clone_for_read(self, snapshot: Any) -> Any:
        return _snapshot_generic(snapshot)

    def estimate_size(self, snapshot: Any) -> int:
        return _estimate_generic_size(snapshot)

    def write_file(self, tmp_path: Path, snapshot: Any) -> None:
        self._write(tmp_path, snapshot)

    def encode_bytes(self, snapshot: Any) -> bytes:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / f"artifact{self._suffix}"
            self.write_file(path, snapshot)
            return path.read_bytes()

    def decode_file(self, path: Path) -> Any:
        return self._read(path)


def _normalize_suffix(suffix: str) -> str:
    if not isinstance(suffix, str):
        raise TypeError(f"artifact suffix must be a string: {suffix!r}")
    normalized = suffix.strip().lower()
    if not normalized or normalized == ".":
        raise ValueError(f"invalid suffix: {suffix!r}")
    return normalized if normalized.startswith(".") else f".{normalized}"


def _temporary_path(destination: Path) -> Path:
    return destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp{destination.suffix}"
    )


def _unlink_temporary(temporary: Path) -> None:
    try:
        temporary.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("failed to remove temporary artifact %s: %s", temporary, exc)


def _file_fingerprint(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _write_bytes_exclusive(path: Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        file = os.fdopen(descriptor, "wb")
    except BaseException:
        os.close(descriptor)
        raise
    with file:
        file.write(data)
        file.flush()


class ArtifactStore:
    """Store artifacts with strict lossless codecs and archive-on-overwrite semantics."""

    def __init__(
        self,
        max_buffer_bytes: int = 128 * 1024**2,
        *,
        max_dirty_items: int = 128,
        max_clean_bytes: int = 64 * 1024**2,
    ) -> None:
        if max_buffer_bytes < 0:
            raise ValueError("max_buffer_bytes must be nonnegative")
        if max_dirty_items < 1:
            raise ValueError("max_dirty_items must be at least 1")
        if not 0 <= max_clean_bytes <= max_buffer_bytes:
            raise ValueError("max_clean_bytes must be between 0 and max_buffer_bytes")
        self._max_buffer_bytes = max_buffer_bytes
        self._max_dirty_items = max_dirty_items
        self._max_clean_bytes = max_clean_bytes
        self._condition = threading.Condition()
        self._codecs: dict[str, LosslessCodec] = {
            ".png": PngCodec(),
            ".jpg": BytesCodec(),
            ".jpeg": BytesCodec(),
            ".mp4": BytesCodec(),
            ".npy": NpyCodec(),
            ".npz": NpzCodec(),
            ".bin": BytesCodec(),
            ".json": JsonCodec(),
            ".jsonl": JsonlCodec(),
            ".txt": TextCodec(),
            ".md": TextCodec(),
        }
        self._queue: deque[_Entry] = deque()
        self._latest: dict[Path, _Entry] = {}
        self._inflight: set[_Entry] = set()
        self._dirty_entries: set[_Entry] = set()
        self._clean_cache: OrderedDict[Path, _Entry] = OrderedDict()
        self._clean_bytes = 0
        self._dirty_count = 0
        self._dirty_bytes = 0
        self._active_failures: dict[Path, str] = {}
        self._historical_failures: dict[str, str] = {}
        self._failure_seq = 0
        self._rev_counters: dict[Path, int] = {}
        self._mutation_epoch = 0
        self._commit_locks: dict[Path, threading.Lock] = {}
        self._worker: threading.Thread | None = None
        self._active_writers = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def is_supported_suffix(self, suffix: str) -> bool:
        if not isinstance(suffix, str):
            return False
        normalized = suffix.strip().lower()
        if not normalized or normalized == ".":
            return False
        if not normalized.startswith("."):
            normalized = f".{normalized}"
        with self._condition:
            return normalized in self._codecs

    def register_codec(
        self,
        suffix: str,
        *,
        codec: LosslessCodec | None = None,
        encode: Callable[[Any], bytes] | None = None,
        decode: Callable[[bytes], Any] | None = None,
        write: Callable[[Path, Any], None] | None = None,
        read: Callable[[Path], Any] | None = None,
        cacheable: bool = True,
    ) -> None:
        key = _normalize_suffix(suffix)
        has_encode = encode is not None or decode is not None
        has_write = write is not None or read is not None
        built: LosslessCodec
        if codec is not None:
            if has_encode or has_write:
                raise ValueError(
                    "specify exactly one of codec, encode/decode, or write/read"
                )
            if not isinstance(codec, LosslessCodec):
                raise TypeError("codec must be a LosslessCodec instance")
            built = codec
        elif has_encode:
            if has_write:
                raise ValueError(
                    "specify exactly one of codec, encode/decode, or write/read"
                )
            if encode is None or decode is None:
                raise ValueError("encode and decode must be provided together")
            built = _EncodeDecodeCodec(
                encode=encode, decode=decode, cacheable=cacheable
            )
        elif has_write:
            if write is None or read is None:
                raise ValueError("write and read must be provided together")
            built = _WriteReadCodec(
                suffix=key, read=read, write=write, cacheable=cacheable
            )
        else:
            raise ValueError(
                "register_codec requires codec, encode/decode, or write/read"
            )
        with self._condition:
            self._codecs[key] = built

    def _require_codec(self, suffix: str) -> LosslessCodec:
        try:
            key = _normalize_suffix(suffix)
        except (TypeError, ValueError):
            key = ""
        with self._condition:
            codec = self._codecs.get(key)
        if codec is None:
            raise ValueError(f"unsupported artifact suffix: {suffix or '<none>'}")
        return codec

    def _commit_lock_for(self, path: Path) -> threading.Lock:
        with self._condition:
            lock = self._commit_locks.get(path)
            if lock is None:
                lock = threading.Lock()
                self._commit_locks[path] = lock
            return lock

    def write(
        self,
        destination: Path,
        value: Any,
        *,
        on_conflict: Literal["error", "archive"] = "error",
        archive_dir: Path | None = None,
        background: bool = True,
    ) -> None:
        destination = Path(destination)
        if on_conflict not in {"error", "archive"}:
            raise ValueError(f"unsupported on_conflict mode: {on_conflict!r}")
        if on_conflict == "archive":
            if archive_dir is None:
                raise ValueError("archive_dir is required when on_conflict='archive'")
            archive_dir = Path(archive_dir)
        codec = self._require_codec(destination.suffix)
        with self._condition:
            self._active_writers += 1
            closed_hint = self._closed
        try:
            codec.validate(value)
            if on_conflict == "error" and os.path.lexists(destination):
                raise FileExistsError(
                    errno.EEXIST, os.strerror(errno.EEXIST), str(destination)
                )
            snapshot: Any = _NO_SNAPSHOT
            size = 0
            if background and codec.is_async and not closed_hint:
                size = codec.estimate_size(value)
                if size <= self._max_buffer_bytes:
                    snapshot = codec.snapshot(value)
            entry: _Entry | None = None
            direct = False
            with self._condition:
                while True:
                    if on_conflict == "error" and (
                        destination in self._latest
                        or destination in self._active_failures
                    ):
                        raise FileExistsError(
                            errno.EEXIST, os.strerror(errno.EEXIST), str(destination)
                        )
                    want_async = (
                        background
                        and codec.is_async
                        and snapshot is not _NO_SNAPSHOT
                        and not self._closed
                    )
                    pending = [
                        other
                        for other in (
                            (*self._queue, *self._inflight)
                            if not want_async
                            else self._inflight
                        )
                        if other.path == destination
                        and (not want_async or not other.is_async)
                        and not other.done.is_set()
                    ]
                    if pending:
                        self._condition.release()
                        try:
                            for other in pending:
                                other.done.wait()
                        finally:
                            self._condition.acquire()
                        continue
                    if want_async and not self._has_dirty_capacity_locked(size):
                        self._condition.wait_for(
                            lambda: (
                                self._closed or self._has_dirty_capacity_locked(size)
                            )
                        )
                        if on_conflict == "error":
                            self._condition.release()
                            try:
                                if os.path.lexists(destination):
                                    raise FileExistsError(
                                        errno.EEXIST,
                                        os.strerror(errno.EEXIST),
                                        str(destination),
                                    )
                            finally:
                                self._condition.acquire()
                        continue
                    self._evict_clean_locked(destination)
                    old_failure, history_key = self._archive_active_failure_locked(
                        destination
                    )
                    self._mutation_epoch += 1
                    if want_async:
                        limit = min(
                            self._max_clean_bytes,
                            max(
                                0,
                                self._max_buffer_bytes - self._dirty_bytes - size,
                            ),
                        )
                        self._evict_clean_to_limit_locked(limit)
                        entry = _Entry(
                            path=destination,
                            codec=codec,
                            snapshot=snapshot,
                            size=size,
                            is_async=True,
                            on_conflict=on_conflict,
                            archive_dir=archive_dir,
                            encoded=(
                                snapshot
                                if codec.passthrough_bytes
                                and isinstance(snapshot, bytes)
                                else None
                            ),
                            charged_bytes=size,
                        )
                        self._queue.append(entry)
                        self._latest[destination] = entry
                        self._dirty_entries.add(entry)
                        self._dirty_count += 1
                        self._dirty_bytes += size
                        try:
                            self._ensure_worker_locked()
                        except BaseException:
                            if self._queue and self._queue[-1] is entry:
                                self._queue.pop()
                            if self._latest.get(destination) is entry:
                                del self._latest[destination]
                            if entry in self._dirty_entries:
                                self._dirty_entries.discard(entry)
                                self._dirty_count -= 1
                                self._dirty_bytes -= entry.charged_bytes
                                entry.charged_bytes = 0
                            if old_failure is not None:
                                self._active_failures[destination] = old_failure
                            if history_key is not None:
                                self._historical_failures.pop(history_key, None)
                            self._condition.notify_all()
                            raise
                        direct = False
                        break
                    entry_snapshot = (
                        snapshot if snapshot is not _NO_SNAPSHOT else _NO_SNAPSHOT
                    )
                    entry = _Entry(
                        path=destination,
                        codec=codec,
                        snapshot=entry_snapshot,
                        size=0,
                        is_async=False,
                        on_conflict=on_conflict,
                        archive_dir=archive_dir,
                        encoded=(
                            entry_snapshot
                            if codec.passthrough_bytes
                            and isinstance(entry_snapshot, bytes)
                            else None
                        ),
                        charged_bytes=0,
                    )
                    self._latest[destination] = entry
                    self._inflight.add(entry)
                    direct = True
                    break
            if not direct:
                return
            assert entry is not None
            value_to_write = (
                entry.snapshot if entry.snapshot is not _NO_SNAPSHOT else value
            )
            try:
                with self._commit_lock_for(destination):
                    self._commit_value(destination, entry, codec, value_to_write)
            except BaseException as error:
                self._finalize(entry, error)
                if isinstance(error, Exception):
                    raise _ArtifactWriteError(error) from error
                raise
            self._finalize(entry, None)
        finally:
            with self._condition:
                self._active_writers -= 1
                if self._active_writers == 0:
                    self._condition.notify_all()

    def _has_dirty_capacity_locked(self, size: int) -> bool:
        return (
            self._dirty_count < self._max_dirty_items
            and self._dirty_bytes + size <= self._max_buffer_bytes
        )

    def _evict_clean_locked(self, path: Path) -> None:
        entry = self._clean_cache.pop(path, None)
        if entry is None:
            return
        self._clean_bytes -= entry.charged_bytes
        entry.charged_bytes = 0
        entry.encoded = None

    def _evict_clean_to_limit_locked(self, limit: int) -> None:
        clean_limit = min(self._max_clean_bytes, max(0, limit))
        while self._clean_bytes > clean_limit and self._clean_cache:
            _, entry = self._clean_cache.popitem(last=False)
            self._clean_bytes -= entry.charged_bytes
            entry.charged_bytes = 0
            entry.encoded = None

    def _validated_clean_entry_locked(self, path: Path) -> _Entry | None:
        cached = self._clean_cache.get(path)
        if cached is None:
            return None
        if (
            cached.disk_fingerprint is None
            or _file_fingerprint(path) != cached.disk_fingerprint
        ):
            self._evict_clean_locked(path)
            return None
        self._clean_cache.move_to_end(path)
        return cached

    def _clear_clean_cache_locked(self) -> None:
        for entry in self._clean_cache.values():
            entry.charged_bytes = 0
            entry.encoded = None
        self._clean_cache.clear()
        self._clean_bytes = 0

    def _archive_active_failure_locked(
        self, path: Path
    ) -> tuple[str | None, str | None]:
        failure = self._active_failures.pop(path, None)
        if failure is None:
            return None, None
        self._failure_seq += 1
        key = f"{path}#attempt{self._failure_seq}"
        self._historical_failures[key] = failure
        return failure, key

    def _raise_if_failed_locked(self, path: Path) -> None:
        failure = self._active_failures.get(path)
        if failure is not None:
            raise FileNotFoundError(f"artifact write failed for {path}: {failure}")

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        worker = threading.Thread(
            target=self._worker_loop,
            name="artifact-store-worker",
            daemon=True,
        )
        self._worker = worker
        try:
            worker.start()
        except BaseException:
            if self._worker is worker:
                self._worker = None
            raise

    def _worker_loop(self) -> None:
        current = threading.current_thread()
        try:
            while True:
                with self._condition:
                    while self._queue and self._queue[0].cancelled:
                        self._queue.popleft()
                    if not self._queue:
                        if self._worker is current:
                            self._worker = None
                        self._condition.notify_all()
                        return
                    entry = self._queue.popleft()
                    self._inflight.add(entry)
                try:
                    self._commit_entry(entry.path, entry)
                except BaseException as error:
                    self._finalize(entry, error)
                else:
                    self._finalize(entry, None)
        finally:
            with self._condition:
                if self._worker is current:
                    self._worker = None
                self._condition.notify_all()

    def _commit_entry(self, path: Path, entry: _Entry) -> None:
        codec = self._require_codec(path.suffix)
        with self._commit_lock_for(path):
            self._commit_value(path, entry, codec, entry.snapshot)

    def _commit_value(
        self,
        destination: Path,
        entry: _Entry,
        codec: LosslessCodec,
        value: Any,
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = _temporary_path(destination)
        try:
            encoded = entry.encoded
            if encoded is not None:
                _write_bytes_exclusive(temporary, encoded)
            else:
                codec.write_file(temporary, value)
            self._publish_file(temporary, destination, entry)
        finally:
            _unlink_temporary(temporary)

    def _publish_file(self, temporary: Path, destination: Path, entry: _Entry) -> None:
        if entry.on_conflict == "error":
            self._publish_error(temporary, destination)
            return
        if entry.archive_dir is None:
            raise ValueError("archive_dir is required when on_conflict='archive'")
        self._publish_archive(temporary, destination, entry.archive_dir)

    def _publish_error(self, temporary: Path, destination: Path) -> None:
        try:
            os.link(temporary, destination)
            return
        except FileExistsError:
            raise
        except OSError as exc:
            if exc.errno not in _LINK_UNSUPPORTED_ERRNOS:
                raise
        if os.path.lexists(destination):
            raise FileExistsError(
                errno.EEXIST, os.strerror(errno.EEXIST), str(destination)
            )
        os.replace(temporary, destination)

    def _publish_archive(
        self, temporary: Path, destination: Path, archive_dir: Path
    ) -> None:
        archive_dir.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(destination):
            self._archive_existing_file(destination, archive_dir)
        os.replace(temporary, destination)

    def _allocate_archive_path(self, canonical: Path, archive_dir: Path) -> Path:
        while True:
            with self._condition:
                sequence = self._rev_counters.get(canonical, 0) + 1
                self._rev_counters[canonical] = sequence
            candidate = (
                archive_dir / f"{canonical.stem}.rev{sequence:04d}{canonical.suffix}"
            )
            if not os.path.lexists(candidate):
                return candidate

    def _archive_existing_file(self, canonical: Path, archive_dir: Path) -> None:
        while True:
            archive_path = self._allocate_archive_path(canonical, archive_dir)
            try:
                os.link(canonical, archive_path)
                return
            except FileExistsError:
                if not archive_dir.is_dir():
                    raise
                continue
            except FileNotFoundError:
                if not os.path.lexists(canonical):
                    return
                raise
            except OSError as exc:
                if exc.errno not in _LINK_UNSUPPORTED_ERRNOS:
                    raise
            temporary = _temporary_path(archive_path)
            try:
                try:
                    shutil.copy2(canonical, temporary)
                except FileNotFoundError:
                    if not os.path.lexists(canonical):
                        return
                    raise
                os.replace(temporary, archive_path)
                return
            finally:
                _unlink_temporary(temporary)

    def _finalize(self, entry: _Entry, error: BaseException | None) -> None:
        path = entry.path
        failure_to_log: str | None = None
        with self._condition:
            self._inflight.discard(entry)
            charged = entry.charged_bytes
            if entry in self._dirty_entries:
                self._dirty_entries.discard(entry)
                self._dirty_count -= 1
                self._dirty_bytes -= charged
            is_latest = self._latest.get(path) is entry
            if error is not None:
                entry.error = error
                entry.charged_bytes = 0
                if is_latest:
                    del self._latest[path]
                failure_text = _format_failure(error)
                failure_to_log = failure_text
                if entry.on_conflict == "error" and isinstance(error, FileExistsError):
                    if entry.is_async:
                        self._failure_seq += 1
                        self._historical_failures[
                            f"{path}#conflict{self._failure_seq}"
                        ] = failure_text
                elif is_latest:
                    self._evict_clean_locked(path)
                    self._active_failures[path] = failure_text
                    self._mutation_epoch += 1
                else:
                    self._failure_seq += 1
                    self._historical_failures[f"{path}#attempt{self._failure_seq}"] = (
                        failure_text
                    )
                entry.encoded = None
                entry.snapshot = _NO_SNAPSHOT
                entry.done.set()
                self._condition.notify_all()
            else:
                if is_latest:
                    del self._latest[path]
                    fingerprint = _file_fingerprint(path)
                    if (
                        not self._closed
                        and path not in self._active_failures
                        and fingerprint is not None
                        and entry.snapshot is not _NO_SNAPSHOT
                        and entry.codec.cacheable
                        and charged <= self._max_clean_bytes
                        and self._dirty_bytes + charged <= self._max_buffer_bytes
                    ):
                        limit = max(
                            0,
                            min(
                                self._max_clean_bytes,
                                self._max_buffer_bytes - self._dirty_bytes,
                            )
                            - charged,
                        )
                        self._evict_clean_to_limit_locked(limit)
                        if (
                            self._clean_bytes + charged <= self._max_clean_bytes
                            and self._dirty_bytes + self._clean_bytes + charged
                            <= self._max_buffer_bytes
                        ):
                            entry.charged_bytes = charged
                            entry.disk_fingerprint = fingerprint
                            self._clean_cache[path] = entry
                            self._clean_cache.move_to_end(path)
                            self._clean_bytes += charged
                        else:
                            entry.charged_bytes = 0
                            entry.encoded = None
                    else:
                        entry.charged_bytes = 0
                        entry.encoded = None
                else:
                    entry.charged_bytes = 0
                entry.done.set()
                self._condition.notify_all()
        if failure_to_log is not None:
            logger.warning("artifact write failed for %s: %s", path, failure_to_log)

    def _get_entry_bytes(self, entry: _Entry) -> bytes:
        if entry.codec.passthrough_bytes and isinstance(entry.snapshot, bytes):
            return entry.snapshot
        with entry.encode_lock:
            if entry.encoded is not None:
                return entry.encoded
            snapshot = entry.snapshot
            if snapshot is _NO_SNAPSHOT:
                raise _SnapshotUnavailable
            encoded = entry.codec.encode_bytes(snapshot)
            extra = len(encoded)
            with self._condition:
                if entry.encoded is None:
                    self._cache_encoded_locked(entry, encoded, extra)
            return encoded

    def _cache_encoded_locked(self, entry: _Entry, encoded: bytes, extra: int) -> bool:
        if entry in self._dirty_entries:
            limit = min(
                self._max_clean_bytes,
                max(0, self._max_buffer_bytes - self._dirty_bytes - extra),
            )
            self._evict_clean_to_limit_locked(limit)
            if self._dirty_bytes + extra > self._max_buffer_bytes:
                return False
            entry.encoded = encoded
            entry.charged_bytes += extra
            self._dirty_bytes += extra
            self._condition.notify_all()
            return True
        if self._clean_cache.get(entry.path) is entry:
            self._clean_cache.move_to_end(entry.path)
            while True:
                if (
                    self._clean_bytes + extra <= self._max_clean_bytes
                    and self._dirty_bytes + self._clean_bytes + extra
                    <= self._max_buffer_bytes
                ):
                    entry.encoded = encoded
                    entry.charged_bytes += extra
                    self._clean_bytes += extra
                    return True
                if not self._clean_cache:
                    return False
                _, oldest = self._clean_cache.popitem(last=False)
                self._clean_bytes -= oldest.charged_bytes
                oldest.charged_bytes = 0
                if oldest is entry:
                    oldest.encoded = None
                    return False
                oldest.encoded = None
        return False

    def read(self, path: Path) -> Any:
        path = Path(path)
        codec = self._require_codec(path.suffix)
        while True:
            wait_entry: _Entry | None = None
            chosen_codec: LosslessCodec | None = None
            chosen_snapshot: Any = _NO_SNAPSHOT
            with self._condition:
                self._raise_if_failed_locked(path)
                entry = self._latest.get(path)
                if entry is not None:
                    snapshot = entry.snapshot
                    if snapshot is not _NO_SNAPSHOT:
                        chosen_codec = entry.codec
                        chosen_snapshot = snapshot
                    else:
                        wait_entry = entry
                else:
                    cached = self._validated_clean_entry_locked(path)
                    if cached is not None:
                        chosen_codec = cached.codec
                        chosen_snapshot = cached.snapshot
                    else:
                        epoch = self._mutation_epoch
            if chosen_codec is not None:
                return chosen_codec.clone_for_read(chosen_snapshot)
            if wait_entry is not None:
                wait_entry.done.wait()
                continue
            fingerprint = _file_fingerprint(path)
            try:
                value = codec.decode_file(path)
            except FileNotFoundError:
                with self._condition:
                    self._raise_if_failed_locked(path)
                raise
            cached = self._maybe_cache_clean(path, codec, value, epoch, fingerprint)
            return codec.clone_for_read(value) if cached else value

    def _maybe_cache_clean(
        self,
        path: Path,
        codec: LosslessCodec,
        value: Any,
        epoch: int,
        expected_fingerprint: tuple[int, int, int] | None,
    ) -> bool:
        if not codec.cacheable or expected_fingerprint is None:
            return False
        size = codec.estimate_size(value)
        if size > self._max_clean_bytes:
            return False
        with self._condition:
            if self._closed or self._mutation_epoch != epoch:
                return False
            if (
                path in self._latest
                or path in self._active_failures
                or path in self._clean_cache
            ):
                return False
            if self._dirty_bytes + size > self._max_buffer_bytes:
                return False
            fingerprint = _file_fingerprint(path)
            if fingerprint is None or fingerprint != expected_fingerprint:
                return False
            limit = max(
                0,
                min(
                    self._max_clean_bytes,
                    self._max_buffer_bytes - self._dirty_bytes,
                )
                - size,
            )
            self._evict_clean_to_limit_locked(limit)
            if (
                self._clean_bytes + size > self._max_clean_bytes
                or self._dirty_bytes + self._clean_bytes + size > self._max_buffer_bytes
            ):
                return False
            cache_entry = _Entry(
                path=path,
                codec=codec,
                snapshot=value,
                size=size,
                is_async=True,
                on_conflict="error",
                archive_dir=None,
                charged_bytes=size,
                disk_fingerprint=fingerprint,
            )
            self._clean_cache[path] = cache_entry
            self._clean_bytes += size
            return True

    def read_bytes(self, path: Path) -> bytes:
        path = Path(path)
        self._require_codec(path.suffix)
        while True:
            wait_entry: _Entry | None = None
            candidate: _Entry | None = None
            with self._condition:
                self._raise_if_failed_locked(path)
                entry = self._latest.get(path)
                if entry is not None:
                    snapshot = entry.snapshot
                    if entry.codec.passthrough_bytes and isinstance(snapshot, bytes):
                        return snapshot
                    if snapshot is not _NO_SNAPSHOT:
                        candidate = entry
                    else:
                        wait_entry = entry
                else:
                    cached = self._validated_clean_entry_locked(path)
                    if cached is not None:
                        if cached.encoded is not None:
                            return cached.encoded
                        if cached.codec.passthrough_bytes and isinstance(
                            cached.snapshot, bytes
                        ):
                            return cached.snapshot
            if wait_entry is not None:
                wait_entry.done.wait()
                continue
            if candidate is not None:
                try:
                    return self._get_entry_bytes(candidate)
                except _SnapshotUnavailable:
                    continue
            try:
                return path.read_bytes()
            except FileNotFoundError:
                with self._condition:
                    self._raise_if_failed_locked(path)
                raise

    def exists(self, path: Path) -> bool:
        path = Path(path)
        with self._condition:
            if path in self._active_failures:
                return False
            if path in self._latest:
                return True
        return path.exists()

    def wait(self, path: Path) -> Path:
        path = Path(path)
        self._require_codec(path.suffix)
        while True:
            wait_entry: _Entry | None = None
            with self._condition:
                self._raise_if_failed_locked(path)
                wait_entry = self._latest.get(path)
            if wait_entry is not None:
                wait_entry.done.wait()
                continue
            if path.is_file():
                return path
            with self._condition:
                self._raise_if_failed_locked(path)
                if path in self._latest:
                    continue
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))

    def flush(self) -> None:
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    not self._queue
                    and not self._inflight
                    and self._worker is None
                    and self._active_writers == 0
                )
            )

    def clear_clean_cache(self) -> None:
        with self._condition:
            self._clear_clean_cache_locked()
            self._mutation_epoch += 1
            self._condition.notify_all()

    def reset_active_state(self) -> None:
        with self._condition:
            self._clear_clean_cache_locked()
            for path in list(self._active_failures):
                self._archive_active_failure_locked(path)
            self._mutation_epoch += 1
            self._condition.notify_all()

    def discard(self, path: Path) -> bool:
        path = Path(path)
        had_state = False
        while True:
            pending: list[_Entry] = []
            with self._condition:
                if self._queue:
                    remaining: deque[_Entry] = deque()
                    for entry in self._queue:
                        if entry.path != path:
                            remaining.append(entry)
                            continue
                        entry.cancelled = True
                        if entry in self._dirty_entries:
                            self._dirty_entries.discard(entry)
                            self._dirty_count -= 1
                            self._dirty_bytes -= entry.charged_bytes
                            entry.charged_bytes = 0
                        if self._latest.get(path) is entry:
                            del self._latest[path]
                        entry.done.set()
                        had_state = True
                    self._queue = remaining
                pending = [entry for entry in self._inflight if entry.path == path]
                if self._clean_cache.get(path) is not None:
                    had_state = True
                    self._evict_clean_locked(path)
                if pending:
                    had_state = True
                    self._condition.notify_all()
                else:
                    self._archive_active_failure_locked(path)
                    self._mutation_epoch += 1
                    self._condition.notify_all()
                    return had_state
            for entry in pending:
                entry.done.wait()

    def record_failure(self, path: Path, error: BaseException) -> None:
        path = Path(path)
        failure_text = _format_failure(error)
        while True:
            with self._condition:
                pending = [
                    entry
                    for entry in (*self._queue, *self._inflight)
                    if entry.path == path and not entry.done.is_set()
                ]
                if not pending:
                    self._evict_clean_locked(path)
                    self._archive_active_failure_locked(path)
                    self._active_failures[path] = failure_text
                    self._mutation_epoch += 1
                    self._condition.notify_all()
                    break
            for entry in pending:
                entry.done.wait()
        logger.warning("artifact preparation failed for %s: %s", path, failure_text)

    def failures(self) -> dict[str, str]:
        with self._condition:
            result = dict(self._historical_failures)
            result.update(
                {str(path): failure for path, failure in self._active_failures.items()}
            )
            return result

    def close(self) -> None:
        with self._condition:
            self._closed = True
            worker = self._worker
            self._condition.notify_all()
        if worker is not None and worker is not threading.current_thread():
            worker.join()
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    not self._queue and not self._inflight and self._active_writers == 0
                )
            )
            self._clear_clean_cache_locked()
            self._mutation_epoch += 1
            self._condition.notify_all()
