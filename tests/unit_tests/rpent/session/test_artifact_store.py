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

"""Lossless ArtifactStore codecs, bounded buffers, and archive contracts."""

from __future__ import annotations

import errno
import io
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pytest

from rpent.session import EnvState, Payload
from rpent.session.artifacts import (
    ArtifactStore,
    BytesCodec,
)
from rpent.session.converters import (
    _prepare_png_image,
    decode_jpeg,
    encode_jpeg,
    encode_mp4,
)

gray = np.arange(12, dtype=np.uint8).reshape(3, 4)
rgb = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
rgba = np.arange(3 * 4 * 4, dtype=np.uint8).reshape(3, 4, 4)
_BUILTIN_CASES: list[tuple[str, Any, bool]] = [
    (".png", gray, True),
    (".png", rgb, True),
    (".png", rgba, True),
    (".npy", np.array([True, False]), True),
    (".npy", np.array([1.5, -0.0, float("inf")], dtype=np.float64), True),
    (".npy", np.array([1 + 2j]), True),
    (".npz", np.array([[1, 2], [3, 4]], dtype=np.int16), True),
    (".bin", b"\x00\x01payload", True),
    (".jpg", b"\xff\xd8fake-jpeg", True),
    (".jpeg", b"\xff\xd8fake-jpeg2", True),
    (".mp4", b"\x00\x00\x00\x18ftypmp42", True),
    (
        ".json",
        {
            "null": None,
            "bool": True,
            "int": 3,
            "float": 1.25,
            "nan": float("nan"),
            "inf": float("inf"),
            "str": "hello 世界\n",
            "list": [1, "two", {"nested": []}],
            "u2028": "a\u2028b\u2029c",
        },
        False,
    ),
    (
        ".jsonl",
        [
            {"step": 1},
            None,
            ["a", 1],
            "裸字符串",
            {"nan": float("nan")},
            "sep\u2028and\u2029",
        ],
        False,
    ),
    (".txt", "line1\r\nline2\nline3 世界", False),
    (".md", "line1\r\nline2\nline3 世界", False),
]
_BUILTIN_CASE_IDS = [
    f"{index}:{suffix}" for index, (suffix, _value, _async) in enumerate(_BUILTIN_CASES)
]


def _assert_equal(actual: Any, expected: Any) -> None:
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        np.testing.assert_array_equal(actual, expected)
        return
    if isinstance(expected, float):
        assert isinstance(actual, float)
        if math.isnan(expected):
            assert math.isnan(actual)
        elif math.isinf(expected):
            assert actual == expected
        else:
            assert actual == expected
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert set(actual) == set(expected)
        for key, value in expected.items():
            _assert_equal(actual[key], value)
        return
    if isinstance(expected, list):
        assert isinstance(actual, list)
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_equal(actual_item, expected_item)
        return
    assert type(actual) is type(expected), (type(actual), type(expected))
    assert actual == expected


def _write(store: ArtifactStore, path: Path, value: Any) -> None:
    store.write(path, value)


@pytest.mark.parametrize(
    "suffix,value,is_async",
    _BUILTIN_CASES,
    ids=_BUILTIN_CASE_IDS,
)
def test_builtin_formats_round_trip_across_store_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    value: Any,
    is_async: bool,
) -> None:
    path = tmp_path / f"artifact{suffix}"
    store = ArtifactStore(max_buffer_bytes=1024 * 1024, max_clean_bytes=1024 * 1024)
    release: threading.Event | None = None
    try:
        if is_async:
            release = threading.Event()
            started = threading.Event()
            original = store._commit_value  # noqa: SLF001

            def gated_commit(*args: Any, **kwargs: Any) -> None:
                started.set()
                assert release.wait(timeout=5)
                original(*args, **kwargs)

            monkeypatch.setattr(store, "_commit_value", gated_commit)
            _write(store, path, value)
            assert started.wait(timeout=5)
            # Pending snapshot is immediately readable without touching disk.
            _assert_equal(store.read(path), value)
            assert not path.exists()
            release.set()
        else:
            _write(store, path, value)
            _assert_equal(store.read(path), value)
        store.flush()
        _assert_equal(store.read(path), value)
        store.clear_clean_cache()
        _assert_equal(store.read(path), value)
        store.close()
        reopened = ArtifactStore(
            max_buffer_bytes=1024 * 1024, max_clean_bytes=1024 * 1024
        )
        try:
            _assert_equal(reopened.read(path), value)
        finally:
            reopened.close()
    finally:
        if release is not None:
            release.set()
        if not store.closed:
            store.close()
    assert store.failures() == {}


def test_preconversion_helpers_validate_and_round_trip() -> None:
    squeezed = _prepare_png_image(np.arange(12, dtype=np.uint8).reshape(3, 4, 1))
    assert squeezed.shape == (3, 4)
    assert squeezed.dtype == np.uint8
    with pytest.raises(ValueError):
        _prepare_png_image(np.zeros((2, 2, 2), dtype=np.uint8))
    frame = np.full((8, 8, 3), 120, dtype=np.uint8)
    jpeg = encode_jpeg(frame)
    assert jpeg.startswith(b"\xff\xd8")
    decoded = decode_jpeg(jpeg)
    assert decoded.shape == (8, 8, 3)
    assert decoded.dtype == np.uint8
    with pytest.raises(ValueError):
        encode_jpeg(frame, quality=0)
    with pytest.raises(ValueError):
        encode_jpeg(frame, quality=True)
    with pytest.raises(TypeError):
        decode_jpeg("not bytes")
    with pytest.raises(ValueError):
        encode_mp4([])
    with pytest.raises(ValueError):
        encode_mp4([frame], fps=0)
    with pytest.raises(ValueError):
        encode_mp4([frame], fps=True)
    pytest.importorskip("imageio_ffmpeg")
    video = encode_mp4(
        [np.zeros((16, 16, 3), dtype=np.uint8), np.ones((16, 16, 3), dtype=np.uint8)],
        fps=1,
    )
    assert video.startswith(b"\x00\x00\x00")
    assert b"ftyp" in video[:64]


@pytest.mark.parametrize(
    "suffix,value",
    [
        (".png", np.zeros((2, 2), dtype=np.float32)),
        (".png", np.zeros((2, 2), dtype=np.int16)),
        (".png", np.zeros((2, 2, 1), dtype=np.uint8)),
        (".png", np.zeros((2, 2, 2), dtype=np.uint8)),
        (".png", np.zeros((0, 2), dtype=np.uint8)),
        (".png", [[0]]),
        (".npy", np.array([object()], dtype=object)),
        (".npz", np.array([object()], dtype=object)),
        (".bin", "text"),
        (".bin", 3),
        (".json", (1, 2)),
        (".json", {1: "key"}),
        (".json", np.array([1])),
        (".json", np.int64(1)),
        (".json", Path("path")),
        (".json", "\ud800"),
        (".jsonl", "bare string"),
        (".jsonl", [{"tuple": (1, 2)}]),
        (".txt", b"bytes"),
        (".txt", 3),
        (".md", "\ud800"),
    ],
)
def test_invalid_values_are_rejected_without_side_effects(
    tmp_path: Path, suffix: str, value: Any
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    path = tmp_path / f"value{suffix}"
    with pytest.raises((TypeError, ValueError)):
        _write(store, path, value)
    assert not path.exists()
    assert store.failures() == {}
    assert not store._inflight  # noqa: SLF001
    assert not store._queue  # noqa: SLF001
    assert store._latest == {}  # noqa: SLF001
    assert store._active_writers == 0  # noqa: SLF001
    store.close()


def test_invalid_json_cycle_is_rejected(tmp_path: Path) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    cycle: dict[str, Any] = {}
    cycle["self"] = cycle
    try:
        with pytest.raises(ValueError, match="circular"):
            _write(store, tmp_path / "cycle.json", cycle)
        with pytest.raises(ValueError, match="circular"):
            _write(store, tmp_path / "cycle.jsonl", [cycle])
    finally:
        store.close()


def test_write_once_rejects_duplicate_pending_and_existing_paths(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024 * 1024, max_clean_bytes=1024 * 1024)
    gate = threading.Event()
    started = threading.Event()
    original = store._commit_value  # noqa: SLF001

    def slow_commit(*args: Any, **kwargs: Any) -> None:
        started.set()
        assert gate.wait(timeout=5)
        original(*args, **kwargs)

    store._commit_value = slow_commit  # noqa: SLF001
    first = tmp_path / "duplicate.bin"
    try:
        _write(store, first, b"first")
        assert started.wait(timeout=5)
        with pytest.raises(FileExistsError):
            _write(store, first, b"second")
    finally:
        gate.set()
        store.flush()
        store.close()
    assert first.read_bytes() == b"first"

    existing = tmp_path / "existing.json"
    existing.write_text('{"old": true}', encoding="utf-8")
    second = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    try:
        with pytest.raises(FileExistsError):
            _write(second, existing, {"new": True})
    finally:
        second.close()
    assert json.loads(existing.read_text(encoding="utf-8")) == {"old": True}


def test_failed_path_cannot_be_reused_and_failures_are_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024 * 1024, max_clean_bytes=1024 * 1024)

    def failing_commit(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store, "_commit_value", failing_commit)
    path = tmp_path / "failed.npy"
    _write(store, path, np.array([1]))
    store.flush()
    store.close()
    assert not path.exists()
    assert store.failures() == {str(path): "OSError: disk full"}
    assert store.exists(path) is False
    with pytest.raises(FileNotFoundError, match="disk full"):
        store.read(path)
    with pytest.raises(FileNotFoundError, match="disk full"):
        store.read_bytes(path)
    with pytest.raises(FileNotFoundError, match="disk full"):
        store.wait(path)
    with pytest.raises(FileExistsError):
        _write(store, path, np.array([2]))


def test_pending_snapshot_reads_are_isolated_and_survive_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024 * 1024, max_clean_bytes=1024 * 1024)
    release = threading.Event()
    started = threading.Event()
    original = store._commit_value  # noqa: SLF001

    def blocked_commit(*args: Any, **kwargs: Any) -> None:
        started.set()
        assert release.wait(timeout=5)
        original(*args, **kwargs)

    monkeypatch.setattr(store, "_commit_value", blocked_commit)
    array = np.array([1.0, 2.0], dtype=np.float32)
    target = tmp_path / "pending.npy"
    try:
        _write(store, target, array)
        array[:] = 99
        loaded = store.read(target)
        np.testing.assert_array_equal(loaded, [1.0, 2.0])
        loaded[:] = -1
        np.testing.assert_array_equal(store.read(target), [1.0, 2.0])
        assert store.exists(target) is True
        assert not target.exists()
    finally:
        release.set()
        store.close()
    assert store.failures() == {}
    np.testing.assert_array_equal(store.read(target), [1.0, 2.0])


def test_read_bytes_returns_pending_bytes_without_disk_and_worker_reuses_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024 * 1024, max_clean_bytes=1024 * 1024)
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    png_codec = store._codecs[".png"]  # noqa: SLF001
    original_encode = png_codec.encode_bytes
    encode_calls = 0

    def counting_encode(snapshot: Any) -> bytes:
        nonlocal encode_calls
        encode_calls += 1
        return original_encode(snapshot)

    monkeypatch.setattr(png_codec, "encode_bytes", counting_encode)
    raw = b"immutable"
    bin_path = tmp_path / "raw.bin"
    image = np.full((2, 2, 3), 7, dtype=np.uint8)
    png_path = tmp_path / "image.png"
    try:
        _write(store, bin_path, raw)
        _write(store, png_path, image)
        assert store.read_bytes(bin_path) is raw
        assert store._latest[bin_path] is not None  # noqa: SLF001
        assert any(entry.path == bin_path for entry in store._queue)  # noqa: SLF001
        assert store.read_bytes(bin_path) is raw
        assert not png_path.exists()
        encoded = store.read_bytes(png_path)
        assert encode_calls == 1
        assert not png_path.exists()
        assert store._latest[png_path].encoded == encoded  # noqa: SLF001
        np.testing.assert_array_equal(imageio.imread(io.BytesIO(encoded)), image)
        release.set()
        store.flush()
        assert png_path.exists()
        assert png_path.read_bytes() == encoded
        assert encode_calls == 1
    finally:
        release.set()
        store.close()
    assert store.failures() == {}
    assert bin_path.read_bytes() == raw
    np.testing.assert_array_equal(store.read(png_path), image)


def test_wait_waits_for_worker_and_reports_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024 * 1024, max_clean_bytes=1024 * 1024)
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    target = tmp_path / "waited.bin"
    results: list[Path] = []
    errors: list[BaseException] = []

    def waiter() -> None:
        try:
            results.append(store.wait(target))
        except BaseException as error:  # pragma: no cover - asserted below
            errors.append(error)

    thread = threading.Thread(target=waiter)
    try:
        _write(store, target, b"data")
        thread.start()
        time.sleep(0.05)
        assert thread.is_alive()
        release.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert errors == []
        assert results == [target]
        assert target.read_bytes() == b"data"
    finally:
        release.set()
        if thread.ident is not None:
            thread.join(timeout=5)
        store.close()

    failing = ArtifactStore(max_buffer_bytes=1024 * 1024, max_clean_bytes=1024 * 1024)
    release = threading.Event()
    original_loop = failing._worker_loop

    def blocked_worker_failure() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(failing, "_worker_loop", blocked_worker_failure)

    def fail_commit(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(failing, "_commit_value", fail_commit)
    failed_path = tmp_path / "failed.bin"
    failure: list[BaseException] = []

    def failing_waiter() -> None:
        try:
            failing.wait(failed_path)
        except BaseException as error:
            failure.append(error)

    thread = threading.Thread(target=failing_waiter)
    try:
        failing.write(failed_path, b"data")
        thread.start()
        time.sleep(0.05)
        assert thread.is_alive()
        release.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert len(failure) == 1
        assert isinstance(failure[0], FileNotFoundError)
        assert "disk full" in str(failure[0])
    finally:
        release.set()
        if thread.ident is not None:
            thread.join(timeout=5)
        failing.close()
    assert not failed_path.exists()
    assert failing.failures() == {str(failed_path): "OSError: disk full"}


def test_read_bytes_returns_pending_bytes_before_failure_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024 * 1024, max_clean_bytes=1024 * 1024)
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    monkeypatch.setattr(
        store,
        "_commit_value",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("boom")),
    )
    target = tmp_path / "image.png"
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    try:
        _write(store, target, image)
        encoded = store.read_bytes(target)
        assert encoded.startswith(b"\x89PNG")
        assert not target.exists()
    finally:
        release.set()
        store.flush()
        store.close()
    assert not target.exists()
    assert store.failures() == {str(target): "OSError: boom"}
    assert store.exists(target) is False
    with pytest.raises(FileNotFoundError, match="boom"):
        store.read_bytes(target)


def test_sync_direct_writes_and_validation_errors_do_not_touch_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=4, max_clean_bytes=4)
    large = tmp_path / "large.bin"
    _write(store, large, b"0123456789")
    assert large.read_bytes() == b"0123456789"
    assert store._worker is None  # noqa: SLF001
    assert not store._queue  # noqa: SLF001

    json_path = tmp_path / "meta.json"
    _write(store, json_path, {"ok": True})
    assert json_path.is_file()
    assert store._worker is None  # noqa: SLF001

    with pytest.raises(TypeError):
        _write(store, tmp_path / "bad.json", {"bad": (1, 2)})
    assert store.failures() == {}

    def failing_publish(temporary: Path, destination: Path, entry: Any) -> None:
        raise OSError("publish failed")

    monkeypatch.setattr(store, "_publish_file", failing_publish)
    failed = tmp_path / "direct.txt"
    with pytest.raises(Exception) as exc_info:
        store.write(failed, "value")
    assert "publish failed" in str(exc_info.value)
    assert not failed.exists()
    assert store.failures() == {str(failed): "OSError: publish failed"}
    with pytest.raises(FileExistsError):
        _write(store, failed, "again")
    store.close()


@pytest.mark.parametrize("link_errno", [errno.EPERM, errno.EACCES])
def test_error_publish_falls_back_without_hardlink_and_never_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_errno: int
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    target = tmp_path / "fallback.bin"
    existing = tmp_path / "existing.bin"
    existing.write_bytes(b"old")

    def unsupported_link(source: Any, destination: Any) -> None:
        raise OSError(link_errno, os.strerror(link_errno))

    monkeypatch.setattr("rpent.session.artifacts.os.link", unsupported_link)
    try:
        with pytest.raises(FileExistsError):
            store.write(existing, b"new")
        assert existing.read_bytes() == b"old"

        store.write(target, b"new")
        store.flush()
        assert target.read_bytes() == b"new"
        assert store.failures() == {}
        assert list(tmp_path.glob(".*.tmp*")) == []
    finally:
        store.close()


def test_close_converts_backpressure_wait_into_direct_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=8, max_dirty_items=1, max_clean_bytes=8)
    first_started = threading.Event()
    first_release = threading.Event()
    second_started = threading.Event()
    second_release = threading.Event()
    waiting = threading.Event()
    second_commits: list[int] = []
    original_commit = store._commit_value  # noqa: SLF001

    def gated_commit(path: Path, entry: Any, codec: Any, value: Any) -> None:
        if path.name == "first.bin":
            first_started.set()
            assert first_release.wait(timeout=5)
        elif path.name == "second.bin":
            assert store.closed is True
            second_commits.append(threading.get_ident())
            second_started.set()
            assert second_release.wait(timeout=5)
        original_commit(path, entry, codec, value)

    monkeypatch.setattr(store, "_commit_value", gated_commit)
    original_has_capacity = store._has_dirty_capacity_locked  # noqa: SLF001

    def observed_has_capacity(size: int) -> bool:
        waiting.set()
        return original_has_capacity(size)

    monkeypatch.setattr(store, "_has_dirty_capacity_locked", observed_has_capacity)
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    _write(store, first, b"12345678")
    assert first_started.wait(timeout=5)
    waiting.clear()

    errors: list[BaseException] = []
    submitter_id: list[int] = []

    def second_writer() -> None:
        submitter_id.append(threading.get_ident())
        try:
            _write(store, second, b"abcdefgh")
        except BaseException as error:  # pragma: no cover - asserted below
            errors.append(error)

    submitter = threading.Thread(target=second_writer)
    close_errors: list[BaseException] = []
    closed = threading.Event()

    def closer() -> None:
        try:
            store.close()
        except BaseException as error:  # pragma: no cover - asserted below
            close_errors.append(error)
        finally:
            closed.set()

    closer_thread = threading.Thread(target=closer)
    try:
        submitter.start()
        assert waiting.wait(timeout=5)
        assert submitter.is_alive()
        closer_thread.start()
        deadline = time.monotonic() + 5
        while not store.closed and time.monotonic() < deadline:
            time.sleep(0.001)
        assert store.closed is True
        assert second_started.wait(timeout=5)
        assert second_commits == submitter_id
        assert not second.exists()
        assert not closed.is_set()
        first_release.set()
        deadline = time.monotonic() + 5
        while store._worker is not None and time.monotonic() < deadline:  # noqa: SLF001
            time.sleep(0.001)
        assert store._worker is None  # noqa: SLF001
        assert not closed.is_set()
        assert not second.exists()
        second_release.set()
        submitter.join(timeout=5)
        assert not submitter.is_alive()
        assert errors == []
        closer_thread.join(timeout=5)
        assert not closer_thread.is_alive()
        assert close_errors == []
        assert store.failures() == {}
        assert store._dirty_count == 0  # noqa: SLF001
        assert store._dirty_bytes == 0  # noqa: SLF001
        assert first.read_bytes() == b"12345678"
        assert second.read_bytes() == b"abcdefgh"
    finally:
        first_release.set()
        second_release.set()
        if submitter.ident is not None:
            submitter.join(timeout=5)
        if closer_thread.ident is not None:
            closer_thread.join(timeout=5)
        if not store.closed:
            store.close()


def test_close_during_lock_off_snapshot_waits_and_writes_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    snapshot_started = threading.Event()
    snapshot_release = threading.Event()
    commit_started = threading.Event()
    commit_release = threading.Event()
    commit_threads: list[int] = []
    original_snapshot = BytesCodec.snapshot

    def gated_snapshot(self: Any, value: Any) -> Any:
        snapshot_started.set()
        assert snapshot_release.wait(timeout=5)
        return original_snapshot(self, value)

    monkeypatch.setattr(BytesCodec, "snapshot", gated_snapshot)
    original_commit = store._commit_value  # noqa: SLF001

    def gated_commit(path: Path, entry: Any, codec: Any, value: Any) -> None:
        commit_threads.append(threading.get_ident())
        commit_started.set()
        assert commit_release.wait(timeout=5)
        original_commit(path, entry, codec, value)

    monkeypatch.setattr(store, "_commit_value", gated_commit)
    target = tmp_path / "late.bin"
    errors: list[BaseException] = []

    def writer() -> None:
        try:
            _write(store, target, b"late")
        except BaseException as error:  # pragma: no cover - asserted below
            errors.append(error)

    writer_thread = threading.Thread(target=writer)
    close_done = threading.Event()
    close_errors: list[BaseException] = []

    def closer() -> None:
        try:
            store.close()
        except BaseException as error:  # pragma: no cover - asserted below
            close_errors.append(error)
        finally:
            close_done.set()

    close_thread = threading.Thread(target=closer)
    try:
        writer_thread.start()
        assert snapshot_started.wait(timeout=5)
        close_thread.start()
        deadline = time.monotonic() + 5
        while not store.closed and time.monotonic() < deadline:
            time.sleep(0.001)
        assert store.closed is True
        assert not close_done.is_set()
        snapshot_release.set()
        assert commit_started.wait(timeout=5)
        assert commit_threads == [writer_thread.ident]
        assert not target.exists()
        assert not close_done.is_set()
        commit_release.set()
        writer_thread.join(timeout=5)
        close_thread.join(timeout=5)
        assert not writer_thread.is_alive()
        assert not close_thread.is_alive()
        assert errors == []
        assert close_errors == []
        assert target.read_bytes() == b"late"
        assert store.failures() == {}
        assert store._worker is None  # noqa: SLF001
        assert store._dirty_count == 0  # noqa: SLF001
        assert store._dirty_bytes == 0  # noqa: SLF001
    finally:
        snapshot_release.set()
        commit_release.set()
        if writer_thread.ident is not None:
            writer_thread.join(timeout=5)
        if close_thread.ident is not None:
            close_thread.join(timeout=5)
        if not store.closed:
            store.close()


def test_backpressure_wake_rechecks_write_once_before_enqueue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=8, max_dirty_items=1, max_clean_bytes=8)
    first_started = threading.Event()
    first_release = threading.Event()
    waiting = threading.Event()
    original_commit = store._commit_value  # noqa: SLF001

    def gated_commit(path: Path, entry: Any, codec: Any, value: Any) -> None:
        if path.name == "first.bin":
            first_started.set()
            assert first_release.wait(timeout=5)
        original_commit(path, entry, codec, value)

    monkeypatch.setattr(store, "_commit_value", gated_commit)
    original_has_capacity = store._has_dirty_capacity_locked  # noqa: SLF001

    def observed_has_capacity(size: int) -> bool:
        waiting.set()
        return original_has_capacity(size)

    monkeypatch.setattr(store, "_has_dirty_capacity_locked", observed_has_capacity)
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    _write(store, first, b"12345678")
    assert first_started.wait(timeout=5)
    waiting.clear()
    errors: list[BaseException] = []

    def writer() -> None:
        try:
            _write(store, second, b"abcdefgh")
        except BaseException as error:
            errors.append(error)

    submitter = threading.Thread(target=writer)
    try:
        submitter.start()
        assert waiting.wait(timeout=5)
        second.write_bytes(b"external")
        first_release.set()
        submitter.join(timeout=5)
        assert not submitter.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], FileExistsError)
        assert second.read_bytes() == b"external"
        store.flush()
        assert store.failures() == {}
        assert store._worker is None  # noqa: SLF001
    finally:
        first_release.set()
        if submitter.ident is not None:
            submitter.join(timeout=5)
        if not store.closed:
            store.close()


def test_npz_avoids_allow_pickle_keyword_for_numpy_before_2_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.session import artifacts as artifacts_module

    original = np.savez_compressed

    def savez_compressed(file: Any, *args: Any, **kwargs: Any) -> Any:
        assert "allow_pickle" not in kwargs
        return original(file, *args, **kwargs)

    monkeypatch.setattr(artifacts_module.np, "savez_compressed", savez_compressed)
    value = np.array([[1, 2], [3, 4]], dtype=np.int32)
    store = ArtifactStore(max_buffer_bytes=0, max_clean_bytes=0)
    path = tmp_path / "array.npz"
    try:
        store.write(path, value)
        assert np.array_equal(store.read(path), value)
        encoded = store._codecs[".npz"].encode_bytes(value)  # noqa: SLF001
        with np.load(io.BytesIO(encoded), allow_pickle=False) as archive:
            assert archive.files == ["array"]
            assert np.array_equal(archive["array"], value)
    finally:
        store.close()


def test_thread_start_failure_rolls_back_queue_and_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=4, max_dirty_items=1, max_clean_bytes=4)

    def failing_start(self: Any) -> None:
        raise RuntimeError("cannot start")

    monkeypatch.setattr(threading.Thread, "start", failing_start)
    target = tmp_path / "target.bin"
    with pytest.raises(RuntimeError, match="cannot start"):
        _write(store, target, b"1234")
    assert not store._queue  # noqa: SLF001
    assert not store._inflight  # noqa: SLF001
    assert store._latest == {}  # noqa: SLF001
    assert not store._dirty_entries  # noqa: SLF001
    assert store._dirty_count == 0  # noqa: SLF001
    assert store._dirty_bytes == 0  # noqa: SLF001
    assert store._active_writers == 0  # noqa: SLF001
    assert store._worker is None  # noqa: SLF001
    assert store.failures() == {}
    assert not target.exists()
    monkeypatch.undo()
    _write(store, target, b"1234")
    store.flush()
    assert target.read_bytes() == b"1234"
    assert store.failures() == {}
    store.close()


def test_constructor_bounds_and_read_bytes_suffix_validation(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="max_buffer_bytes"):
        ArtifactStore(max_buffer_bytes=-1)
    with pytest.raises(ValueError, match="max_dirty_items"):
        ArtifactStore(max_buffer_bytes=1, max_dirty_items=0)
    with pytest.raises(ValueError, match="max_clean_bytes"):
        ArtifactStore(max_buffer_bytes=1, max_clean_bytes=-1)
    with pytest.raises(ValueError, match="max_clean_bytes"):
        ArtifactStore(max_buffer_bytes=1, max_clean_bytes=2)
    store = ArtifactStore(max_buffer_bytes=16, max_clean_bytes=16)
    try:
        with pytest.raises(ValueError, match="unsupported artifact suffix"):
            store.read_bytes(tmp_path / "video.xyz")
        with pytest.raises(ValueError, match="unsupported artifact suffix"):
            store.read(tmp_path / "video.xyz")
    finally:
        store.close()


def test_close_is_idempotent_and_post_close_writes_are_synchronous(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    target = tmp_path / "before.bin"
    _write(store, target, b"before")
    store.close()
    store.close()
    assert store.closed is True
    assert store._worker is None  # noqa: SLF001
    after = tmp_path / "after.bin"
    _write(store, after, bytearray(b"after"))
    assert after.read_bytes() == b"after"
    assert store._worker is None  # noqa: SLF001
    assert store.failures() == {}


def test_worker_is_lazy_restarts_after_idle_and_holds_until_drained(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    try:
        assert store._worker is None  # noqa: SLF001
        first = tmp_path / "first.bin"
        _write(store, first, b"1")
        store.flush()
        assert store._worker is None  # noqa: SLF001
        second = tmp_path / "second.bin"
        _write(store, second, b"2")
        store.flush()
        assert second.read_bytes() == b"2"
        assert store._worker is None  # noqa: SLF001
    finally:
        store.close()


def test_reset_active_state_clears_clean_cache_and_archives_failures(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    cached = tmp_path / "cached.bin"
    failed = tmp_path / "failed.bin"
    try:
        _write(store, cached, b"cached")
        store.flush()
        assert cached in store._clean_cache  # noqa: SLF001
        store.record_failure(failed, OSError("prep"))
        assert store.failures() == {str(failed): "OSError: prep"}
        store.reset_active_state()
        assert store._clean_cache == {}  # noqa: SLF001
        assert store._clean_bytes == 0  # noqa: SLF001
        assert store.exists(failed) is False
        failures = store.failures()
        assert str(failed) not in failures
        archived = [
            (key, error)
            for key, error in failures.items()
            if key.startswith(f"{failed}#attempt")
        ]
        assert len(archived) == 1
        assert archived[0][1] == "OSError: prep"
        assert cached.read_bytes() == b"cached"
    finally:
        store.close()


def test_discard_cancels_queued_without_promotion_and_waits_for_inflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    target = tmp_path / "discarded.bin"
    try:
        _write(store, target, b"data")
        assert store._latest[target] is not None  # noqa: SLF001
        assert any(entry.path == target for entry in store._queue)  # noqa: SLF001
        assert store.discard(target) is True
        assert target not in store._latest  # noqa: SLF001
        assert target not in store._clean_cache  # noqa: SLF001
        assert not store._queue  # noqa: SLF001
        assert store._dirty_count == 0  # noqa: SLF001
        assert store._dirty_bytes == 0  # noqa: SLF001
        assert not target.exists()
        with pytest.raises(FileNotFoundError):
            store.read(target)
    finally:
        release.set()
        store.close()
    assert store._clean_cache == {}  # noqa: SLF001

    writing_store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    started = threading.Event()
    gate = threading.Event()
    original_commit = writing_store._commit_value  # noqa: SLF001

    def gated_commit(path: Path, entry: Any, codec: Any, value: Any) -> None:
        started.set()
        assert gate.wait(timeout=5)
        original_commit(path, entry, codec, value)

    monkeypatch.setattr(writing_store, "_commit_value", gated_commit)
    writing_target = tmp_path / "writing-discard.bin"
    errors: list[BaseException] = []
    discarded: list[bool] = []
    try:
        _write(writing_store, writing_target, b"value")
        assert started.wait(timeout=5)

        def discarder() -> None:
            try:
                discarded.append(writing_store.discard(writing_target))
            except BaseException as error:  # pragma: no cover - asserted below
                errors.append(error)

        thread = threading.Thread(target=discarder)
        thread.start()
        time.sleep(0.05)
        assert thread.is_alive()
        gate.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert errors == []
        assert discarded == [True]
        assert writing_target.exists()
        assert writing_target not in writing_store._clean_cache  # noqa: SLF001
        assert not writing_store._inflight  # noqa: SLF001
    finally:
        gate.set()
        writing_store.close()


def test_record_failure_settles_inflight_before_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    started = threading.Event()
    gate = threading.Event()
    original_commit = store._commit_value  # noqa: SLF001

    def gated_commit(path: Path, entry: Any, codec: Any, value: Any) -> None:
        started.set()
        assert gate.wait(timeout=5)
        original_commit(path, entry, codec, value)

    monkeypatch.setattr(store, "_commit_value", gated_commit)
    target = tmp_path / "recovered.bin"
    errors: list[BaseException] = []

    def recorder() -> None:
        try:
            store.record_failure(target, OSError("prep"))
        except BaseException as error:  # pragma: no cover - asserted below
            errors.append(error)

    try:
        _write(store, target, b"value")
        assert started.wait(timeout=5)
        thread = threading.Thread(target=recorder)
        thread.start()
        time.sleep(0.05)
        assert thread.is_alive()
        gate.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert errors == []
        assert target.read_bytes() == b"value"
        assert store.exists(target) is False
        assert store.failures() == {str(target): "OSError: prep"}
        with pytest.raises(FileNotFoundError, match="prep"):
            store.read(target)
    finally:
        gate.set()
        store.close()


@pytest.mark.parametrize("link_errno", [errno.EPERM, errno.EACCES])
def test_archive_falls_back_to_copy_when_hardlinks_are_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_errno: int
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    canonical = tmp_path / "data.bin"
    archive_dir = tmp_path / "archive"
    original_link = os.link

    def selective_link(source: Any, destination: Any) -> None:
        if Path(destination).parent == archive_dir and Path(source) == canonical:
            raise OSError(link_errno, "hardlink denied")
        original_link(source, destination)

    try:
        _write(store, canonical, b"old")
        store.flush()
        monkeypatch.setattr("rpent.session.artifacts.os.link", selective_link)
        store.write(
            canonical,
            b"new",
            on_conflict="archive",
            archive_dir=archive_dir,
        )
        store.flush()
        assert canonical.read_bytes() == b"new"
        archived = archive_dir / "data.rev0001.bin"
        assert archived.read_bytes() == b"old"
        assert list(archive_dir.glob(".*.tmp*")) == []
        assert store.failures() == {}
    finally:
        store.close()


def test_publish_time_file_exists_does_not_poison_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    sync_path = tmp_path / "existing.txt"
    codec = sync_store._codecs[".txt"]  # noqa: SLF001
    original_write = codec.write_file

    def racing_write(temporary: Any, snapshot: Any) -> None:
        sync_path.write_text("original", encoding="utf-8")
        original_write(temporary, snapshot)

    monkeypatch.setattr(codec, "write_file", racing_write)
    try:
        with pytest.raises(Exception) as exc_info:
            sync_store.write(sync_path, "new")
        assert isinstance(exc_info.value.__cause__, FileExistsError)
        assert sync_path.read_text(encoding="utf-8") == "original"
        assert sync_store.exists(sync_path) is True
        assert sync_store.failures() == {}
        assert sync_store.read(sync_path) == "original"
    finally:
        sync_store.close()

    async_store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    async_path = tmp_path / "existing.bin"
    original_commit = async_store._commit_value  # noqa: SLF001

    def racing_commit(path: Path, entry: Any, codec_arg: Any, value: Any) -> None:
        async_path.write_bytes(b"existing")
        original_commit(path, entry, codec_arg, value)

    monkeypatch.setattr(async_store, "_commit_value", racing_commit)
    try:
        async_store.write(async_path, b"new")
        async_store.flush()
        assert async_path.read_bytes() == b"existing"
        assert async_store.exists(async_path) is True
        assert async_store.read_bytes(async_path) == b"existing"
        assert async_store.read(async_path) == b"existing"
        failures = async_store.failures()
        assert str(async_path) not in failures
        assert len(failures) == 1
        key, error = next(iter(failures.items()))
        assert key.startswith(f"{async_path}#conflict")
        assert error.startswith("FileExistsError:")
    finally:
        async_store.close()


def test_cold_read_cache_returns_isolated_clone(tmp_path: Path) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    try:
        path = tmp_path / "array.npy"
        original = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        _write(store, path, original)
        store.flush()
        store.clear_clean_cache()
        cold = store.read(path)
        cold[:] = 999
        np.testing.assert_array_equal(store.read(path), original)
        np.testing.assert_array_equal(np.load(path), original)
    finally:
        store.close()


def test_direct_archive_write_waits_for_queued_same_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    canonical = tmp_path / "data.bin"
    archive_dir = tmp_path / "archive"
    errors: list[BaseException] = []
    thread: threading.Thread | None = None

    def write_direct() -> None:
        try:
            store.write(
                canonical,
                b"second",
                on_conflict="archive",
                archive_dir=archive_dir,
                background=False,
            )
        except BaseException as error:  # pragma: no cover - asserted below
            errors.append(error)

    try:
        store.write(
            canonical,
            b"first",
            on_conflict="archive",
            archive_dir=archive_dir,
        )
        thread = threading.Thread(target=write_direct)
        thread.start()
        time.sleep(0.05)
        assert thread.is_alive()
        release.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert errors == []
        assert canonical.read_bytes() == b"second"
        assert (archive_dir / "data.rev0001.bin").read_bytes() == b"first"
        assert store.read(canonical) == b"second"
        assert store.failures() == {}
    finally:
        release.set()
        if thread is not None:
            thread.join(timeout=5)
        store.close()


def test_async_archive_write_waits_for_inflight_direct_same_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    direct_started = threading.Event()
    release_direct = threading.Event()
    original_lock_for = store._commit_lock_for

    def gated_lock_for(path: Path) -> threading.Lock:
        if (
            threading.current_thread().name == "direct-writer"
            and not direct_started.is_set()
        ):
            direct_started.set()
            assert release_direct.wait(timeout=5)
        return original_lock_for(path)

    monkeypatch.setattr(store, "_commit_lock_for", gated_lock_for)
    canonical = tmp_path / "data.bin"
    archive_dir = tmp_path / "archive"
    errors: list[BaseException] = []

    def write_direct() -> None:
        try:
            store.write(
                canonical,
                b"v1",
                on_conflict="archive",
                archive_dir=archive_dir,
                background=False,
            )
        except BaseException as error:  # pragma: no cover - asserted below
            errors.append(error)

    def write_async() -> None:
        try:
            store.write(
                canonical,
                b"v2",
                on_conflict="archive",
                archive_dir=archive_dir,
            )
        except BaseException as error:  # pragma: no cover - asserted below
            errors.append(error)

    direct_thread = threading.Thread(target=write_direct, name="direct-writer")
    async_thread: threading.Thread | None = None
    try:
        direct_thread.start()
        assert direct_started.wait(timeout=5)
        async_thread = threading.Thread(target=write_async)
        async_thread.start()
        time.sleep(0.05)
        assert async_thread.is_alive()
        release_direct.set()
        direct_thread.join(timeout=5)
        async_thread.join(timeout=5)
        assert not direct_thread.is_alive()
        assert not async_thread.is_alive()
        assert errors == []
        store.flush()
        assert canonical.read_bytes() == b"v2"
        assert (archive_dir / "data.rev0001.bin").read_bytes() == b"v1"
        assert store.read(canonical) == b"v2"
        assert store.failures() == {}
    finally:
        release_direct.set()
        direct_thread.join(timeout=5)
        if async_thread is not None:
            async_thread.join(timeout=5)
        store.close()


def test_record_failure_waits_for_concurrent_inflight_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    target = tmp_path / "data.bin"
    failure_started = threading.Event()
    proceed_failure = threading.Event()
    commit_started = threading.Event()
    release_commit = threading.Event()
    original_commit = store._commit_value

    class BlockingError(Exception):
        def __str__(self) -> str:
            failure_started.set()
            assert proceed_failure.wait(timeout=5)
            return "preparation failed"

    def gated_commit(*args: Any, **kwargs: Any) -> None:
        commit_started.set()
        assert release_commit.wait(timeout=5)
        original_commit(*args, **kwargs)

    monkeypatch.setattr(store, "_commit_value", gated_commit)
    failure_errors: list[BaseException] = []
    write_errors: list[BaseException] = []

    def record() -> None:
        try:
            store.record_failure(target, BlockingError("preparation failed"))
        except BaseException as error:  # pragma: no cover - asserted below
            failure_errors.append(error)

    def write() -> None:
        try:
            store.write(target, b"value")
        except BaseException as error:  # pragma: no cover - asserted below
            write_errors.append(error)

    failure_thread = threading.Thread(target=record)
    write_thread = threading.Thread(target=write)
    try:
        failure_thread.start()
        assert failure_started.wait(timeout=5)
        write_thread.start()
        assert commit_started.wait(timeout=5)
        proceed_failure.set()
        time.sleep(0.05)
        release_commit.set()
        failure_thread.join(timeout=5)
        write_thread.join(timeout=5)
        assert not failure_thread.is_alive()
        assert not write_thread.is_alive()
        assert failure_errors == []
        assert write_errors == []
        assert target in store._active_failures  # noqa: SLF001
        assert target not in store._clean_cache  # noqa: SLF001
        assert str(target) in store.failures()
    finally:
        proceed_failure.set()
        release_commit.set()
        failure_thread.join(timeout=5)
        write_thread.join(timeout=5)
        store.close()


def test_clean_cache_invalidates_when_disk_file_disappears_or_changes(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    try:
        image_path = tmp_path / "frame.png"
        bin_path = tmp_path / "payload.bin"
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        _write(store, image_path, image)
        _write(store, bin_path, b"payload")
        store.flush()
        assert image_path in store._clean_cache  # noqa: SLF001
        assert bin_path in store._clean_cache  # noqa: SLF001

        image_path.unlink()
        bin_path.unlink()
        with pytest.raises(FileNotFoundError):
            store.read(image_path)
        assert image_path not in store._clean_cache  # noqa: SLF001
        with pytest.raises(FileNotFoundError):
            store.read_bytes(image_path)
        with pytest.raises(FileNotFoundError):
            store.read_bytes(bin_path)
        assert bin_path not in store._clean_cache  # noqa: SLF001

        _write(store, image_path, image)
        store.flush()
        assert image_path in store._clean_cache  # noqa: SLF001
        replacement = np.full((2, 2, 3), 255, dtype=np.uint8)
        replacement_path = tmp_path / "replacement.png"
        imageio.imwrite(replacement_path, replacement, format="PNG")
        os.replace(replacement_path, image_path)
        np.testing.assert_array_equal(store.read(image_path), replacement)
        encoded = store.read_bytes(image_path)
        np.testing.assert_array_equal(imageio.imread(io.BytesIO(encoded)), replacement)
    finally:
        store.close()


def test_clean_lru_respects_caps_epoch_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=16, max_clean_bytes=8)
    try:
        first = tmp_path / "first.bin"
        second = tmp_path / "second.bin"
        _write(store, first, b"12345678")
        _write(store, second, b"abcdefgh")
        store.flush()
        assert list(store._clean_cache) == [second]  # noqa: SLF001
        assert store._clean_bytes == 8  # noqa: SLF001
        assert store.read(first) == b"12345678"
        assert list(store._clean_cache) == [first]  # noqa: SLF001
        assert store._clean_bytes == 8  # noqa: SLF001

        store.clear_clean_cache()
        assert store._clean_cache == {}  # noqa: SLF001
        assert store._clean_bytes == 0  # noqa: SLF001
        codec = store._codecs[".bin"]  # noqa: SLF001
        original_decode = codec.decode_file
        decode_started = threading.Event()
        decode_release = threading.Event()

        def gated_decode(path: Path) -> Any:
            value = original_decode(path)
            decode_started.set()
            assert decode_release.wait(timeout=5)
            return value

        monkeypatch.setattr(codec, "decode_file", gated_decode)
        results: list[Any] = []
        errors: list[BaseException] = []

        def reader() -> None:
            try:
                results.append(store.read(first))
            except BaseException as error:  # pragma: no cover - asserted below
                errors.append(error)

        thread = threading.Thread(target=reader)
        thread.start()
        assert decode_started.wait(timeout=5)
        store.discard(first)
        decode_release.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert errors == []
        assert results == [b"12345678"]
        assert first not in store._clean_cache  # noqa: SLF001
        assert store._clean_bytes == 0  # noqa: SLF001
    finally:
        store.close()

    cached = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    try:
        path = tmp_path / "cached.bin"
        _write(cached, path, b"cached")
        cached.flush()
        assert path in cached._clean_cache  # noqa: SLF001
    finally:
        cached.close()
    assert cached._clean_cache == {}  # noqa: SLF001
    assert cached._clean_bytes == 0  # noqa: SLF001
    assert cached.read(path) == b"cached"
    assert path not in cached._clean_cache  # noqa: SLF001


def test_archive_fifo_keeps_both_queued_versions_and_skips_existing_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    canonical = tmp_path / "data.bin"
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    (archive_dir / "data.rev0001.bin").write_bytes(b"keep")
    try:
        store.write(canonical, b"first", on_conflict="archive", archive_dir=archive_dir)
        assert any(entry.path == canonical for entry in store._queue)  # noqa: SLF001
        assert store._latest[canonical] is not None  # noqa: SLF001
        assert not store._inflight  # noqa: SLF001
        store.write(
            canonical, b"second", on_conflict="archive", archive_dir=archive_dir
        )
        assert len(store._queue) == 2  # noqa: SLF001
        release.set()
        store.flush()
        assert canonical.read_bytes() == b"second"
        assert (archive_dir / "data.rev0001.bin").read_bytes() == b"keep"
        assert (archive_dir / "data.rev0002.bin").read_bytes() == b"first"
        assert not store._inflight  # noqa: SLF001
        assert not store._queue  # noqa: SLF001
        assert store._latest == {}  # noqa: SLF001
        assert store._dirty_count == 0  # noqa: SLF001
        assert store._dirty_bytes == 0  # noqa: SLF001
        assert store.failures() == {}
    finally:
        release.set()
        store.close()


def test_archive_fifo_keeps_existing_canonical_as_rev0001(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    canonical = tmp_path / "data.bin"
    archive_dir = tmp_path / "archive"
    canonical.write_bytes(b"v0")
    try:
        store.write(canonical, b"v1", on_conflict="archive", archive_dir=archive_dir)
        store.write(canonical, b"v2", on_conflict="archive", archive_dir=archive_dir)
        assert len(store._queue) == 2  # noqa: SLF001
        release.set()
        store.flush()
        assert canonical.read_bytes() == b"v2"
        assert (archive_dir / "data.rev0001.bin").read_bytes() == b"v0"
        assert (archive_dir / "data.rev0002.bin").read_bytes() == b"v1"
        assert store.failures() == {}
    finally:
        release.set()
        store.close()


def test_register_codec_requires_paired_handlers_and_round_trips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    try:
        with pytest.raises(ValueError, match="encode and decode"):
            store.register_codec(".bad", encode=lambda value: b"x")
        with pytest.raises(ValueError, match="write and read"):
            store.register_codec(".bad", read=lambda path: path.read_bytes())
        with pytest.raises(ValueError, match="specify exactly one"):
            store.register_codec(
                ".bad",
                encode=lambda value: b"x",
                decode=lambda data: data,
                write=lambda path, value: None,
                read=lambda path: path.read_bytes(),
            )
        with pytest.raises(TypeError, match="LosslessCodec"):
            store.register_codec(".bad", codec=object())
        with pytest.raises(ValueError, match="requires"):
            store.register_codec(".bad")
        store.register_codec(".raw", codec=BytesCodec())
        assert store.is_supported_suffix(".raw")
        assert store.is_supported_suffix("RAW")
        calls: list[Any] = []

        def encode(value: Any) -> bytes:
            calls.append(value)
            return json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")

        store.register_codec(
            "meta",
            encode=encode,
            decode=lambda data: json.loads(data.decode("utf-8")),
        )
        assert store.is_supported_suffix(".meta")
        meta = tmp_path / "item.meta"
        store.write(meta, {"nested": [1, 2]})
        assert store.read_bytes(meta) == b'{"nested": [1, 2]}'
        assert store.read(meta) == {"nested": [1, 2]}
        assert calls == [{"nested": [1, 2]}]
        release.set()
        store.flush()
        assert meta.is_file()
        assert calls == [{"nested": [1, 2]}]

        store.register_codec(
            ".pair",
            write=lambda path, value: path.write_text(
                json.dumps(value, ensure_ascii=False), encoding="utf-8"
            ),
            read=lambda path: json.loads(path.read_text(encoding="utf-8")),
        )
        pair = tmp_path / "pair.pair"
        store.write(pair, {"k": "a", "v": "1"})
        assert store.wait(pair) == pair
        assert store.read(pair) == {"k": "a", "v": "1"}
        store.clear_clean_cache()
        assert store.read(pair) == {"k": "a", "v": "1"}
        assert json.loads(pair.read_text(encoding="utf-8")) == {"k": "a", "v": "1"}
    finally:
        release.set()
        store.close()


def test_registered_write_read_codec_pending_bytes_keep_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(max_buffer_bytes=1024, max_clean_bytes=1024)
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    seen_suffixes: list[str] = []

    def write(path: Path, value: Any) -> None:
        seen_suffixes.append(path.suffix)
        path.write_text(str(value), encoding="utf-8")

    def read(path: Path) -> Any:
        return path.read_text(encoding="utf-8")

    try:
        store.register_codec(".suffix", write=write, read=read)
        target = tmp_path / "item.suffix"
        store.write(target, "payload")
        assert store.read_bytes(target) == b"payload"
        assert seen_suffixes == [".suffix"]
    finally:
        release.set()
        store.close()


def test_encoded_cache_respects_dirty_and_clean_buffer_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    snapshot_size = int(image.nbytes)
    store = ArtifactStore(
        max_buffer_bytes=snapshot_size,
        max_clean_bytes=snapshot_size,
    )
    release = threading.Event()
    original_loop = store._worker_loop

    def blocked_worker() -> None:
        assert release.wait(timeout=5)
        original_loop()

    monkeypatch.setattr(store, "_worker_loop", blocked_worker)
    target = tmp_path / "bounded.png"
    try:
        _write(store, target, image)
        assert store._dirty_bytes == snapshot_size  # noqa: SLF001
        encoded = store.read_bytes(target)
        assert encoded.startswith(b"\x89PNG")
        entry = store._latest[target]  # noqa: SLF001
        assert entry.encoded is None
        assert store._dirty_bytes == snapshot_size  # noqa: SLF001
        release.set()
        store.flush()
        assert store._clean_bytes == snapshot_size  # noqa: SLF001
        assert target.read_bytes() == encoded
        assert store.read_bytes(target) == encoded
        assert store._dirty_bytes + store._clean_bytes <= snapshot_size  # noqa: SLF001
    finally:
        release.set()
        store.close()


def test_env_state_end_planner_task_collects_drained_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.planner.base import PlannerResult
    from rpent.session.planner_capture import end_planner_task

    state = EnvState(tmp_path)
    state.start_task(instruction="test", config=Payload("rpent.task_config", {}))
    monkeypatch.setattr(
        state._artifacts,
        "_commit_value",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    assert state.save(
        "missing.png", np.zeros((2, 2, 3), dtype=np.uint8), step=None
    ) == ("missing.png")
    original_stats = {"tool_calls": 3}
    result = PlannerResult(stats=original_stats)
    end_planner_task(
        state,
        result,
        finish_result=None,
        environment_success=False,
        exception=None,
    )
    assert original_stats == {"tool_calls": 3}
    task_json = json.loads((state.trajectory_dir / "task.json").read_text())
    assert task_json["task"]["result"]["data"]["stats"]["artifact_write_failures"] == {
        str(tmp_path / "missing.png"): "OSError: disk full"
    }
