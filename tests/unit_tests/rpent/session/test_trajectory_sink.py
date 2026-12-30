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

"""Offline unit tests for bounded background trajectory artifact writes."""

from __future__ import annotations

import gc
import json
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest

import rpent.session.trajectory_sink as sink_mod
from rpent.session import EnvState, Payload
from rpent.session.trajectory_sink import TrajectorySink


def test_sink_writes_snapshots_atomically_for_npy_and_bin(tmp_path: Path) -> None:
    sink = TrajectorySink()
    array = np.arange(12, dtype=np.int32).reshape(3, 4)
    npy_dest = tmp_path / "artifacts" / "arr.npy"
    bin_dest = tmp_path / "artifacts" / "raw.bin"

    sink.enqueue(npy_dest, array)
    sink.enqueue(bin_dest, b"payload-bytes")
    # Mutate caller array after enqueue; snapshot must preserve original data.
    array[:] = -1

    assert sink.wait(npy_dest) is None
    assert sink.wait(bin_dest) is None
    sink.close()
    sink.close()  # idempotent

    expected = np.arange(12, dtype=np.int32).reshape(3, 4)
    np.testing.assert_array_equal(np.load(npy_dest, allow_pickle=False), expected)
    assert bin_dest.read_bytes() == b"payload-bytes"
    assert not list(tmp_path.rglob(".*.tmp*"))


def test_sink_backpressure_falls_back_to_sync_write(tmp_path: Path) -> None:
    sink = TrajectorySink(max_bytes=8)
    big_bytes = b"0123456789abcdef"
    dest = tmp_path / "artifacts" / "big.bin"

    sink.enqueue(dest, big_bytes)
    # Sync fallback completes before enqueue returns.
    assert dest.read_bytes() == big_bytes
    assert sink.wait(dest) is None
    sink.close()


def test_sink_records_failure_in_ledger_and_unblocks_waiters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    dest = tmp_path / "artifacts" / "bad.bin"

    def fail_write(path: Path, value: np.ndarray | bytes) -> None:
        del path, value
        started.set()
        assert release.wait(5)
        raise OSError("disk full")

    monkeypatch.setattr(
        "rpent.session.trajectory_sink._write_atomic",
        fail_write,
    )
    sink = TrajectorySink()
    sink.enqueue(dest, b"data")
    assert started.wait(5)
    release.set()

    error = sink.wait(dest)
    assert error is not None
    assert "OSError: disk full" in error
    sink.wait_all()
    sink.close()


def test_sink_rejects_invalid_max_bytes_and_payload_type(tmp_path: Path) -> None:
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="max_bytes"):
            TrajectorySink(max_bytes=bad)
    sink = TrajectorySink()
    with pytest.raises(TypeError, match="numpy arrays or bytes"):
        sink.enqueue(tmp_path / "x.bin", "not-bytes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="object arrays"):
        sink.enqueue(
            tmp_path / "x.npy",
            np.array([object()], dtype=object),
        )
    assert not (tmp_path / "x.npy").exists()
    sink.close()


def test_env_state_marks_failed_async_trajectory_artifact_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = EnvState(tmp_path)
    state.start_task(
        instruction="test",
        config=Payload(
            format="rpent.task_config",
            format_version="1",
            data={},
            completeness="complete",
        ),
    )

    def fail_write(path: Path, value: np.ndarray | bytes) -> None:
        del value
        if path.name == "fail.npy":
            raise OSError("no space left")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.array([1, 2, 3]), allow_pickle=False)

    monkeypatch.setattr(
        "rpent.session.trajectory_sink._write_atomic",
        fail_write,
    )
    bad_ref = state.save_trajectory_artifact(
        np.array([4, 5, 6], dtype=np.int32), name="fail.npy"
    )
    state.register_observation(
        payload=Payload(
            format="rpent.obs",
            format_version="1",
            data={"frame": bad_ref},
            completeness="complete",
        )
    )
    obs_id = next(iter(state._observations))
    tool_id = state.register_tool_call(
        planner_id=None,
        name="move",
        arguments=Payload(
            format="rpent.args",
            format_version="1",
            data={"array": bad_ref},
            completeness="complete",
        ),
    )
    state.register_action(
        tool_call_id=tool_id,
        source="direct",
        action=Payload(
            format="rpent.action",
            format_version="1",
            data={"x": 1},
            completeness="complete",
        ),
        before_observation_id=obs_id,
        after_observation_id=None,
    )
    state.end_task(status="completed", stop_reason="done")

    root = state.save_planner_trajectory()
    state.close_trajectory_sink()
    state.close_trajectory_sink()  # idempotent

    action_row = json.loads((root / "actions.jsonl").read_text().strip())
    obs_payload = action_row["before_observation"]["payload"]
    assert obs_payload["completeness"] == "partial"
    assert obs_payload["data"]["frame"] is None
    assert obs_payload["missing"]["/frame"]["reason"] == "capture_failed"
    assert "OSError: no space left" in obs_payload["missing"]["/frame"]["detail"]


def test_save_planner_trajectory_handles_duplicate_failing_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = EnvState(tmp_path)
    state.start_task(
        instruction="dup_fail",
        config=Payload(
            format="rpent.task_config",
            format_version="1",
            data={},
            completeness="complete",
        ),
    )

    def fail_write(path: Path, value: np.ndarray | bytes) -> None:
        if path.suffix == ".bin":
            raise OSError("disk full")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ok")

    monkeypatch.setattr("rpent.session.trajectory_sink._write_atomic", fail_write)
    blob = b"identical-failing-bytes"
    state.register_observation(
        payload=Payload(
            format="rpent.obs",
            format_version="1",
            data={"first": blob, "second": blob},
            completeness="complete",
        )
    )
    obs_id = next(iter(state._observations))
    tool_id = state.register_tool_call(
        planner_id=None,
        name="noop",
        arguments=Payload(
            format="rpent.args",
            format_version="1",
            data={},
            completeness="complete",
        ),
    )
    state.register_action(
        tool_call_id=tool_id,
        source="direct",
        action=Payload(
            format="rpent.action",
            format_version="1",
            data={},
            completeness="complete",
        ),
        before_observation_id=obs_id,
        after_observation_id=None,
    )
    state.end_task(status="completed", stop_reason="done")

    root = state.save_planner_trajectory()
    state.close_trajectory_sink()

    action_row = json.loads((root / "actions.jsonl").read_text().strip())
    obs_payload = action_row["before_observation"]["payload"]
    assert obs_payload["completeness"] == "partial"
    assert obs_payload["data"]["first"] is None
    assert obs_payload["data"]["second"] is None
    assert obs_payload["missing"]["/first"]["reason"] == "capture_failed"
    assert obs_payload["missing"]["/second"]["reason"] == "capture_failed"


def test_sink_flush_allows_subsequent_async_enqueue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer_threads: list[int] = []

    def record_write(path: Path, value: np.ndarray | bytes) -> None:
        writer_threads.append(threading.get_ident())
        path.parent.mkdir(parents=True, exist_ok=True)
        assert isinstance(value, bytes)
        path.write_bytes(value)

    monkeypatch.setattr("rpent.session.trajectory_sink._write_atomic", record_write)
    caller_tid = threading.get_ident()
    sink = TrajectorySink()

    first = tmp_path / "artifacts" / "first.bin"
    sink.enqueue(first, b"one")
    sink.flush()
    assert first.read_bytes() == b"one"
    assert sink._closed is False

    second = tmp_path / "artifacts" / "second.bin"
    sink.enqueue(second, b"two")
    assert sink.wait(second) is None
    assert second.read_bytes() == b"two"
    assert all(tid != caller_tid for tid in writer_threads)
    sink.close()


def test_sink_close_waits_for_inflight_sync_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_started = threading.Event()
    release_sync = threading.Event()
    sync_finished = threading.Event()
    close_finished = threading.Event()

    def slow_write(path: Path, value: np.ndarray | bytes) -> None:
        sync_started.set()
        assert release_sync.wait(5.0)
        path.parent.mkdir(parents=True, exist_ok=True)
        assert isinstance(value, bytes)
        path.write_bytes(value)
        sync_finished.set()

    monkeypatch.setattr("rpent.session.trajectory_sink._write_atomic", slow_write)
    sink = TrajectorySink(max_bytes=4)
    dest = tmp_path / "artifacts" / "sync.bin"

    enqueuer = threading.Thread(target=sink.enqueue, args=(dest, b"12345678"))
    enqueuer.start()
    assert sync_started.wait(5.0)

    closer = threading.Thread(
        target=lambda: (sink.close(), close_finished.set()),
    )
    closer.start()
    # close() must stay blocked while sync fallback is still in flight.
    assert not close_finished.wait(0.05)

    release_sync.set()
    enqueuer.join(timeout=5.0)
    closer.join(timeout=5.0)
    assert sync_finished.is_set()
    assert close_finished.is_set()
    assert dest.read_bytes() == b"12345678"


def test_sink_concurrent_flush_and_enqueue(tmp_path: Path) -> None:
    sink = TrajectorySink()
    paths = [tmp_path / "artifacts" / f"item_{i}.bin" for i in range(40)]
    errors: list[BaseException] = []

    def producer() -> None:
        try:
            for i, path in enumerate(paths):
                sink.enqueue(path, f"v{i}".encode())
        except BaseException as exc:  # pragma: no cover - test capture
            errors.append(exc)

    def flusher() -> None:
        try:
            for _ in range(15):
                sink.flush()
        except BaseException as exc:  # pragma: no cover - test capture
            errors.append(exc)

    t1 = threading.Thread(target=producer)
    t2 = threading.Thread(target=flusher)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not t1.is_alive()
    assert not t2.is_alive()
    sink.close()

    assert not errors
    for i, path in enumerate(paths):
        assert path.read_bytes() == f"v{i}".encode()


def test_sink_flush_and_concurrent_enqueue_do_not_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_started = threading.Event()
    release_first = threading.Event()
    real_write = sink_mod._write_atomic

    def blocked_first(dest: Path, value: np.ndarray | bytes) -> None:
        if dest.name == "first.bin":
            first_started.set()
            assert release_first.wait(5.0)
        real_write(dest, value)

    monkeypatch.setattr(sink_mod, "_write_atomic", blocked_first)
    sink = TrajectorySink()
    first = tmp_path / "artifacts" / "first.bin"
    second = tmp_path / "artifacts" / "second.bin"
    sink.enqueue(first, b"1")
    assert first_started.wait(5.0)

    flusher = threading.Thread(target=sink.flush)
    flusher.start()
    # Wait until flush() has entered draining while worker is still busy.
    deadline = time.monotonic() + 5.0
    while sink._draining == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert sink._draining > 0

    enqueuer = threading.Thread(target=sink.enqueue, args=(second, b"2"))
    enqueuer.start()
    time.sleep(0.03)
    release_first.set()

    flusher.join(timeout=5.0)
    enqueuer.join(timeout=5.0)
    assert not flusher.is_alive()
    assert not enqueuer.is_alive()
    sink.close()
    assert first.read_bytes() == b"1"
    assert second.read_bytes() == b"2"


def test_sink_temporary_file_name_cannot_be_attachment(tmp_path: Path) -> None:
    dest = tmp_path / "artifacts" / "x.bin"
    temporary = sink_mod._temporary_file(dest)
    assert temporary.parent == dest.parent
    assert temporary.suffix == ".tmp"
    assert temporary.name != ".x.tmp.bin"
    with pytest.raises(ValueError, match="unsupported artifact suffix"):
        EnvState._validate_name(temporary.name)


def test_sink_sync_fallback_cleans_pending_on_base_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(path: Path, value: np.ndarray | bytes) -> None:
        del path, value
        raise KeyboardInterrupt

    monkeypatch.setattr(sink_mod, "_write_atomic", interrupt)
    sink = TrajectorySink(max_bytes=1)
    dest = tmp_path / "artifacts" / "x.bin"
    with pytest.raises(KeyboardInterrupt):
        sink.enqueue(dest, b"1234")
    error = sink.wait(dest)
    assert error is not None
    assert "KeyboardInterrupt" in error
    assert not sink._pending_paths
    sink.close()


def test_sink_worker_base_exception_fails_remaining_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()

    def interrupt_first(dest: Path, value: np.ndarray | bytes) -> None:
        del value
        if dest.name == "first.bin":
            started.set()
            assert release.wait(5.0)
            raise KeyboardInterrupt
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"unexpected")

    monkeypatch.setattr(sink_mod, "_write_atomic", interrupt_first)
    sink = TrajectorySink()
    first = tmp_path / "artifacts" / "first.bin"
    second = tmp_path / "artifacts" / "second.bin"
    sink.enqueue(first, b"1")
    assert started.wait(5.0)
    sink.enqueue(second, b"2")
    release.set()
    error_first = sink.wait(first)
    error_second = sink.wait(second)
    assert error_first is not None and "KeyboardInterrupt" in error_first
    assert error_second is not None and "KeyboardInterrupt" in error_second
    sink.wait_all()
    sink.close()


def test_sink_falls_back_to_sync_when_worker_thread_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FailThread:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(sink_mod.threading, "Thread", _FailThread)
    sink = TrajectorySink()
    dest = tmp_path / "artifacts" / "fallback.bin"
    sink.enqueue(dest, b"fallback")
    assert dest.read_bytes() == b"fallback"
    assert sink._worker is None
    assert sink.wait(dest) is None
    sink.close()


def test_sink_abort_clears_worker_before_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    follow_done = threading.Event()
    original_write = sink_mod._write_atomic

    def interrupt_first(destination: Path, value: np.ndarray | bytes) -> None:
        del destination, value
        started.set()
        assert release.wait(5.0)
        raise KeyboardInterrupt("worker aborted")

    def follow_write(destination: Path, value: np.ndarray | bytes) -> None:
        original_write(destination, value)
        follow_done.set()

    monkeypatch.setattr(sink_mod, "_write_atomic", interrupt_first)
    sink = TrajectorySink()
    follow = tmp_path / "artifacts" / "follow.bin"

    def warning(message: object, *args: object, **kwargs: object) -> None:
        del args, kwargs
        if "aborted" in str(message):
            monkeypatch.setattr(sink_mod, "_write_atomic", follow_write)
            sink.enqueue(follow, b"follow")

    monkeypatch.setattr(sink_mod.logger, "warning", warning)
    try:
        first = tmp_path / "artifacts" / "first.bin"
        sink.enqueue(first, b"1")
        assert started.wait(5.0)
        release.set()
        assert follow_done.wait(5.0)
        assert sink.wait(follow) is None
        assert follow.read_bytes() == b"follow"
        assert not sink._pending_paths
    finally:
        release.set()
        sink.close()


def test_sink_releases_payload_while_worker_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Marker:
        pass

    refs: list[weakref.ReferenceType[_Marker]] = []

    def snapshot(value: np.ndarray | bytes) -> _Marker:
        del value
        marker = _Marker()
        refs.append(weakref.ref(marker))
        return marker

    def write(dest: Path, value: object) -> None:
        assert isinstance(value, _Marker)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"ok")

    monkeypatch.setattr(sink_mod, "_snapshot", snapshot)
    monkeypatch.setattr(sink_mod, "_write_atomic", write)
    sink = TrajectorySink()
    dest = tmp_path / "artifacts" / "released.bin"
    sink.enqueue(dest, np.zeros(4, dtype=np.uint8))
    assert len(refs) == 1
    assert sink.wait(dest) is None
    deadline = time.monotonic() + 5.0
    while refs[0]() is not None and time.monotonic() < deadline:
        gc.collect()
        time.sleep(0.01)
    assert refs[0]() is None
    assert sink._worker is not None and sink._worker.is_alive()
    sink.close()
