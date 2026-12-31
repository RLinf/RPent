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

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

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


def test_sink_enqueue_after_close_writes_synchronously(tmp_path: Path) -> None:
    sink = TrajectorySink()
    sink.close()
    dest = tmp_path / "artifacts" / "closed.bin"

    sink.enqueue(dest, b"0123456789abcdef")
    # Closed sinks write synchronously before enqueue returns.
    assert dest.read_bytes() == b"0123456789abcdef"
    assert sink.wait(dest) is None


def test_sink_records_failure_in_ledger_and_unblocks_waiters(
    tmp_path: Path,
) -> None:
    blocker = tmp_path / "artifacts"
    blocker.write_bytes(b"not a directory")
    dest = blocker / "bad.bin"
    sink = TrajectorySink()
    try:
        sink.enqueue(dest, b"data")
        error = sink.wait(dest)
        assert error is not None
        assert "FileExistsError" in error
        sink.wait_all()
        assert not dest.exists()
    finally:
        sink.close()


def test_sink_rejects_invalid_payload_type(tmp_path: Path) -> None:
    sink = TrajectorySink()
    bad_payload: Any = "not-bytes"
    with pytest.raises(TypeError, match="numpy arrays or bytes"):
        sink.enqueue(tmp_path / "x.bin", bad_payload)
    with pytest.raises(ValueError, match="object arrays"):
        sink.enqueue(
            tmp_path / "x.npy",
            np.array([object()], dtype=object),
        )
    assert not (tmp_path / "x.npy").exists()
    sink.close()


def test_env_state_marks_failed_async_trajectory_artifact_partial(
    tmp_path: Path,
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
    failed_artifact = state.trajectory_dir / "artifacts" / "fail.npy"
    failed_artifact.mkdir(parents=True)
    bad_ref = state.save_trajectory_artifact(
        np.array([4, 5, 6], dtype=np.int32), name="fail.npy"
    )
    obs_id = state.register_observation(
        payload=Payload(
            format="rpent.obs",
            format_version="1",
            data={"frame": bad_ref},
            completeness="complete",
        )
    )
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
    assert "IsADirectoryError" in obs_payload["missing"]["/frame"]["detail"]


def test_save_planner_trajectory_handles_duplicate_failing_bytes(
    tmp_path: Path,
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
    failed_payload = state.trajectory_dir / "artifacts" / "payload-000001.bin"
    failed_payload.mkdir(parents=True)
    blob = b"identical-failing-bytes"
    obs_id = state.register_observation(
        payload=Payload(
            format="rpent.obs",
            format_version="1",
            data={"first": blob, "second": blob},
            completeness="complete",
        )
    )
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
    assert (
        obs_payload["missing"]["/first"]["detail"]
        == (obs_payload["missing"]["/second"]["detail"])
    )
    assert "IsADirectoryError" in obs_payload["missing"]["/first"]["detail"]


def test_sink_flush_allows_subsequent_async_enqueue(tmp_path: Path) -> None:
    sink = TrajectorySink()

    first = tmp_path / "artifacts" / "first.bin"
    sink.enqueue(first, b"one")
    sink.flush()
    assert first.read_bytes() == b"one"

    second = tmp_path / "artifacts" / "second.bin"
    sink.enqueue(second, b"two")
    assert sink.wait(second) is None
    assert second.read_bytes() == b"two"
    sink.close()


def test_sink_close_drains_pending_writes(tmp_path: Path) -> None:
    sink = TrajectorySink()
    paths = [tmp_path / "artifacts" / f"item_{i}.bin" for i in range(20)]
    for i, path in enumerate(paths):
        sink.enqueue(path, f"v{i}".encode())

    sink.close()

    for i, path in enumerate(paths):
        assert path.read_bytes() == f"v{i}".encode()
    assert not list(tmp_path.rglob(".*.tmp*"))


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
    tmp_path: Path,
) -> None:
    sink = TrajectorySink()
    first = [tmp_path / "artifacts" / f"first_{i}.bin" for i in range(10)]
    second = [tmp_path / "artifacts" / f"second_{i}.bin" for i in range(10)]
    errors: list[BaseException] = []

    def enqueue_all(paths: list[Path]) -> None:
        try:
            for path in paths:
                sink.enqueue(path, path.stem.encode())
        except BaseException as exc:  # pragma: no cover - test capture
            errors.append(exc)

    producer_a = threading.Thread(target=enqueue_all, args=(first,))
    flusher = threading.Thread(target=sink.flush)
    producer_b = threading.Thread(target=enqueue_all, args=(second,))
    producer_a.start()
    flusher.start()
    producer_b.start()
    for thread in (producer_a, flusher, producer_b):
        thread.join(timeout=10.0)
        assert not thread.is_alive()
    sink.close()

    assert not errors
    for path in [*first, *second]:
        assert path.read_bytes() == path.stem.encode()


def test_sink_temporary_files_never_persist(tmp_path: Path) -> None:
    sink = TrajectorySink()
    dest = tmp_path / "artifacts" / "x.bin"
    sink.enqueue(dest, b"payload")
    sink.close()

    assert dest.read_bytes() == b"payload"
    assert not list(tmp_path.rglob(".*.tmp*"))
    with pytest.raises(ValueError, match="unsupported artifact suffix"):
        EnvState.validate_name(".x.tmp")
