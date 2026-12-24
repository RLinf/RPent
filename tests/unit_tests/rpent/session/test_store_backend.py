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

"""Unit tests for StoreBackend and EnvState.register_format."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rpent.planner.base import PlannerResult
from rpent.session import EnvState, Payload, StoreBackend
from rpent.session.planner_capture import end_planner_task


def test_store_backend_lazy_register_oversized_and_close(tmp_path: Path) -> None:
    store = StoreBackend(max_bytes=64)
    assert store._worker is None  # noqa: SLF001
    store.register(
        ".meta",
        encode=lambda obj: json.dumps(obj, sort_keys=True).encode("utf-8"),
        decode=lambda raw: json.loads(raw.decode("utf-8")),
    )
    small = tmp_path / "small.meta"
    assert store.submit(small, {"ok": True}) is True
    store.wait(small)
    store.flush()
    assert store._worker is None  # noqa: SLF001
    assert json.loads(small.read_text(encoding="utf-8")) == {"ok": True}

    big = tmp_path / "big.meta"
    assert store.submit(big, {"blob": "x" * 200}) is False
    assert json.loads(big.read_text(encoding="utf-8")) == {"blob": "x" * 200}

    with pytest.raises(KeyError):
        store.submit(tmp_path / "unknown.xyz", b"data")
    with pytest.raises(ValueError, match="exactly one"):
        store.register(".bad", encode=lambda v: b"", write=lambda p, v: None)

    store.close()
    assert store.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        store.submit(tmp_path / "after.meta", {"a": 1})


def test_env_state_register_format_and_post_close_sync_save(tmp_path: Path) -> None:
    encode_calls = 0
    release = threading.Event()

    def encode(obj: dict) -> bytes:
        nonlocal encode_calls
        assert release.wait(timeout=5)
        encode_calls += 1
        return json.dumps(obj, sort_keys=True).encode("utf-8")

    state = EnvState(tmp_path)
    state.register_format(
        ".meta", encode=encode, decode=lambda raw: json.loads(raw.decode("utf-8"))
    )
    state.register_format(
        ".kv",
        write=lambda path, val: path.write_text(
            f"{val['k']}={val['v']}", encoding="utf-8"
        ),
        read=lambda path: dict([path.read_text(encoding="utf-8").split("=", 1)]),
    )
    try:
        with state.record_step(state={}):
            data = {"score": 1}
            assert state.save("report.meta", data) == "report.meta"
            data["score"] = 999
            assert state.save("pair.kv", {"k": "a", "v": "1"}) == "pair.kv"
        assert state.load("report.meta") == {"score": 1}
        release.set()
        assert state.load_bytes("report.meta") == b'{"score": 1}'
    finally:
        release.set()
        state.close_artifacts()
    assert encode_calls == 1
    assert state.load("report.meta") == {"score": 1}
    assert state.load("pair.kv") == {"a": "1"}

    # Saving after close_artifacts() falls back synchronously (e.g. episode.mp4)
    assert state.save("after.bin", b"done", step=None) == "after.bin"
    assert state.artifact_path("after.bin", step=None).read_bytes() == b"done"


def test_builtin_jpeg_and_bin_and_nonblocking_derived_load(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def slow_write(path: Path, data: bytes) -> None:
        started.set()
        assert release.wait(timeout=5)
        path.write_bytes(data)

    def transform(arr: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return arr + 10.0

    state = EnvState(tmp_path)
    try:
        state.store_backend.submit(tmp_path / "blocker.mp4", b"video", write=slow_write)
        assert started.wait(timeout=5)
        with state.record_step(state={}):
            assert (
                state.save("cam.jpg", np.full((8, 8, 3), 120, dtype=np.uint8))
                == "cam.jpg"
            )
            assert state.save("blob.bin", b"\x00robot") == "blob.bin"
            assert (
                state.save(
                    "world.npz", np.ones((2, 2), dtype=np.float32), transform=transform
                )
                == "world.npz"
            )
        assert state.load_bytes("blob.bin") == b"\x00robot"
        assert state.load_bytes("cam.jpg").startswith(b"\xff\xd8")
        loaded = state.load("world.npz")
        np.testing.assert_array_equal(loaded, np.full((2, 2), 11.0, dtype=np.float32))
        loaded[0, 0] = -1.0
        assert calls == 1
    finally:
        release.set()
        state.close_artifacts()
    assert calls == 1
    np.testing.assert_array_equal(
        state.load("world.npz"), np.full((2, 2), 11.0, dtype=np.float32)
    )


def test_end_planner_task_copies_result_stats(tmp_path: Path) -> None:
    state = EnvState(tmp_path)
    state._writer._failures[tmp_path / "missing.png"] = "OSError: disk full"  # noqa: SLF001
    state.start_task(
        instruction="test",
        config=Payload(
            format="rpent.task_config",
            format_version="1",
            data={},
            completeness="complete",
        ),
    )
    original_stats = {"tool_calls": 3}
    try:
        end_planner_task(
            state,
            PlannerResult(stats=original_stats),
            finish_result=None,
            environment_success=False,
            exception=None,
        )
    finally:
        state.close_artifacts()
    assert original_stats == {"tool_calls": 3}
    task_json = json.loads((state.trajectory_dir / "task.json").read_text())
    assert task_json["task"]["result"]["data"]["stats"]["artifact_write_failures"] == {
        str(tmp_path / "missing.png"): "OSError: disk full"
    }


def test_store_backend_same_path_resubmit_does_not_crash_worker(tmp_path: Path) -> None:
    gate = threading.Event()
    started = threading.Event()
    calls: list[bytes] = []

    def encode_slow(data: bytes) -> bytes:
        if not started.is_set():
            started.set()
            gate.wait(timeout=5.0)
        calls.append(data)
        return data

    store = StoreBackend(max_bytes=1024 * 1024, max_items=8)
    store.register(".raw", encode=encode_slow)
    target = tmp_path / "same.raw"
    try:
        store.submit(target, b"first")
        assert started.wait(timeout=5.0)
        resubmitter = threading.Thread(target=lambda: store.submit(target, b"second"))
        resubmitter.start()
        time.sleep(0.05)
        gate.set()
        resubmitter.join(timeout=5.0)
        assert not resubmitter.is_alive()
        store.flush()
    finally:
        store.close()
    assert target.read_bytes() == b"second"
    assert calls == [b"first", b"second"]


def test_store_backend_custom_format_pending_read_isolates_mutable_values(
    tmp_path: Path,
) -> None:
    gate = threading.Event()
    store = StoreBackend(max_bytes=1024 * 1024, max_items=8)
    store.register(
        ".cfg",
        encode=lambda obj: (
            (gate.wait(timeout=5.0) or True) and json.dumps(obj).encode()
        ),
        decode=lambda raw: json.loads(raw.decode()),
    )
    target = tmp_path / "item.cfg"
    try:
        store.submit(target, {"nested": [1, 2]})
        pending = store.pending(target)
        assert pending is not None
        snap = pending.read()
        snap["nested"].append(999)
        assert pending.read() == {"nested": [1, 2]}
        gate.set()
        store.flush()
    finally:
        store.close()
    assert json.loads(target.read_text()) == {"nested": [1, 2]}


def test_store_backend_oversized_submit_checks_closed_and_save_soft_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = StoreBackend(max_bytes=8, max_items=4)
    store.register(".bin", encode=lambda b: b)
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.submit(tmp_path / "big.bin", b"0123456789abcdef")

    state = EnvState(tmp_path)
    state._writer.max_bytes = 8  # noqa: SLF001

    def _boom(_path: Path, _item: Any) -> None:
        raise RuntimeError("encoder boom")

    state.register_format(".boom", write=lambda p, v: _boom(p, v))
    try:
        with state.record_step(state={"ok": True}) as step_idx:
            saved = state.save("oversized.boom", b"0123456789abcdef", step=step_idx)
            assert saved is None
    finally:
        state.close_artifacts()
    assert state.latest_step == 0
