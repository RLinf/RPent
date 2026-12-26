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

"""EnvState artifact-format contracts migrated off the removed legacy backend.

These exercise only the public EnvState API (``register_format``,
``save``/``load``/``load_bytes``, ``record_step``, ``record_artifact_failure``,
``artifact_write_failures``, ``close_artifacts``) and the built-in byte
formats, independent of any storage-backend internals.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rpent.planner.base import PlannerResult
from rpent.session import EnvState, Payload
from rpent.session.converters import decode_jpeg, encode_jpeg
from rpent.session.planner_capture import end_planner_task


def test_env_state_register_format_round_trips_and_post_close_save(
    tmp_path: Path,
) -> None:
    state = EnvState(tmp_path)
    state.register_format(
        ".meta",
        encode=lambda obj: json.dumps(obj, sort_keys=True).encode("utf-8"),
        decode=lambda raw: json.loads(raw.decode("utf-8")),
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
            data["score"] = 999  # caller mutation must not reach the snapshot
            assert state.save("pair.kv", {"k": "a", "v": "1"}) == "pair.kv"
        # Pending read of the encode/decode format returns the detached snapshot.
        assert state.load("report.meta") == {"score": 1}
    finally:
        state.close_artifacts()
    # After draining, values round-trip through disk (encode/decode + write/read).
    assert state.load("report.meta") == {"score": 1}
    assert state.load("pair.kv") == {"a": "1"}
    assert state.load_bytes("report.meta") == b'{"score": 1}'

    # Saving after close_artifacts() falls back synchronously (e.g. episode.mp4).
    assert state.save("after.bin", b"done", step=None) == "after.bin"
    assert state.artifact_path("after.bin", step=None).read_bytes() == b"done"


def test_register_format_bytes_payload_round_trips_through_custom_encoder(
    tmp_path: Path,
) -> None:
    state = EnvState(tmp_path)
    state.register_format(
        ".wrap",
        encode=lambda raw: b"header:" + raw,
        decode=lambda data: data.split(b":", 1)[1],
    )
    try:
        with state.record_step(state={}):
            assert state.save("payload.wrap", b"data") == "payload.wrap"
            assert state.load("payload.wrap") == b"data"
            assert state.load_bytes("payload.wrap") == b"header:data"
        assert state.load("payload.wrap") == b"data"
        assert state.load_bytes("payload.wrap") == b"header:data"
    finally:
        state.close_artifacts()


def test_builtin_byte_formats_read_pending_then_from_disk(tmp_path: Path) -> None:
    state = EnvState(tmp_path)
    jpeg = encode_jpeg(np.full((8, 8, 3), 120, dtype=np.uint8))
    mp4 = b"\x00\x00\x00\x18ftypmp42"
    raw = b"\x00robot"
    try:
        with state.record_step(state={}):
            assert state.save("cam.jpg", jpeg) == "cam.jpg"
            assert state.save("photo.jpeg", jpeg) == "photo.jpeg"
            assert state.save("clip.mp4", mp4) == "clip.mp4"
            assert state.save("blob.bin", raw) == "blob.bin"
            # Byte artifacts are readable from memory before they reach disk.
            assert state.exists("cam.jpg")
            assert state.load_bytes("cam.jpg") == jpeg
            assert state.load("cam.jpg") == jpeg
            assert state.load_bytes("photo.jpeg") == jpeg
            assert state.load("clip.mp4") == mp4
            assert state.load("blob.bin") == raw
            assert decode_jpeg(state.load_bytes("cam.jpg")).shape == (8, 8, 3)
    finally:
        state.close_artifacts()
    # The same bytes are recovered from disk after draining.
    assert state.load("cam.jpg") == jpeg
    assert state.load("photo.jpeg") == jpeg
    assert state.load("clip.mp4") == mp4
    assert state.load("blob.bin") == raw


def test_end_planner_task_records_artifact_write_failures_in_task_stats(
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
    state.record_artifact_failure("missing.png", OSError("disk full"), step=None)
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


def test_register_format_write_failure_is_recorded_and_blocks_reads(
    tmp_path: Path,
) -> None:
    state = EnvState(tmp_path)

    def fail_write(_path: Path, _value: bytes) -> None:
        raise RuntimeError("encoder boom")

    state.register_format(
        ".boom", write=fail_write, read=lambda path: path.read_bytes()
    )
    try:
        with state.record_step(state={"ok": True}) as step_idx:
            # The failing custom codec is queued asynchronously; save reports the name.
            saved = state.save("oversized.boom", b"0123456789abcdef", step=step_idx)
            assert saved == "oversized.boom"
    finally:
        state.close_artifacts()
    assert state.latest_step == 0
    failed = tmp_path / "oversized.boom" / "00.boom"
    assert state.artifact_write_failures() == {
        str(failed): "RuntimeError: encoder boom"
    }
    assert state.exists("oversized.boom", step=0) is False
    with pytest.raises(FileNotFoundError, match="encoder boom"):
        state.load("oversized.boom", step=0)
