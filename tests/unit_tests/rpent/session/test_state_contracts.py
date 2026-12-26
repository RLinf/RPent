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

from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rpent.session import EnvState, StepRecord


class _StepFailure(Exception):
    pass


def test_pending_observations_are_readable_before_disk_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = EnvState(tmp_path / "async")
    synchronous = EnvState(tmp_path / "sync")
    frame = np.full((4, 4, 3), 42, dtype=np.uint8)
    depth = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert synchronous.save("camera.png", frame, step=None)
    expected_png = synchronous.load_bytes("camera.png", step=None)
    expected_depth = depth.copy()
    release = threading.Event()
    writing = threading.Event()
    commit = state._artifacts._commit_value  # noqa: SLF001

    def blocked_commit(*args, **kwargs):
        writing.set()
        assert release.wait(timeout=5)
        commit(*args, **kwargs)

    monkeypatch.setattr(state._artifacts, "_commit_value", blocked_commit)
    try:
        with state.record_step(state={}):
            assert state.save("depth.npz", depth)
            assert state.save("camera.png", frame)
        assert writing.wait(timeout=5)
        frame[:] = 0
        depth[:] = 0
        assert not state.artifact_path("camera.png").exists()
        assert state.exists("camera.png")
        assert state.load_bytes("camera.png") == expected_png
        state.load("depth.npz")[:] = 33
        np.testing.assert_array_equal(state.load("depth.npz"), expected_depth)
    finally:
        release.set()
        state.close_artifacts()
    assert state.wait_artifact("camera.png").read_bytes() == expected_png
    np.testing.assert_array_equal(state.load("depth.npz"), expected_depth)


def test_background_write_failure_is_reported_at_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok_state = EnvState(tmp_path)
    assert ok_state.save("ok.npy", np.array([1]), step=None)
    ok_state.close_artifacts()

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    state = EnvState(tmp_path / "failed")
    monkeypatch.setattr(state._artifacts, "_commit_value", fail_write)
    with state.record_step(state={}):
        assert state.save("broken.npy", np.array([1])) == "broken.npy"
    state.close_artifacts()

    assert not state.exists("broken.npy")
    with pytest.raises(FileNotFoundError, match="disk full"):
        state.load("broken.npy")
    assert state.artifact_write_failures() == {
        str(tmp_path / "failed" / "broken.npy" / "00.npy"): "OSError: disk full"
    }


def test_async_save_snapshots_caller_arrays_and_bytes(tmp_path: Path) -> None:
    state = EnvState(tmp_path)
    try:
        with state.record_step(state={}):
            depth = np.array([1.0, 2.0], dtype=np.float32)
            raw = bytearray(b"original")
            assert state.save("depth.npy", depth) == "depth.npy"
            assert state.save("payload.bin", raw) == "payload.bin"
        depth[:] = 99
        raw[:] = b"mutated!"
        np.testing.assert_array_equal(state.load("depth.npy"), [1.0, 2.0])
        assert state.load("payload.bin") == b"original"
    finally:
        state.close_artifacts()


def test_failed_step_is_rolled_back_and_archived_for_audit(
    tmp_path: Path,
) -> None:
    state = EnvState(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="could not capture state") as exc_info:
            with state.record_step(state={}) as step:
                assert state.save("depth.npy", np.array([1])) == "depth.npy"
                state.wait_artifact("depth.npy")
                raise _StepFailure("could not capture state")
        assert isinstance(exc_info.value.__cause__, _StepFailure)
        assert step == 0
        assert state.records() == []
        assert state.latest_step is None
        assert not state.artifact_path("depth.npy", step=0).exists()
        aborted = tmp_path / "_history" / "aborted_steps" / "aborted_0001_step_00"
        assert aborted.is_dir()
        np.testing.assert_array_equal(np.load(aborted / "depth.npy"), [1])
        with state.record_step(state={}) as next_step:
            assert state.save("depth.npy", np.array([2])) == "depth.npy"
        assert next_step == 0
        assert state.latest_step == 0
        np.testing.assert_array_equal(state.load("depth.npy", step=0), [2])
    finally:
        state.close_artifacts()


def test_step_record_serializes_optional_fields_and_sorts_artifacts() -> None:
    minimal = StepRecord(
        step_idx=2,
        state={"objects": ["cup"]},
        artifacts={"z.txt", "a.json"},
    )
    complete = StepRecord(
        step_idx=3,
        state={"ready": True},
        terminated=True,
        truncated=True,
        artifacts={"frame.png"},
        command={"action": "move"},
        result={"success": True},
        elapsed_s=1.25,
        extras={"attempt": 4},
    )

    assert minimal.to_blob() == {
        "step_idx": 2,
        "state": {"objects": ["cup"]},
        "terminated": False,
        "truncated": False,
        "artifacts": ["a.json", "z.txt"],
    }
    assert complete.to_blob() == {
        "step_idx": 3,
        "state": {"ready": True},
        "terminated": True,
        "truncated": True,
        "artifacts": ["frame.png"],
        "command": {"action": "move"},
        "result": {"success": True},
        "elapsed_s": 1.25,
        "extras": {"attempt": 4},
    }


def test_env_state_records_copies_and_latest_step_behavior(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)
    state = {"objects": [{"name": "cup"}]}
    command = {"action": "move", "offset": [1, 2]}
    result = {"success": True}
    extras = {"attempt": 1}

    assert env_state.latest_step is None
    assert env_state.latest_record() is None
    assert env_state.records() == []
    assert env_state.exists("frame.png") is False

    with env_state.record_step(
        state=state,
        command=command,
        result=result,
        elapsed_s=0.5,
        extras=extras,
    ) as step:
        assert step == 0
    state["objects"][0]["name"] = "changed"
    command["offset"].append(3)
    result["success"] = False
    extras["attempt"] = 2

    with env_state.record_step(state={"objects": []}, terminated=True) as step:
        assert step == 1

    assert env_state.latest_step == 1
    assert env_state.latest_record() is not None
    assert env_state.latest_record().step_idx == 1
    first = env_state.get(0)
    assert first.state == {"objects": [{"name": "cup"}]}
    assert first.command == {"action": "move", "offset": [1, 2]}
    assert first.result == {"success": True}
    assert first.extras == {"attempt": 1}
    assert env_state.get().step_idx == 1

    first.state["objects"].clear()
    records = env_state.records()
    records[0].command["offset"].append(99)
    assert env_state.get(0).state == {"objects": [{"name": "cup"}]}
    assert env_state.get(0).command == {"action": "move", "offset": [1, 2]}


@pytest.mark.parametrize(
    "name",
    [
        "",
        None,
        1,
        Path("data.json"),
        ".",
        "..",
        "states.json",
        "without_suffix",
        "unsupported.csv",
        "nested/data.json",
        "../escape.json",
    ],
)
def test_env_state_rejects_invalid_artifact_names(
    tmp_path: Path,
    name: Any,
) -> None:
    env_state = EnvState(tmp_path / "output")

    with pytest.raises(ValueError):
        env_state.artifact_path(name, step=None)
    with pytest.raises(ValueError):
        env_state.save(name, "value", step=None)


def test_env_state_rejects_absolute_artifact_names(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path / "output")
    absolute_name = str(tmp_path / "outside.json")

    with pytest.raises(ValueError, match="base filename"):
        env_state.artifact_path(absolute_name, step=None)
    assert not (tmp_path / "outside.json").exists()


def test_env_state_rejects_invalid_steps(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)

    with pytest.raises(ValueError, match="-1, None, or nonnegative"):
        env_state.artifact_path("data.json", step=-2)
    with pytest.raises(LookupError, match="no steps available"):
        env_state.load("data.json")
    assert env_state.exists("data.json") is False


def test_env_state_exists_validates_name_before_step_resolution(
    tmp_path: Path,
) -> None:
    env_state = EnvState(tmp_path)
    for name in ("../escape.json", "bad.xyz", "nested/data.json", ""):
        with pytest.raises(ValueError):
            env_state.exists(name)
        with pytest.raises(ValueError):
            env_state.artifact_path(name)
        with pytest.raises(ValueError):
            env_state.load(name)


def test_session_index_names_reserved_and_operator_events_are_run_artifacts(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    env_state = EnvState(output)
    try:
        for reserved in ("states.json", "States.json", "_history"):
            with pytest.raises(ValueError, match="reserved"):
                env_state.save(reserved, [{"kind": "x"}], step=None)
        with pytest.raises(ValueError, match="reserved"):
            env_state.load("States.json", step=None)
        assert (
            env_state.save("operator_events.json", [{"kind": "x"}], step=None)
            == "operator_events.json"
        )
        assert env_state.load("operator_events.json", step=None) == [{"kind": "x"}]
        assert (
            env_state.save("operator_events.json", [{"kind": "y"}], step=None)
            == "operator_events.json"
        )
        assert env_state.load("operator_events.json", step=None) == [{"kind": "y"}]
        archived = (
            output / "_history" / "revisions" / "run" / "operator_events.rev0001.json"
        )
        assert json.loads(archived.read_text(encoding="utf-8")) == [{"kind": "x"}]
        assert env_state.artifact_path("operator_events.json", step=None) == (
            output / "operator_events.json"
        )
        assert env_state.artifact_write_failures() == {}
    finally:
        env_state.close_artifacts()


def test_env_state_run_level_artifact_round_trips(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)
    array = np.array([[1, 2], [3, 4]], dtype=np.int16)
    image = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 255]],
        ],
        dtype=np.uint8,
    )
    cases: list[tuple[str, Any]] = [
        (
            "metadata.json",
            {
                "array": [1, 2],
                "scalar": 3,
                "path": "relative/file",
            },
        ),
        ("events.jsonl", [{"step": 1}, {"step": 2}]),
        ("array.npy", array),
        ("compressed.npz", array),
        ("notes.txt", "hello 世界"),
        ("frame.png", image),
        ("payload.bin", b"\x00\x01bytes"),
        ("legacy.jpg", b"\xff\xd8legacy-jpeg"),
        ("legacy.jpeg", b"\xff\xd8legacy-jpeg2"),
        ("video.mp4", b"\x00\x00\x00\x18ftypmp42"),
    ]

    try:
        for name, value in cases:
            assert env_state.save(name, value, step=None) == name
            assert env_state.exists(name, step=None)
            assert env_state.artifact_path(name, step=None) == tmp_path / name

        assert env_state.load("metadata.json", step=None) == {
            "array": [1, 2],
            "scalar": 3,
            "path": "relative/file",
        }
        assert env_state.load("events.jsonl", step=None) == [
            {"step": 1},
            {"step": 2},
        ]
        np.testing.assert_array_equal(env_state.load("array.npy", step=None), array)
        np.testing.assert_array_equal(
            env_state.load("compressed.npz", step=None), array
        )
        assert env_state.load("notes.txt", step=None) == "hello 世界"
        np.testing.assert_array_equal(env_state.load("frame.png", step=None), image)
        assert env_state.load("payload.bin", step=None) == b"\x00\x01bytes"
        assert env_state.load("legacy.jpg", step=None) == b"\xff\xd8legacy-jpeg"
        assert env_state.load("legacy.jpeg", step=None) == b"\xff\xd8legacy-jpeg2"
        assert env_state.load("video.mp4", step=None) == b"\x00\x00\x00\x18ftypmp42"
        state = env_state
        # Async formats are readable before and after draining.
        for name in (
            "frame.png",
            "payload.bin",
            "legacy.jpg",
            "legacy.jpeg",
            "video.mp4",
        ):
            state.wait_artifact(name, step=None)
        np.testing.assert_array_equal(state.load("frame.png", step=None), image)
        assert state.load("payload.bin", step=None) == b"\x00\x01bytes"
        assert state.load("legacy.jpg", step=None) == b"\xff\xd8legacy-jpeg"
        assert state.load("legacy.jpeg", step=None) == b"\xff\xd8legacy-jpeg2"
        assert state.load("video.mp4", step=None) == b"\x00\x00\x00\x18ftypmp42"
    finally:
        env_state.close_artifacts()


def test_env_state_rejects_non_lossless_json_values(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)
    circular: dict[str, Any] = {}
    circular["self"] = circular
    for value in (
        {"array": np.array([1, 2])},
        {"scalar": np.int64(3)},
        {"path": Path("relative/file")},
        {"ok": (1, 2)},
        {1: "non-string key"},
        circular,
    ):
        with pytest.raises((TypeError, ValueError)):
            env_state.save("value.json", value, step=None)
    with pytest.raises(TypeError):
        env_state.save("value.jsonl", '{"step": 1}', step=None)
    with pytest.raises(ValueError):
        env_state.save("invalid.txt", "\ud800", step=None)
    assert not (tmp_path / "value.json").exists()
    assert (
        env_state.save(
            "nonfinite.json",
            {"nan": float("nan"), "inf": float("inf"), "ninf": float("-inf")},
            step=None,
        )
        == "nonfinite.json"
    )
    loaded = env_state.load("nonfinite.json", step=None)
    assert math.isnan(loaded["nan"])
    assert loaded["inf"] == float("inf")
    assert loaded["ninf"] == float("-inf")
    assert env_state.artifact_write_failures() == {}


def test_env_state_text_preserves_newlines_and_round_trips(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)
    try:
        for name in ("notes.txt", "notes.md"):
            value = "line1\r\nline2\nline3"
            assert env_state.save(name, value, step=None) == name
            assert env_state.load(name, step=None) == value
            assert env_state.load_bytes(name, step=None) == value.encode("utf-8")
    finally:
        env_state.close_artifacts()


def test_env_state_per_step_paths_save_load_and_exists(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)

    with env_state.record_step(state={"value": 0}) as first_step:
        assert env_state.save("detail.json", {"step": 0}) == "detail.json"
    with env_state.record_step(state={"value": 1}) as second_step:
        assert env_state.save("detail.json", {"step": 1}) == "detail.json"

    assert (first_step, second_step) == (0, 1)
    assert env_state.artifact_path("detail.json", step=0) == (
        tmp_path / "detail.json" / "00.json"
    )
    assert env_state.artifact_path("detail.json", step=1) == (
        tmp_path / "detail.json" / "01.json"
    )
    assert env_state.load("detail.json", step=0) == {"step": 0}
    assert env_state.load("detail.json") == {"step": 1}
    assert env_state.exists("detail.json", step=0)
    assert env_state.exists("detail.json")
    assert env_state.get(0).artifacts == {"detail.json"}
    assert env_state.get(1).artifacts == {"detail.json"}


def test_same_path_rewrites_archive_previous_versions(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)
    try:
        assert (
            env_state.save("detail.json", {"first": True}, step=None) == "detail.json"
        )
        assert (
            env_state.save("detail.json", {"second": True}, step=None) == "detail.json"
        )
        assert env_state.load("detail.json", step=None) == {"second": True}
        archived = tmp_path / "_history" / "revisions" / "run" / "detail.rev0001.json"
        assert json.loads(archived.read_text(encoding="utf-8")) == {"first": True}
        with env_state.record_step(state={}):
            assert (
                env_state.save("frame.png", np.zeros((2, 2, 3), dtype=np.uint8))
                == "frame.png"
            )
            assert (
                env_state.save("frame.png", np.ones((2, 2, 3), dtype=np.uint8))
                == "frame.png"
            )
        np.testing.assert_array_equal(
            env_state.load("frame.png", step=0),
            np.ones((2, 2, 3), dtype=np.uint8),
        )
    finally:
        env_state.close_artifacts()
    archived_frame = (
        tmp_path
        / "_history"
        / "revisions"
        / "steps"
        / "00"
        / "frame.png"
        / "00.rev0001.png"
    )
    assert archived_frame.is_file()
    assert env_state.artifact_write_failures() == {}


def test_env_state_default_manifest_updates_with_deterministic_artifact_order(
    tmp_path: Path,
) -> None:
    env_state = EnvState(tmp_path)
    try:
        assert env_state.save("z.txt", "last", step=None) == "z.txt"
        assert env_state.save("a.json", {"first": True}, step=None) == "a.json"

        with env_state.record_step(
            state={"array": np.array([2, 1])},
            command={"action": "capture"},
        ):
            assert env_state.save("z.bin", b"z") == "z.bin"
            assert env_state.save("a.txt", "a") == "a.txt"

        manifest = json.loads((tmp_path / "states.json").read_text())

        assert manifest["run_artifacts"] == ["a.json", "z.txt"]
        assert manifest["steps"] == [
            {
                "step_idx": 0,
                "state": {"array": [2, 1]},
                "terminated": False,
                "truncated": False,
                "artifacts": ["a.txt", "z.bin"],
                "command": {"action": "capture"},
            }
        ]
        assert list(tmp_path.glob(".*.tmp*")) == []
    finally:
        env_state.close_artifacts()


def test_failed_artifact_write_removes_temporary_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_state = EnvState(tmp_path)

    def fail_after_partial_write(file: Any, value: Any, **kwargs: Any) -> None:
        file.write(b"partial")
        raise RuntimeError("image encoder failed")

    monkeypatch.setattr(
        "rpent.session.artifacts.imageio.imwrite",
        fail_after_partial_write,
    )

    assert env_state.save(
        "broken.png", np.zeros((2, 2, 3), dtype=np.uint8), step=None
    ) == ("broken.png")
    env_state.close_artifacts()
    assert not env_state.exists("broken.png", step=None)
    assert not env_state.artifact_path("broken.png", step=None).exists()
    assert (
        "image encoder failed"
        in env_state.artifact_write_failures()[str(tmp_path / "broken.png")]
    )
    assert list(tmp_path.rglob(".*.tmp*")) == []


def test_sync_write_failure_returns_none_and_records_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    env_state = EnvState(tmp_path)
    env_state.close_artifacts()

    def fail_publish(
        self: Any, temporary: Path, destination: Path, archive_dir: Path
    ) -> None:
        raise OSError("publish failed")

    monkeypatch.setattr(
        "rpent.session.artifacts.ArtifactStore._publish_archive", fail_publish
    )
    assert env_state.save("notes.txt", "value", step=None) is None
    assert not env_state.exists("notes.txt", step=None)
    assert "publish failed" in caplog.text
    assert env_state.artifact_write_failures() == {
        str(tmp_path / "notes.txt"): "OSError: publish failed"
    }
    monkeypatch.undo()
    assert env_state.save("notes.txt", "again", step=None) == "notes.txt"
    assert env_state.load("notes.txt", step=None) == "again"
    assert env_state.artifact_write_failures() == {
        f"{tmp_path / 'notes.txt'}#attempt1": "OSError: publish failed"
    }


def test_record_step_wraps_caller_failure_and_rolls_back_record(
    tmp_path: Path,
) -> None:
    env_state = EnvState(tmp_path)
    try:
        with pytest.raises(
            RuntimeError,
            match="failed to record step 0: step failed",
        ) as exc_info:
            with env_state.record_step(state={"partial": True}):
                raise _StepFailure("step failed")

        assert isinstance(exc_info.value.__cause__, _StepFailure)
        assert env_state.records() == []
        assert env_state.latest_step is None
        assert env_state.latest_record() is None
        assert json.loads((tmp_path / "states.json").read_text())["steps"] == []
    finally:
        env_state.close_artifacts()


def test_record_step_failure_moves_artifacts_to_aborted_steps(
    tmp_path: Path,
) -> None:
    env_state = EnvState(tmp_path)

    with pytest.raises(RuntimeError) as exc_info:
        with env_state.record_step(state={"partial": True}) as step:
            assert env_state.save("partial.bin", b"partial") == "partial.bin"
            env_state.wait_artifact("partial.bin")
            raise _StepFailure("step failed")

    assert isinstance(exc_info.value.__cause__, _StepFailure)
    assert env_state.records() == []
    env_state.close_artifacts()
    assert not env_state.artifact_path("partial.bin", step=step).exists()
    with pytest.raises(FileNotFoundError):
        env_state.load("partial.bin", step=step)
    aborted = tmp_path / "_history" / "aborted_steps" / "aborted_0001_step_00"
    assert (aborted / "partial.bin").read_bytes() == b"partial"


def test_record_step_rollback_preserves_error_when_aborted_dir_fails(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    (tmp_path / "_history").mkdir()
    (tmp_path / "_history" / "aborted_steps").write_text("not a directory")
    env_state = EnvState(tmp_path)

    with pytest.raises(
        RuntimeError, match="failed to record step 0: step failed"
    ) as exc_info:
        with env_state.record_step(state={"partial": True}) as step:
            assert env_state.save("partial.bin", b"partial") == "partial.bin"
            env_state.wait_artifact("partial.bin")
            raise _StepFailure("step failed")

    assert isinstance(exc_info.value.__cause__, _StepFailure)
    assert env_state.records() == []
    assert "failed to create aborted step dir" in caplog.text
    env_state.close_artifacts()
    assert json.loads((tmp_path / "states.json").read_text())["steps"] == []
    # The unarchiveable file must not remain on the canonical step path,
    # otherwise the next step reusing index 0 would read stale data.
    assert not env_state.artifact_path("partial.bin", step=step).exists()
    assert not env_state.exists("partial.bin", step=step)


def test_record_step_rollback_cancels_queued_artifacts_without_settling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_state = EnvState(tmp_path)
    # Keep every write queued (no background worker) so rollback must cancel
    # queued items in memory instead of forcing them to disk.
    monkeypatch.setattr(
        env_state._artifacts,
        "_ensure_worker_locked",
        lambda: None,  # noqa: SLF001
    )
    error = KeyboardInterrupt("stop")
    try:
        with pytest.raises(KeyboardInterrupt) as exc_info:
            with env_state.record_step(state={"partial": True}) as step:
                assert (
                    env_state.save("frame.png", np.zeros((2, 2, 3), np.uint8))
                    == "frame.png"
                )
                assert env_state.save("depth.npy", np.zeros((2, 2))) == "depth.npy"
                raise error
        assert exc_info.value is error
        assert env_state.records() == []
        assert env_state.latest_step is None
        assert not env_state.artifact_path("frame.png", step=step).exists()
        assert not env_state.artifact_path("depth.npy", step=step).exists()
        assert not (tmp_path / "_history" / "aborted_steps").exists()
    finally:
        env_state.close_artifacts()
    assert json.loads((tmp_path / "states.json").read_text())["steps"] == []


@pytest.mark.parametrize("keep_last", [0, -1])
def test_prune_artifacts_ignores_nonpositive_keep_last(
    tmp_path: Path,
    keep_last: int,
) -> None:
    env_state = EnvState(tmp_path)
    with env_state.record_step(state={}) as step:
        assert (
            env_state.save("frame.png", np.zeros((2, 2, 3), dtype=np.uint8), step=step)
            == "frame.png"
        )
    env_state.close_artifacts()
    path = env_state.artifact_path("frame.png", step=step)

    env_state.prune_artifacts(("frame.png",), step=step, keep_last=keep_last)

    assert path.is_file()
    assert env_state.load("frame.png", step=step).shape == (2, 2, 3)
    assert (
        json.loads((tmp_path / "states.json").read_text()).get("pruned_artifacts")
        is None
    )


def test_prune_artifacts_ignores_missing_and_failed_unlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    env_state = EnvState(tmp_path)
    with env_state.record_step(state={}):
        assert env_state.save("frame.png", np.zeros((2, 2, 3), np.uint8)) == "frame.png"
    with env_state.record_step(state={}):
        pass
    env_state.close_artifacts()

    # An artifact that was never generated must not create a prune record.
    env_state.prune_artifacts(("never.bin",), step=1, keep_last=1)
    assert env_state._pruned_artifacts == []  # noqa: SLF001
    manifest = json.loads((tmp_path / "states.json").read_text())
    assert "pruned_artifacts" not in manifest

    # A failed unlink must warn without recording a prune entry.
    real_unlink = Path.unlink

    def fail_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.parent.name == "frame.png":
            raise OSError("permission denied")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    env_state.prune_artifacts(("frame.png",), step=1, keep_last=1)
    assert env_state._pruned_artifacts == []  # noqa: SLF001
    assert "failed to prune artifact" in caplog.text
    assert (tmp_path / "frame.png" / "00.png").is_file()

    # A successful unlink after the failure is recorded exactly once.
    monkeypatch.undo()
    env_state.prune_artifacts(("frame.png",), step=1, keep_last=1)
    expected = {"step": 0, "name": "frame.png"}
    assert env_state._pruned_artifacts == [expected]  # noqa: SLF001
    assert not (tmp_path / "frame.png" / "00.png").exists()
    assert "pruned_artifacts" in json.loads((tmp_path / "states.json").read_text())


def test_reset_archives_epoch_and_clears_episode_state(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)
    try:
        with env_state.record_step(state={}):
            assert (
                env_state.save("frame.png", np.zeros((2, 2, 3), np.uint8))
                == "frame.png"
            )
        for _ in range(3):
            with env_state.record_step(state={}):
                pass
        with env_state.record_step(state={}) as last_step:
            assert env_state.save("detail.json", {"step": last_step}) == "detail.json"
        assert env_state.save("events.json", [{"kind": "run"}], step=None)
        env_state.record_artifact_failure("broken.bin", RuntimeError("boom"))
        env_state.prune_artifacts(("frame.png",), step=last_step, keep_last=4)
        assert env_state._pruned_artifacts == [  # noqa: SLF001
            {"step": 0, "name": "frame.png"}
        ]
        broken_path = env_state.artifact_path("broken.bin", step=last_step)
        assert str(broken_path) in env_state.artifact_write_failures()

        env_state.reset()

        # Episode state is fully cleared, including prune records and the
        # previously recorded active write failure.
        assert env_state.records() == []
        assert env_state.latest_step is None
        assert env_state.latest_record() is None
        assert env_state._pruned_artifacts == []  # noqa: SLF001
        assert env_state._open_step_failed_artifacts == set()  # noqa: SLF001
        failures = env_state.artifact_write_failures()
        assert str(broken_path) not in failures
        assert any(key.startswith(f"{broken_path}#") for key in failures)

        # Old steps of the previous episode are unreachable in the new one.
        assert not env_state.exists("detail.json", step=last_step)
        assert not env_state.exists("frame.png", step=0)
        assert not env_state.exists("events.json", step=None)
        with pytest.raises(FileNotFoundError):
            env_state.load("detail.json", step=last_step)

        # The epoch archive is self-contained and keeps every file.
        epoch = tmp_path / "_history" / "epochs" / "epoch_0001"
        assert epoch.is_dir()
        assert (epoch / "detail.json" / "04.json").is_file()
        assert (epoch / "events.json").is_file()
        assert not (tmp_path / "detail.json").exists()
        assert not (tmp_path / "events.json").exists()
        archived = json.loads((epoch / "states.json").read_text())
        assert len(archived["steps"]) == 5
        assert archived["run_artifacts"] == ["events.json"]
        assert archived["pruned_artifacts"] == [{"step": 0, "name": "frame.png"}]

        # A new episode starts from a clean root.
        with env_state.record_step(state={}):
            assert env_state.save("fresh.json", {"fresh": True}) == "fresh.json"
        assert env_state.load("fresh.json", step=0) == {"fresh": True}
        manifest = json.loads((tmp_path / "states.json").read_text())
        assert len(manifest["steps"]) == 1
        assert "pruned_artifacts" not in manifest
    finally:
        env_state.close_artifacts()


def test_reset_without_state_is_a_noop(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)
    try:
        env_state.reset()
        assert env_state.records() == []
        assert env_state.latest_step is None
        assert not (tmp_path / "_history" / "epochs").exists()
    finally:
        env_state.close_artifacts()


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_record_step_preserves_control_flow_exceptions(
    tmp_path: Path,
    error_type: type[BaseException],
) -> None:
    env_state = EnvState(tmp_path)
    error = error_type("stop")

    with pytest.raises(error_type) as exc_info:
        with env_state.record_step(state={"partial": True}) as step:
            assert env_state.save("partial.bin", b"partial") == "partial.bin"
            env_state.wait_artifact("partial.bin")
            raise error

    assert exc_info.value is error
    assert env_state.records() == []
    env_state.close_artifacts()
    assert not env_state.artifact_path("partial.bin", step=step).exists()
    aborted = tmp_path / "_history" / "aborted_steps" / "aborted_0001_step_00"
    assert (aborted / "partial.bin").read_bytes() == b"partial"
    assert json.loads((tmp_path / "states.json").read_text())["steps"] == []


def test_env_state_rejects_nested_step_records(tmp_path: Path) -> None:
    env_state = EnvState(tmp_path)
    try:
        with pytest.raises(
            RuntimeError,
            match="failed to record step 0: a step record is already open",
        ) as exc_info:
            with env_state.record_step(state={"outer": True}):
                with env_state.record_step(state={"inner": True}):
                    pass

        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert "a step record is already open" in str(exc_info.value.__cause__)
        assert env_state.records() == []
        assert env_state.latest_step is None
    finally:
        env_state.close_artifacts()


@pytest.mark.parametrize("second_name", ["first.json", "second.json"])
def test_concurrent_saves_keep_artifacts_and_manifest_consistent(
    tmp_path, monkeypatch, second_name
):
    import os

    state = EnvState(tmp_path)
    with state.record_step(state={}):
        pass
    first_manifest = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    replace = os.replace

    def delayed_replace(source, destination):
        if Path(destination).name == "states.json" and not first_manifest.is_set():
            first_manifest.set()
            assert release.wait(5)
        replace(source, destination)

    def save_second():
        second_started.set()
        return state.save(second_name, {"value": 2})

    monkeypatch.setattr("rpent.session.base.os.replace", delayed_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(state.save, "first.json", {"value": 1})
        try:
            assert first_manifest.wait(3)
            second = pool.submit(save_second)
            assert second_started.wait(3)
            assert not second.done()
        finally:
            release.set()
        assert first.result(timeout=3) == "first.json"
        assert second.result(timeout=3) == second_name
    manifest = json.loads((tmp_path / "states.json").read_text())
    expected = (
        {"first.json"} if second_name == "first.json" else {"first.json", second_name}
    )
    assert set(manifest["steps"][0]["artifacts"]) == expected
    if second_name == "first.json":
        history = list(
            (tmp_path / "_history" / "revisions" / "steps" / "00" / "first.json").glob(
                "00.rev*.json"
            )
        )
        assert len(history) == 1
        archived = json.loads(history[0].read_text(encoding="utf-8"))
        current = state.load("first.json")
        assert {json.dumps(current), json.dumps(archived)} == {
            json.dumps({"value": 1}),
            json.dumps({"value": 2}),
        }
    else:
        assert state.load("first.json") == {"value": 1}
        assert state.load(second_name) == {"value": 2}
