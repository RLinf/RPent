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

"""Unit tests for read-only stateless observation collection."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.context.types import infer_image_media_type
from rpent.planner.driver.observation import (
    collect_observation,
    extract_observation,
)
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit

_PNG_HEADER = b"\x89PNG\r\n\x1a\n"
_JPEG_HEADER = b"\xff\xd8\xff\xe0"
_GIF_HEADER = b"GIF89a"
_WEBP_HEADER = b"RIFF\x00\x00\x00\x00WEBP"


class _StateLessToolkit(Toolkit):
    _capture_observations = False

    def __init__(self) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=None,
            memory=None,
        )


class _StubToolkit:
    def __init__(self, state: Any) -> None:
        self._state = state

    @property
    def optional_state(self) -> Any:
        return self._state


class _HostPolicyStub(CodePolicyTools):
    def __init__(
        self,
        *,
        state: Any = None,
        has_observe: bool = False,
        observe_result: ToolResult | None = None,
        has_view: bool = True,
        view_result: ToolResult | None = None,
        execution_uncertain: bool = False,
    ) -> None:
        self._state = state
        self._has_observe = has_observe
        self._observe_result = observe_result
        self._has_view = has_view
        self._view_result = view_result
        self._execution_uncertain_flag = execution_uncertain
        self.calls: list[tuple[str, dict[str, Any]]] = []

    @property
    def execution_uncertain(self) -> bool:
        return self._execution_uncertain_flag

    @property
    def optional_state(self) -> Any:
        return self._state

    def has_underlying_tool(self, name: str) -> bool:
        if name == "observe":
            return self._has_observe
        if name == "view_env_state":
            return self._has_view
        return False

    def execute_host_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.calls.append((name, dict(arguments)))
        if name == "observe":
            assert self._observe_result is not None
            return self._observe_result
        assert self._view_result is not None
        return self._view_result


@dataclass
class _FakeRecord:
    step_idx: int
    blob: dict[str, Any]
    artifacts: set[str] = field(default_factory=set)

    def to_blob(self) -> dict[str, Any]:
        return self.blob


class _FakeState:
    def __init__(
        self,
        record: _FakeRecord | None,
        files: dict[str, bytes] | None = None,
        *,
        records_by_step: dict[int, _FakeRecord] | None = None,
    ) -> None:
        self._record = record
        self._records_by_step = dict(records_by_step or {})
        if record is not None:
            self._records_by_step.setdefault(record.step_idx, record)
        self._files = dict(files or {})
        self.write_calls: list[str] = []

    def latest_record(self) -> _FakeRecord | None:
        return self._record

    def get(self, idx: int) -> _FakeRecord:
        if idx == -1 and self._record is not None:
            return self._record
        if idx in self._records_by_step:
            return self._records_by_step[idx]
        raise LookupError(f"no step {idx}")

    def load_bytes(self, name: str, *, step: int | None = -1) -> bytes:
        del step
        if name not in self._files:
            raise FileNotFoundError(name)
        return self._files[name]

    def save(self, *args: Any, **kwargs: Any) -> None:
        self.write_calls.append("save")
        raise AssertionError("ObservationCollector must not mutate state")


class _GetOnlyEmptyState:
    def latest_record(self) -> None:
        return None

    def get(self, idx: int) -> Any:
        raise LookupError(f"no step {idx}")


def test_infer_image_media_type_magic_bytes_and_fallback() -> None:
    assert infer_image_media_type(_JPEG_HEADER + b"body") == "image/jpeg"
    assert infer_image_media_type(_PNG_HEADER + b"body") == "image/png"
    assert infer_image_media_type(_GIF_HEADER + b"body") == "image/gif"
    assert infer_image_media_type(_WEBP_HEADER + b"body") == "image/webp"
    # Magic bytes override misleading filename extension.
    assert (
        infer_image_media_type(_JPEG_HEADER + b"body", fallback_name="cam.png")
        == "image/jpeg"
    )
    assert (
        infer_image_media_type(_PNG_HEADER + b"body", fallback_name="cam.jpg")
        == "image/png"
    )
    # Unknown header falls back to extension, then image/png.
    assert infer_image_media_type(b"raw", fallback_name="cam.jpeg") == "image/jpeg"
    assert infer_image_media_type(b"raw", fallback_name="cam.webp") == "image/webp"
    assert infer_image_media_type(b"raw", fallback_name="cam.gif") == "image/gif"
    assert infer_image_media_type(b"raw") == "image/png"


def test_collect_when_toolkit_state_is_missing() -> None:
    # A Toolkit without state raises on .state but exposes optional_state == None.
    snap_stateless = collect_observation(_StateLessToolkit())
    assert snap_stateless.state is None
    assert snap_stateless.text == "No environment state available."
    assert snap_stateless.images == ()
    assert snap_stateless.step_index is None

    snap_none = collect_observation(
        _StubToolkit(None)  # type: ignore[arg-type]
    )
    assert snap_none.state is None
    assert snap_none.text == "No environment state available."
    assert snap_none.images == ()
    assert snap_none.step_index is None


def test_collect_when_no_record_available() -> None:
    snap_empty = collect_observation(
        _StubToolkit(_FakeState(None))  # type: ignore[arg-type]
    )
    assert snap_empty.state is None
    assert snap_empty.text == "No observation steps recorded yet."
    assert snap_empty.images == ()
    assert snap_empty.step_index is None

    snap_lookup = collect_observation(
        _StubToolkit(_GetOnlyEmptyState())  # type: ignore[arg-type]
    )
    assert snap_lookup.state is None
    assert snap_lookup.text == "No observation steps recorded yet."
    assert snap_lookup.images == ()
    assert snap_lookup.step_index is None


def test_collect_prefers_view_env_state_and_matches_camera_names_by_bytes() -> None:
    front_bytes = _PNG_HEADER + b"front-camera-payload"
    wrist_bytes = _JPEG_HEADER + b"wrist-camera-payload"
    dup_bytes = _PNG_HEADER + b"duplicate-payload"

    record = _FakeRecord(
        step_idx=7,
        blob={"step_idx": 7, "stale": True},
        artifacts={
            "front_rgb.png",
            "wrist_cam.jpg",
            "dup_a.png",
            "dup_b.png",
            "notes.json",
        },
    )
    env_state = _FakeState(
        record,
        files={
            "front_rgb.png": front_bytes,
            "wrist_cam.jpg": wrist_bytes,
            "dup_a.png": dup_bytes,
            "dup_b.png": dup_bytes,
            "notes.json": b"{}",
        },
    )
    view_result = ToolResult(
        data={
            "state": {
                "ee_pos": [0.1, 0.2, 0.3],
                "image": "strip-me",
                "nested": {"images": ["strip-me-too"], "keep": True},
            },
            "images": [
                {},
                {"camera": "wrist_cam"},
                {},
            ],
        },
        images=[front_bytes, wrist_bytes, dup_bytes],
    )
    host_policy = _HostPolicyStub(
        state=env_state, has_view=True, view_result=view_result
    )

    snapshot = collect_observation(
        host_policy,  # type: ignore[arg-type]
    )

    assert host_policy.calls == [("view_env_state", {})]
    assert snapshot.step_index == 7
    assert snapshot.state == {"ee_pos": [0.1, 0.2, 0.3], "nested": {"keep": True}}
    assert json.loads(snapshot.text) == snapshot.state
    assert len(snapshot.images) == 3

    # Unlabeled image 0 byte-matched to front_rgb.png.
    assert (
        snapshot.images[0].label == "Current camera: front_rgb (pixel_xy=[column,row])"
    )
    assert snapshot.images[0].data == front_bytes
    assert snapshot.images[0].media_type == "image/png"

    # Labeled image 1 preserves explicit camera metadata without byte matching.
    assert (
        snapshot.images[1].label == "Current camera: wrist_cam (pixel_xy=[column,row])"
    )
    assert snapshot.images[1].data == wrist_bytes
    assert snapshot.images[1].media_type == "image/jpeg"

    # Ambiguous byte match (two artifacts share dup_bytes) falls back to camera_2.
    assert (
        snapshot.images[2].label == "Current camera: camera_2 (pixel_xy=[column,row])"
    )
    assert snapshot.images[2].data == dup_bytes
    assert snapshot.images[2].media_type == "image/png"
    assert env_state.write_calls == []


def test_collect_falls_back_on_view_env_state_failure_and_errors_when_no_record() -> (
    None
):
    record = _FakeRecord(
        step_idx=3,
        blob={"step_idx": 3, "state": {"from_record": True}},
        artifacts={"cam.jpg"},
    )
    env_state = _FakeState(record, files={"cam.jpg": _JPEG_HEADER + b"fallback"})

    # When view_env_state errors and env_state has a latest_record, fall back to it.
    failing_policy = _HostPolicyStub(
        state=env_state,
        has_view=True,
        view_result=ToolResult(
            data={"error": "sensor busy"},
            execution_uncertain=True,
        ),
    )
    snap_fallback = collect_observation(
        failing_policy,  # type: ignore[arg-type]
    )
    assert failing_policy.calls == [("view_env_state", {})]
    assert snap_fallback.is_error is False
    assert snap_fallback.step_index == 3
    assert snap_fallback.state == {"step_idx": 3, "state": {"from_record": True}}
    assert len(snap_fallback.images) == 1
    assert snap_fallback.execution_uncertain is True

    # When view_env_state errors and env_state has no record, return an error snapshot.
    empty_state = _FakeState(None)
    failing_empty_policy = _HostPolicyStub(
        state=empty_state,
        has_view=True,
        view_result=ToolResult(
            data={"error": "sensor busy"},
            execution_uncertain=True,
        ),
    )
    snap_err = collect_observation(
        failing_empty_policy,  # type: ignore[arg-type]
    )
    assert snap_err.is_error is True
    assert snap_err.error == "sensor busy"
    assert snap_err.state == {}
    assert snap_err.text == "sensor busy"
    assert snap_err.images == ()
    assert snap_err.step_index is None
    assert snap_err.execution_uncertain is True

    missing_view_policy = _HostPolicyStub(state=env_state, has_view=False)
    snap_missing = collect_observation(
        missing_view_policy,  # type: ignore[arg-type]
    )
    assert missing_view_policy.calls == []
    assert snap_missing.is_error is False
    assert snap_missing.step_index == 3
    assert snap_missing.state == {"step_idx": 3, "state": {"from_record": True}}


def test_full_state_dict_not_truncated_by_depth_or_length_only_strips_images() -> None:
    deep_payload = "v" * 5500
    original_blob: dict[str, Any] = {
        "step_idx": 9,
        "image": "top-level-blob",
        "images": ["ignored"],
        "l1": {
            "l2": {
                "l3": {
                    "l4": {
                        "l5": {
                            "l6": {
                                "deep_text": deep_payload,
                                "image": "deep-image-blob",
                                "images": ["deep-images"],
                                "nums": [1, 2, 3],
                            }
                        }
                    }
                }
            }
        },
    }
    record = _FakeRecord(step_idx=9, blob=copy.deepcopy(original_blob))
    state = _FakeState(record)
    snapshot = collect_observation(_StubToolkit(state))  # type: ignore[arg-type]

    assert snapshot.state is not None
    assert "image" not in snapshot.state
    assert "images" not in snapshot.state
    leaf = snapshot.state["l1"]["l2"]["l3"]["l4"]["l5"]["l6"]
    assert leaf["deep_text"] == deep_payload
    assert len(leaf["deep_text"]) == 5500
    assert leaf["nums"] == [1, 2, 3]
    assert "image" not in leaf
    assert "images" not in leaf
    assert len(snapshot.text) > 5500

    # Read-only guarantee: original record blob was not mutated.
    assert record.blob == original_blob
    assert state.write_calls == []


def test_collect_and_extract_respect_no_images_max_images_and_max_total_bytes() -> None:
    img1 = _PNG_HEADER + b"a" * 2  # 10 bytes
    img2 = _JPEG_HEADER + b"b" * 16  # 20 bytes
    img3 = _PNG_HEADER + b"c" * 2  # 10 bytes

    # Test on latest_record() fallback path.
    record = _FakeRecord(
        step_idx=2,
        blob={"step_idx": 2, "state": {"ok": True}},
        artifacts={"01_front.png", "02_wrist.jpeg", "03_side.png"},
    )
    state = _FakeState(
        record,
        files={
            "01_front.png": img1,
            "02_wrist.jpeg": img2,
            "03_side.png": img3,
        },
    )
    toolkit = _StubToolkit(state)

    snap_no_img = collect_observation(
        toolkit,  # type: ignore[arg-type]
        no_images=True,
    )
    assert snap_no_img.step_index == 2
    assert snap_no_img.images == ()

    snap_max_img = collect_observation(
        toolkit,  # type: ignore[arg-type]
        max_images=2,
    )
    assert [img.label for img in snap_max_img.images] == [
        "Current camera: 01_front (pixel_xy=[column,row])",
        "Current camera: 02_wrist (pixel_xy=[column,row])",
    ]
    assert snap_max_img.images[0].media_type == "image/png"
    assert snap_max_img.images[1].media_type == "image/jpeg"

    # Budget of 20 bytes fits 01_front (10B), skips 02_wrist (20B), fits 03_side (10B).
    snap_max_bytes = collect_observation(
        toolkit,  # type: ignore[arg-type]
        max_total_image_bytes=20,
    )
    assert [img.label for img in snap_max_bytes.images] == [
        "Current camera: 01_front (pixel_xy=[column,row])",
        "Current camera: 03_side (pixel_xy=[column,row])",
    ]
    assert sum(len(img.data) for img in snap_max_bytes.images) == 20

    # Test the same limits on extract_observation (view_env_state path).
    view_res = ToolResult(
        data={
            "step": 2,
            "ok": True,
            "images": [
                {"label": "Custom Front"},
                {"camera": "wrist"},
                {"camera": "side"},
            ],
        },
        images=[img1, img2, img3],
    )
    _, imgs_none, step = extract_observation(view_res, no_images=True)
    assert step == 2
    assert imgs_none == []

    _, imgs_capped, _ = extract_observation(
        view_res, no_images=False, max_images=2, max_total_image_bytes=100
    )
    assert [img.label for img in imgs_capped] == [
        "Custom Front (pixel_xy=[column,row])",
        "Current camera: wrist (pixel_xy=[column,row])",
    ]

    _, imgs_budgeted, _ = extract_observation(
        view_res, no_images=False, max_images=8, max_total_image_bytes=20
    )
    assert [img.label for img in imgs_budgeted] == [
        "Custom Front (pixel_xy=[column,row])",
        "Current camera: side (pixel_xy=[column,row])",
    ]


def test_empty_zero_byte_images_are_skipped_in_extract_and_collect() -> None:
    valid_img = _PNG_HEADER + b"valid"

    # 1) extract_observation skips 0-byte images while preserving metadata alignment.
    view_res = ToolResult(
        data={
            "step": 4,
            "ok": True,
            "images": [
                {"camera": "empty_cam"},
                {"camera": "front_cam"},
                {"camera": "also_empty"},
            ],
        },
        images=[b"", valid_img, b""],
    )
    _, extracted_imgs, step = extract_observation(view_res, no_images=False)
    assert step == 4
    assert len(extracted_imgs) == 1
    assert (
        extracted_imgs[0].label == "Current camera: front_cam (pixel_xy=[column,row])"
    )
    assert extracted_imgs[0].data == valid_img

    # 2) ObservationCollector.collect() fallback path skips 0-byte artifact files.
    record = _FakeRecord(
        step_idx=4,
        blob={"step_idx": 4, "ok": True},
        artifacts={"01_empty.png", "02_front.png", "03_zero.jpg"},
    )
    state = _FakeState(
        record,
        files={
            "01_empty.png": b"",
            "02_front.png": valid_img,
            "03_zero.jpg": b"",
        },
    )
    snap = collect_observation(_StubToolkit(state))  # type: ignore[arg-type]
    assert len(snap.images) == 1
    assert snap.images[0].label == "Current camera: 02_front (pixel_xy=[column,row])"
    assert snap.images[0].data == valid_img


def test_strip_images_safely_serializes_bytes_and_ndarray_like_objects() -> None:
    class _FakeArray:
        def __init__(
            self,
            shape: tuple[int, ...],
            dtype: str,
            data: Any = None,
            *,
            fail_tolist: bool = False,
            include_tolist: bool = True,
        ) -> None:
            self.shape = shape
            self.dtype = dtype
            size = 1
            for d in shape:
                size *= d
            self.size = size
            self._data = data
            self._fail_tolist = fail_tolist
            if not include_tolist:
                self.tolist = None  # type: ignore[assignment]

        def tolist(self) -> Any:
            if self._fail_tolist:
                raise RuntimeError("cannot convert")
            return self._data

    blob: dict[str, Any] = {
        "raw_bytes": b"\x00\x01\x02\x03",
        "raw_bytearray": bytearray(b"hello"),
        "raw_memoryview": memoryview(b"abcdef"),
        "small_vec": _FakeArray((3,), "float32", [0.1, 0.2, 0.3]),
        "large_img_array": _FakeArray((128, 128, 3), "uint8", []),
        "unconvertible_small": _FakeArray((2, 2), "float64", fail_tolist=True),
        "no_tolist_small": _FakeArray((4,), "int32", include_tolist=False),
        "nested": [
            {"buf": b"xy", "arr": _FakeArray((10, 10), "float32", [])},
        ],
    }
    record = _FakeRecord(step_idx=1, blob=blob)
    state = _FakeState(record)
    snap = collect_observation(_StubToolkit(state))  # type: ignore[arg-type]

    assert snap.state is not None
    assert snap.state["raw_bytes"] == "<bytes len=4>"
    assert snap.state["raw_bytearray"] == "<bytes len=5>"
    assert snap.state["raw_memoryview"] == "<bytes len=6>"
    assert snap.state["small_vec"] == [0.1, 0.2, 0.3]
    assert snap.state["large_img_array"] == "<ndarray shape=(128, 128, 3) dtype=uint8>"
    assert snap.state["unconvertible_small"] == "<ndarray shape=(2, 2) dtype=float64>"
    assert snap.state["no_tolist_small"] == "<ndarray shape=(4,) dtype=int32>"
    assert snap.state["nested"] == [
        {"buf": "<bytes len=2>", "arr": "<ndarray shape=(10, 10) dtype=float32>"}
    ]
    assert json.loads(snap.text) == snap.state


def test_collect_prefers_observe_handles_native_finish_and_errors() -> None:
    img = _PNG_HEADER + b"live-frame"
    record = _FakeRecord(step_idx=1, blob={"step_idx": 1, "stale": True})
    env_state = _FakeState(record)

    # 1) observe is preferred over view_env_state and propagates native_finish.
    finish_payload = {
        "_finish": True,
        "status": "success",
        "step": 2,
        "images": [
            {
                "camera": "front",
                "observation_id": "obs_42",
                "image_width": 640,
                "image_height": 480,
            }
        ],
    }
    policy = _HostPolicyStub(
        state=env_state,
        has_observe=True,
        observe_result=ToolResult(data=finish_payload, images=[img]),
        has_view=True,
        view_result=ToolResult(data={"state": {"should_not_be_called": True}}),
    )
    snap = collect_observation(
        policy,  # type: ignore[arg-type]
    )
    assert policy.calls == [("observe", {})]
    assert snap.is_error is False
    assert snap.cancelled is False
    assert snap.native_finish == finish_payload
    assert snap.native_stop_reason == "native_task_success"
    assert len(snap.images) == 1
    assert "pixel_xy=[column,row]" in snap.images[0].label

    # 1b) observe preserves explicit stop_reason and does not let stale env_state
    # artifacts wipe fresh camera labels/metadata.
    stale_record = _FakeRecord(
        step_idx=1,
        blob={"step_idx": 1},
        artifacts={"stale_cam.png"},
    )
    stale_env_state = _FakeState(
        stale_record,
        files={"stale_cam.png": _PNG_HEADER + b"different-stale-bytes"},
    )
    custom_finish_payload = {
        "_finish": True,
        "stop_reason": "episode_goal_reached",
        "images": [{"label": "Live Overhead", "camera": "overhead"}],
    }
    fresh_policy = _HostPolicyStub(
        state=stale_env_state,
        has_observe=True,
        observe_result=ToolResult(data=custom_finish_payload, images=[img]),
    )
    fresh_snap = collect_observation(fresh_policy)  # type: ignore[arg-type]
    assert fresh_snap.native_stop_reason == "episode_goal_reached"
    assert len(fresh_snap.images) == 1
    assert fresh_snap.images[0].label == "Live Overhead (pixel_xy=[column,row])"

    # 1c) observe cancellation sets cancelled=True and is_error=False.
    cancel_policy = _HostPolicyStub(
        state=env_state,
        has_observe=True,
        observe_result=ToolResult(
            data={
                "error": "operation cancelled",
                "code": "tool_cancelled",
                "interrupted": True,
            }
        ),
    )
    cancel_snap = collect_observation(cancel_policy)  # type: ignore[arg-type]
    assert cancel_snap.cancelled is True
    assert cancel_snap.is_error is False
    assert cancel_snap.error == "operation cancelled"

    # 2) observe error returns is_error=True without falling back to stale record.
    err_policy = _HostPolicyStub(
        state=env_state,
        has_observe=True,
        observe_result=ToolResult(data={"error": "camera timeout"}),
        has_view=True,
        view_result=ToolResult(data={"state": {"should_not_be_called": True}}),
        execution_uncertain=True,
    )
    err_snap = collect_observation(
        err_policy,  # type: ignore[arg-type]
    )
    assert err_policy.calls == [("observe", {})]
    assert err_snap.is_error is True
    assert err_snap.error == "camera timeout"
    assert err_snap.state == {}
    assert err_snap.images == ()
    assert err_snap.step_index is None
    assert err_snap.execution_uncertain is True


def test_extract_observation_preserves_metadata_when_env_state_has_no_record() -> None:
    img = _PNG_HEADER + b"no-disk-record"
    empty_env_state = _FakeState(None)
    view_res = ToolResult(
        data={
            "state": {"ok": True},
            "images": [{"label": "Custom Front Label", "camera": "front_cam"}],
        },
        images=[img],
    )
    _, turn_images, step_idx = extract_observation(
        view_res,
        no_images=False,
        env_state=empty_env_state,
    )
    assert step_idx is None
    assert len(turn_images) == 1
    assert turn_images[0].label == "Custom Front Label (pixel_xy=[column,row])"


def test_early_return_fallback_preserves_execution_uncertain() -> None:
    # 1) env_state is None with policy_tools.execution_uncertain=True.
    policy_no_state = _HostPolicyStub(
        state=None,
        has_observe=False,
        has_view=False,
        execution_uncertain=True,
    )
    snap_no_state = collect_observation(
        policy_no_state,  # type: ignore[arg-type]
    )
    assert snap_no_state.state is None
    assert snap_no_state.execution_uncertain is True

    # 2) env_state has no recorded steps yet with policy_tools.execution_uncertain=True.
    policy_empty_state = _HostPolicyStub(
        state=_FakeState(None),
        has_observe=False,
        has_view=False,
        execution_uncertain=True,
    )
    snap_empty_state = collect_observation(
        policy_empty_state,  # type: ignore[arg-type]
    )
    assert snap_empty_state.state is None
    assert snap_empty_state.execution_uncertain is True


def test_observation_collector_sanitizes_non_finite_and_uncloneable_values() -> None:
    """ObservationCollector handles NaN/Inf, non-deepcopyable objects, and strict JSON."""

    class _NoCopy:
        def __deepcopy__(self, memo: Any) -> Any:
            raise TypeError("cannot deepcopy _NoCopy")

        def __str__(self) -> str:
            return "<uncloneable-obj>"

    class _ImageKeyObj:
        def __str__(self) -> str:
            return "image"

    payload: dict[Any, Any] = {
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        "ninf_val": float("-inf"),
        "opaque": _NoCopy(),
        _ImageKeyObj(): "should-be-stripped",
        "ok": True,
    }
    policy = _HostPolicyStub(
        state=None,
        has_observe=True,
        observe_result=ToolResult(data=payload),
    )
    snap = collect_observation(policy, no_images=True)  # type: ignore[arg-type]
    assert snap.state is not None
    assert snap.state["nan_val"] == "nan"
    assert snap.state["inf_val"] == "inf"
    assert snap.state["ninf_val"] == "-inf"
    assert snap.state["opaque"] == "<uncloneable-obj>"
    assert "image" not in snap.state
    assert snap.state["ok"] is True
    # Strict JSON: allow_nan=False produced valid JSON with stringified non-finite floats.
    parsed = json.loads(snap.text)
    assert parsed == snap.state


def test_collect_observation_native_finish_stop_reason_defaults_by_status() -> None:
    """When _finish=True and stop_reason is absent, only status='success' defaults to native_task_success."""
    success_policy = _HostPolicyStub(
        state=None,
        has_observe=True,
        observe_result=ToolResult(data={"_finish": True, "status": "success"}),
    )
    failure_policy = _HostPolicyStub(
        state=None,
        has_observe=True,
        observe_result=ToolResult(data={"_finish": True, "status": "failure"}),
    )
    custom_policy = _HostPolicyStub(
        state=None,
        has_observe=True,
        observe_result=ToolResult(
            data={
                "_finish": True,
                "status": "failure",
                "stop_reason": "episode_terminated",
            }
        ),
    )

    assert (
        collect_observation(success_policy, no_images=True).native_stop_reason
        == "native_task_success"
    )  # type: ignore[arg-type]
    assert (
        collect_observation(failure_policy, no_images=True).native_stop_reason
        == "finish"
    )  # type: ignore[arg-type]
    assert (
        collect_observation(custom_policy, no_images=True).native_stop_reason
        == "episode_terminated"
    )  # type: ignore[arg-type]


def test_extract_observation_skips_disk_reads_when_labels_exist_and_preserves_string_cameras() -> (
    None
):
    """extract_observation skips EnvState artifact reads when all images are labeled, including string entries."""
    img1 = _PNG_HEADER + b"cam1"
    img2 = _JPEG_HEADER + b"cam2"

    class _NoDiskReadState:
        def latest_record(self) -> Any:
            raise AssertionError(
                "latest_record must not be called when step and labels exist"
            )

        def get(self, idx: int) -> Any:
            raise AssertionError(f"get({idx}) must not be called when labels exist")

        def load_bytes(self, name: str, *, step: int | None = -1) -> bytes:
            raise AssertionError(f"load_bytes({name!r}) must not be called")

    res = ToolResult(
        data={
            "step": 5,
            "state": {"ok": True},
            "images": ["front_cam", {"label": "Custom Wrist"}],
        },
        images=[img1, img2],
    )
    _, images, step_idx = extract_observation(
        res,
        no_images=False,
        env_state=_NoDiskReadState(),
    )
    assert step_idx == 5
    assert [img.label for img in images] == [
        "Current camera: front_cam (pixel_xy=[column,row])",
        "Custom Wrist (pixel_xy=[column,row])",
    ]


def test_extract_observation_uses_camera_images_mapping_without_disk_reads() -> None:
    """extract_observation labels view_env_state images from data['camera_images'] without disk re-reads."""
    front_img = _PNG_HEADER + b"front-frame"
    wrist_img = _JPEG_HEADER + b"wrist-frame"

    class _NoDiskReadState:
        def latest_record(self) -> Any:
            raise AssertionError(
                "latest_record must not be called when step and camera_images exist"
            )

        def get(self, idx: int) -> Any:
            raise AssertionError(f"get({idx}) must not be called")

        def load_bytes(self, name: str, *, step: int | None = -1) -> bytes:
            raise AssertionError(f"load_bytes({name!r}) must not be called")

    res = ToolResult(
        data={
            "step": 6,
            "state": {"ok": True},
            "camera_images": {
                "front_cam": "/tmp/camera_front_cam_ep000_s000006.png",
                "wrist_cam": "/tmp/camera_wrist_cam_ep000_s000006.png",
            },
        },
        images=[front_img, wrist_img],
    )
    obs_state, images, step_idx = extract_observation(
        res,
        no_images=False,
        env_state=_NoDiskReadState(),
    )
    assert step_idx == 6
    assert "camera_images" in obs_state
    assert [img.label for img in images] == [
        "Current camera: front_cam (pixel_xy=[column,row])",
        "Current camera: wrist_cam (pixel_xy=[column,row])",
    ]
    assert [img.data for img in images] == [front_img, wrist_img]
