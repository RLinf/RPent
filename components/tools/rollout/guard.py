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

"""Perception tool guard for ``components/tools/rollout/`` schemas.

Importing this module stays free of heavy simulator, SciPy, Pillow, and
``pydantic_ai`` dependencies so training loops can pass
``tool_guard_factory=PerceptionToolGuard`` directly to ``RolloutPlanner`` or
``tool_guard=PerceptionToolGuard(...)`` to ``validate_tool_calls_batch``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from jsonschema import Draft202012Validator


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def validate_relations(arguments: dict[str, Any]) -> None:
    """Validate cross-field box/z-range invariants not expressible in JSON Schema."""
    box = arguments.get("box")
    if box is not None:
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("box must be [row_min, col_min, row_max, col_max]")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("box must have row_min < row_max and col_min < col_max")
    for z_key in ("z_range_cm", "z_range_m"):
        z = arguments.get(z_key)
        if z is not None:
            if not isinstance(z, list) or len(z) != 2:
                raise ValueError(f"{z_key} must have 2 elements [low, high]")
            if z[0] > z[1]:
                raise ValueError(f"{z_key} must be [low,high] with low <= high")


class PerceptionToolGuard:
    """Enforce perception tool invariants (box/z-range bounds, seen views, and mask IDs).

    Satisfies :class:`rpent.planner.rollout.ToolGuard`. Pass
    ``tool_guard_factory=PerceptionToolGuard`` to
    :class:`~rpent.planner.rollout.RolloutPlanner` (or pass directly to
    :func:`~rpent.planner.rollout.validate_tool_calls_batch`) when using
    ``components/tools/rollout/``.
    """

    def __init__(self, *, enforce_seen_views: bool | None = None) -> None:
        self.enforce_seen_views = enforce_seen_views
        self.latest_step = 0
        self.default_camera: str | None = None
        self.seen_views: set[tuple[int, str]] = set()
        self.known_mask_ids: dict[str, tuple[int, str]] = {}
        self._max_parallel_read_calls = 1

    def on_opening(
        self,
        initial_observation_text: str,
        initial_image_cameras: Sequence[str],
        validators: Mapping[str, Draft202012Validator],
        readonly_tools: tuple[str, ...],
        *,
        max_parallel_read_calls: int,
    ) -> None:
        """Initialize camera, step, and view state from the opening payload."""
        self._max_parallel_read_calls = max_parallel_read_calls
        # readonly_tools lists parallelizable measurement/query tools only;
        # view-acquisition tools that reveal unseen cameras must run solo.
        for name in readonly_tools:
            validator = validators.get(name)
            if validator is None:
                continue
            cam_prop = validator.schema.get("properties", {}).get("camera")
            if isinstance(cam_prop, dict) and (
                cam_prop.get("default") == "all"
                or (
                    isinstance(cam_prop.get("enum"), list) and "all" in cam_prop["enum"]
                )
            ):
                raise ValueError(
                    f"View-acquisition tool {name!r} must not be listed in "
                    "readonly_tools; keep view-fetching tools solo so they can "
                    "reveal and record unseen cameras."
                )

        opening = _json_object(initial_observation_text) or {}
        step = opening.get("step")
        if type(step) is not int and isinstance(opening.get("state"), dict):
            step = opening["state"].get("step")
        self.latest_step = step if type(step) is int else 0
        cameras = initial_image_cameras
        if not cameras and isinstance(opening.get("images"), list):
            cameras = [
                i.get("camera") for i in opening["images"] if isinstance(i, dict)
            ]
        physical = [str(c) for c in cameras if c]
        self.default_camera = self._infer_default_camera(validators, physical)
        self.seen_views = {(self.latest_step, cam) for cam in physical}
        self.known_mask_ids = {}

    @staticmethod
    def _infer_default_camera(
        validators: Mapping[str, Draft202012Validator],
        opening_cameras: Sequence[str],
    ) -> str | None:
        excluded = {None, "all", "none"}
        for validator in validators.values():
            prop = validator.schema.get("properties", {}).get("camera", {})
            if isinstance(prop, dict):
                default = prop.get("default")
                if isinstance(default, str) and default not in excluded:
                    return default
        if opening_cameras:
            return opening_cameras[0]
        for prop_name in ("camera", "observe"):
            for validator in validators.values():
                prop = validator.schema.get("properties", {}).get(prop_name, {})
                if not isinstance(prop, dict):
                    continue
                enum_vals = prop.get("enum")
                if isinstance(enum_vals, list):
                    for val in enum_vals:
                        if isinstance(val, str) and val not in excluded:
                            return val
        return None

    def validate_call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        is_readonly: bool,
        batch_size: int,
    ) -> tuple[str, str] | None:
        """Check perception bounds, mask binding, and displayed-view constraints."""
        try:
            validate_relations(arguments)
        except ValueError as exc:
            return (
                "tool_arguments",
                f"Invalid tool arguments: {exc}. "
                "Follow the declared required fields and value ranges. No tool executed.",
            )
        if not is_readonly:
            return None

        check_views = (
            bool(self.seen_views)
            if self.enforce_seen_views is None
            else self.enforce_seen_views
        )
        enforce_masks = (
            check_views or self._max_parallel_read_calls > 1 or batch_size > 1
        )

        step, camera = arguments.get("step"), arguments.get("camera")
        mid = arguments.get("mask_id")
        if mid is not None and enforce_masks:
            if not isinstance(mid, str):
                return (
                    "tool_arguments",
                    f"Invalid tool arguments: mask_id must be a string, got {mid!r}. "
                    "No tool executed.",
                )
            if mid not in self.known_mask_ids:
                return (
                    "tool_unknown_mask_id",
                    f"Unknown mask_id {mid!r}. Only reference a mask_id returned "
                    "by an earlier turn (never guess a mask_id in the same turn). "
                    "No tool executed.",
                )
            bound_step, bound_cam = self.known_mask_ids[mid]
            if camera is not None and (
                not isinstance(camera, str) or camera != bound_cam
            ):
                return (
                    "tool_arguments",
                    f"Invalid tool arguments: mask_id {mid!r} belongs to camera "
                    f"{bound_cam!r}, got {camera!r}. No tool executed.",
                )
            if step is not None and (type(step) is not int or step != bound_step):
                return (
                    "tool_arguments",
                    f"Invalid tool arguments: mask_id {mid!r} belongs to step "
                    f"{bound_step!r}, got {step!r}. No tool executed.",
                )
        elif mid is None and check_views:
            if step is not None and type(step) is not int:
                return (
                    "tool_arguments",
                    f"Invalid tool arguments: step must be an integer, got {step!r}. "
                    "No tool executed.",
                )
            if camera is not None and not isinstance(camera, str):
                return (
                    "tool_arguments",
                    f"Invalid tool arguments: camera must be a string, got {camera!r}. "
                    "No tool executed.",
                )
            step = self.latest_step if step is None else step
            camera = self.default_camera if camera is None else camera
            # A text-only query may ask for a new camera at the latest step.
            latest_text_only = (
                arguments.get("prompt") is not None
                and arguments.get("point") is None
                and arguments.get("box") is None
                and step == self.latest_step
            )
            if (
                not latest_text_only
                and camera is not None
                and (step, camera) not in self.seen_views
            ):
                return (
                    "tool_unseen_view",
                    f"View (step={step}, camera={camera!r}) has not been "
                    "displayed yet. Request it before measuring. No tool executed.",
                )
        return None

    def _record_views(self, observation: Mapping[str, Any]) -> None:
        step = observation.get("step")
        view_step = step if type(step) is int else self.latest_step
        if type(step) is int:
            self.latest_step = max(self.latest_step, step)
        for item in observation.get("images") or ():
            camera = item.get("camera") if isinstance(item, dict) else None
            if camera:
                self.seen_views.add((view_step, str(camera)))

    def on_tool_result(self, tool_name: str, text: str, *, is_readonly: bool) -> None:
        """Record displayed views, monotonic step progress, and returned mask IDs."""
        data = _json_object(text)
        if not data or data.get("error"):
            return
        if not is_readonly:
            final_state = data.get("final_state")
            if isinstance(final_state, dict) and type(final_state.get("step")) is int:
                self.latest_step = max(self.latest_step, final_state["step"])
            elif type(data.get("step")) is int and "mask_id" not in data:
                self.latest_step = max(self.latest_step, data["step"])
            observation = data.get("observation")
            if isinstance(observation, dict):
                self._record_views(observation)
            elif isinstance(data.get("images"), list):
                self._record_views(data)
        mid = data.get("mask_id")
        if isinstance(mid, str) and mid:
            step, camera = data.get("step"), data.get("camera")
            self.known_mask_ids[mid] = (
                step if type(step) is int else self.latest_step,
                camera
                if isinstance(camera, str) and camera
                else self.default_camera or "",
            )
