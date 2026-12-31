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

"""Stateful perception context guard for :class:`~rpent.planner.rollout.RolloutPlanner`.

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


class PerceptionToolGuard:
    """Enforce cross-turn perception context invariants (seen views and mask IDs).

    Satisfies :class:`rpent.planner.rollout.ToolGuard`. Pass
    ``tool_guard_factory=PerceptionToolGuard`` to
    :class:`~rpent.planner.rollout.RolloutPlanner` (or pass directly to
    :func:`~rpent.planner.rollout.validate_tool_calls_batch`) to block
    measurements on undisplayed views or guessed same-turn ``mask_id`` values.
    """

    def __init__(self, *, enforce_seen_views: bool | None = None) -> None:
        self.enforce_seen_views = enforce_seen_views
        self.latest_step = 0
        self.default_camera: str | None = None
        self.tool_default_cameras: dict[str, str] = {}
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
        if not cameras and isinstance(opening.get("cameras"), list):
            cameras = [c for c in opening["cameras"] if isinstance(c, str)]
        physical = [str(c) for c in cameras if c]
        self.default_camera = self._infer_default_camera(validators, physical)
        self.tool_default_cameras = self._infer_tool_default_cameras(
            validators, physical, self.default_camera
        )
        self.seen_views = {(self.latest_step, cam) for cam in physical}
        self.known_mask_ids = {}

    @staticmethod
    def _infer_tool_default_cameras(
        validators: Mapping[str, Draft202012Validator],
        opening_cameras: Sequence[str],
        fallback: str | None,
    ) -> dict[str, str]:
        excluded = {None, "all", "none"}
        defaults: dict[str, str] = {}
        for tool_name, validator in validators.items():
            prop = validator.schema.get("properties", {}).get("camera")
            if not isinstance(prop, dict):
                continue
            default = prop.get("default")
            if isinstance(default, str) and default not in excluded:
                defaults[tool_name] = default
                continue
            enum_vals = prop.get("enum")
            allowed = (
                [v for v in enum_vals if isinstance(v, str) and v not in excluded]
                if isinstance(enum_vals, list)
                else None
            )
            if opening_cameras:
                if allowed is None:
                    defaults[tool_name] = opening_cameras[0]
                    continue
                matched = next((c for c in opening_cameras if c in allowed), None)
                if matched is not None:
                    defaults[tool_name] = matched
                    continue
            if allowed:
                defaults[tool_name] = allowed[0]
            elif fallback is not None:
                defaults[tool_name] = fallback
        return defaults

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
        """Check mask-ID bindings and displayed-view constraints."""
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
        selection = arguments.get("selection")
        mid = arguments.get("mask_id")
        if mid is None and isinstance(selection, Mapping):
            mid = selection.get("mask_id")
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
            if step is not None:
                if type(step) is not int:
                    return (
                        "tool_arguments",
                        f"Invalid tool arguments: step must be an integer, got {step!r}. "
                        "No tool executed.",
                    )
                resolved_step = self.latest_step if step == -1 else step
                if resolved_step != bound_step:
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
            step = self.latest_step if step in (None, -1) else step
            camera = (
                self.tool_default_cameras.get(name, self.default_camera)
                if camera is None
                else camera
            )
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
        for cam in observation.get("cameras") or ():
            if isinstance(cam, str) and cam:
                self.seen_views.add((view_step, cam))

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
            elif isinstance(data.get("images"), list) or isinstance(
                data.get("cameras"), list
            ):
                self._record_views(data)
        mid = data.get("mask_id")
        if isinstance(mid, str) and mid:
            step, camera = data.get("step"), data.get("camera")
            self.known_mask_ids[mid] = (
                step if type(step) is int else self.latest_step,
                camera
                if isinstance(camera, str) and camera
                else self.tool_default_cameras.get(tool_name, self.default_camera)
                or "",
            )
