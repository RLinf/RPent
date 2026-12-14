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

"""Observation state extraction and camera-label matching for stateless turns."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from rpent.planner.stateless.contracts import TurnImage
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.tools.base import ToolResult

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})


def _format_camera_label(
    meta: Mapping[str, Any], index: int, *, include_pixel_source: bool = False
) -> str:
    custom_label = meta.get("label")
    if isinstance(custom_label, str) and custom_label.strip():
        return custom_label
    camera = str(meta.get("camera") or f"camera_{index}")
    robot_camera = meta.get("robot_camera")
    display_camera = (
        f"{camera} ({robot_camera})"
        if isinstance(robot_camera, str) and robot_camera and robot_camera != camera
        else camera
    )
    if include_pixel_source:
        obs_id, width, height = (
            meta.get("observation_id"),
            meta.get("width"),
            meta.get("height"),
        )
        if obs_id is not None and width is not None and height is not None:
            return (
                f"Current camera: {display_camera}; observation_id={obs_id}; "
                f"image_width={width}, image_height={height}; "
                "pixel_xy=[column,row] (zero-based)"
            )
    return f"Current camera: {display_camera}"


def _match_image_artifacts_by_bytes(
    images: list[bytes],
    *,
    env_state: Any | None,
    step_idx: int | None,
) -> list[dict[str, Any]]:
    """Match returned image bytes to EnvState artifact filenames for a single step."""
    if env_state is None or not images:
        return []
    try:
        record = (
            env_state.get(step_idx)
            if step_idx is not None
            else env_state.latest_record()
        )
    except LookupError:
        return []
    if record is None:
        return []
    by_bytes: dict[bytes, list[str]] = {}
    for name in sorted(record.artifacts):
        if Path(name).suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        try:
            raw = env_state.load_bytes(name, step=record.step_idx)
        except FileNotFoundError:
            continue
        by_bytes.setdefault(raw, []).append(Path(name).stem)
    return [
        {"camera": stems[0]}
        if (stems := by_bytes.get(img_bytes)) and len(stems) == 1
        else {}
        for img_bytes in images
    ]


def extract_observation(
    result: ToolResult,
    *,
    no_images: bool,
    include_pixel_source: bool = False,
    env_state: Any | None = None,
) -> tuple[dict[str, Any], list[TurnImage]]:
    """Extract normalized state dict and labeled turn images from a tool result."""
    data = result.data if isinstance(result.data, Mapping) else {}
    if isinstance(data.get("state"), Mapping) and set(data.keys()) <= {
        "state",
        "images",
    }:
        obs_state = deepcopy(dict(data["state"]))
    else:
        obs_state = {
            key: deepcopy(value) for key, value in data.items() if key != "images"
        }

    images_meta = data.get("images")
    raw_meta_list: list[Any] = images_meta if isinstance(images_meta, list) else []
    byte_matched: list[dict[str, Any]] | None = None
    if not no_images and result.images and env_state is not None:
        raw_step = data.get("step")
        step_idx = raw_step if type(raw_step) is int else None
        byte_matched = _match_image_artifacts_by_bytes(
            result.images, env_state=env_state, step_idx=step_idx
        )
    turn_images: list[TurnImage] = []
    if not no_images and result.images:
        for index, img_bytes in enumerate(result.images):
            meta = (
                dict(raw_meta_list[index])
                if index < len(raw_meta_list)
                and isinstance(raw_meta_list[index], Mapping)
                else {}
            )
            if byte_matched is not None:
                matched = byte_matched[index] if index < len(byte_matched) else {}
                matched_stem = matched.get("camera")
                meta.pop("label", None)
                if isinstance(matched_stem, str) and matched_stem:
                    robot_camera = meta.get("camera")
                    if (
                        isinstance(robot_camera, str)
                        and robot_camera
                        and robot_camera != matched_stem
                    ):
                        meta["robot_camera"] = robot_camera
                    meta["camera"] = matched_stem
                else:
                    meta.pop("camera", None)
                    meta.pop("robot_camera", None)
            label = _format_camera_label(
                meta, index, include_pixel_source=include_pixel_source
            )
            turn_images.append(TurnImage(label=label, image_bytes=img_bytes, meta=meta))
    return obs_state, turn_images


def load_latest_state_observation(
    toolkit: StatelessCodePolicyTools,
    *,
    user_message: str,
    no_images: bool,
    include_pixel_source: bool = False,
) -> tuple[dict[str, Any], list[TurnImage]]:
    """Read the latest recorded state and images when a robot defines no ``observe`` tool."""
    try:
        state = toolkit.state
    except RuntimeError:
        state = None
    if toolkit.has_underlying_tool("view_env_state"):
        view_result = toolkit.execute_host_tool("view_env_state", {})
        if not view_result.is_error:
            obs_state, turn_images = extract_observation(
                view_result,
                no_images=no_images,
                include_pixel_source=include_pixel_source,
                env_state=state,
            )
            obs_state.setdefault("task", user_message)
            return obs_state, turn_images

    record = state.latest_record() if state is not None else None
    if record is not None:
        obs_state = record.to_blob()
        obs_state.setdefault("task", user_message)
        turn_images: list[TurnImage] = []
        if not no_images:
            image_names = [
                name
                for name in sorted(record.artifacts)
                if Path(name).suffix.lower() in _IMAGE_SUFFIXES
            ]
            for index, name in enumerate(image_names):
                try:
                    img_bytes = state.load_bytes(name, step=record.step_idx)
                except FileNotFoundError:
                    continue
                meta = {"camera": Path(name).stem}
                label = _format_camera_label(
                    meta, index, include_pixel_source=include_pixel_source
                )
                turn_images.append(
                    TurnImage(label=label, image_bytes=img_bytes, meta=meta)
                )
        return obs_state, turn_images

    return {"task": user_message}, []
