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

"""Read-only observation snapshot collection and camera-label matching."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rpent.code_policy.toolkit import MAX_IMAGE_BYTES, MAX_IMAGES, CodePolicyTools
from rpent.planner.context.types import (
    ImagePart,
    ObservationSnapshot,
    infer_image_media_type,
    sanitize_json_value,
)
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_IMAGE_KEYS = frozenset({"image", "images"})


def _format_camera_label(meta: Mapping[str, Any], index: int) -> str:
    custom = meta.get("label")
    cam, rcam = str(meta.get("camera") or f"camera_{index}"), meta.get("robot_camera")
    base = (
        custom
        if isinstance(custom, str) and custom.strip()
        else f"Current camera: {f'{cam} ({rcam})' if isinstance(rcam, str) and rcam and rcam != cam else cam}"
    )
    return f"{base} (pixel_xy=[column,row])"


def _cap_image_parts(
    candidates: Iterable[tuple[bytes, str, str]],
    *,
    max_images: int,
    max_total_image_bytes: int,
) -> list[ImagePart]:
    """Collect up to ``max_images`` non-empty images within ``max_total_image_bytes``."""
    if max_images <= 0:
        return []
    parts: list[ImagePart] = []
    total_bytes = 0
    for img_bytes, media_type, label in candidates:
        if len(parts) >= max_images:
            break
        if not img_bytes or total_bytes + len(img_bytes) > max_total_image_bytes:
            continue
        total_bytes += len(img_bytes)
        parts.append(ImagePart(data=img_bytes, media_type=media_type, label=label))
    return parts


def _extract_image_meta(raw_meta: Sequence[Any], idx: int) -> dict[str, Any]:
    if idx >= len(raw_meta):
        return {}
    entry = raw_meta[idx]
    if isinstance(entry, Mapping):
        return dict(entry)
    if isinstance(entry, str) and entry.strip():
        return {"camera": entry.strip()}
    return {}


def _has_camera_label(meta: Mapping[str, Any]) -> bool:
    label = meta.get("label")
    camera = meta.get("camera")
    return (isinstance(label, str) and bool(label.strip())) or (
        isinstance(camera, str) and bool(camera.strip())
    )


def _match_image_artifacts_by_bytes(
    images: list[bytes],
    *,
    env_state: Any | None,
    step_idx: int | None,
    raw_meta: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    if env_state is None or not images:
        return []
    if raw_meta is not None and all(
        _has_camera_label(_extract_image_meta(raw_meta, idx))
        for idx in range(len(images))
    ):
        return []
    try:
        record = (
            env_state.get(step_idx)
            if step_idx is not None
            else env_state.latest_record()
        )
    except (LookupError, ValueError):
        return []
    if record is None:
        return []
    by_bytes: dict[bytes, list[str]] = {}
    for name in sorted(record.artifacts):
        if Path(name).suffix.lower() in _IMAGE_SUFFIXES:
            try:
                by_bytes.setdefault(
                    env_state.load_bytes(name, step=record.step_idx), []
                ).append(Path(name).stem)
            except (FileNotFoundError, OSError):
                continue
    return [
        {"camera": stems[0]} if (stems := by_bytes.get(b)) and len(stems) == 1 else {}
        for b in images
    ]


def extract_observation(
    result: ToolResult,
    *,
    no_images: bool,
    env_state: Any | None = None,
    max_images: int = MAX_IMAGES,
    max_total_image_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[dict[str, Any], list[ImagePart], int | None]:
    """Extract normalized state dict, labeled image parts, and step index from a tool result."""
    data = result.data if isinstance(result.data, Mapping) else {}
    obs_state = sanitize_json_value(
        dict(data["state"])
        if isinstance(data.get("state"), Mapping)
        and set(data.keys()) <= {"state", "images"}
        else {k: v for k, v in data.items() if k not in _IMAGE_KEYS},
        strip_keys=_IMAGE_KEYS,
    )
    step_idx = data.get("step") if type(data.get("step")) is int else None
    if (
        step_idx is None
        and env_state is not None
        and (latest := env_state.latest_record()) is not None
    ):
        step_idx = latest.step_idx
    raw_meta = data.get("images") if isinstance(data.get("images"), list) else []
    turn_images: list[ImagePart] = []
    if not no_images and result.images and max_images > 0:
        camera_images = data.get("camera_images")
        if (
            not raw_meta
            and isinstance(camera_images, Mapping)
            and len(camera_images) == len(result.images)
        ):
            metas = [{"camera": str(cam)} for cam in camera_images.keys()]
        else:
            metas = [
                _extract_image_meta(raw_meta, idx) for idx in range(len(result.images))
            ]
        needs_byte_match = env_state is not None and any(
            not _has_camera_label(meta) for meta in metas
        )
        byte_matched = (
            _match_image_artifacts_by_bytes(
                result.images,
                env_state=env_state,
                step_idx=step_idx,
                raw_meta=raw_meta,
            )
            if needs_byte_match
            else None
        )

        def _iter_result_images() -> Iterable[tuple[bytes, str, str]]:
            for idx, img_bytes in enumerate(result.images):
                meta = metas[idx]
                if byte_matched and not _has_camera_label(meta):
                    stem = (byte_matched[idx] if idx < len(byte_matched) else {}).get(
                        "camera"
                    )
                    if isinstance(stem, str) and stem:
                        meta["camera"] = stem
                yield (
                    img_bytes,
                    infer_image_media_type(img_bytes),
                    _format_camera_label(meta, idx),
                )

        turn_images = _cap_image_parts(
            _iter_result_images(),
            max_images=max_images,
            max_total_image_bytes=max_total_image_bytes,
        )
    return obs_state, turn_images, step_idx


def _extract_result_error(res: ToolResult, default: str) -> str:
    raw = res.data.get("error") if isinstance(res.data, Mapping) else None
    return str(raw or default)


def collect_observation(
    toolkit: Toolkit,
    *,
    no_images: bool = False,
    max_images: int = MAX_IMAGES,
    max_total_image_bytes: int = MAX_IMAGE_BYTES,
) -> ObservationSnapshot:
    """Read live observation via ``observe`` / ``view_env_state`` or fall back to ``toolkit.state``."""
    policy_tools = toolkit if isinstance(toolkit, CodePolicyTools) else None
    obs_tool = next(
        (
            t
            for t in ("observe", "view_env_state")
            if policy_tools is not None and policy_tools.has_underlying_tool(t)
        ),
        None,
    )
    env_state = None if obs_tool == "observe" else toolkit.optional_state
    fallback_uncertain = (
        bool(policy_tools.execution_uncertain) if policy_tools is not None else False
    )
    if obs_tool is not None and policy_tools is not None:
        res = policy_tools.execute_host_tool(obs_tool, {})
        uncertain = bool(res.execution_uncertain or fallback_uncertain)
        d = res.data if isinstance(res.data, Mapping) else None
        if d is not None and (
            d.get("code") == "tool_cancelled"
            or (
                d.get("interrupted") is True
                and d.get("code") in {"tool_cancelled", "cancelled"}
            )
        ):
            msg = _extract_result_error(res, "observation cancelled")
            return ObservationSnapshot(
                state={},
                text=msg,
                error=msg,
                execution_uncertain=uncertain,
                cancelled=True,
            )
        if not res.is_error:
            nf = (
                dict(d)
                if obs_tool == "observe" and d is not None and d.get("_finish") is True
                else None
            )
            raw_stop = (
                d.get("stop_reason") if nf is not None and d is not None else None
            )
            default_stop = (
                "native_task_success"
                if d is not None and d.get("status") == "success"
                else "finish"
            )
            obs_state, turn_images, step_idx = extract_observation(
                res,
                no_images=no_images,
                env_state=None if obs_tool == "observe" else env_state,
                max_images=max_images,
                max_total_image_bytes=max_total_image_bytes,
            )
            return ObservationSnapshot(
                state=obs_state,
                images=tuple(turn_images),
                step_index=step_idx,
                native_finish=nf,
                execution_uncertain=uncertain,
                native_stop_reason=(
                    raw_stop if isinstance(raw_stop, str) and raw_stop else default_stop
                )
                if nf is not None
                else None,
            )
        if not (
            obs_tool == "view_env_state"
            and env_state is not None
            and env_state.latest_record() is not None
        ):
            msg = _extract_result_error(res, "observation failed")
            return ObservationSnapshot(
                state={},
                text=msg,
                is_error=True,
                error=msg,
                execution_uncertain=uncertain,
            )
        fallback_uncertain = uncertain
    record = env_state.latest_record() if env_state is not None else None
    if env_state is None or record is None:
        return ObservationSnapshot(
            state=None,
            text="No environment state available."
            if env_state is None
            else "No observation steps recorded yet.",
            execution_uncertain=fallback_uncertain,
        )
    images: list[ImagePart] = []
    if not no_images and max_images > 0:

        def _iter_artifact_images() -> Iterable[tuple[bytes, str, str]]:
            for idx, name in enumerate(sorted(record.artifacts)):
                if Path(name).suffix.lower() not in _IMAGE_SUFFIXES:
                    continue
                try:
                    raw = env_state.load_bytes(name, step=record.step_idx)
                except (FileNotFoundError, OSError):
                    continue
                yield (
                    raw,
                    infer_image_media_type(raw, fallback_name=name),
                    _format_camera_label({"camera": Path(name).stem}, idx),
                )

        images = _cap_image_parts(
            _iter_artifact_images(),
            max_images=max_images,
            max_total_image_bytes=max_total_image_bytes,
        )
    return ObservationSnapshot(
        state=sanitize_json_value(record.to_blob(), strip_keys=_IMAGE_KEYS),
        images=tuple(images),
        step_index=record.step_idx,
        execution_uncertain=fallback_uncertain,
    )
