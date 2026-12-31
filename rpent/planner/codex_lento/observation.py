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

"""Read-only observation snapshot collection for Codex Lento planner turns."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.codex_lento.history import (
    ObservationImage,
    ObservationSnapshot,
    sanitize_json_value,
)
from rpent.session import EnvState
from rpent.tools.base import ToolResult
from rpent.tools.media import (
    MAX_IMAGE_BYTES,
    MAX_IMAGES,
    CameraMetadata,
    select_images,
)
from rpent.tools.toolkit import Toolkit

_IMAGE_KEYS = frozenset({"image", "images"})


def _observation_image(
    index: int, raw: bytes, meta: CameraMetadata
) -> ObservationImage:
    if meta.has_label:
        return ObservationImage(data=raw, metadata=meta)
    fallback = f"Current camera: camera_{index}"
    label = f"{fallback} {meta.label}" if meta.label else fallback
    return ObservationImage(
        data=raw, media_type=meta.media_type, label=label, metadata=meta
    )


def extract_observation(
    result: ToolResult,
    *,
    no_images: bool,
    env_state: EnvState | None = None,
    max_images: int = MAX_IMAGES,
    max_total_image_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[dict[str, Any], list[ObservationImage], int | None]:
    """Extract normalized state dict, labeled images, and step index from a tool result."""
    obs_state, step_idx = _observation_state(result, env_state)
    turn_images = (
        []
        if no_images
        else [
            _observation_image(index, raw, meta)
            for index, (raw, meta) in enumerate(
                select_images(
                    result.iter_images(fallback_step=step_idx),
                    max_images=max_images,
                    max_total_image_bytes=max_total_image_bytes,
                )
            )
        ]
    )
    return obs_state, turn_images, step_idx


def _observation_state(
    result: ToolResult, env_state: EnvState | None
) -> tuple[dict[str, Any], int | None]:
    data = result.data if isinstance(result.data, Mapping) else {}
    obs_state = sanitize_json_value(
        dict(data["state"])
        if isinstance(data.get("state"), Mapping)
        and set(data.keys()) <= {"state", "images"}
        else {k: v for k, v in data.items() if k not in _IMAGE_KEYS},
        strip_keys=_IMAGE_KEYS,
    )
    step_idx = result.recorded_step
    if (
        step_idx is None
        and env_state is not None
        and (latest := env_state.latest_record()) is not None
    ):
        step_idx = latest.step_idx

    return obs_state, step_idx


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
    observation = toolkit.read_observation(
        max_images=0 if no_images else max_images,
        max_total_image_bytes=max_total_image_bytes,
    )
    env_state = toolkit.optional_state
    fallback_uncertain = (
        toolkit.execution_uncertain if isinstance(toolkit, CodePolicyTools) else False
    )
    if observation is None:
        return ObservationSnapshot(
            state=None,
            text=(
                "No environment state available."
                if env_state is None
                else "No observation steps recorded yet."
            ),
            execution_uncertain=fallback_uncertain,
        )

    obs_tool, res = observation
    uncertain = bool(res.execution_uncertain or fallback_uncertain)
    d = res.data if isinstance(res.data, Mapping) else {}
    if d.get("code") == "tool_cancelled" or (
        d.get("interrupted") is True
        and d.get("code") in {"tool_cancelled", "cancelled"}
    ):
        msg = _extract_result_error(res, "observation cancelled")
        return ObservationSnapshot(
            state={},
            text=msg,
            error=msg,
            execution_uncertain=uncertain,
            cancelled=True,
        )
    if res.is_error:
        msg = _extract_result_error(res, "observation failed")
        return ObservationSnapshot(
            state={}, text=msg, is_error=True, error=msg, execution_uncertain=uncertain
        )

    nf = dict(d) if obs_tool == "observe" and d.get("_finish") is True else None
    raw_stop = d.get("stop_reason") if nf is not None else None
    default_stop = "native_task_success" if d.get("status") == "success" else "finish"
    obs_state, step_idx = _observation_state(
        res, None if obs_tool == "observe" else env_state
    )
    return ObservationSnapshot(
        state=obs_state,
        images=tuple(
            _observation_image(index, raw, meta)
            for index, (raw, meta) in enumerate(res.iter_images())
        ),
        step_index=step_idx,
        native_finish=nf,
        execution_uncertain=uncertain,
        native_stop_reason=(
            raw_stop if isinstance(raw_stop, str) and raw_stop else default_stop
        )
        if nf is not None
        else None,
    )
