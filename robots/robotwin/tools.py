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

"""RoboTwin tool schemas and observation artifact helpers."""

from __future__ import annotations

from typing import Annotated, Any
from uuid import uuid4

from pydantic import Field

from components.sim.robotwin.contracts import ROBOTWIN_CAMERA_NAMES
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool
from rpent.tools.world_coordinates import (
    WorldMapQueries,
    artifact_name,
    prepare_view_artifacts,
)

_queries = WorldMapQueries(
    missing_state_message="The requested RoboTwin state artifact does not exist.",
    invalid_shape_message="A RoboTwin world map must have shape [H,W,3].",
    per_axis_median=True,
)
sample_world_xyz = _queries.sample_world_xyz
query_world_map = _queries.query_world_map


def dump_observation(
    observation: dict[str, Any],
    *,
    env_state: EnvState,
    status: dict[str, Any],
    log: dict[str, Any] | None,
) -> StepRecord:
    """Persist one agent-visible observation without simulator oracle state."""
    step_idx = 0 if env_state.latest_step is None else env_state.latest_step + 1
    paths, view_specs, files = prepare_view_artifacts(
        env_state, observation["views"], step=step_idx
    )

    state = {
        "step_idx": step_idx,
        "observation_id": uuid4().hex,
        "task_name": observation["task_name"],
        "task_language": observation["task_language"],
        "robot_state": observation["robot_state"],
        "episode_status": status,
        "artifacts": paths,
        "view_specs": view_specs,
        "log": log,
    }
    eval_success = status.get("eval_success") is True
    with env_state.record_step(
        state=state,
        terminated=eval_success,
        truncated=observation["truncated"],
        command=(log or {}).get("command"),
        result=(log or {}).get("result"),
        elapsed_s=(log or {}).get("elapsed_s"),
        extras={"task_language": observation.get("task_language")},
    ) as recorded_step:
        for name, value in files:
            env_state.save(name, value, step=recorded_step)
    return env_state.get(step_idx)


def load_camera_images(state: EnvState, record: StepRecord) -> dict[str, bytes]:
    """Load available RGB images in native camera order for one recorded step."""
    pairs = ((camera, artifact_name(camera, "rgb")) for camera in ROBOTWIN_CAMERA_NAMES)
    return {camera: raw for camera, _, raw in state.iter_recorded_images(record, pairs)}


@tool(readonly=True, exclude=("state",))
def view_env_state(
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
) -> ToolResult:
    """Read one EnvState step and its synchronized RoboTwin observation artifacts. Step -1 selects the latest entry. Embeds the head, left wrist, and right wrist RGB images when available.

    Args:
        step: Step number; 0 = initial, -1 = latest.
    """
    try:
        record = state.get(step)
    except Exception as error:
        return ToolResult(data={"error": f"state step not available: {error}"})
    result: dict[str, Any] = {
        "step": record.step_idx,
        "terminated": record.terminated,
        "truncated": record.truncated,
        "state": record.state,
        "artifacts": sorted(record.artifacts),
        "task_language": record.extras.get("task_language"),
    }
    result["log"] = {
        "command": record.command,
        "result": record.result,
        "elapsed_s": record.elapsed_s,
    }
    images = load_camera_images(state, record)
    return ToolResult(data=result, images=list(images.values()))
