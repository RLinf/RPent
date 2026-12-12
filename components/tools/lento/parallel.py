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

"""Prepare two arms against one snapshot and submit a single native stream."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from rpent.tools.toolkit import ToolCancelled

PARALLEL_PRIMITIVES = frozenset({"move_pose", "move_delta", "set_gripper"})
PARALLEL_ARMS = ("left", "right")
PARALLEL_SCHEMA = "rpent.lento.parallel.v1"
ACT_VERSION = "rpent.lento.act.v1"
PARALLEL_SYNCHRONIZATION = (
    "shared control submissions; no guaranteed simultaneous arrival"
)
PARALLEL_RETURNS_DOC: str = (
    "A group receipt under result: children in input order, each with act, "
    "status, planning, requested/executed/held_steps, commands_completed, "
    "measured robot and (for movement) reached/final_dist_m/orientation_error_rad "
    "when available. Preparation failure means no group motion. Partial or "
    "unknown execution is not rolled back. state is shared: refreshed after "
    "motion, unchanged on preparation rejection; there are no intermediate "
    "per-arm observations. The group status, each arm's pose completion and "
    "task success are distinct. parallel consumes TWO ACT budget units and "
    "one Python tool call."
)


@dataclass(frozen=True, slots=True)
class PreparedMotion:
    """A non-stepping plan with its TCP goal and native tolerance arguments."""

    goal_world_from_tcp: np.ndarray
    native_arguments: dict[str, Any]
    planning_result: dict[str, Any]
    updates: list[Any]


@dataclass(frozen=True, slots=True)
class ParallelAdapter:
    """Only apply_parallel_updates may step. Mark pending_step until confirmation."""

    validate_child: Callable[[Mapping[str, Any]], Any]
    group_state: Callable[[], dict[str, Any]]
    ground_target: Callable[[Any], dict[str, Any]]
    prepare_gripper: Callable[[Any, dict[str, Any]], list[Any]]
    prepare_motion: Callable[
        [Any, np.ndarray | None, dict[str, Any], str], PreparedMotion
    ]
    apply_parallel_updates: Callable[[dict[str, list[Any]], dict[str, Any]], None]
    completion_fields: Callable[[int, int, Mapping[str, Any] | None], dict[str, Any]]
    raise_if_cancelled: Callable[[], None]


@dataclass(slots=True)
class ParallelGroupContext:
    """Plans and progress needed to project the shared boundary observation."""

    arms: list[str]
    children: list[dict[str, Any]]
    paths: dict[str, list[Any]]
    goals: dict[str, tuple[np.ndarray, dict[str, Any]]]
    execution: dict[str, Any]


@dataclass(slots=True)
class ParallelOutcome:
    """Group receipt before the toolkit captures the boundary observation."""

    group_result: dict[str, Any]
    context: ParallelGroupContext | None
    argument_error: str | None = None
    cancelled_exc: ToolCancelled | None = None

    @property
    def motion_attempted(self) -> bool:
        return self.group_result["motion_attempted"]

    @property
    def has_pending_step(self) -> bool:
        return self.group_result.get("execution", {}).get("pending_step") is not None


class ParallelRequest(BaseModel):
    """The two raw child dictionaries are retained in the receipt."""

    actions: list[dict] = Field(min_length=2, max_length=2)


def validate_parallel_actions(
    actions: Any,
    validate_child: Callable[[Mapping[str, Any]], Any],
) -> tuple[list[dict[str, Any]], list[Any], str | None]:
    """Validate both children before grounding or planning either one."""
    children = []
    acts = []
    try:
        for raw in ParallelRequest(actions=actions).actions:
            children.append(
                {
                    "act_version": ACT_VERSION,
                    "act": deepcopy(raw),
                    "status": "not_executed",
                    "motion_attempted": False,
                }
            )
        for child in children:
            raw = child["act"]
            if raw.get("primitive") not in PARALLEL_PRIMITIVES:
                raise ValueError(
                    "parallel accepts move_pose, move_delta or set_gripper only"
                )
            act = validate_child(dict(raw))
            if raw.get("arm") not in PARALLEL_ARMS:
                raise ValueError(
                    "each parallel child must explicitly select left or right"
                )
            acts.append(act)
        if acts[0].arm == acts[1].arm:
            raise ValueError(
                "parallel requires one action per arm; duplicate arms are not allowed"
            )
    except (ValueError, TypeError) as exc:
        return children, acts, str(exc)
    return children, acts, None


def run_parallel_group(
    actions: Any,
    adapter: ParallelAdapter,
    *,
    source_observation_id: str,
) -> ParallelOutcome:
    """Plan both paths, then execute jointly and retain partial progress on failure."""
    children, acts, error = validate_parallel_actions(actions, adapter.validate_child)
    result = {
        "schema": PARALLEL_SCHEMA,
        "group_id": uuid.uuid4().hex,
        "status": "argument_error",
        "act_count": 2,
        "motion_attempted": False,
        "children": children,
        "collision_checked": False,
        "synchronization": PARALLEL_SYNCHRONIZATION,
    }
    if error:
        result["error"] = error
        return ParallelOutcome(result, None, error)
    execution = result["execution"] = {}
    ctx = ParallelGroupContext([act.arm for act in acts], children, {}, {}, execution)
    outcome = ParallelOutcome(result, ctx)
    preparing = True
    try:
        adapter.raise_if_cancelled()
        result["source_observation_id"] = source_observation_id
        model = adapter.group_state()
        for act, child in zip(acts, children, strict=True):
            adapter.raise_if_cancelled()
            xyz = None
            if act.primitive == "move_pose" and act.target is not None:
                point = child["grounding"] = adapter.ground_target(act.target)
                if not point["found"]:
                    child["status"] = "localization_failed"
                    result.update(
                        status="localization_failed",
                        stop_reason="preparation_failed",
                        observation_id=source_observation_id,
                    )
                    return outcome
                xyz = np.asarray(point["world_xyz"]) + act.target.offset_xyz
            if act.primitive == "set_gripper":
                updates = adapter.prepare_gripper(act, model)
                child["planning"] = {"status": "not_required"}
            else:
                plan = adapter.prepare_motion(act, xyz, model, act.arm)
                ctx.goals[act.arm] = (plan.goal_world_from_tcp, plan.native_arguments)
                child.update(
                    planning=plan.planning_result,
                    native_arguments=plan.native_arguments,
                )
                updates = plan.updates
            if not updates:
                child["status"] = "planning_failed"
                result.update(
                    status="execution_failed",
                    stop_reason="preparation_failed",
                    observation_id=source_observation_id,
                )
                return outcome
            ctx.paths[act.arm] = updates
            child["requested_steps"] = len(updates)
        adapter.raise_if_cancelled()
        preparing = False
        adapter.apply_parallel_updates(ctx.paths, execution)
        adapter.raise_if_cancelled()
        result.update(
            status="completed",
            **adapter.completion_fields(
                execution["requested_actions"],
                execution["executed_actions"],
                execution["episode_status"],
            ),
        )
    except ToolCancelled as exc:
        outcome.cancelled_exc = exc
        result.update(
            status="interrupted",
            interrupted=True,
            error=str(exc),
            stop_reason="cancelled",
        )
    except (ValueError, TypeError) as exc:
        if preparing and len(ctx.paths) < len(children):
            children[len(ctx.paths)]["status"] = "planning_failed"
            result["observation_id"] = source_observation_id
        result.update(
            status="execution_failed",
            error=f"{type(exc).__name__}: {exc}",
            stop_reason="preparation_failed" if preparing else "execution_failed",
        )
    except Exception as exc:
        result.update(
            status="infrastructure_error",
            error=f"{type(exc).__name__}: {exc}",
            stop_reason="preparation_error" if preparing else "execution_error",
        )
    result["motion_attempted"] = execution.get("attempted_actions", 0) > 0
    if outcome.has_pending_step:
        result.update(
            status="infrastructure_error", stop_reason="execution_state_unknown"
        )
        for child in children:
            child["status"] = "infrastructure_error"
    return outcome


def _progress(
    ctx: ParallelGroupContext, arm: str, child: dict[str, Any], obs_id: str | None
) -> None:
    done = ctx.execution.get("executed_actions", 0)
    length = len(ctx.paths.get(arm, ()))
    child.update(
        executed_steps=min(done, length),
        held_steps=max(0, done - length),
        commands_completed=bool(length and done >= length),
        motion_attempted=ctx.execution.get("attempted_actions", 0) > 0,
        observation_id=obs_id,
    )


def populate_parallel_children(
    ctx: ParallelGroupContext, group_result: dict[str, Any]
) -> None:
    """Measure each arm against its TCP goal after the shared observation commits."""
    arms = (group_result.get("robot") or {}).get("arms", {})
    for arm, child in zip(ctx.arms, ctx.children, strict=True):
        _progress(ctx, arm, child, group_result.get("observation_id"))
        child["status"] = (
            "completed" if child["commands_completed"] else "execution_failed"
        )
        if arm not in arms:
            child["status"] = "state_unavailable"
        else:
            measured = child["robot"] = arms[arm]
            if arm in ctx.goals:
                from scipy.spatial.transform import Rotation

                goal, args = ctx.goals[arm]
                dist = float(
                    np.linalg.norm(
                        np.asarray(measured["eef_position_world_m"]) - goal[:3, 3]
                    )
                )
                angle = float(
                    (
                        Rotation.from_matrix(goal[:3, :3])
                        * Rotation.from_quat(measured["eef_quaternion_xyzw"]).inv()
                    ).magnitude()
                )
                child.update(
                    final_dist_m=dist,
                    orientation_error_rad=angle,
                    reached=dist <= args["tol"] and angle <= args["ori_tol"],
                )
                if not child["reached"]:
                    child["status"] = "execution_failed"
        if group_result["status"] in {"interrupted", "infrastructure_error"}:
            child["status"] = group_result["status"]
    if group_result["status"] == "completed" and any(
        c["status"] != "completed" for c in ctx.children
    ):
        group_result["status"] = "execution_failed"


def populate_cancelled_parallel_children(
    ctx: ParallelGroupContext,
    group_result: dict[str, Any],
    *,
    cancel_obs_id: str,
    robot_arms: Mapping[str, Any],
    has_pending_step: bool,
) -> None:
    """Report confirmed progress even if the next command was interrupted."""
    group_result["observation_id"] = cancel_obs_id
    if has_pending_step:
        group_result.update(
            status="infrastructure_error", stop_reason="execution_state_unknown"
        )
    for arm, child in zip(ctx.arms, ctx.children, strict=True):
        _progress(ctx, arm, child, cancel_obs_id)
        if arm in robot_arms:
            child["robot"] = robot_arms[arm]
        child.update(
            stop_reason=group_result["stop_reason"],
            status="infrastructure_error"
            if has_pending_step
            else "completed"
            if child["commands_completed"]
            else "interrupted",
        )


def inject_parallel_composition_schema(api_ref_json: str) -> str:
    """Derive parallel child choices from the registered public method schemas."""
    contract = json.loads(api_ref_json)
    choices = []
    for name in sorted(PARALLEL_PRIMITIVES):
        definition = deepcopy(contract["methods"][name])
        # The absolute move schema retains the filtered enum of its original aliases.
        primitive = {"enum": [name]} if name == "move_pose" else {"const": name}
        primitive.update(title="Primitive", type="string")
        fields = definition["properties"]
        fields["arm"] = {"type": "string", "enum": list(PARALLEL_ARMS)}
        definition["properties"] = {"primitive": primitive, **fields}
        definition["required"] = ["primitive", *definition["required"], "arm"]
        choices.append(definition)
    contract["composition"] = {
        "parallel": {
            "type": "object",
            "additionalProperties": False,
            "required": ["actions"],
            "properties": {
                "actions": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {"oneOf": choices},
                    "description": "Exactly one explicit left-arm ACT and one right-arm ACT; no duplicate arm or nested group.",
                }
            },
        }
    }
    contract["returns"]["parallel"] = PARALLEL_RETURNS_DOC
    return json.dumps(contract, ensure_ascii=False)
