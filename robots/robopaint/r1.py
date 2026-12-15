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


"""Calibrated paint strokes, RGB views and one explicit submission per episode."""

from __future__ import annotations

import io
import json
import os
import re
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from PIL import Image
from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from scipy.spatial.transform import Rotation

from components.tools.r1 import prompts
from components.tools.r1.actions import ActionBatch, Vector3
from components.tools.r1.geometry import Coordinates, display_shape, grasp_axes
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.sim2real import Sim2RealPerturbationConfig
from components.tools.r1.toolkit import R1Toolkit, bind_episode
from components.tools.r1.units import CENTIMETERS, publish_tool_schema
from robots.robopaint.canvas import LocalRoboPaintEnv
from robots.robopaint.contract import (
    MAX_STEPS_PER_ATTEMPT,
    SUCCESS_THRESHOLD,
    RoboPaintError,
)
from rpent.tools import Tool, ToolResult, tool

PAINT_MAX_WAYPOINTS = 32
BASE_ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
TOOL_ROTATION = grasp_axes(np.array([1.0, -1.0, 0.0]), np.array([-1.0, -1.0, 0.0]))
# Reference wrist-flange height for a medium stroke on the fixed paper.
TABLE_HEIGHT_ABOVE_BASE_M = 0.078
_ACTION_STATUS = re.compile(r"Action status=([a-zA-Z_]+)\.")
_SIMULATED_TIME = re.compile(r"Simulated time=([\d.]+) s")
_MAX_STALLED_RETREATS = 6
_BLOCKED_CONTACT_HINT = (
    "Six consecutive vertical retreats made no measurable upward progress. Call "
    "submit_painting to save the current marks and score this canvas."
)
_CONTACT_TOLERANCE_M = 0.001
_COMPLETED_MOTION = {"completed", "motion_complete"}


def brush_coordinates() -> Coordinates:
    """Return the calibrated base frame at the native wrist flange."""
    return Coordinates(
        np.zeros(3),
        BASE_ROTATION.copy(),
        table_height_m=TABLE_HEIGHT_ABOVE_BASE_M,
        tcp="native_flange",
    )


def brush_orientation(flange_xyzw: Any) -> np.ndarray:
    """Convert the measured Unity flange quaternion to RPent brush RPY."""
    native = Rotation.from_quat(flange_xyzw).as_matrix()
    return Rotation.from_matrix(BASE_ROTATION.T @ native @ TOOL_ROTATION).as_euler(
        "xyz"
    )


def flange_orientation(brush_rpy: Any) -> np.ndarray:
    """Convert RPent brush RPY to the native Unity flange quaternion."""
    brush = Rotation.from_euler("xyz", brush_rpy).as_matrix()
    return Rotation.from_matrix(BASE_ROTATION @ brush @ TOOL_ROTATION.T).as_quat()


_CM_ROUND_FIELDS = frozenset({"xyz", "world_xyz", "tcp_xyz", "base_xyz"})


def _round_float(value: float, digits: int) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


def _round_nested(value: Any, digits: int) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _round_float(value, digits)
    if isinstance(value, (list, tuple)):
        return [_round_nested(item, digits) for item in value]
    return value


def clean_painting_cm_payload(value: Any) -> Any:
    """Round centimetre coordinates and radians to remove IEEE-754 long tails."""
    if isinstance(value, list):
        return [clean_painting_cm_payload(item) for item in value]
    if not isinstance(value, dict):
        return value
    cleaned = {}
    for key, item in value.items():
        if key in _CM_ROUND_FIELDS or key.endswith("_cm"):
            cleaned[key] = _round_nested(item, 2)
        elif key == "orientation_rpy":
            cleaned[key] = _round_nested(item, 4)
        elif key == "simulated_time_s" and isinstance(item, (int, float)):
            cleaned[key] = _round_float(item, 4)
        else:
            cleaned[key] = clean_painting_cm_payload(item)
    return cleaned


class PaintPrimitives(RecordedPerception):
    """Expose the single-attempt Unity painting tools in the calibrated base frame."""

    cameras = ("overhead", "side")
    has_depth = False
    retain_latest_view_only = True
    defer_unrecorded_capture = True

    def __init__(self, **kwargs: Any):
        kwargs.pop("sim2real", None)
        self._init_perception(
            sim2real=Sim2RealPerturbationConfig(enabled=False), **kwargs
        )
        self._perturber = None
        self.coordinates = brush_coordinates()
        self.contact_blocked = False
        self.stalled_retreat_count = 0
        self.last_contact_xyz: np.ndarray | None = None

    @property
    def episode_ended(self) -> bool:
        """Report the native terminal boundary independently of reward."""
        return self.env.episode_ended

    @property
    def ended(self) -> bool:
        return self.episode_ended

    @property
    def terminal_result(self) -> dict[str, Any] | None:
        """Return the envelope fields after completed export and scoring."""
        if (
            self.episode_ended
            and self.env.terminal_result is None
            and not self.infrastructure_error
        ):
            raise RuntimeError("Painting ended without a scored export")
        return self.env.terminal_result

    def native_success(self) -> bool:
        """Apply the success threshold to the raw continuous score."""
        terminal = self.terminal_result
        return terminal is not None and terminal["reward"] >= SUCCESS_THRESHOLD

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        """Record the native end reason separately from score-derived success."""
        terminal = self.terminal_result or {}
        reason = terminal.get("termination_reason")
        return {
            "terminated": reason == "submit_painting",
            "truncated": reason == "environment_step_limit",
        }

    def capture(self, camera: str) -> tuple[np.ndarray, None, dict[str, Any]]:
        return self.env.views[self.cameras.index(camera)], None, {}

    def configure_sim2real(
        self,
        config: Any = None,
        *,
        episode_seed: Any = None,
    ) -> None:
        """Disable RGB-D/camera Sim2Real perturbations for RoboPaint.

        RoboPaint is a 2D reference-reproduction task scored against exact
        color/LAB pigment targets with no depth channel; applying camera color
        jitter or depth perturbation would corrupt pigment perception.
        """
        del config, episode_seed
        self.sim2real = None
        self._sim2real_cfg = Sim2RealPerturbationConfig(enabled=False)
        self._perturber = None

    def _display_shape(self, native_shape: tuple[int, int]) -> tuple[int, int]:
        return display_shape(native_shape, self.display_size)

    def robot_state(self) -> dict[str, Any]:
        return {
            "xyz": self.coordinates.points(self.env.position).tolist(),
            "orientation_rpy": brush_orientation(self.env.quaternion).tolist(),
        }

    def execute_waypoints(self, actions: list[Any]) -> ToolResult:
        """Forward one validated waypoint batch while respecting the contact latch."""
        if self.contact_blocked:
            return ToolResult(
                data={
                    "status": "partial",
                    "reason": "blocked",
                    "feedback": {"protection": _BLOCKED_CONTACT_HINT},
                }
            )
        orientation = self.env.quaternion
        waypoints = []
        for move in actions:
            if move.orientation_rpy is not None:
                orientation = flange_orientation(move.orientation_rpy).tolist()
            waypoints.append(
                {
                    "position_m": self.coordinates.world_position(move.xyz).tolist(),
                    "orientation_xyzw": orientation,
                    "duration_s": move.duration_s,
                }
            )
        return self._step(
            "MoveFlange", {"waypointsJson": json.dumps({"waypoints": waypoints})}
        )

    def submit_painting(self) -> ToolResult:
        """Submit the current canvas, including after contact protection blocks movement."""
        return self._step("SubmitPainting", {})

    def _step(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self._check_cancelled()
        try:
            self.env.step(name, arguments)
        except RoboPaintError as exc:
            self.infrastructure_error = exc.as_dict()
            raise
        except Exception as exc:
            wrapped = RoboPaintError(
                "unity_runtime",
                f"Unexpected RoboPaint runtime error during {name}: {exc}",
                retryable=True,
            )
            self.infrastructure_error = wrapped.as_dict()
            raise wrapped from exc
        self.env_steps += 1
        state = self.robot_state()
        measured_xyz = np.asarray(state["xyz"])
        # Submission may return the last motion report. It has no waypoints.
        message = self.env.action_message if name == "MoveFlange" else ""
        match = _ACTION_STATUS.search(message)
        native_status = match.group(1) if match else None
        status = "error"
        if native_status in _COMPLETED_MOTION or (
            name == "SubmitPainting" and self.ended
        ):
            status = "ok"
        feedback: dict[str, Any] = {"action_status": native_status}
        if clock := _SIMULATED_TIME.search(message):
            feedback["simulated_time_s"] = float(clock.group(1))
        if native_status == "contact_protection":
            status = self._record_contact(arguments, measured_xyz, feedback)
        else:
            self.last_contact_xyz = None
            self.stalled_retreat_count = 0
        if native_status == "motion_not_reached" and name == "MoveFlange":
            target = json.loads(arguments["waypointsJson"])["waypoints"][-1][
                "position_m"
            ]
            feedback.update(
                CENTIMETERS.payload(
                    {
                        "commanded_target_xyz_m": self.coordinates.points(
                            target
                        ).tolist(),
                        "measured_xyz_m": measured_xyz.tolist(),
                    }
                )
            )
            feedback["target_source"] = "last_commanded_waypoint"
            feedback["hint"] = (
                "Flange did not reach the waypoint within duration_s. Compare measured_xyz_cm with "
                "commanded_target_xyz_cm. If Z stopped above the target, raise Z or adjust XY. "
                "Otherwise increase duration_s."
            )
        self.record_observation(
            command={"action": name}, result={"status": status, **feedback}
        )
        payload = {
            "status": status,
            "remaining_actions_in_attempt": 0
            if self.ended
            else self.env.max_steps_per_attempt - self.env_steps,
            "state": state,
            "feedback": clean_painting_cm_payload(feedback),
        }
        if self.contact_blocked and native_status == "contact_protection":
            payload["reason"] = "blocked"
        return ToolResult(data=payload)

    def _record_contact(
        self,
        arguments: dict[str, Any],
        measured_xyz: np.ndarray,
        feedback: dict[str, Any],
    ) -> str:
        previous = self.last_contact_xyz
        stalled = False
        if (
            previous is not None
            and measured_xyz[2] <= previous[2] + _CONTACT_TOLERANCE_M
        ):
            targets = self.coordinates.points(
                [
                    item["position_m"]
                    for item in json.loads(arguments["waypointsJson"])["waypoints"]
                ]
            )
            stalled = bool(
                np.all(
                    np.linalg.norm(targets[:, :2] - previous[:2], axis=1)
                    <= _CONTACT_TOLERANCE_M
                )
                and np.all(targets[:, 2] > previous[2] + _CONTACT_TOLERANCE_M)
            )
        self.last_contact_xyz = measured_xyz
        self.stalled_retreat_count = self.stalled_retreat_count + 1 if stalled else 0
        self.contact_blocked = self.stalled_retreat_count >= _MAX_STALLED_RETREATS
        if self.contact_blocked:
            feedback.update(protection=_BLOCKED_CONTACT_HINT, reason="blocked")
            return "partial"
        feedback["protection"] = (
            "Rigid handle or ferrule contacted the surface. Remaining waypoints were canceled "
            "and existing marks remain. Lift vertically at the measured XY, first by 2 cm "
            "over at least 2 s, then to travel height in the same batch. Omit orientation_rpy."
        )
        if stalled:
            feedback["protection"] += (
                " The retreat made no measurable upward progress. Retry at the measured XY "
                "or lift straight to travel height in one slower waypoint."
            )
        return "contact_protection"


def _painting_reference_view(
    reference: bytes, size: int | None
) -> tuple[bytes, list[int]]:
    with Image.open(io.BytesIO(reference)) as image:
        height, width = display_shape((image.height, image.width), size)
        if (width, height) == image.size:
            return reference, [height, width]
        frame = io.BytesIO()
        image.resize((width, height), Image.Resampling.LANCZOS).save(
            frame, format="PNG"
        )
        return frame.getvalue(), [height, width]


class PaintMoveAction(BaseModel):
    """One timed native flange waypoint in the selected frame."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_to"]
    xyz: Vector3 = Field(
        description="Absolute wrist flange xyz in metres from the mounting base."
    )
    orientation_rpy: Vector3 | None = Field(
        default=None,
        description="Absolute brush orientation in fixed-axis XYZ radians. Omit to preserve measured orientation.",
    )
    duration_s: Annotated[float, Field(ge=0.08, le=20)] = 0.5


def _timed_stroke(actions: list[PaintMoveAction]) -> list[PaintMoveAction]:
    if sum(item.duration_s for item in actions) > 20 + 1e-9:
        raise ValueError("Total waypoint duration exceeds 20 seconds")
    return actions


class PaintBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[
            list[PaintMoveAction],
            Field(min_length=1, max_length=PAINT_MAX_WAYPOINTS),
            AfterValidator(_timed_stroke),
        ],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K timed flange waypoints in one native action. Validate the entire list before moving and run waypoints strictly in list order. Stop immediately on contact protection, success, truncation, error or partial motion. Read the measured state, request a post-batch observation, or use view_env to inspect after moving.

        Args:
            actions: Ordered move_to waypoints with xyz in metres, optional brush orientation_rpy in radians, and duration_s of 0.08 to 20 seconds per waypoint. The total duration must not exceed 20 seconds.
            observe: Optional post-batch RGB capture ("none", "side", "overhead", or "all"). Defaults to "none".
        """
        tk = self.toolkit
        assert tk is not None
        result = tk._primitives.execute_waypoints(actions)
        if (
            observe != "none"
            and not tk._primitives.ended
            and tk.infrastructure_error is None
        ):
            step = tk._primitives.latest_step
            result.images, summaries = tk._collect_views(observe, step)
            result.data["observation"] = {
                "step": step,
                "camera": observe,
                "images": summaries,
            }
        return result

    @tool
    def submit_painting(self) -> ToolResult:
        """Submit the current canvas for scoring and end the episode. Call alone."""
        assert self.toolkit is not None
        return self.toolkit._primitives.submit_painting()


class PaintingToolkit(R1Toolkit):
    """Keep RGB references and the continuous terminal score out of the camera API."""

    def _episode_tools(self) -> list[Tool]:
        owner = self._primitives
        max_actions = self.max_actions_per_call
        paint = PaintBatch(self)
        batch = paint.execute_actions
        schema = batch.input_schema
        schema["properties"]["actions"]["maxItems"] = max_actions
        batch = replace(
            batch,
            _input_schema=schema,
            description=batch.description.replace("1..K", f"1..{max_actions}"),
        )
        view = replace(
            owner.view_env,
            description="Read the latest RGB from overhead, side, or all cameras, with image height and width. This costs zero native actions.",
        )
        declarations = [view, batch, paint.submit_painting]
        return [
            publish_tool_schema(decl, cameras=owner.cameras) for decl in declarations
        ]

    def _opening_views(self, step: int):
        opening_items = super()._opening_views(step)
        reference = self._primitives.env.reference
        frame, shape = _painting_reference_view(reference, self.image_size)
        opening_items.insert(0, (frame, {"camera": "reference", "size": shape}))
        return opening_items

    def render_prompts(self, **options: object) -> tuple[str, str]:
        batch_limit = self.max_actions_per_call
        waypoint_pack = (
            f"Pack 8 to {batch_limit} waypoints into each batch."
            if batch_limit >= 8
            else f"Pack up to {batch_limit} waypoints into each batch."
        )
        system = CENTIMETERS.description(
            self._instructions.strip().format(
                steps=self._primitives.env.max_steps_per_attempt,
                batch=batch_limit,
                waypoint_pack=waypoint_pack,
                reasoning=(
                    prompts._REASONING_GUIDANCE
                    if self.reasoning
                    else "Call the next tool directly without reasoning or explanatory text."
                ),
            )
        )

        return system, prompts.user_prompt(options)

    def _model_feedback(self, result: ToolResult) -> ToolResult:
        result = super()._model_feedback(result)
        result.data = clean_painting_cm_payload(result.data)
        return result


@contextmanager
def open_episode(
    task: dict[str, Any],
    *,
    max_episode_steps: int = MAX_STEPS_PER_ATTEMPT,
    cache=None,
    max_actions_per_call: int | None = None,
    reward_endpoint: str | None = None,
    port: int | None = None,
    **options: Any,
) -> Iterator[PaintingToolkit]:
    """Run one private Unity player. Deployment paths and scoring hosts are local."""
    try:
        env = LocalRoboPaintEnv(
            task,
            None,
            reward_endpoint=reward_endpoint
            or os.environ.get("ROBOPAINT_REWARD_ENDPOINT", ""),
            port=port,
            max_episode_steps=max_episode_steps,
            output_dir=options.get("output_dir"),
            record_artifacts=options.get("record_artifacts", False),
        )
    except RoboPaintError as exc:
        if not exc.retryable:
            raise ValueError(str(exc)) from exc
        raise
    with (
        closing(env),
        bind_episode(
            PaintPrimitives,
            env,
            Path(__file__).with_name("r1.md"),
            toolkit_type=PaintingToolkit,
            max_actions_per_call=min(
                PAINT_MAX_WAYPOINTS,
                PAINT_MAX_WAYPOINTS
                if max_actions_per_call is None
                else max_actions_per_call,
            ),
            max_episode_steps=env.max_steps_per_attempt,
            init_state_id=int(task.get("seed", 107)),
            **options,
        ) as kit,
    ):
        yield kit
