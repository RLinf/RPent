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

"""R2 Rubik's Cube tool schemas, primitives wrapper, and step artifact capture."""

from __future__ import annotations

import select
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import Field

from robots.r2.contracts import R2_CAMERA_NAMES
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool

if TYPE_CHECKING:
    from robots.r2.env_client import R2EnvClient


def dump_observation(
    observation: dict[str, Any],
    *,
    env_state: EnvState,
    log: dict[str, Any] | None,
) -> StepRecord:
    """Persist one synchronized R2 robot, camera, HUD, and 3x3 cube step."""
    step_idx = 0 if env_state.latest_step is None else env_state.latest_step + 1
    views = observation.get("views", {})
    artifact_paths: dict[str, str] = {}
    if observation.get("cube_net") is not None:
        artifact_paths["cube_net"] = str(
            env_state.artifact_path("cube_net.png", step=step_idx)
        )
    if observation.get("vision_hud") is not None:
        artifact_paths["vision_hud"] = str(
            env_state.artifact_path("vision_hud.png", step=step_idx)
        )
    for cam in R2_CAMERA_NAMES:
        view = views.get(cam)
        if isinstance(view, dict) and view.get("rgb") is not None:
            artifact_paths[f"{cam}_rgb"] = str(
                env_state.artifact_path(f"{cam}_rgb.png", step=step_idx)
            )

    state_payload = {
        "step_idx": step_idx,
        "task": observation["task"],
        "task_language": observation["task_language"],
        "robot_state": observation["robot_state"],
        "cube_state": observation["cube_state"],
        "artifact_paths": artifact_paths,
        "log": log,
    }
    terminated = bool(observation.get("terminated", False))
    truncated = bool(observation.get("truncated", False))
    with env_state.record_step(
        state=state_payload,
        terminated=terminated,
        truncated=truncated,
        command=(log or {}).get("command"),
        result=(log or {}).get("result"),
        elapsed_s=(log or {}).get("elapsed_s"),
        extras={"task_language": observation.get("task_language")},
    ) as recorded_step:
        if observation.get("cube_net") is not None:
            env_state.save(
                "cube_net.png",
                np.asarray(observation["cube_net"], dtype=np.uint8),
                step=recorded_step,
            )
        if observation.get("vision_hud") is not None:
            env_state.save(
                "vision_hud.png",
                np.asarray(observation["vision_hud"], dtype=np.uint8),
                step=recorded_step,
            )
        for cam in R2_CAMERA_NAMES:
            view = views.get(cam)
            if not isinstance(view, dict):
                continue
            if view.get("rgb") is not None:
                env_state.save(
                    f"{cam}_rgb.png",
                    np.asarray(view["rgb"], dtype=np.uint8),
                    step=recorded_step,
                )
            if view.get("depth") is not None:
                env_state.save(
                    f"{cam}_depth.npy",
                    np.asarray(view["depth"], dtype=np.float32),
                    step=recorded_step,
                )
            if view.get("camera_meta") is not None:
                env_state.save(
                    f"{cam}_camera_meta.json",
                    view["camera_meta"],
                    step=recorded_step,
                )
    return env_state.get(step_idx)


@tool(readonly=True, exclude=("state",))
def view_env_state(
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
) -> ToolResult:
    """Read one synchronized R2 robot, 6D cube pose, and 54-sticker net snapshot.

    Args:
        step: Step index to read (``-1`` reads the most recent step).
    """
    try:
        record = state.get(step)
    except Exception as error:
        return ToolResult(data={"error": f"state step not available: {error}"})
    result = {
        "step": record.step_idx,
        "terminated": record.terminated,
        "truncated": record.truncated,
        "state": record.state,
        "artifacts": sorted(record.artifacts),
        "task_language": record.extras.get("task_language"),
        "log": {
            "command": record.command,
            "result": record.result,
            "elapsed_s": record.elapsed_s,
        },
    }
    images: list[bytes] = []
    for name in ("cube_net.png", "vision_hud.png", "head_rgb.png"):
        if name in record.artifacts:
            try:
                images.append(state.load_bytes(name, step=record.step_idx))
            except FileNotFoundError:
                pass
    return ToolResult(data=result, images=images)


def _wait_for_operator_enter(prompt: str, check_cancelled: Callable[[], None]) -> bool:
    """Print ``prompt`` and wait for an operator Enter keystroke when stdin is a TTY."""
    if sys.stdin is None or not sys.stdin.isatty():
        return False
    print(prompt, flush=True)
    while True:
        check_cancelled()
        readable, _, _ = select.select([sys.stdin], [], [], 0.1)
        if readable:
            sys.stdin.readline()
            return True


class R2Primitives:
    """Agent-facing action primitives driving :class:`R2EnvClient`."""

    def __init__(
        self,
        *,
        env: R2EnvClient,
        check_cancelled: Callable[[], None],
        no_prompt: bool = False,
        confirm_handoff: Callable[[str], bool] | None = None,
    ) -> None:
        self.env = env
        self._check_cancelled = check_cancelled
        self._no_prompt = bool(no_prompt)
        self._confirm_handoff = confirm_handoff

    @tool(readonly=True)
    def diagnose_robot(self) -> ToolResult:
        """Read R2 controller health, EtherCAT status, and dual-arm FK vs TCP errors."""
        self._check_cancelled()
        return ToolResult(data=self.env.diagnose())

    @tool(readonly=True)
    def compile_moves(
        self,
        moves: str,
        *,
        allow_opposite_commute: Annotated[
            bool, Field(json_schema_extra={"default": True})
        ] = True,
    ) -> ToolResult:
        """Preview the 96-state DP compiled dual-arm operations and symbolic post-state without moving R2.

        Args:
            moves: Space-separated Singmaster moves (e.g. ``"F' D' U2 B'"``).
            allow_opposite_commute: Allow adjacent opposite faces (``U/D``, ``L/R``, ``F/B``) to commute to minimize handoffs.
        """
        self._check_cancelled()
        return ToolResult(
            data=self.env.compile_moves(
                moves, allow_opposite_commute=allow_opposite_commute
            )
        )

    @tool
    def observe(
        self,
        *,
        force_register: Annotated[
            bool, Field(json_schema_extra={"default": False})
        ] = False,
    ) -> ToolResult:
        """Refresh R2's 3-camera RGB-D + FoundationPose 6D cube pose without moving the arms.

        Args:
            force_register: Run full 11-view FoundationPose global registration instead of temporal tracking.
        """
        self._check_cancelled()
        snap = self.env.observe(refresh_pose=True, force_register=force_register)
        return ToolResult(
            data={
                "ok": True,
                "cube_pose": snap["cube_state"]["pose"],
                "dist_to_nominal_mm": snap["cube_state"]["dist_to_nominal_mm"],
                "is_solved": snap["cube_state"]["is_solved"],
            }
        )

    @tool
    def recover_robot(self) -> ToolResult:
        """Run tiered R2 fault recovery (drive power, clear faults, 21-axis enable, ServoJ) and re-assert holder clamping."""
        self._check_cancelled()
        return ToolResult(data=self.env.recover_robot())

    @tool
    def move_to_start(self) -> ToolResult:
        """Move both R2 arms safely to the collision-free start pose with both grippers open."""
        self._check_cancelled()
        return ToolResult(data=self.env.move_to_start())

    @tool
    def handoff_cube(
        self,
        *,
        move_start_first: Annotated[
            bool, Field(json_schema_extra={"default": False})
        ] = False,
    ) -> ToolResult:
        """Move to the open start pose (if requested), wait for operator Enter confirmation, then close the holding gripper and register 6D cube pose.

        Args:
            move_start_first: Move both arms to the open start pose before waiting for Enter and closing the holding gripper.
        """
        self._check_cancelled()
        if move_start_first:
            self.env.move_to_start()
            self._check_cancelled()

        is_dummy = bool(self.env.server_meta.get("dummy", False))
        prompted = False
        if not is_dummy and not self._no_prompt:
            prompt_msg = (
                "\n[HANDOFF] 双臂已移动到初始位置（左臂夹爪张开，右臂位于上方安全位）。\n"
                "          请将三阶魔方放入左臂夹爪两指之间（白面朝上 U、绿面朝向机器人胸口 F）。\n"
                "[HANDOFF] 放稳后按 Enter 键让左臂关闭夹爪..."
            )
            if self._confirm_handoff is not None:
                prompted = bool(self._confirm_handoff(prompt_msg))
            else:
                prompted = _wait_for_operator_enter(prompt_msg, self._check_cancelled)
            if prompted:
                print(
                    "[HANDOFF] 正在闭合左臂夹爪（夹紧后请松手撤回双手，2.5 秒后开始视觉定位）...",
                    flush=True,
                )

        settle_s = 2.5 if prompted else 0.0
        return ToolResult(
            data=self.env.handoff_cube(
                move_start_first=False,
                settle_after_grip_s=settle_s,
            )
        )

    @tool
    def pickup_cube(self) -> ToolResult:
        """Execute four-stage autonomous tabletop visual pickup and transfer the cube to the left midair hold."""
        self._check_cancelled()
        return ToolResult(data=self.env.pickup_cube())

    @tool
    def recenter_cube(self) -> ToolResult:
        """Compensate pad slip via negative-feedback visual recentering back to ``[0.42, 0.00, 1.15] m``."""
        self._check_cancelled()
        return ToolResult(data=self.env.recenter_cube())

    @tool
    def normalize_posture(self) -> ToolResult:
        """Return a tilted holding arm smoothly to the standard horizontal midair hold."""
        self._check_cancelled()
        return ToolResult(data=self.env.normalize_posture())

    @tool
    def apply_moves(
        self,
        moves: str,
        *,
        allow_opposite_commute: Annotated[
            bool, Field(json_schema_extra={"default": True})
        ] = True,
    ) -> ToolResult:
        """Compile one or more Singmaster moves via the 96-state wide-elbow DP compiler and execute them closed-loop on R2.

        Args:
            moves: Space-separated Singmaster moves using ``U, R, F, D, L, B`` with optional ``'`` or ``2``.
            allow_opposite_commute: Reorder adjacent commuting opposite-face turns when doing so reduces handoffs.
        """
        self._check_cancelled()
        return ToolResult(
            data=self.env.apply_moves(
                moves, allow_opposite_commute=allow_opposite_commute
            )
        )

    @tool
    def twist_top(
        self,
        quarter_turns: Annotated[
            Literal[-2, -1, 1, 2], Field(json_schema_extra={"default": -1})
        ] = -1,
    ) -> ToolResult:
        """Twist the face currently oriented along world ``+Z`` using the free gripper (``-1``=CW, ``1``=CCW, ``2``=180 deg).

        Args:
            quarter_turns: Signed 90-degree turns about ``+Z`` (``-1`` for standard clockwise Singmaster turn).
        """
        self._check_cancelled()
        return ToolResult(data=self.env.twist_top(int(quarter_turns)))

    @tool
    def twist_side(
        self,
        quarter_turns: Annotated[
            Literal[-2, -1, 1, 2], Field(json_schema_extra={"default": -1})
        ] = -1,
    ) -> ToolResult:
        """Twist the outer ``-Y``/``+Y`` side face exposed to the free gripper (``-1``=CW, ``1``=CCW, ``2``=180 deg).

        Args:
            quarter_turns: Signed 90-degree turns about the exposed side normal (``-1`` for clockwise).
        """
        self._check_cancelled()
        return ToolResult(data=self.env.twist_side(int(quarter_turns)))

    @tool
    def switch_holder(self) -> ToolResult:
        """Transfer the cube hold between left and right grippers in place without rotating the cube."""
        self._check_cancelled()
        return ToolResult(data=self.env.switch_holder())

    @tool
    def reorient_y(
        self,
        quarter_turns: Annotated[
            Literal[-1, 1], Field(json_schema_extra={"default": 1})
        ] = 1,
    ) -> ToolResult:
        """Rotate the whole cube 90 degrees about world ``+Y`` along the wide-elbow collision-free arc and hand off.

        Args:
            quarter_turns: ``1`` for ``+90 deg`` about ``+Y`` (standard wide-elbow path), ``-1`` for ``-90 deg``.
        """
        self._check_cancelled()
        return ToolResult(
            data=self.env.reorient_handoff(axis="y", quarter_turns=int(quarter_turns))
        )
