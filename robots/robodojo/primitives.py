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

"""RoboDojo actions composed over the environment RPC boundary."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from functools import partial
from threading import Lock
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from components.sim.robodojo import x5_tcp
from components.sim.robodojo.access import public_episode_budget
from components.sim.robodojo.tasks import validate_instruction
from robots.robodojo.env_client import ActionRejected, ExecutionSyncError
from rpent.session.env_capture import CapturingEnvClient
from rpent.tools import ToolResult, tool
from rpent.tools.move_to import planned_move_to
from rpent.tools.move_to.orientation import to_wxyz
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger

logger = get_logger(__name__)

Arm = Literal["left", "right"]
Vector3 = Annotated[
    Sequence[Annotated[float, Field(allow_inf_nan=False)]],
    Field(min_length=3, max_length=3),
]
Opening = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
SignedGrip = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]


def _gripper_target(state: dict, arm: Arm) -> float:
    target = float(state["targets"][f"{arm}_ee_joint_state"][0])
    if not 0 <= target <= 1:
        raise ValueError(f"Expected a normalized {arm} gripper target, got {target}")
    return target


def _native_gripper(command: float | Literal["hold"], previous: float) -> float:
    if command == "hold" or command == 0:
        return previous
    if not -1 <= command <= 1:
        raise ValueError(f"Expected gripper in [-1, 1], got {command!r}")
    return (1.0 - command) / 2


def _qmult(left, right):
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


class RoboDojoPrimitives:
    """Execute bounded actions through the environment RPC interface."""

    def __init__(
        self,
        *,
        env,
        check_cancelled: Callable[[], None],
        sam3_client=None,
        vla_client=None,
        vla_backend="vpp2",
        exploration=False,
        default_arm: Arm = "right",
    ):
        self.env = env
        self._check_cancelled = check_cancelled
        self.sam3_client = sam3_client
        self.vla_client = vla_client
        self.exploration = exploration
        self.default_arm = default_arm
        self._last_obs = None
        self._segment_index = 0
        self._segment_index_lock = Lock()
        self._uses_awomo05 = vla_backend == "awomo05" and vla_client is not None
        self._awomo05_session_active = False
        self._closed = False
        if self._uses_awomo05:
            try:
                env.register_policy_observer(self._awomo05_execution_event)
            except Exception:
                try:
                    self.close()
                except Exception:
                    logger.warning(
                        "Failed to release Awomo05 after startup error", exc_info=True
                    )
                raise

    def close(self) -> None:
        """Release execution state; Runtime retains environment and model connections."""
        if self._closed:
            return
        try:
            if self._uses_awomo05:
                self.env.unregister_policy_observer(self._awomo05_execution_event)
        finally:
            self._closed = True
            if self._uses_awomo05:
                self._end_awomo05_episode()

    def reserve_segment_index(self) -> int:
        """Allocate a trace-wide artifact index, including across resets."""
        with self._segment_index_lock:
            index = self._segment_index
            self._segment_index += 1
        return index

    @staticmethod
    def _public_status(status: dict[str, Any]) -> dict[str, Any]:
        """Filter episode status to public budget counters and the success flag."""
        result: dict[str, Any] = dict(public_episode_budget(status))
        if "success" in status:
            result["success"] = status["success"]
        return result

    def _execute(self, updates: list[dict], *, policy_actions: bool = False) -> dict:
        if self._closed:
            raise RuntimeError("Execution was released")
        executed = 0
        status = self.env.get_status()
        reason = None
        error = None
        uncertain = False
        episode_ended = self.env.episode_ended
        for update in updates:
            if (
                episode_ended
                or status.get("success") is True
                or status["step"] >= status["step_limit"]
            ):
                break
            try:
                self._check_cancelled()
                if policy_actions:
                    _, _, _, info = self.env.step(update)
                    result = {**info, "episode_status": info["status"]}
                else:
                    result = self.env.step_joint_update(**update)
            except ToolCancelled as exc:
                reason, error = "cancelled", str(exc)
                self.env.pause_execution()
                break
            except ActionRejected as exc:
                reason, error = "rejected", str(exc)
                break
            except ExecutionSyncError as exc:
                if exc.feedback is not None:
                    executed += int(exc.feedback["executed_actions"])
                    status = exc.feedback["episode_status"]
                    episode_ended = (
                        exc.feedback["terminated"] or exc.feedback["truncated"]
                    )
                uncertain = exc.execution_uncertain
                reason, error = (
                    ("execution_unknown" if uncertain else "synchronization_lost"),
                    str(exc),
                )
                break
            except Exception as exc:
                # A timed-out mutation may have executed remotely. Do not retry
                # it or claim that only the acknowledged actions took place.
                reason = "execution_unknown"
                error = str(exc)
                uncertain = True
                break
            count = int(result["executed_actions"])
            executed += count
            status = result["episode_status"]
            episode_ended = result["terminated"] or result["truncated"]
            if episode_ended:
                break
            if count != 1:
                reason, error = "runtime_failure", "Native action was not executed"
                break
        completed = (
            executed == len(updates) and error is None and reason != "runtime_failure"
        )
        if reason is None:
            reason = (
                "native_success"
                if status.get("success") is True
                else "budget_exhausted"
                if status["step"] >= status["step_limit"]
                else "episode_end"
                if episode_ended
                else "completed"
            )
        return {
            "success": error is None and reason != "runtime_failure",
            "completed": completed,
            "requested_steps": len(updates),
            "executed_steps": executed,
            "requested_actions": len(updates),
            "executed_actions": executed,
            "stop_reason": reason,
            "episode_status": self._public_status(status),
            "episode_ended": bool(
                episode_ended
                or status.get("success") is True
                or status["step"] >= status["step_limit"]
            ),
            **({"error": error, "execution_uncertain": uncertain} if error else {}),
            **(
                {"code": "tool_cancelled", "interrupted": True}
                if reason == "cancelled"
                else {}
            ),
        }

    def _execute_policy(
        self,
        *,
        chunks: int,
        replan_steps: int,
        instruction: str,
        infer: Callable[[], list[dict]],
    ) -> dict:
        if type(chunks) is not int or chunks < 1:
            raise ValueError("chunks must be a positive integer")
        result = self._execute([])
        executed = completed_chunks = 0
        for _ in range(chunks):
            if result["stop_reason"] != "completed":
                break
            try:
                self._check_cancelled()
                self.env.require_policy_ready()
                prediction = (
                    self.env.prediction(instruction)
                    if isinstance(self.env, CapturingEnvClient)
                    else nullcontext()
                )
                with prediction:
                    actions = infer()
                    try:
                        result = self._execute(actions, policy_actions=True)
                    except Exception as exc:
                        result.update(
                            success=False, stop_reason="runtime_failure", error=str(exc)
                        )
                        break
            except ToolCancelled as exc:
                self.env.pause_execution()
                result.update(
                    success=False,
                    stop_reason="cancelled",
                    error=str(exc),
                    code="tool_cancelled",
                    interrupted=True,
                )
                break
            except ExecutionSyncError as exc:
                result.update(
                    success=False,
                    stop_reason="synchronization_lost",
                    error=str(exc),
                    execution_uncertain=exc.execution_uncertain,
                )
                break
            except Exception as exc:
                result.update(
                    success=False, stop_reason="inference_failed", error=str(exc)
                )
                break
            executed += result["executed_actions"]
            completed_chunks += int(result["completed"])
            if not result["completed"]:
                break
        result.update(
            requested_chunks=chunks,
            executed_chunks=completed_chunks,
            requested_steps=chunks * replan_steps,
            requested_actions=chunks * replan_steps,
            executed_steps=executed,
            executed_actions=executed,
            completed=completed_chunks == chunks and "error" not in result,
        )
        return result

    @tool(requires_action_model=True)
    def vpp2_act(
        self,
        *,
        instruction: Annotated[str, Field(min_length=1)],
        chunks: Annotated[int, Field(ge=1)] = 1,
    ) -> ToolResult:
        """Execute a natural-language subtask with VPP2. Each chunk predicts 32 native dual-arm EE targets and executes the first 24, then replans from real feedback. Completion means commands executed, not subtask success. Inspect fresh images afterward."""
        from components.models.vpp2.client import REPLAN_STEPS

        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty subtask string")
        if self.vla_client is None:
            raise RuntimeError("VPP2 is not connected")
        result = self._execute_policy(
            chunks=chunks,
            replan_steps=REPLAN_STEPS,
            instruction=instruction,
            infer=lambda: self.vla_client.infer(
                self.env.policy_observation(), instruction
            ),
        )
        result["instruction"] = instruction
        return ToolResult(
            data=result, execution_uncertain=result.get("execution_uncertain") is True
        )

    @tool(requires_action_model=True)
    def awomo05_act(
        self,
        *,
        chunks: Annotated[int, Field(ge=1)] = 1,
    ) -> ToolResult:
        """Execute the official task instruction with Awomo05. Each chunk executes 8 native dual-arm joint targets with per-step feedback, then replans. Completion means commands executed, not task success. Inspect fresh images afterward."""
        from components.models.awomo05.client import REPLAN_STEPS

        if not self._uses_awomo05:
            raise RuntimeError("Awomo05 is not connected")

        def infer():
            try:
                return self.vla_client.get_action()
            except Exception as exc:
                self.env.invalidate_execution()
                raise ExecutionSyncError(f"policy inference uncertain: {exc}") from exc

        result = self._execute_policy(
            chunks=chunks,
            replan_steps=REPLAN_STEPS,
            instruction=self._awomo05_instruction,
            infer=infer,
        )
        return ToolResult(
            data=result, execution_uncertain=result.get("execution_uncertain") is True
        )

    def _awomo05_execution_event(self, event: dict) -> None:
        """Consume each confirmed observation once, without maintaining model history."""
        kind = event["kind"]
        if kind in ("attached", "reset"):
            self._awomo05_origin_step = event["status"]["step"]
            self._awomo05_instruction = validate_instruction(
                event["observation"]["instruction"]
            )
            # Even a failed reset response may have acquired the remote session.
            self._awomo05_session_active = True
            self.vla_client.reset_session()
            self._observe_awomo05(event["observation"], 0)
        elif kind == "action_feedback" and event["executed_actions"]:
            # Official Awomo deploy.py excludes the terminal observation.
            if not (event["terminated"] or event["truncated"]):
                self._observe_awomo05(
                    event["observation"],
                    event["step_after"] - self._awomo05_origin_step,
                )
        elif kind == "closed":
            self._end_awomo05_episode()

    def _observe_awomo05(self, obs: dict, step: int) -> None:
        self.vla_client.update_obs(
            {**obs, "instruction": self._awomo05_instruction}, step
        )

    def _end_awomo05_episode(self) -> None:
        if self._awomo05_session_active:
            try:
                self.vla_client.end_episode()
            finally:
                self._awomo05_session_active = False

    def _read_pose(self, arm: Literal["left", "right"]) -> np.ndarray:
        return np.asarray(
            self.env.get_motion_state()[f"{arm}_eef_pose"], dtype=np.float64
        )

    def _plan_path(
        self, arm: Literal["left", "right"], pose: np.ndarray
    ) -> dict[str, Any]:
        return self.env.plan_arm_path(arm, pose.tolist())

    def _execute_path(
        self,
        waypoints: np.ndarray,
        *,
        arm: Literal["left", "right"],
        gripper: float | None,
    ) -> tuple[ToolResult, bool]:
        data = self._execute(
            [
                {"arm": arm, "arm_qpos": q.tolist(), "gripper": gripper}
                for q in waypoints
            ]
        )
        return ToolResult(
            data=data, execution_uncertain=data.get("execution_uncertain") is True
        ), data["episode_ended"]

    @tool
    def move_to(
        self,
        *,
        arm: Literal["left", "right"],
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        quat: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None,
        gripper: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None,
        substeps: Annotated[int, Field(ge=0)] = 25,
    ) -> ToolResult:
        """Plan a world-metre xyz and wxyz orientation. Omitted orientation/opening is held. Use substeps=25 by default; choose only 1, 5, 10 or 25 using the motion guidance. Each executed waypoint consumes one native action step; completion does not guarantee arrival. Sampling can skip detours, and the native planner does not model every scene obstacle."""
        if arm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        if type(substeps) is not int or substeps < 0:
            raise ValueError("substeps must be a nonnegative integer")
        if gripper is not None and (not np.isfinite(gripper) or not 0 <= gripper <= 1):
            raise ValueError("gripper must be finite and in [0,1]")
        if self._closed:
            raise RuntimeError("Execution was released")

        return planned_move_to(
            xyz,
            quat,
            substeps=substeps,
            read_pose=partial(self._read_pose, arm),
            plan_path=partial(self._plan_path, arm),
            execute_path=partial(self._execute_path, arm=arm, gripper=gripper),
            check_cancelled=self._check_cancelled,
        )

    @tool
    def move_delta(
        self,
        *,
        arm: Arm | None = None,
        dxyz: Vector3 = (0.0, 0.0, 0.0),
        rotation_vector_world: Vector3 | None = None,
        gripper: SignedGrip | SkipJsonSchema[Literal["hold"]] = 0.0,
        max_steps: Annotated[
            int, Field(ge=1, le=1000, json_schema_extra={"default": 120})
        ] = 120,
        tol: Annotated[
            float,
            Field(gt=0, allow_inf_nan=False, json_schema_extra={"default": 0.003}),
        ] = 0.003,
        ori_tol: Annotated[
            float, Field(gt=0, allow_inf_nan=False, json_schema_extra={"default": 0.05})
        ] = 0.05,
    ) -> ToolResult:
        """Move the nominal X5 TCP between the fingers relative to its measured pose.

        Args:
            arm: Select left or right. Omit to use the configured default arm.
            dxyz: World translation in metres. Defaults to zero.
            rotation_vector_world: World-axis rotation vector in radians about the TCP.
            gripper: -1 opens, +1 closes, 0 (default) holds the controller target.
            max_steps: Waypoint budget, capped at 25.
            tol: TCP position tolerance in metres.
            ori_tol: TCP orientation tolerance in radians.
        """
        arm = arm or self.default_arm
        key = f"{arm}_eef_pose"
        self._check_cancelled()
        try:
            state = self.env.get_motion_state()
            goal = x5_tcp.tcp_from_native(state[key])
            goal[:3] += dxyz
            if rotation_vector_world is not None:
                from scipy.spatial.transform import Rotation

                rotation = Rotation.from_rotvec(rotation_vector_world)
                goal[3:] = _qmult(to_wxyz(rotation.as_quat(), "xyzw"), goal[3:])
            grip = _native_gripper(gripper, _gripper_target(state, arm))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return ToolResult(data={"error": f"Cannot prepare {arm} TCP move: {exc}"})

        def read_pose() -> np.ndarray:
            return x5_tcp.tcp_from_native(self.env.get_motion_state()[key])

        result = planned_move_to(
            goal[:3],
            goal[3:],
            substeps=min(max_steps, 25),
            read_pose=read_pose,
            plan_path=lambda pose: self.env.plan_arm_path(
                arm, pose.tolist(), pose_reference=x5_tcp.POSE_REFERENCE
            ),
            execute_path=lambda path: self._execute_path(path, arm=arm, gripper=grip),
            check_cancelled=self._check_cancelled,
            pos_tol=tol,
            rot_tol=ori_tol,
        )
        data = result.data
        data["pose_reference"] = x5_tcp.POSE_REFERENCE
        if "final_eef_xyz" in data:
            data["final_tcp_xyz"] = data.pop("final_eef_xyz")
        return result

    @tool
    def rotate_wrist(
        self,
        *,
        arm: Literal["left", "right"],
        delta_yaw_deg: float,
        gripper: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None,
        substeps: Annotated[int, Field(ge=0)] = 25,
    ) -> ToolResult:
        """Rotate the end effector about world Z by a relative angle in degrees. Use the same substeps selection as move_to: 25 by default, or 10, 5 or 1 for progressively smaller adjustments. Inspect the achieved orientation and held object afterward."""
        if not np.isfinite(delta_yaw_deg):
            raise ValueError("delta_yaw_deg must be finite")
        self._check_cancelled()
        pose = self.env.get_motion_state()[f"{arm}_eef_pose"]
        half_yaw = np.deg2rad(delta_yaw_deg) / 2
        quat = _qmult([np.cos(half_yaw), 0, 0, np.sin(half_yaw)], pose[3:])
        result = self.move_to(
            arm=arm,
            xyz=pose[:3],
            quat=quat.tolist(),
            gripper=gripper,
            substeps=substeps,
        )
        result.data["requested_delta_yaw_deg"] = delta_yaw_deg
        return result

    def interpolate_gripper(
        self,
        *,
        arm: Literal["left", "right"],
        val: float,
        steps: int = 10,
        state_key: str | None = None,
        result_key: str = "gripper_val",
        initial_target: float | None = None,
    ) -> ToolResult:
        """Interpolate to val from the reported opening or a held controller target."""
        if arm not in ("left", "right") or not np.isfinite(val) or not 0 <= val <= 1:
            raise ValueError("val must be finite and in [0,1]")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        key = state_key or f"{arm}_gripper"
        current = initial_target
        if current is None:
            self._check_cancelled()
            measured = float(self.env.get_motion_state()[key])
            if not np.isfinite(measured):
                raise ValueError(f"Non-finite {key}: {measured!r}")
            # Physical overshoot is possible. Saturate only the interpolation start.
            current = float(np.clip(measured, 0, 1))
        values = np.linspace(current, val, steps + 1)[1:]
        result = self._execute([{"arm": arm, "gripper": float(v)} for v in values])
        try:
            state = self.env.get_motion_state()
            result[result_key] = state[key]
            if initial_target is not None:
                result["gripper_target"] = _gripper_target(state, arm)
        except Exception as exc:
            result["feedback_error"] = str(exc)
        return ToolResult(
            data=result, execution_uncertain=result.get("execution_uncertain") is True
        )

    @tool
    def set_gripper(
        self,
        *,
        arm: Arm | None = None,
        val: Opening | None = None,
        gripper: SignedGrip | None = None,
        steps: Annotated[int, Field(ge=1)] | None = None,
    ) -> ToolResult:
        """Move one gripper. Supply exactly one of val and gripper.

        Args:
            arm: Required for val. Signed commands use the configured arm if omitted.
            val: Opening from 0 (closed) to 1 (open). Starts at measured opening.
            gripper: Signed command from -1 (open) to +1 (closed). Starts at the
                previous controller target. Zero preserves that target.
            steps: Action count. Defaults to 10 for val and 5 for gripper (1 to 1000).
        """
        if (val is None) == (gripper is None):
            return ToolResult(data={"error": "Supply exactly one of val and gripper"})
        if val is not None:
            if arm is None:
                return ToolResult(data={"error": "val requires an explicit arm"})
            return self.interpolate_gripper(
                arm=arm, val=val, steps=10 if steps is None else steps
            )

        arm = arm or self.default_arm
        steps = 5 if steps is None else steps
        if type(steps) is not int or not 1 <= steps <= 1000:
            return ToolResult(
                data={"error": f"Expected 1 to 1000 gripper steps, got {steps!r}"}
            )
        self._check_cancelled()
        try:
            current = _gripper_target(self.env.get_motion_state(), arm)
            goal = _native_gripper(gripper, current)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return ToolResult(
                data={"error": f"Cannot prepare {arm} gripper command: {exc}"}
            )
        return self.interpolate_gripper(
            arm=arm, val=goal, steps=steps, initial_target=current
        )

    @tool
    def release(
        self,
        *,
        arm: Literal["left", "right"],
        val: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 1.0,
        steps: Annotated[int, Field(ge=1)] = 10,
    ) -> ToolResult:
        """Open one gripper, by default to 1.0 over ten action targets."""
        return self.set_gripper(arm=arm, val=val, steps=steps)

    def reset(self) -> dict:
        """Restart the configured task/seed/layout without clearing EnvState."""
        self._check_cancelled()
        self.env.reset()
        self._last_obs = None
        return {"success": True}

    @tool(readonly=True)
    def finish(self, *, status: str, summary: str) -> ToolResult:
        """Stop the run; the environment, not the requested status, judges task success."""
        try:
            native = self._public_status(self.env.get_status())
        except Exception as exc:
            return ToolResult(
                data={
                    "_finish": True,
                    "status": "error",
                    "summary": summary,
                    "runtime_error": str(exc),
                }
            )
        success = native.get("success")
        reported = (
            "success"
            if success is True
            else "failure"
            if status.lower() == "success"
            else status
        )
        return ToolResult(
            data={
                "_finish": True,
                "status": reported,
                "summary": summary,
                "requested_success": status.lower() == "success",
                "success": success,
                "episode_status": native,
            }
        )
