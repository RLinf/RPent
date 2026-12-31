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

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from threading import Lock
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from components.sim.robodojo.access import public_episode_budget
from components.sim.robodojo.tasks import validate_instruction
from robots.robodojo.env_client import ActionRejected, ExecutionSyncError
from rpent.session.env_capture import CapturingEnvClient
from rpent.spatial.orientation import quat_multiply_wxyz
from rpent.tools import (
    Tool,
    ToolPreExecutionError,
    ToolRefusedError,
    ToolResult,
    ToolValidationError,
    tool,
)
from rpent.tools.motion import planned_move_to
from rpent.tools.robot.action_model import ActionModelProvider
from rpent.tools.robot.capabilities import (
    ActionModelDriver,
    ChunkOutcome,
    EpisodeState,
)
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger

logger = get_logger(__name__)


class _VPP2Args(BaseModel):
    instruction: str = Field(min_length=1)

    @field_validator("instruction")
    @classmethod
    def _nonempty_instruction(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("instruction must be a nonempty subtask string")
        return value


class _Awomo05ModelAdapter:
    """Wrap an Awomo05 client so prediction failures invalidate execution sync."""

    is_stateless = False

    def __init__(self, client: Any, env: Any) -> None:
        self._client = client
        self._env = env

    def predict(self, observation: Any) -> Any:
        try:
            return self._client.predict(observation)
        except Exception as exc:
            self._env.invalidate_execution()
            raise ExecutionSyncError(f"policy inference uncertain: {exc}") from exc


class RoboDojoActionModelDriver:
    """Adapt ``RoboDojoPrimitives`` to ``ActionModelDriver`` with receipt tracking."""

    def __init__(self, primitives: RoboDojoPrimitives, *, replan_steps: int) -> None:
        self._primitives = primitives
        self._replan_steps = replan_steps
        self.last_result: dict[str, Any] = {}
        self.executed_actions = 0
        self.completed_chunks = 0
        self.phase: Literal["idle", "predict", "execute"] = "idle"
        self._current_instruction: str | None = None

    def reset_receipt(self) -> None:
        """Reset per-call receipt accumulators against the current episode status."""
        self.last_result = self._primitives._execute([])
        self.executed_actions = 0
        self.completed_chunks = 0
        self.phase = "idle"
        self._current_instruction = None

    @property
    def instruction(self) -> str:
        if self._current_instruction is not None:
            return self._current_instruction
        return self._primitives._awomo05_instruction

    def get_policy_observation(self) -> Any:
        self._primitives.env.require_policy_ready()
        self._current_instruction = None
        self.phase = "predict"
        return None

    def prepare_vpp2_input(
        self, _driver: ActionModelDriver, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        instruction = params["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty subtask string")
        self._primitives.env.require_policy_ready()
        self._current_instruction = instruction
        self.phase = "predict"
        return {**self._primitives.env.policy_observation(), "instruction": instruction}

    def prediction_scope(self, model_input: Any) -> AbstractContextManager[Any]:
        env = self._primitives.env
        if not isinstance(env, CapturingEnvClient):
            return nullcontext()
        instruction = (
            model_input["instruction"]
            if isinstance(model_input, Mapping) and "instruction" in model_input
            else self.instruction
        )
        return env.prediction(instruction)

    def execute_action_chunk(self, actions: Sequence[Any] | np.ndarray) -> ChunkOutcome:
        self.phase = "execute"
        result = self._primitives._execute(list(actions), policy_actions=True)
        self.last_result = result
        self.executed_actions += result["executed_actions"]
        self.completed_chunks += int(result["completed"])
        self.phase = "idle"
        status = result["episode_status"]
        terminated = bool(
            result["episode_ended"] and status["step"] < status["step_limit"]
        )
        truncated = bool(status["step"] >= status["step_limit"])
        stopped = not result["completed"] and not (terminated or truncated)
        return ChunkOutcome(
            steps_executed=result["executed_actions"],
            terminated=terminated,
            truncated=truncated,
            stopped=stopped,
            stop_detail=None if not stopped else result["stop_reason"],
        )

    def episode_state(self) -> EpisodeState:
        status = self._primitives.env.get_status()
        terminated = bool(
            self._primitives.env.episode_ended or status.get("success") is True
        )
        truncated = bool(status["step"] >= status["step_limit"])
        return EpisodeState(terminated=terminated, truncated=truncated)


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
    ):
        self.env = env
        self._check_cancelled = check_cancelled
        self.sam3_client = sam3_client
        self.vla_client = vla_client
        self.vla_backend = vla_backend
        self.exploration = exploration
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

    def _call_policy_with_receipt(
        self,
        raw_tool: Tool,
        driver: RoboDojoActionModelDriver,
        replan_steps: int,
        *,
        max_chunks: int = 1,
        **kwargs: Any,
    ) -> ToolResult:
        if type(max_chunks) is not int or max_chunks < 1:
            raise ValueError("max_chunks must be a positive integer")
        driver.reset_receipt()
        instruction = kwargs.get("instruction")
        empty_actions = False
        try:
            run_result = raw_tool(max_chunks=max_chunks, **kwargs)
            if (
                run_result.data.get("stop_reason") == "empty_actions"
                and driver.executed_actions == 0
            ):
                empty_actions = True
                driver.last_result.update(
                    success=False,
                    completed=False,
                    stop_reason="empty_actions",
                )
        except ToolValidationError:
            raise
        except ToolRefusedError as exc:
            if driver.executed_actions == 0:
                raise
            driver.last_result.update(
                success=False, stop_reason="runtime_failure", error=str(exc)
            )
        except ToolCancelled as exc:
            self.env.pause_execution()
            driver.last_result.update(
                success=False,
                stop_reason="cancelled",
                error=str(exc),
                code="tool_cancelled",
                interrupted=True,
            )
        except ExecutionSyncError as exc:
            driver.last_result.update(
                success=False,
                stop_reason="synchronization_lost",
                error=str(exc),
                execution_uncertain=exc.execution_uncertain,
            )
        except Exception as exc:
            if driver.phase == "predict":
                detail = (
                    str(exc.__cause__)
                    if isinstance(exc, ToolPreExecutionError)
                    and exc.__cause__ is not None
                    else str(exc)
                )
                driver.last_result.update(
                    success=False, stop_reason="inference_failed", error=detail
                )
            else:
                driver.last_result.update(
                    success=False, stop_reason="runtime_failure", error=str(exc)
                )
        result = dict(driver.last_result)
        result.update(
            requested_chunks=max_chunks,
            executed_chunks=driver.completed_chunks,
            requested_steps=max_chunks * replan_steps,
            requested_actions=max_chunks * replan_steps,
            executed_steps=driver.executed_actions,
            executed_actions=driver.executed_actions,
            completed=(
                not empty_actions
                and driver.completed_chunks == max_chunks
                and "error" not in result
            ),
        )
        if instruction is not None:
            result["instruction"] = instruction
        return ToolResult(
            data=result, execution_uncertain=result.get("execution_uncertain") is True
        )

    def build_policy_tool(self, backend: str) -> Tool:
        """Build the ``ActionModelProvider``-backed policy tool with RoboDojo receipts."""
        if backend == "vpp2":
            from components.models.vpp2.client import REPLAN_STEPS

            if self.vla_client is None:
                raise RuntimeError("VPP2 is not connected")
            driver = RoboDojoActionModelDriver(self, replan_steps=REPLAN_STEPS)
            provider = ActionModelProvider(
                driver=driver,
                model=self.vla_client,
                tool_name="vpp2_act",
                check_cancelled=lambda: self._check_cancelled(),
                namespace="robodojo.vpp2",
                max_chunks_cap=20,
                description=(
                    "Execute a natural-language subtask with VPP2. Each chunk predicts "
                    "32 native dual-arm EE targets and executes the first 24, then "
                    "replans from real feedback. Completion means commands executed, "
                    "not subtask success. Inspect fresh images afterward."
                ),
                extra_args=_VPP2Args,
                prepare_input=driver.prepare_vpp2_input,
                chunk_context=driver.prediction_scope,
                preserve_result=False,
            )
            replan_steps = REPLAN_STEPS
        elif backend == "awomo05":
            from components.models.awomo05.client import REPLAN_STEPS

            if not self._uses_awomo05:
                raise RuntimeError("Awomo05 is not connected")
            driver = RoboDojoActionModelDriver(self, replan_steps=REPLAN_STEPS)
            provider = ActionModelProvider(
                driver=driver,
                model=_Awomo05ModelAdapter(self.vla_client, self.env),
                tool_name="awomo05_act",
                check_cancelled=lambda: self._check_cancelled(),
                namespace="robodojo.awomo05",
                max_chunks_cap=20,
                description=(
                    "Execute the official task instruction with Awomo05. Each chunk "
                    "executes 8 native dual-arm joint targets with per-step feedback, "
                    "then replans. Completion means commands executed, not task "
                    "success. Inspect fresh images afterward."
                ),
                chunk_context=driver.prediction_scope,
                preserve_result=False,
            )
            replan_steps = REPLAN_STEPS
        else:
            raise ValueError(f"Unsupported RoboDojo policy backend: {backend!r}")

        (raw_tool,) = provider.tools()
        return raw_tool.with_handler(
            partial(self._call_policy_with_receipt, raw_tool, driver, replan_steps)
        )

    def vpp2_act(
        self,
        *,
        instruction: str,
        max_chunks: int = 1,
    ) -> ToolResult:
        """Execute a natural-language subtask with VPP2."""
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty subtask string")
        return self.build_policy_tool("vpp2")(
            instruction=instruction, max_chunks=max_chunks
        )

    def awomo05_act(
        self,
        *,
        max_chunks: int = 1,
    ) -> ToolResult:
        """Execute the official task instruction with Awomo05."""
        return self.build_policy_tool("awomo05")(max_chunks=max_chunks)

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
        quat = quat_multiply_wxyz([np.cos(half_yaw), 0, 0, np.sin(half_yaw)], pose[3:])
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
    ) -> ToolResult:
        """Interpolate a gripper command from ``state_key`` to ``val``."""
        if arm not in ("left", "right") or not np.isfinite(val) or not 0 <= val <= 1:
            raise ValueError("val must be finite and in [0,1]")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        self._check_cancelled()
        key = state_key or f"{arm}_gripper"
        measured = float(self.env.get_motion_state()[key])
        if not np.isfinite(measured):
            raise ValueError(f"Non-finite {key}: {measured!r}")
        # Physical overshoot is possible. Saturate the interpolation start,
        # never the user's input; keep the actual value in feedback.
        current = float(np.clip(measured, 0, 1))
        values = np.linspace(current, val, steps + 1)[1:]
        result = self._execute([{"arm": arm, "gripper": float(v)} for v in values])
        try:
            result[result_key] = self.env.get_motion_state()[key]
        except Exception as exc:
            result["feedback_error"] = str(exc)
        return ToolResult(
            data=result, execution_uncertain=result.get("execution_uncertain") is True
        )

    @tool
    def set_gripper(
        self,
        *,
        arm: Literal["left", "right"],
        val: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)],
        steps: Annotated[int, Field(ge=1)] = 10,
    ) -> ToolResult:
        """Move one gripper from measured opening to val (0 closed, 1 open). steps counts gradual native action targets, not physics steps. Other controller targets are retained."""
        return self.interpolate_gripper(arm=arm, val=val, steps=steps)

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
