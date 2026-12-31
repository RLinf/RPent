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

from collections.abc import Callable
from functools import partial
from threading import Lock
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from components.sim.robodojo.access import public_episode_budget
from components.sim.robodojo.tasks import validate_instruction
from robots.robodojo.env_client import ActionRejected, ExecutionSyncError
from rpent.spatial.orientation import quat_multiply_wxyz
from rpent.tools import ToolPreExecutionError, ToolRefusedError, ToolResult, tool
from rpent.tools.motion import planned_move_to
from rpent.tools.robot import action_model as am
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import get_logger

logger = get_logger(__name__)


class _TrackedPolicyClient:
    """Delegate policy calls while recording failures raised inside ``predict``."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self.predict_failed = False

    def predict(self, obs: Any) -> Any:
        self.predict_failed = False
        try:
            return self._client.predict(obs)
        except BaseException:
            self.predict_failed = True
            raise

    def reset(self) -> None:
        self._client.reset()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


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
        self._tracked_model = (
            _TrackedPolicyClient(vla_client)
            if vla_client is not None and vla_backend in ("vpp2", "awomo05")
            else None
        )
        self.action_model = (
            am.ActionModelProvider(
                f"robodojo.{vla_backend}",
                self.awomo05_act if self._uses_awomo05 else self.vpp2_act,
                model=self._tracked_model,
                env=env,
                check_cancelled=check_cancelled,
                episode_state=lambda: self._ep_state(
                    self.env.get_status(), self.env.episode_ended
                ),
            )
            if self._tracked_model is not None
            else None
        )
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

    def _ep_state(self, st: dict, ended: bool) -> am.EpisodeState:
        return (
            bool(ended or st.get("success") is True),
            bool(st["step"] >= st["step_limit"]),
        )

    def _execute(self, updates: list[dict], *, policy_actions: bool = False) -> dict:
        if self._closed:
            raise RuntimeError("Execution was released")
        status, ended = self.env.get_status(), self.env.episode_ended
        executed, reason, error, uncertain = 0, None, None, False

        def _one(update: dict) -> int:
            nonlocal executed, status, ended
            if policy_actions:
                info = self.env.step(update)[3]
                res = {**info, "episode_status": info["status"]}
            else:
                res = self.env.step_joint_update(**update)
            count = int(res["executed_actions"])
            executed, status = executed + count, res["episode_status"]
            ended = res["terminated"] or res["truncated"]
            return count

        try:
            oc = am.step_actions_with_cancel(
                updates,
                _one,
                check_cancelled=self._check_cancelled,
                episode_state=lambda: self._ep_state(status, ended),
                stop_when=lambda _i, n: "runtime_failure" if n != 1 else None,
            )
            if oc.stopped:
                reason, error = "runtime_failure", "Native action was not executed"
        except ToolCancelled as exc:
            reason, error = "cancelled", str(exc)
            self.env.pause_execution()
        except ActionRejected as exc:
            reason, error = "rejected", str(exc)
        except ExecutionSyncError as exc:
            if fb := exc.feedback:
                executed += int(fb["executed_actions"])
                status = fb["episode_status"]
                ended = fb["terminated"] or fb["truncated"]
            uncertain, error = exc.execution_uncertain, str(exc)
            reason = "execution_unknown" if uncertain else "synchronization_lost"
        except Exception as exc:
            reason, error, uncertain = "execution_unknown", str(exc), True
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
                if ended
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
                ended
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

    def _run_policy(
        self,
        *,
        max_chunks: int,
        replan_steps: int,
        instruction: str,
        prepare: Callable[[], Any],
        invalidate_on_predict_error: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> ToolResult:
        if type(max_chunks) is not int or not 1 <= max_chunks <= 20:
            raise ToolRefusedError(
                "max_chunks must be 1..20", code="invalid_max_chunks"
            )
        if self.action_model is None or self._tracked_model is None:
            raise RuntimeError("Policy client is not connected")
        result, executed, completed_chunks = self._execute([]), 0, 0
        self._tracked_model.predict_failed = False

        def _finalize(*, empty_actions: bool = False) -> ToolResult:
            if empty_actions:
                result.update(
                    success=False, completed=False, stop_reason="empty_actions"
                )
            result.update(
                requested_chunks=max_chunks,
                executed_chunks=completed_chunks,
                requested_steps=max_chunks * replan_steps,
                requested_actions=max_chunks * replan_steps,
                executed_steps=executed,
                executed_actions=executed,
                completed=not empty_actions
                and completed_chunks == max_chunks
                and "error" not in result,
            )
            if extra:
                result.update(extra)
            return ToolResult(
                data=result,
                execution_uncertain=result.get("execution_uncertain") is True,
            )

        def _prepare() -> Any:
            self.env.require_policy_ready()
            return prepare()

        def _exec(actions: Any) -> am.ChunkOutcome:
            nonlocal result, executed, completed_chunks
            result = self._execute(list(actions), policy_actions=True)
            n = int(result["executed_actions"])
            executed += n
            completed_chunks += int(result["completed"])
            st = result["episode_status"]
            term = bool(result["episode_ended"] and st["step"] < st["step_limit"])
            trunc = bool(st["step"] >= st["step_limit"])
            stopped = not result["completed"] and not (term or trunc)
            return am.ChunkOutcome(
                n, term, trunc, stopped, result["stop_reason"] if stopped else None
            )

        try:
            run = self.action_model.run(
                prepare_input=_prepare,
                execute_actions=_exec,
                max_chunks=max_chunks,
                capture_label=instruction,
            )
            return _finalize(
                empty_actions=run.stop_reason == "empty_actions" and executed == 0
            )
        except BaseException as exc:
            predicting = self._tracked_model.predict_failed
            self._tracked_model.predict_failed = False
            is_refused = isinstance(exc, ToolRefusedError) or isinstance(
                exc.__cause__, ToolRefusedError
            )
            if predicting and invalidate_on_predict_error and not is_refused:
                self.env.invalidate_execution()
                if not isinstance(exc, Exception):
                    raise
                exc = ExecutionSyncError(f"policy inference uncertain: {exc}")
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, ToolRefusedError):
                if executed == 0:
                    raise
                result.update(
                    success=False, stop_reason="runtime_failure", error=str(exc)
                )
            elif isinstance(exc, ToolCancelled):
                self.env.pause_execution()
                result.update(
                    success=False,
                    stop_reason="cancelled",
                    error=str(exc),
                    code="tool_cancelled",
                    interrupted=True,
                )
            elif isinstance(exc, ExecutionSyncError):
                result.update(
                    success=False,
                    stop_reason="synchronization_lost",
                    error=str(exc),
                    execution_uncertain=exc.execution_uncertain,
                )
            else:
                is_pre = isinstance(exc, ToolPreExecutionError) and exc.__cause__
                detail = str(exc.__cause__ if (is_pre or is_refused) else exc)
                reason = (
                    "inference_failed"
                    if predicting and not is_refused
                    else "runtime_failure"
                )
                result.update(success=False, stop_reason=reason, error=detail)
            return _finalize()
        finally:
            self._tracked_model.predict_failed = False

    @tool(requires_action_model=True)
    def vpp2_act(
        self,
        *,
        instruction: Annotated[str, Field(min_length=1)],
        max_chunks: Annotated[
            int,
            Field(
                ge=1,
                le=20,
                description="Maximum number of action-model chunks to predict and execute (default 1, max 20).",
                json_schema_extra={"default": 1},
            ),
        ] = 1,
    ) -> ToolResult:
        """Execute a natural-language subtask with VPP2. Each chunk predicts 32 native dual-arm EE targets and executes the first 24, then replans from real feedback. Completion means commands executed, not subtask success. Inspect fresh images afterward."""
        from components.models.vpp2.client import REPLAN_STEPS

        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty subtask string")
        if self.vla_client is None:
            raise RuntimeError("VPP2 is not connected")
        return self._run_policy(
            max_chunks=max_chunks,
            replan_steps=REPLAN_STEPS,
            instruction=instruction,
            prepare=lambda: {
                **self.env.policy_observation(),
                "instruction": instruction,
            },
            extra={"instruction": instruction},
        )

    @tool(requires_action_model=True)
    def awomo05_act(
        self,
        *,
        max_chunks: Annotated[
            int,
            Field(
                ge=1,
                le=20,
                description="Maximum number of action-model chunks to predict and execute (default 1, max 20).",
                json_schema_extra={"default": 1},
            ),
        ] = 1,
    ) -> ToolResult:
        """Execute the official task instruction with Awomo05. Each chunk executes 8 native dual-arm joint targets with per-step feedback, then replans. Completion means commands executed, not task success. Inspect fresh images afterward."""
        from components.models.awomo05.client import REPLAN_STEPS

        if not self._uses_awomo05:
            raise RuntimeError("Awomo05 is not connected")
        return self._run_policy(
            max_chunks=max_chunks,
            replan_steps=REPLAN_STEPS,
            instruction=self._awomo05_instruction,
            prepare=lambda: None,
            invalidate_on_predict_error=True,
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
            self.action_model.reset()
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
