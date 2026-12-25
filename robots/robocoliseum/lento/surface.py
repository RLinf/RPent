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

"""Seven-primitive Toolkit surface for RoboColiseum Genie Sim G2 over EnvState."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import Field, ValidationError
from scipy.spatial.transform import Rotation

from components.tools.lento import state_format as sf
from components.tools.lento.semantic_map import SemanticMap, format_semantic_map_view
from robots.robocoliseum import contracts as _c
from robots.robocoliseum.lento import observation as obs_mod
from robots.robocoliseum.lento.prompts import LENTO_PRIMITIVE_NAMES
from robots.robocoliseum.primitives import RoboColiseumPrimitives
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState, StepRecord
from rpent.tools import Toolkit, ToolResult, iter_tools, tool
from rpent.tools.toolkit import ToolCancelled, ToolLimitExceeded
from rpent.utils.logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager

logger = get_logger("robocoliseum_lento_toolkit")

_ACT_TOOLS = frozenset(LENTO_PRIMITIVE_NAMES)
_NON_CLEAN_STOPS = frozenset(
    {"execution_state_unknown", "cancelled", "interrupted", "infrastructure_error"}
)
VERDICT_KEYS = (
    "episode_id",
    "control_steps",
    "task_success",
    "terminated",
    "truncated",
)
_DEFAULT_MAX_DATA_BYTES = 256 * 1024 * 1024
_GRIP_DESC = "-1 opens, +1 closes, 0 preserves the previous gripper control target."
_QUAT_DESC = "Absolute WORLD-from-gripper-center unit quaternion [x,y,z,w]."
_ROTVEC_DESC = "Relative world-axis rotation vector, radians; left multiplied onto execution-start native TCP orientation."
_YAW_DESC = "Absolute G2 waist yaw joint angle (idx05_body_joint5) in radians within [-3.05, 3.05]; positive turns left, negative turns right."
_DYAW_DESC = "Relative G2 waist yaw increment in radians from execution start; positive turns left, negative turns right."
_PAR_DESC = "Exactly one explicit left-arm ACT and one right-arm ACT; no duplicate arm or nested group."
_FIN_DESC = "success requires native task success; stuck is reserved for explicitly exhausted task budget or host terminal state. Continue trying while task budget remains."
_ParallelChild = _c.ColiseumMove | _c.ColiseumDelta | _c.ColiseumGripper
_QuatOpt = Annotated[_c.Quat4 | None, Field(description=_QUAT_DESC)]
_RotVecOpt = Annotated[_c.Vector3 | None, Field(description=_ROTVEC_DESC)]
_GripCmd = Annotated[_c.StrictGripCommand, Field(description=_GRIP_DESC)]
_GripVal = Annotated[_c.StrictGripFloat, Field(description=_GRIP_DESC)]
_YawOpt = Annotated[
    float | None, Field(ge=-3.05, le=3.05, allow_inf_nan=False, description=_YAW_DESC)
]
_DYawOpt = Annotated[sf.FiniteFloat | None, Field(description=_DYAW_DESC)]
_ParList = Annotated[
    list[_c.ParallelColiseumAction],
    Field(min_length=2, max_length=2, description=_PAR_DESC),
]
_FinStatus = Annotated[Literal["success", "stuck"], Field(description=_FIN_DESC)]


def project_verdict_fields(verdict: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the public native status keys from a sealed verdict."""
    return {k: verdict[k] for k in VERDICT_KEYS if k in verdict}


def _localization_hint(camera: str) -> str:
    if camera == "head":
        return (
            "Target was not located in head; an arm or gripper may occlude it—"
            "try left_wrist/right_wrist, refine the query, or move slightly for a clear view."
        )
    return (
        f"Target was not located in {camera}; check whether it is in view, "
        "try head or the other wrist camera, or refine the query."
    )


def _act_receipt(
    status: str,
    *,
    obs_id: str | None,
    state: Mapping[str, Any],
    started: float | None = None,
    motion_attempted: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    return {
        **extra,
        "status": status,
        "motion_attempted": motion_attempted,
        "observation_id": obs_id or str(state.get("observation_id") or ""),
        "episode_status": state.get("episode_status"),
        "elapsed_s": 0.0 if started is None else time.perf_counter() - started,
    }


def _motion_envelope(
    result: dict[str, Any],
    *,
    started: float,
    fallback_obs_id: str,
    action_count: int,
    capture_pending: bool,
) -> ToolResult:
    meta: dict[str, Any] = {
        "started": started,
        "fallback_obs_id": fallback_obs_id,
        "action_count": action_count,
        "capture_pending": capture_pending,
    }
    return ToolResult(data={"_motion": result, "_meta": meta})


class LentoRoboColiseumToolkit(Toolkit):
    """RoboColiseum G2 toolkit exposing 7 primitives + data.* + observe over EnvState."""

    _act_tool_names = _ACT_TOOLS
    _cameras = obs_mod.CAMERA_NAMES

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager | None = None,
        default_arm: _c.ArmName = "right",
        max_data_bytes: int = _DEFAULT_MAX_DATA_BYTES,
        state_output_dir: Path | str | None = None,
    ) -> None:
        env, molmo = runtime_kwargs.get("env"), runtime_kwargs.get("molmo_client")
        if env is None or molmo is None:
            raise ValueError(
                "LentoRoboColiseumToolkit requires runtime_kwargs['env'] and ['molmo_client']"
            )
        self._env, self._molmo_client, self._default_arm = env, molmo, default_arm
        self._task_language = str(env.get_task_language())
        self._episode_id: str | None = env.episode_id
        open_rad = float(env.get_env_meta().get("gripper_open_rad", 0.8))
        self._primitives = RoboColiseumPrimitives(
            env, default_arm, open_rad, self.raise_if_cancelled
        )
        self._state_lock = threading.RLock()
        self._closed = self._acts_since_observe = self._map_refresh_pending = False
        self._stop_reason: str | None = None
        self._unclean_stop_reason: str | None = None
        self._interruption_error: str | None = None
        self._terminal_record: dict[str, Any] | None = None
        self._sealed_verdict: dict[str, Any] | None = None
        self._scoring_error: str | None = None
        self._last_task_status: dict[str, Any] | None = None
        self._map_error: str | None = None
        self._actions_executed = 0
        self._measurements: list[dict[str, Any]] = []
        self._refs = sf.StepArtifactRefs(max_bytes=max_data_bytes)
        self._rgb_by_cam: dict[str, np.ndarray] = {}
        self._images_cache: tuple[list[dict[str, Any]], list[bytes]] | None = None
        self._parallel_ctx: dict[str, tuple[Any, ...]] = {}
        sem_map = runtime_kwargs.get("semantic_map")
        sem_frontend = runtime_kwargs.get("semantic_map_frontend")
        self._semantic_map: SemanticMap | None = (
            sem_map
            if sem_map is not None
            else (SemanticMap(sem_frontend) if sem_frontend is not None else None)
        )
        super().__init__(
            dashboard_events=dashboard_events,
            state=EnvState(Path(state_output_dir or get_output_dir())),
            memory=memory,
            action_model_available=False,
        )
        init = self._capture({"action": "init"})
        self._last_published_step_idx = self._last_observed_step = init.step_idx
        self._refs.refs_for_step(init, self._cameras)
        self._refresh_semantic_map()
        self.add_tools(iter_tools(self))

    def _register_common_tools(self) -> None:
        return

    @property
    def max_data_bytes(self) -> int:
        return self._refs.max_bytes

    @property
    def is_state_unknown(self) -> bool:
        with self._state_lock:
            return self._stop_reason == "execution_state_unknown"

    def _publish_step(self, record: StepRecord) -> None:
        if record.step_idx > self._last_published_step_idx:
            super()._publish_step(record)
            self._last_published_step_idx = record.step_idx

    def _mark_cancelled(self, error: str, *, certain: bool) -> None:
        if not certain:
            self._lock_unknown(error)
            return
        with self._state_lock:
            if self._unclean_stop_reason is None:
                self._unclean_stop_reason = "cancelled"
                self._interruption_error = error

    def _cancel_result(
        self, exc: ToolCancelled, *, command: dict[str, Any] | None = None
    ) -> ToolResult:
        certain = self._recapture_after_cancel(command=command)
        self._mark_cancelled(str(exc), certain=certain)
        return sf.cancelled_result(exc, state_certain=certain)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Block locked action calls, delegate to Toolkit, and lock on uncertainty."""
        is_act = name in self._act_tool_names and name in self._tools
        if is_act and self._closed:
            return sf.cancelled_result(RuntimeError("Toolkit is closed."))
        if is_act and name == "move_pose" and "xyz" in input_dict:
            res = self._serialized_arg_error(sf.MOLMO_DIRECT_XYZ_ERROR)
        else:
            try:
                res = super().execute_tool(name, input_dict)
            except BaseException as exc:
                if is_act:
                    self._lock_unknown(str(exc))
                raise
            if (
                is_act
                and not res.execution_uncertain
                and res.data.get("error") == f"bad arguments for {name}"
                and "errors" in res.data
            ):
                res = self._serialized_arg_error(
                    f"bad arguments for {name}: {res.data['errors']}"
                )
        if res.execution_uncertain:
            self._lock_unknown(str(res.data.get("error") or "Execution state unknown."))
        return res

    def _serialized_arg_error(self, message: str) -> ToolResult:
        try:
            with self.tool_operation(readonly=True), self._state_lock:
                return self._arg_error(message)
        except ToolLimitExceeded as exc:
            return ToolResult(data={"error": str(exc), "code": "tool_limit"})
        except ToolCancelled as exc:
            return sf.cancelled_result(exc)

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        with self._state_lock:
            if self._images_cache is None:
                self._images_cache = obs_mod.encode_camera_images(
                    self._record.state["observation_id"],
                    self._rgb_by_cam,
                    self._cameras,
                )
            metas, pngs = self._images_cache
            return [dict(m) for m in metas], list(pngs)

    def refresh_observation_for_replan(self) -> bool:
        try:
            return not self.refresh_observation().data.get("_skipped")
        except ToolCancelled:
            return False

    def _commit_prepared(
        self,
        prepared: dict[str, Any],
        *,
        command: dict[str, Any],
        result: dict[str, Any] | None = None,
        elapsed_s: float = 0.0,
    ) -> StepRecord:
        arrays = prepared["arrays"]
        with self._state_lock:
            if result is not None:
                self._refs.check_capacity(
                    sum(a.nbytes for c in arrays.values() for a in c.values())
                )
            with self.state.record_step(
                state=prepared["step_state"],
                command=command,
                result=result or {},
                elapsed_s=round(elapsed_s, 4),
                terminated=prepared["terminated"],
                truncated=prepared["truncated"],
                extras={"task_language": self._task_language},
            ) as step:
                for cam, img in prepared["rgb_by_cam"].items():
                    if self.state.save(f"{cam}_rgb.png", img) is None:
                        raise OSError(f"failed to save {cam}_rgb.png")
            rec = self.state.get(step)
            self._refs.put_step(step, arrays)
            self._record = rec
            self._rgb_by_cam = prepared["rgb_by_cam"]
            self._images_cache = None
            return rec

    def _capture(self, command: dict[str, Any]) -> StepRecord:
        return self._commit_prepared(
            obs_mod.prepare_boundary_capture(
                self._env, default_arm=self._default_arm, cameras=self._cameras
            ),
            command=command,
        )

    def _refresh_semantic_map(self, result: dict[str, Any] | None = None) -> None:
        if self._semantic_map is None:
            return
        self._map_refresh_pending = False
        try:
            rec = self._record
            arrays = {
                cam: {
                    kind: self._refs.get_array(rec.step_idx, cam, kind)
                    for kind in ("rgb", "depth", "intrinsics", "world_from_camera")
                }
                for cam in self._cameras
            }
            self._semantic_map.refresh(
                obs_mod.build_semantic_map_input(rec.state, arrays, self._cameras)
            )
            self._map_error = None
            if result is not None:
                result["semantic_refresh_s"] = self._semantic_map.last_timing[
                    "refresh_s"
                ]
        except ToolCancelled:
            raise
        except Exception as exc:
            self._map_error = f"{type(exc).__name__}: {exc}"
            if result is not None:
                result["map_error"] = self._map_error
            logger.warning("semantic map refresh failed: %s", exc)

    def _query_task_status(self) -> dict[str, Any]:
        self._last_task_status = dict(self._env.task_status())
        return self._last_task_status

    def _status_flags(self, ts: Mapping[str, Any] | None) -> tuple[bool, bool, bool]:
        src = ts if ts is not None else self._last_task_status
        if src is not None:
            return (
                src.get("task_success") is True,
                bool(src.get("terminated")),
                bool(src.get("truncated")),
            )
        return False, bool(self._env.terminated), bool(self._env.truncated)

    def _snapshot_state(
        self,
        *,
        check_native_success: bool = True,
        task_status: dict[str, Any] | None = None,
        fallback_id: str | None = None,
        allow_missing: bool = False,
    ) -> dict[str, Any]:
        with self._state_lock:
            rec = self._record
            resolved = task_status
            if resolved is None and check_native_success and not self.is_state_unknown:
                resolved = self._query_task_status()
            native_ok, term, trunc = self._status_flags(resolved)
            try:
                obs_id = rec.state["observation_id"]
                refs = self._refs.refs_for_step(rec, self._cameras)
                robot = deepcopy(rec.state["robot"])
                ep_status = rec.state.get(
                    "episode_status"
                ) or obs_mod.extract_episode_budget(resolved)
            except Exception as exc:
                if not allow_missing:
                    raise
                logger.warning("Failed to prepare last observation: %s", exc)
                obs_id, refs, robot, ep_status = fallback_id, [], None, None
            return {
                "schema": sf.STATE_SCHEMA,
                "task": self._task_language,
                "available_primitives": list(LENTO_PRIMITIVE_NAMES),
                "pointing_mode": "molmo",
                "observation_id": obs_id,
                "robot": robot,
                "episode_status": dict(ep_status) if ep_status is not None else None,
                "semantic_map": format_semantic_map_view(
                    self._semantic_map, obs_id or "", self._map_error
                ),
                "measurements": deepcopy(self._measurements),
                "actions_executed": self._actions_executed,
                "task_success": bool(term and not trunc and native_ok),
                "observation_refs": refs,
                "environment_terminal": bool(term or trunc),
            }

    def _safe_state(self, fallback_id: str | None = None) -> dict[str, Any]:
        return self._snapshot_state(
            check_native_success=False, allow_missing=True, fallback_id=fallback_id
        )

    def _set_terminal(
        self, *, stop_reason: str, status: str, summary: str
    ) -> dict[str, Any]:
        with self._state_lock:
            # Concurrent read-only calls can finish after another call lost state.
            if self.is_state_unknown:
                assert self._terminal_record is not None
                return dict(self._terminal_record)
            rec = sf.format_terminal_record(
                stop_reason=stop_reason, status=status, summary=summary
            )
            self._stop_reason = stop_reason
            if stop_reason in _NON_CLEAN_STOPS:
                self._unclean_stop_reason = stop_reason
                self._interruption_error = summary
            self._terminal_record = dict(rec)
            return rec

    def _lock_unknown(self, summary: str) -> dict[str, Any]:
        return self._set_terminal(
            stop_reason="execution_state_unknown", status="failure", summary=summary
        )

    def _infra_receipt(
        self,
        summary: str,
        obs_id: str | None,
        started: float,
        *,
        count: bool = False,
    ) -> ToolResult:
        if count:
            self._actions_executed += 1
        term = self._lock_unknown(summary)
        return sf.format_non_motion_receipt(
            "infrastructure_error",
            term["summary"],
            obs_id,
            self._safe_state(obs_id),
            started=started,
            terminal=term,
            uncertain=True,
        )

    def _locked_unknown(self, started: float) -> ToolResult:
        return self._infra_receipt(
            "Previous infrastructure error left physical state unknown.",
            self._record.state["observation_id"],
            started,
        )

    def _arg_error(
        self, message: str, *, extra_result: Mapping[str, Any] | None = None
    ) -> ToolResult:
        if self.is_state_unknown:
            return self._locked_unknown(time.perf_counter())
        state = self._safe_state()
        act = _act_receipt(
            "argument_error",
            obs_id=None,
            state=state,
            error=message,
            **(extra_result or {}),
        )
        return ToolResult(data={"result": act, "state": state})

    def _infra_error(
        self, error: str, obs_id: str | None, started: float
    ) -> ToolResult:
        return self._infra_receipt(error, obs_id, started, count=True)

    def _post_motion_terminal(
        self,
        act_result: Mapping[str, Any] | None = None,
        *,
        task_status: dict[str, Any] | None = None,
        allow_success: bool = True,
    ) -> dict[str, Any] | None:
        if self._terminal_record is not None:
            return dict(self._terminal_record)
        if act_result and act_result.get("status") == "infrastructure_error":
            return self._lock_unknown(
                str(act_result.get("error") or "Execution state unknown.")
            )
        native_ok, term, trunc = self._status_flags(task_status)
        if native_ok:
            if not allow_success:
                return None
            return self._set_terminal(
                stop_reason="native_task_success",
                status="success",
                summary="Native RoboColiseum task_success reached.",
            )
        if term or trunc:
            return self._set_terminal(
                stop_reason="environment_terminal",
                status="failure",
                summary="RoboColiseum environment reached terminal state.",
            )
        return None

    def _check_terminal(
        self, started: float, *, allow_finish_check: bool = False
    ) -> ToolResult | None:
        if self.is_state_unknown:
            return self._locked_unknown(started)
        obs_id: str | None = None
        try:
            obs_id = self._record.state["observation_id"]
            ts = (
                None if self._terminal_record is not None else self._query_task_status()
            )
            term = self._post_motion_terminal(
                task_status=ts, allow_success=not allow_finish_check
            )
            if term is None:
                return None
            unknown = term["stop_reason"] == "execution_state_unknown"
            state = (
                self._safe_state(obs_id)
                if unknown
                else self._snapshot_state(check_native_success=False, task_status=ts)
            )
            act = _act_receipt(
                "infrastructure_error" if unknown else "execution_failed",
                obs_id=obs_id,
                state=state,
                started=started,
                error=term["summary"] or "episode terminal; no action executed",
            )
            return ToolResult(
                data={"result": act, "state": state, **term},
                execution_uncertain=unknown,
            )
        except ToolCancelled as exc:
            return self._cancel_result(exc)
        except Exception as exc:
            return self._infra_error(f"{type(exc).__name__}: {exc}", obs_id, started)

    def _recapture_after_cancel(self, *, command: dict[str, Any] | None = None) -> bool:
        with self._state_lock:
            if self._closed or self.is_state_unknown:
                return False
            try:
                self._capture(command or {"action": "post_cancel_recapture"})
                if self._semantic_map is not None:
                    self._map_refresh_pending = True
                return True
            except Exception as exc:
                logger.warning("Failed to recapture after cancellation: %s", exc)
                self._lock_unknown(f"Post-cancel observation capture failed: {exc}")
                return False

    # ------------------------------------------------------------------
    # Scoring, sealing, and evaluation metrics
    # ------------------------------------------------------------------

    def _is_unclean(self) -> bool:
        return (
            self._unclean_stop_reason is not None
            or self._stop_reason in _NON_CLEAN_STOPS
        )

    def _boundary_matches_episode(self) -> bool:
        cur = self._env.episode_id
        return self._episode_id is None or cur is None or cur == self._episode_id

    def _freeze_verdict(self, verdict: Mapping[str, Any]) -> dict[str, Any]:
        steps = verdict.get("control_steps")
        frozen: dict[str, Any] = {
            "episode_id": verdict.get("episode_id") or self._episode_id,
            "control_steps": self._env.control_steps if steps is None else steps,
            "task_success": verdict.get("task_success") is True,
            "terminated": bool(verdict.get("terminated", False)),
            "truncated": bool(verdict.get("truncated", False)),
        }
        if isinstance(scores := verdict.get("scores"), Mapping):
            frozen["scores"] = deepcopy(dict(scores))
        if (termination := verdict.get("termination")) is not None:
            frozen["termination"] = deepcopy(termination)
        return frozen

    def solved(self) -> bool | None:
        with self._state_lock:
            if self._is_unclean():
                return None
            if self._sealed_verdict is not None:
                return bool(self._sealed_verdict["task_success"])
            if not self._boundary_matches_episode():
                self._scoring_error = "episode_boundary_changed"
                return None
            try:
                verdict = self._env.evaluate_current(
                    close=True, reason=self._stop_reason or "session_end"
                )
            except Exception as exc:
                self._scoring_error = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "RoboColiseum final evaluation failed: %s", self._scoring_error
                )
                return None
            self._sealed_verdict = self._freeze_verdict(verdict)
            self._last_task_status = dict(verdict)
            return bool(self._sealed_verdict["task_success"])

    def evaluation_metrics(self, *, success: bool | None = None) -> dict[str, Any]:
        del success
        interrupted = self._is_unclean()
        metrics: dict[str, Any] = {
            "native_actions": self._primitives.native_actions,
            "actions_executed": self._actions_executed,
            "execution_interrupted": interrupted,
        }
        for key, val in (
            ("episode_id", self._episode_id),
            ("stop_reason", self._stop_reason),
        ):
            if val is not None:
                metrics[key] = val
        if isinstance(ep_st := self._record.state.get("episode_status"), dict):
            metrics["control_steps"] = ep_st.get("control_steps")
        if self._scoring_error is not None:
            metrics.update(
                scoring_error=self._scoring_error,
                execution_interrupted=True,
                unclean_stop_reason=(
                    "episode_boundary_changed"
                    if self._scoring_error == "episode_boundary_changed"
                    else "scoring_failed"
                ),
            )
        elif interrupted:
            metrics["unclean_stop_reason"] = (
                self._unclean_stop_reason or self._stop_reason
            )
            if self._interruption_error is not None:
                metrics["interruption_error"] = self._interruption_error
        if (s := self._sealed_verdict) is not None:
            metrics.update(
                sealed_verdict=deepcopy(s),
                control_steps=s.get("control_steps"),
                native_task_status=project_verdict_fields(s),
                **{k: deepcopy(s[k]) for k in ("scores", "termination") if k in s},
            )
        elif self._scoring_error is None and self._boundary_matches_episode():
            try:
                ns = self._env.task_status()
                metrics["episode_status"] = ns
                if interrupted:
                    metrics["diagnostic_native_task_success"] = (
                        ns.get("task_success") is True
                    )
            except Exception as exc:
                metrics["status_query_error"] = f"{type(exc).__name__}: {exc}"
        return metrics

    # ------------------------------------------------------------------
    # Post-motion EnvState capture & completion
    # ------------------------------------------------------------------

    def get_env_state(
        self,
        *,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float = 0.0,
    ) -> ToolResult:
        del elapsed_s
        cmd = command or {}
        if cmd.get("action") == "refresh_observation":
            with self._state_lock:
                if self._closed or self.is_state_unknown:
                    return ToolResult(data={"_skipped": True})
                self._capture(cmd)
                self._refresh_semantic_map()
                return ToolResult(
                    data={"state": self._snapshot_state(check_native_success=False)}
                )
        res = dict(result or {})
        if res.get("code") == "tool_cancelled" or "state" in res or "_meta" not in res:
            return ToolResult(data=res)
        return self._complete_motion(cmd, dict(res["_motion"]), res["_meta"])

    def _complete_motion(
        self, command: dict[str, Any], act_result: dict[str, Any], meta: dict[str, Any]
    ) -> ToolResult:
        started, fallback_obs_id = meta["started"], meta["fallback_obs_id"]
        par_pop = self._parallel_ctx.pop(act_result.get("group_id"), None)
        ts, ts_queried, terminal = None, False, None

        def _fail_infra(err: str) -> None:
            nonlocal terminal
            if "error" in act_result and "execution_error" not in act_result:
                act_result["execution_error"] = act_result["error"]
            act_result.update(status="infrastructure_error", error=err)
            terminal = self._lock_unknown(err)

        def _poll_status() -> None:
            nonlocal ts, ts_queried
            if (
                ts_queried
                or act_result.get("status") == "infrastructure_error"
                or self.is_state_unknown
            ):
                return
            try:
                ts, ts_queried = self._query_task_status(), True
            except ToolCancelled:
                raise
            except Exception as exc:
                _fail_infra(
                    f"post-motion state/terminal query failed: {type(exc).__name__}: {exc}"
                )

        if meta.get("capture_pending"):
            try:
                prep = obs_mod.prepare_boundary_capture(
                    self._env, default_arm=self._default_arm, cameras=self._cameras
                )
                st = prep["step_state"]
                act_result.update(
                    observation_id=st["observation_id"],
                    episode_status=st.get("episode_status"),
                    robot=deepcopy(st["robot"]),
                )
                if par_pop is not None and act_result.get("motion_attempted"):
                    self._populate_parallel_children(par_pop, act_result)
                _poll_status()
                act_result["elapsed_s"] = time.perf_counter() - started
                self._commit_prepared(
                    prep,
                    command=command,
                    result=act_result,
                    elapsed_s=act_result["elapsed_s"],
                )
                self._refresh_semantic_map(act_result)
            except ToolCancelled as exc:
                return self._cancel_result(exc)
            except Exception as exc:
                prev = self._record
                act_result.pop("robot", None)
                act_result.update(
                    observation_id=prev.state["observation_id"],
                    episode_status=prev.state.get("episode_status"),
                    elapsed_s=time.perf_counter() - started,
                )
                _fail_infra(
                    f"post-motion observation capture failed: {type(exc).__name__}: {exc}"
                )
                if par_pop is not None and act_result.get("motion_attempted"):
                    self._populate_parallel_children(par_pop, act_result)
                with self.state.record_step(
                    state=prev.state,
                    command=command,
                    result=act_result,
                    elapsed_s=round(act_result["elapsed_s"], 4),
                    terminated=bool(self._env.terminated),
                    truncated=bool(self._env.truncated),
                    extras={
                        "task_language": self._task_language,
                        "observation_step": prev.step_idx,
                        "capture_failed": True,
                    },
                ):
                    pass

        self._actions_executed += meta.get("action_count", 1)
        act_result["elapsed_s"] = time.perf_counter() - started
        act_result.setdefault("motion_attempted", True)
        act_result.setdefault("observation_id", fallback_obs_id)
        try:
            _poll_status()
            state = self._snapshot_state(check_native_success=False, task_status=ts)
            act_result.setdefault("episode_status", state.get("episode_status"))
            if terminal is None:
                terminal = self._post_motion_terminal(act_result, task_status=ts)
        except ToolCancelled as exc:
            return self._cancel_result(exc)
        except Exception as exc:
            _fail_infra(
                f"post-motion state/terminal query failed: {type(exc).__name__}: {exc}"
            )
            state = self._safe_state(
                act_result.get("observation_id") or fallback_obs_id
            )
        uncertain = (
            act_result.get("status") == "infrastructure_error"
            or (terminal or {}).get("stop_reason") == "execution_state_unknown"
            or self.is_state_unknown
        )
        return ToolResult(
            data={"result": act_result, "state": state, **(terminal or {})},
            execution_uncertain=uncertain,
        )

    # ------------------------------------------------------------------
    # Single-arm and waist primitives
    # ------------------------------------------------------------------

    def _ground(self, rec: StepRecord, query: str, camera: str) -> dict[str, Any]:
        res = sf.ground_on_step(
            rec,
            self._refs,
            camera=camera,
            cameras=self._cameras,
            molmo_client=self._molmo_client,
            query=query,
            is_still_current=lambda: self._record.step_idx == rec.step_idx,
            out_dtype=np.float64,
        )
        if res.get("found"):
            self._measurements.append(deepcopy(res))
        return res

    def _dispatch(
        self,
        name: str,
        model_cls: type[Any],
        fields: Mapping[str, Any],
        *,
        ground_target: bool = False,
    ) -> ToolResult:
        started = time.perf_counter()
        payload: dict[str, Any] = {"primitive": name}
        for k, v in fields.items():
            if k == "self" or (v is None and k in {"step_clip", "ori_tol"}):
                continue
            payload[k] = (
                v.model_dump() if k == "target" and hasattr(v, "model_dump") else v
            )
        try:
            act = model_cls.model_validate(payload)
        except (ValidationError, ValueError) as exc:
            return self._arg_error(str(exc))
        if (early := self._check_terminal(started)) is not None:
            return early
        rec = self._record
        obs_id = rec.state["observation_id"]
        self._acts_since_observe = True
        xyz = grounding = None
        if ground_target and act.target is not None:
            try:
                try:
                    grounding = self._ground(rec, act.target.query, act.target.camera)
                except (ValueError, TypeError) as exc:
                    return self._arg_error(str(exc))
                if not grounding.get("found"):
                    self._actions_executed += 1
                    state = self._snapshot_state()
                    act_res = _act_receipt(
                        "localization_failed",
                        obs_id=obs_id,
                        state=state,
                        started=started,
                        error=grounding.get("error") or "target localization failed",
                        hint=_localization_hint(act.target.camera),
                        grounding=grounding,
                    )
                    return ToolResult(data={"result": act_res, "state": state})
            except ToolCancelled as exc:
                return self._cancel_result(exc)
            except Exception as exc:
                return self._infra_error(
                    f"{type(exc).__name__}: {exc}", obs_id, started
                )
            xyz = np.asarray(grounding["world_xyz"], float) + np.asarray(
                act.target.offset_xyz, float
            )
        result: dict[str, Any] = (
            {"grounding": grounding} if grounding is not None else {}
        )
        motion_attempted = False
        try:
            native_tool, native_args, raw = self._primitives.execute(act, xyz)
            motion_attempted = bool(raw.get("motion_attempted", True))
            native_done = (
                raw.get("stop_reason") == "native_success"
                and raw.get("terminated") is True
            )
            result.update(
                status="completed"
                if (raw.get("ok") or native_done)
                else "execution_failed",
                native_tool=native_tool,
                native_arguments=native_args,
                execution=raw,
                motion_attempted=motion_attempted,
            )
            if not motion_attempted:
                result["observation_id"] = obs_id
        except ToolCancelled as exc:
            return self._cancel_result(exc, command={"action": name})
        except (ValueError, TypeError) as exc:
            result.update(
                status="execution_failed",
                error=str(exc),
                motion_attempted=False,
                observation_id=obs_id,
            )
        except Exception as exc:
            motion_attempted = True
            result.update(
                status="infrastructure_error", error=f"{type(exc).__name__}: {exc}"
            )
        return _motion_envelope(
            result,
            started=started,
            fallback_obs_id=obs_id,
            action_count=1,
            capture_pending=motion_attempted,
        )

    @tool
    def move_pose(
        self,
        target: _c.ColiseumSurface | None = None,
        quaternion_xyzw: _QuatOpt = None,
        arm: _c.ArmName | None = None,
        gripper: _GripCmd = 0.0,
        max_steps: _c.MaxSteps = _c.DEFAULT_MOVE_POSE_MAX_STEPS,
        tol: _c.PositiveFiniteFloat = _c.DEFAULT_MOVE_POSE_TOL,
        step_clip: _c.PositiveFiniteFloat | None = None,
        ori_tol: _c.PositiveFiniteFloat | None = None,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Move a G2 arm to an absolute WORLD pose grounded through Molmo."""
        return self._dispatch(
            "move_pose", _c.ColiseumMove, locals(), ground_target=True
        )

    @tool
    def move_delta(
        self,
        dxyz: _c.Vector3 = [0.0, 0.0, 0.0],  # noqa: B006
        rotation_vector_world: _RotVecOpt = None,
        ori_tol: _c.PositiveFiniteFloat | None = None,
        gripper: _GripCmd = 0.0,
        max_steps: _c.MaxSteps = _c.DEFAULT_MOVE_DELTA_MAX_STEPS,
        step_clip: _c.PositiveFiniteFloat | None = None,
        tol: _c.PositiveFiniteFloat = _c.DEFAULT_MOVE_DELTA_TOL,
        arm: _c.ArmName | None = None,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """World-frame translation/rotation from the execution-start TCP pose."""
        return self._dispatch("move_delta", _c.ColiseumDelta, locals())

    @tool
    def set_gripper(
        self,
        gripper: _GripVal,
        steps: _c.MaxSteps = _c.DEFAULT_GRIPPER_STEPS,
        arm: _c.ArmName | None = None,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Hold arm joints and drive fingers: -1 opens, +1 closes, 0 preserves the previous gripper control target."""
        return self._dispatch("set_gripper", _c.ColiseumGripper, locals())

    @tool
    def move_torso(
        self,
        yaw_rad: _YawOpt = None,
        delta_yaw_rad: _DYawOpt = None,
        tol: _c.PositiveFiniteFloat = _c.DEFAULT_TORSO_TOL,
        max_steps: _c.TorsoMaxSteps = _c.DEFAULT_TORSO_MAX_STEPS,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Rotate the G2 waist yaw joint (idx05_body_joint5) while retaining arm and gripper targets."""
        return self._dispatch("move_torso", _c.ColiseumTorso, locals())

    # ------------------------------------------------------------------
    # Dual-arm parallel execution
    # ------------------------------------------------------------------

    @staticmethod
    def _project_child_progress(
        act: _ParallelChild,
        child: dict[str, Any],
        *,
        paths: Mapping[str, Any],
        execution: Mapping[str, Any],
        obs_id: str | None,
        motion_attempted: bool,
        robot_arms: Mapping[str, Any],
        skip_none_stop: bool = False,
    ) -> tuple[bool, Mapping[str, Any] | None]:
        completed = execution.get("executed_actions", 0)
        length = len(paths[act.arm]) if act.arm in paths else 0
        prog = execution.get("per_arm", {}).get(act.arm)
        if isinstance(prog, Mapping):
            child.update(
                {
                    k: deepcopy(v)
                    for k, v in prog.items()
                    if not skip_none_stop or k != "stop_reason" or v is not None
                }
            )
        confirmed = (
            int(prog["executed_steps"])
            if isinstance(prog, Mapping) and "executed_steps" in prog
            else min(completed, length)
        )
        cmds_done = act.arm in paths and confirmed >= length
        child.update(
            executed_steps=confirmed,
            steps_used=confirmed,
            held_steps=max(0, completed - confirmed),
            commands_completed=cmds_done,
            motion_attempted=motion_attempted,
            observation_id=obs_id,
        )
        if act.arm in robot_arms:
            child["robot"] = robot_arms[act.arm]
        return cmds_done, prog if isinstance(prog, Mapping) else None

    @classmethod
    def _populate_parallel_children(
        cls, par_ctx: tuple[Any, ...], group_result: dict[str, Any]
    ) -> None:
        acts, children, paths, execution = par_ctx
        robot_arms = (group_result.get("robot") or {}).get("arms", {})
        attempted = execution.get("attempted_actions", 0) > 0
        for act, child in zip(acts, children, strict=True):
            cmds_done, _ = cls._project_child_progress(
                act,
                child,
                paths=paths,
                execution=execution,
                obs_id=group_result.get("observation_id"),
                motion_attempted=attempted,
                robot_arms=robot_arms,
            )
            native_success = group_result.get("stop_reason") == "native_success"
            child["status"] = (
                "completed" if (cmds_done or native_success) else "execution_failed"
            )
            if not attempted:
                continue
            path = paths[act.arm]
            if act.arm not in robot_arms:
                child["status"] = "state_unavailable"
            elif path.goal is not None:
                goal = path.goal
                m = robot_arms[act.arm]
                dist = float(
                    np.linalg.norm(np.asarray(m["eef_position_world_m"]) - goal[:3, 3])
                )
                ang = float(
                    (
                        Rotation.from_matrix(goal[:3, :3])
                        * Rotation.from_quat(m["eef_quaternion_xyzw"]).inv()
                    ).magnitude()
                )
                reached = dist <= path.tol and ang <= path.ori_tol
                child.update(
                    final_dist_m=dist, orientation_error_rad=ang, reached=reached
                )
                if (
                    not reached or child.get("stop_reason") == "act_budget_exhausted"
                ) and group_result.get("stop_reason") != "native_success":
                    child["status"] = "execution_failed"
            if group_result["status"] in {"interrupted", "infrastructure_error"}:
                child["status"] = group_result["status"]
        if group_result["status"] == "completed" and any(
            c["status"] != "completed" for c in children
        ):
            group_result["status"] = "execution_failed"
            if group_result["stop_reason"] == "completed" and any(
                c.get("stop_reason") == "act_budget_exhausted" for c in children
            ):
                group_result["stop_reason"] = "act_budget_exhausted"

    def _parallel_cancel_result(
        self,
        cancelled_exc: ToolCancelled,
        par_ctx: tuple[Any, ...],
        group_result: dict[str, Any],
        fallback_obs_id: str,
        started: float,
        captured: bool,
    ) -> ToolResult:
        acts, children, paths, execution = par_ctx
        has_pending = execution.get("pending_step") is not None
        self._mark_cancelled(str(cancelled_exc), certain=captured and not has_pending)
        robot_arms = (
            (self._record.state.get("robot") or {}).get("arms", {}) if captured else {}
        )
        cancel_obs_id = (
            self._record.state["observation_id"] if captured else fallback_obs_id
        )
        for act, child in zip(acts, children, strict=True):
            cmds_done, prog = self._project_child_progress(
                act,
                child,
                paths=paths,
                execution=execution,
                obs_id=cancel_obs_id,
                motion_attempted=group_result["motion_attempted"],
                robot_arms=robot_arms,
                skip_none_stop=True,
            )
            arm_stop = (prog.get("stop_reason") if prog else None) or (
                "execution_state_unknown" if has_pending else "cancelled"
            )
            child.update(
                stop_reason=arm_stop,
                status=(
                    "infrastructure_error"
                    if has_pending
                    else "completed"
                    if cmds_done and arm_stop in {"completed", "target_reached"}
                    else "interrupted"
                ),
            )
        group_result.update(
            elapsed_s=time.perf_counter() - started, observation_id=cancel_obs_id
        )
        self._actions_executed += 2
        payload: dict[str, Any] = {
            "error": str(cancelled_exc),
            "code": "tool_cancelled",
            "interrupted": True,
            "result": group_result,
            **({"state": self._safe_state(cancel_obs_id)} if captured else {}),
        }
        return ToolResult(data=payload, execution_uncertain=not captured)

    @tool
    def parallel(self, actions: _ParList) -> ToolResult:
        """Submit one explicit left-arm ACT and one right-arm ACT together (move_pose, move_delta, or set_gripper only)."""
        started = time.perf_counter()
        children = [
            {
                "act_version": "rpent.lento.act.v1",
                "act": item.model_dump(exclude_none=True),
                "status": "not_executed",
                "motion_attempted": False,
            }
            for item in actions
        ]
        group_result: dict[str, Any] = {
            "schema": "rpent.lento.parallel.v1",
            "group_id": uuid.uuid4().hex,
            "status": "argument_error",
            "act_count": 2,
            "motion_attempted": False,
            "children": children,
            "collision_checked": False,
            "synchronization": "shared control submissions; no guaranteed simultaneous arrival",
        }
        if {act.arm for act in actions} != {"left", "right"}:
            return self._arg_error(
                "parallel requires one action per arm; duplicate arms are not allowed",
                extra_result=group_result,
            )
        if (early := self._check_terminal(started)) is not None:
            return early

        before, obs_id = self._record, self._record.state["observation_id"]
        self._acts_since_observe = True
        execution: dict[str, Any] = {}
        paths: dict[str, Any] = {}
        group_result.update(source_observation_id=obs_id, execution=execution)
        phase, cancelled_exc, prep_failed = "preparation", None, False
        try:
            self.raise_if_cancelled()
            model = self._env.model_state()
            for act, child in zip(actions, children, strict=True):
                self.raise_if_cancelled()
                xyz = None
                if isinstance(act, _c.ColiseumMove) and act.target is not None:
                    point = self._ground(before, act.target.query, act.target.camera)
                    child["grounding"] = point
                    if not point["found"]:
                        child["status"] = "localization_failed"
                        group_result.update(
                            status="localization_failed",
                            stop_reason="preparation_failed",
                            hint=_localization_hint(act.target.camera),
                            observation_id=obs_id,
                        )
                        prep_failed = True
                        break
                    xyz = np.asarray(point["world_xyz"], float) + np.asarray(
                        act.target.offset_xyz, float
                    )
                if isinstance(act, _c.ColiseumGripper):
                    paths[act.arm] = self._primitives.prepare_gripper(act, model)
                    child["planning"] = {"status": "not_required"}
                else:
                    _, args, prepared = self._primitives.prepare_motion(
                        act, xyz, model, act.arm
                    )
                    child.update(planning=prepared["result"], native_arguments=args)
                    if not prepared["updates"]:
                        child["status"] = "planning_failed"
                        group_result.update(
                            status="execution_failed",
                            stop_reason="preparation_failed",
                            observation_id=obs_id,
                        )
                        prep_failed = True
                        break
                    paths[act.arm] = prepared["updates"]
                child["requested_steps"] = len(paths[act.arm])
            if not prep_failed:
                self.raise_if_cancelled()
                phase = "execution"
                group_result["motion_attempted"] = True
                self._primitives.apply_parallel_qpos_updates(paths, progress=execution)
                self.raise_if_cancelled()
                raw_ep_status = execution.get("episode_status")
                completion = self._primitives.completion(
                    requested=execution["requested_actions"],
                    executed=execution["executed_actions"],
                    status=raw_ep_status,
                )
                native_done = (
                    completion.get("stop_reason") == "native_success"
                    and isinstance(raw_ep_status, Mapping)
                    and raw_ep_status.get("terminated") is True
                )
                group_result.update(
                    status="completed"
                    if (completion["completed"] or native_done)
                    else "execution_failed",
                    **completion,
                )
        except ToolCancelled as exc:
            cancelled_exc = exc
            group_result.update(
                status="interrupted",
                interrupted=True,
                error=str(exc),
                stop_reason="cancelled",
            )
        except (ValueError, TypeError) as exc:
            group_result.update(
                status="execution_failed",
                error=f"{type(exc).__name__}: {exc}",
                stop_reason=(
                    "preparation_failed"
                    if phase == "preparation"
                    else "execution_failed"
                ),
            )
        except Exception as exc:
            group_result.update(
                status="infrastructure_error",
                error=f"{type(exc).__name__}: {exc}",
                stop_reason=(
                    "execution_state_unknown"
                    if execution.get("pending_step") is not None
                    else "execution_error"
                    if phase == "execution"
                    else "preparation_error"
                ),
            )

        self._primitives.native_actions += execution.get("executed_actions", 0)
        if isinstance(execution.get("episode_status"), Mapping):
            execution["episode_status"] = obs_mod.extract_episode_budget(
                execution["episode_status"]
            )
        has_pending = execution.get("pending_step") is not None
        if has_pending:
            group_result.update(
                status="infrastructure_error", stop_reason="execution_state_unknown"
            )
        attempted = execution.get("attempted_actions", 0) > 0
        group_result["motion_attempted"] = attempted
        par_ctx = (list(actions), children, paths, execution)
        if cancelled_exc is not None:
            captured = (
                False
                if (has_pending or self.is_state_unknown)
                else self._recapture_after_cancel(command={"action": "parallel"})
            )
            return self._parallel_cancel_result(
                cancelled_exc, par_ctx, group_result, obs_id, started, captured
            )
        if group_result.get("executed_steps") == 0:
            group_result["observation_id"] = obs_id
            self._populate_parallel_children(par_ctx, group_result)
        self._parallel_ctx[group_result["group_id"]] = par_ctx
        return _motion_envelope(
            group_result,
            started=started,
            fallback_obs_id=obs_id,
            action_count=2,
            capture_pending=attempted,
        )

    # ------------------------------------------------------------------
    # Read-only tools: ground, finish, data_state, data_read, observe
    # ------------------------------------------------------------------

    def _run_readonly(
        self,
        started: float,
        *,
        allow_finish_check: bool,
        body: Callable[[StepRecord, str], ToolResult],
    ) -> ToolResult:
        obs_id: str | None = None
        try:
            if (
                early := self._check_terminal(
                    started, allow_finish_check=allow_finish_check
                )
            ) is not None:
                return early
            rec = self._record
            obs_id = rec.state["observation_id"]
            self._acts_since_observe = True
            return body(rec, obs_id)
        except ToolCancelled as exc:
            return self._cancel_result(exc)
        except Exception as exc:
            return self._infra_error(f"{type(exc).__name__}: {exc}", obs_id, started)

    @tool(readonly=True)
    def ground(
        self,
        query: Annotated[str, Field(min_length=1)],
        camera: _c.CameraName = "head",
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Locate one visible surface point in the current cached RGB-D frame via Molmo."""
        del explanation
        started = time.perf_counter()

        def _body(rec: StepRecord, _obs_id: str) -> ToolResult:
            try:
                raw = self._ground(rec, query, camera)
            except (ValueError, TypeError) as exc:
                return self._arg_error(str(exc))
            self._actions_executed += 1
            state = self._snapshot_state()
            raw.update(
                status="completed" if raw["found"] else "localization_failed",
                motion_attempted=False,
                episode_status=state.get("episode_status"),
                elapsed_s=time.perf_counter() - started,
                **({} if raw["found"] else {"hint": _localization_hint(camera)}),
            )
            return ToolResult(data={"result": raw, "state": state})

        return self._run_readonly(started, allow_finish_check=False, body=_body)

    @tool(readonly=True)
    def finish(
        self,
        status: _FinStatus,
        summary: str,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Request task completion after paused-frame native verification."""
        del explanation
        started = time.perf_counter()

        def _body(_rec: StepRecord, obs_id: str) -> ToolResult:
            self.raise_if_cancelled()
            ts = dict(
                self._env.evaluate_current(
                    close=status == "stuck", reason=f"finish_{status}"
                )
            )
            native_ok = ts.get("task_success") is True
            accepted = status != "success" or native_ok
            with self._state_lock:
                self._actions_executed += 1
                if self.is_state_unknown:
                    return self._locked_unknown(started)
                self._last_task_status = ts
                state = self._snapshot_state(check_native_success=False, task_status=ts)
                term = {}
                if accepted:
                    self._sealed_verdict = self._freeze_verdict(ts)
                    term = self._set_terminal(
                        stop_reason="finish_requested", status=status, summary=summary
                    )
            result = _act_receipt(
                "completed" if accepted else "task_not_complete",
                obs_id=obs_id,
                state=state,
                started=started,
                task_success=native_ok,
                finish_requested=status,
                summary=summary,
                **(
                    {}
                    if accepted
                    else {
                        "error": "finish(status='success') rejected: native task_success is false"
                    }
                ),
            )
            return ToolResult(data={"result": result, "state": state, **term})

        return self._run_readonly(started, allow_finish_check=True, body=_body)

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Independent current-state dict, same shape as ACT state. Read-only; no capture, simulation step or map refresh. Raises RuntimeError if the observation cache is unavailable.

        observation_id: str: current cached capture ID; historical nested evidence retains its own source ID.
        robot: dict: selected_arm is the configured default (left/right); arms.left and arms.right each contain eef_position_world_m float[3] in world meters, eef_quaternion_xyzw float[4] (WORLD-from-native-TCP at gripper center), arm_qpos_rad list[float], gripper_joint_rad float, gripper_target_rad float when available, and contact dict. Top-level pose/contact fields alias the selected arm, not the last commanded arm; always index robot.arms[arm]. robot.torso (when present) exposes available (bool), waist_yaw_rad (measured idx05_body_joint5 angle in radians; positive left, negative right), target_rad, and limits_rad [-3.05, 3.05]. robot.base (when present) exposes position_world_m float[3], torso-aligned axes_world ({forward, left, up} unit vectors in world coordinates), chassis_axes_world (fixed base_link axes), and reference_grasp_orientations_xyzw ({forward_tilt_30_deg, forward_tilt_45_deg, forward_horizontal} scene- and waist-aligned xyzw quaternions with horizontal jaw opening along base.axes_world.left). control_steps counts native control steps.
        robot.contact: Per-arm contact dict with available=False on G2 (no finger-contact sensors are exposed). Unavailable is not no contact; verify possession visually after a small lift.
        semantic_map: None if disabled, otherwise dict with status current/historical/unavailable, observation_id, objects and relations. Optional error is diagnostic text. Object fields: id/category str, status observed/historical, observation_id str, center_world_m float[3], bounds_world_m float[2][3], identity_verified/label_verified bool, views dict. Centers and bounds estimate visible surfaces; IDs/labels are not verified. Relations near/above are estimates, not containment or success.
        measurements: list[dict]: accumulated successful grounding measurements; may be historical. Each has found bool, world_xyz float[3], pixel_xy int[2], camera/episode_id/observation_id str, frame world and units meter. Failed localization is in the ACT result, not this list. Filter by source ID when current evidence is required.
        observation_refs: list[dict]: ref str, episode_id/observation_id/camera/kind str, shape list[int], dtype str, units str or None. kind is rgb/depth/intrinsics/world_from_camera. Depth is meters; intrinsics use pixels; world_from_camera maps camera to world with dimensionless rotation and translation in meters.
        progress_fields: Top-level keys (not a nested progress object): actions_executed int, task_success bool (native environment verdict), environment_terminal bool, available_primitives list[str], pointing_mode str. Task text and native action history are also retained, not parsed as control evidence.
        """
        try:
            return ToolResult(data=self._snapshot_state())
        except ToolCancelled as exc:
            return self._cancel_result(exc)

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array. References are cell-local; loaded arrays can persist as historical evidence. Mutating a returned array or state dictionary cannot change host state.

        Args:
            ref: Observation reference token string or an entry dict from state['observation_refs'].
        """
        with self._state_lock:
            return ToolResult(data=self._refs.read_wire(ref))

    def _observe_unknown(self, summary: str) -> ToolResult:
        return ToolResult(
            data={
                "state": self._safe_state(),
                "images": [],
                **self._lock_unknown(summary),
            },
            execution_uncertain=True,
        )

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Host-only read-only snapshot of current cached Lento state and native-resolution RGB PNGs."""
        with self._state_lock:
            if self.is_state_unknown:
                return self._observe_unknown(
                    "Previous infrastructure error left physical state unknown."
                )
            try:
                if self._map_refresh_pending and self._semantic_map is not None:
                    self._refresh_semantic_map()
                step = self._record.step_idx
                if self._acts_since_observe or step != self._last_observed_step:
                    self._refs.clear(keep_step=step)
                    self._last_observed_step, self._acts_since_observe = step, False
                st = self._snapshot_state()
            except ToolCancelled as exc:
                if not self._recapture_after_cancel():
                    return self._observe_unknown(str(exc))
                return sf.cancelled_result(exc, state_certain=True)
            metas, pngs = self.snapshot_observation_images()
        return ToolResult(data={"state": st, "images": metas}, images=pngs)

    def close(self) -> None:
        super().close()
        self._closed = True
        try:
            self._env.close()
        except Exception as exc:
            logger.warning("failed to close RoboColiseum env client: %s", exc)
