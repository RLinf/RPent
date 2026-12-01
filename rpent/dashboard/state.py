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

"""Thread-safe in-memory state for dashboard live runs."""

from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from jsonschema.exceptions import SchemaError, ValidationError
from jsonschema.validators import validator_for

from rpent.dashboard.events import (
    DashboardEvent,
    RunStartedEvent,
    RuntimeStatusEvent,
    StepRecordEvent,
    TranscriptEvent,
    UsageEvent,
)
from rpent.dashboard.interaction import (
    DashboardInteractionError,
    DashboardMessage,
    DashboardMessageConflictError,
    InteractionUnavailableError,
    MessageConsumption,
    PlannerActivity,
    UnknownDashboardMessageError,
)
from rpent.dashboard.spec import DashboardSpec, TaskSpec
from rpent.utils.logging import get_logger
from rpent.utils.templates import substitute

if TYPE_CHECKING:
    from rpent.session import EnvState, StepRecord
    from rpent.tools.human_in_the_loop import HumanInTheLoopInput
    from rpent.tools.toolkit import Toolkit, ToolResult

RUNTIME_STATUSES = {"pending", "starting", "ready", "failed"}
TERMINAL_RUN_STATES = {"succeeded", "failed", "cancelled"}
_PLANNER_ACTIVITIES = {"starting", "idle", "busy", "ended"}
_ALREADY_CONSUMED = "Input was already consumed and could not be withdrawn."
InterruptRequestResult = Literal["accepted", "duplicate", "noop"]
InputMode = Literal["command_only", "conversation", "disabled"]
TaskRequest = dict[str, Any]
_INTEGER = re.compile(r"-?[0-9]+")
_UNSAFE_SLUG = re.compile(r"[^A-Za-z0-9_.-]+")

logger = get_logger("dashboard_state")


class PrimitiveArgumentError(ValueError):
    """Dashboard primitive arguments do not satisfy the Toolkit schema."""


class PrimitiveConfigError(RuntimeError):
    """A Toolkit primitive has no usable Dashboard input schema."""


def _primitive_validator(name: str, schema: Any) -> Any:
    """Return the validator class for one well-formed primitive schema."""
    if not isinstance(schema, dict):
        raise PrimitiveConfigError(f"primitive {name!r} has no valid input schema")
    validator_type = validator_for(schema)
    try:
        validator_type.check_schema(schema)
    except SchemaError as exc:
        raise PrimitiveConfigError(
            f"primitive {name!r} has an invalid input schema"
        ) from exc
    return validator_type


def _validate_primitive_arguments(
    name: str,
    arguments: dict[str, Any],
    schema: Any,
) -> None:
    """Validate untrusted Dashboard arguments against one Toolkit schema."""
    validator_type = _primitive_validator(name, schema)

    try:
        validator_type(schema).validate(arguments)
    except ValidationError as exc:
        location = "$" + "".join(
            f"[{part}]" if isinstance(part, int) else f".{part}"
            for part in exc.absolute_path
        )
        raise PrimitiveArgumentError(
            f"invalid arguments for {name} at {location}: {exc.message}"
        ) from exc


def _to_json_safe(value: Any) -> Any:
    """Normalize common non-JSON values (numpy / Path) used in Dashboard timeline data."""
    if isinstance(value, np.ndarray):
        return _to_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _to_json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _to_json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]
    return value


def _parse_task(task_spec: TaskSpec, text: str) -> TaskRequest | None:
    tokens = text.split()
    command = task_spec["command"]
    if tokens[0].startswith("/rpent-") and tokens[0] != command:
        raise ValueError(f"unknown Dashboard command: {tokens[0]}")
    if tokens[0] != command:
        return None

    fields = task_spec["fields"]
    if len(tokens) != len(fields) + 1:
        raise ValueError(f"expected {task_spec['usage']}")

    request: TaskRequest = {}
    for field, raw in zip(fields, tokens[1:], strict=True):
        name = field["name"]
        choices = field.get("choices", ())
        if choices and raw not in choices:
            raise ValueError(f"unsupported {name}: {raw}")
        if field.get("kind") != "integer":
            request[name] = raw
            continue
        if _INTEGER.fullmatch(raw) is None:
            raise ValueError(f"{name} must be an integer, got {raw!r}")
        value = int(raw)
        minimum = field.get("minimum")
        if minimum is not None and value < minimum:
            raise ValueError(f"{name} must be at least {minimum}, got {value}")
        request[name] = value
    return request


def _format_task(
    task_spec: TaskSpec,
    key: Literal["display", "output_slug"],
    request: TaskRequest,
) -> str:
    return task_spec[key].format(**request)


@dataclass(frozen=True, slots=True)
class ClaimedTask:
    """One last-write-wins task command claimed by the Session controller."""

    number: int
    request: TaskRequest
    output_dir: Path


class DashboardState:
    """Thread-safe projection for one sequential Dashboard Session."""

    @property
    def enabled(self) -> bool:
        return True

    def __init__(
        self,
        *,
        output_dir: str | Path,
        dashboard_spec: DashboardSpec,
    ) -> None:
        root = Path(output_dir)
        self.dashboard_spec = dashboard_spec
        self.video_path = root / "episode.mp4"
        self._session_root = root
        self._task_spec = dashboard_spec["task"]
        self._runtime_components = dashboard_spec["runtime_components"]
        self._runtime_names = {
            component["name"] for component in self._runtime_components
        }
        self._primitive_allowlist = dashboard_spec["primitives"]

        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._next_model: str | None = None
        self._task_state: str | None = None
        self._terminated = False
        self._truncated = False
        self._error: str | None = None
        self._usage = {"in": 0, "out": 0, "tool_calls": 0}
        self._planner_usage_base = {"in": 0, "out": 0, "tool_calls": 0}
        self._runtime = {
            component["name"]: {"status": "pending", "error": None}
            for component in self._runtime_components
        }
        self._events: list[dict[str, Any]] = []
        self._timeline: list[dict[str, Any]] = []
        self._frames: dict[str, bytes] = {}
        self._frame_idx = -1
        self.env_state: EnvState | None = None
        self._state_step_offset = 0
        self._action_video_paths: dict[int, Path] = {}
        self._accepting_input = False
        self._planner_activity: PlannerActivity = "starting"
        self._interrupt_requested = False
        self._interrupt_in_flight = False
        self._messages: list[DashboardMessage] = []
        self._messages_by_id: dict[str, DashboardMessage] = {}
        self._next_pending_message_index = 0
        self._last_interaction_error: str | None = None
        self._interaction_version = 0
        self._projection_version = 0
        self._session_state = "starting_shared_services"
        self._task_generation = 0
        self._pending_task: TaskRequest | None = None
        self._current_task: TaskRequest | None = None
        self._control_feedback: list[str] = []
        self._control_error: str | None = None
        self._shutdown_requested = False
        self._toolkit: Toolkit | None = None
        self._active_primitive_calls: dict[int, int] = {}
        self._manual_results: list[str] = []
        self._confirmed_manual_actions = 0
        self._manual_pause_confirmed = False
        self._refresh_manual_observations = False
        self._withdraw_queued = False
        self._message_withdrawals: list[str] = []
        self._explore_paused = False
        self._exploration_message: DashboardMessage | None = None
        self.operator: HumanInTheLoopInput | None = None
        self.operator_verdict: str | None = None
        self.operator_exploration = False

    def configure_planner_control(
        self, *, refresh_manual_observations: bool, withdraw_queued: bool
    ) -> None:
        """Enable capabilities implemented by the active planner driver."""
        with self._condition:
            self._refresh_manual_observations = refresh_manual_observations
            self._withdraw_queued = withdraw_queued

    def operator_changed(self) -> None:
        with self._condition:
            self._projection_changed_locked()

    def operator_snapshot(self) -> dict[str, Any]:
        with self._condition:
            return {
                "active": self._toolkit is not None,
                "pending": self.operator.snapshot() if self.operator else None,
                "exploration": self.operator_exploration,
            }

    def _finish_operator_locked(self, verdict: str) -> None:
        if self._toolkit is None:
            raise ValueError("no matching active operator task")
        if not self._toolkit.request_direct_verdict(verdict):
            raise ValueError("operator verdict refused in current state")
        self.operator_verdict = verdict
        self._pending_task = None
        self._session_state = "switch_pending"
        self._accepting_input = False
        self.operator.close()
        self._interaction_changed_locked()

    def bind_toolkit(self, toolkit: Toolkit) -> None:
        """Expose a TaskRun Toolkit through the Dashboard primitive API."""
        with self._condition:
            if self._toolkit is not None and self._toolkit is not toolkit:
                raise RuntimeError("a Dashboard Toolkit is already bound")
            self._toolkit = toolkit
            self._projection_changed_locked()

    def unbind_toolkit(self, toolkit: Toolkit) -> None:
        """Stop new calls, cancel the active operation, and drain this Toolkit."""
        toolkit_key = id(toolkit)
        operator = None
        with self._condition:
            if self._toolkit is toolkit:
                self._toolkit = None
                operator, self.operator = self.operator, None
                self._projection_changed_locked()
        try:
            if operator is not None:
                operator.close()
        finally:
            toolkit.cancel_active_and_wait()
            with self._condition:
                self._condition.wait_for(
                    lambda: self._active_primitive_calls.get(toolkit_key, 0) == 0,
                )

    def _primitives_available_locked(self, *, manual: bool = True) -> bool:
        """Return whether manual primitives are safe at this planner boundary."""
        return (
            self._toolkit is not None
            and self._session_state not in {"switch_pending", "fatal"}
            and self._planner_activity == "idle"
            and (
                not manual
                or not self._refresh_manual_observations
                or self._manual_pause_confirmed
            )
            and not self._interrupt_requested
            and not self._interrupt_in_flight
            and not self._active_primitive_calls
            and not any(m.status == "sending" for m in self._messages)
        )

    def primitive_specs(self) -> list[dict[str, Any]]:
        """Return Dashboard control schemas in robot allowlist order."""
        with self._lock:
            toolkit = self._toolkit
            allowlist = self._primitive_allowlist
            if not self._primitives_available_locked():
                raise InteractionUnavailableError(
                    "TaskRun primitives are not available"
                )
            assert toolkit is not None
            by_name = {
                spec.get("name"): spec
                for spec in [
                    {
                        "name": declaration.name,
                        "input_schema": substitute(declaration.input_schema),
                    }
                    for declaration in toolkit.list_tools()
                ]
            }
            primitives = []
            for name in allowlist:
                spec = by_name.get(name)
                if spec is None:
                    continue
                schema = spec.get("input_schema")
                try:
                    _primitive_validator(name, schema)
                except PrimitiveConfigError as exc:
                    logger.warning("omitting Dashboard primitive: %s", exc)
                    continue
                primitives.append({"name": name, "input_schema": schema})
            return primitives

    def execute_primitive(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        generation: int | None = None,
    ) -> ToolResult:
        """Execute one allowlisted primitive through the current Toolkit."""
        with self._condition:
            self._check_generation_locked(generation)
            toolkit = self._toolkit
            if not self._primitives_available_locked():
                raise InteractionUnavailableError(
                    "TaskRun primitives are not available"
                )
            assert toolkit is not None
            if name not in self._primitive_allowlist:
                raise ValueError(f"primitive is not allowed: {name}")
            available = {
                spec.get("name"): spec
                for spec in [
                    {
                        "name": declaration.name,
                        "input_schema": substitute(declaration.input_schema),
                    }
                    for declaration in toolkit.list_tools()
                ]
            }
            spec = available.get(name)
            if spec is None:
                raise ValueError(f"primitive is not available: {name}")
            _validate_primitive_arguments(
                name,
                arguments,
                spec.get("input_schema"),
            )
            self._pause_exploration_locked()
            task_generation = self._task_generation
            manual_log = (
                self.video_path.parent / "manual_actions.jsonl"
                if self._refresh_manual_observations
                else None
            )
            toolkit_key = id(toolkit)
            self._active_primitive_calls[toolkit_key] = (
                self._active_primitive_calls.get(toolkit_key, 0) + 1
            )
            self._projection_changed_locked()
        summary = {
            "source": "dashboard",
            "execution_certain": False,
            "tool": name,
            "arguments": arguments,
            "outcome": "execution outcome unknown",
        }
        result_delivered = False
        try:
            result = toolkit.execute_tool(name, arguments)
            summary["execution_certain"] = not result.execution_uncertain
            raw = result.to_dict()
            log = raw.get("log")
            if isinstance(log, dict) and isinstance(log.get("result"), dict):
                # Stateful tools wrap the primitive result in the observation log.
                raw = {**log["result"], **raw}
            summary["result"] = {
                k: raw[k]
                for k in (
                    "success",
                    "completed",
                    "executed_steps",
                    "executed_actions",
                    "stop_reason",
                    "recoverable",
                    "error",
                    "state_capture_error",
                    "episode_status",
                )
                if k in raw
            }
            summary["outcome"] = (
                "returned; consult actual result, not transport success"
            )
            result_delivered = raw.get("code") != "tool_result_serialization_failed"
            return result
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            with self._condition:
                record = json.dumps(summary, default=str)
                current_task = task_generation == self._task_generation
                if current_task:
                    if not summary["execution_certain"] or not result_delivered:
                        self.fail_session(
                            "Manual action execution or result delivery is uncertain."
                        )
                    self._manual_results.append(record[:6000])
                if manual_log is not None:
                    try:
                        manual_log.parent.mkdir(parents=True, exist_ok=True)
                        with manual_log.open("a") as log:
                            log.write(record + "\n")
                    except OSError as exc:
                        warning = (
                            f"Could not save the record of manual action {name}: {exc}"
                        )
                        logger.warning("%s", warning)
                        if current_task:
                            self.emit(
                                TranscriptEvent(
                                    {
                                        "type": "meta",
                                        "tag": "Dashboard",
                                        "text": warning,
                                    }
                                )
                            )
                remaining = self._active_primitive_calls[toolkit_key] - 1
                if remaining:
                    self._active_primitive_calls[toolkit_key] = remaining
                else:
                    del self._active_primitive_calls[toolkit_key]
                self._interaction_changed_locked()

    @property
    def session_state(self) -> str:
        with self._lock:
            return self._session_state

    @property
    def shutdown_requested(self) -> bool:
        """Whether the operator has requested process-level shutdown."""
        with self._lock:
            return self._shutdown_requested

    @property
    def cancellation_requested(self) -> bool:
        """Whether control requires the current input or observation to stop."""
        with self._lock:
            return (
                self._shutdown_requested
                or self._interrupt_requested
                or self._session_state == "switch_pending"
                or self._planner_activity == "ended"
            )

    @property
    def task_replacement_requested(self) -> bool:
        with self._lock:
            return self._session_state == "switch_pending"

    @property
    def task_finalization_cancelled(self) -> bool:
        """Whether replacement, abort or Session closure prevents publication."""
        with self._lock:
            return (
                self._pending_task is not None
                or self._shutdown_requested
                or self._session_state == "fatal"
                or self.operator_verdict == "abort"
            )

    def shared_services_ready(self) -> None:
        """Open the command channel after shared services have started."""
        with self._condition:
            if self._session_state == "fatal":
                return
            self._session_state = "ready"
            self._planner_activity = "ended"
            self._accepting_input = False
            self._control_error = None
            self._interaction_changed_locked()

    def fail_session(self, error: BaseException | str) -> None:
        """Seal an unsafe Session until process exit, preserving its first cause."""
        with self._condition:
            if self._session_state == "fatal":
                return
            self._task_state = "failed"
            self._session_state = "fatal"
            self._error = str(error)
            self._control_error = str(error)
            self._pending_task = None
            self._seal_interaction_locked()
            self._interaction_changed_locked()

    def request_shutdown(self) -> None:
        """Wake the controller so process-level cleanup can proceed."""
        with self._condition:
            self._shutdown_requested = True
            self._seal_interaction_locked()
            self._interaction_changed_locked()

    def continue_exploration(
        self, *, explicit: bool = False, generation: int | None = None
    ) -> None:
        with self._condition:
            self._check_generation_locked(generation)
            if self._explore_paused and not explicit:
                return
            if not self._primitives_available_locked(manual=False):
                if explicit:
                    raise InteractionUnavailableError(
                        "Wait for the active Agent/tool to finish or interrupt it first"
                    )
                return
            toolkit = self._toolkit
            key = id(toolkit)
            self._active_primitive_calls[key] = 1
        try:
            message = (
                toolkit.exploration_continuation(explicit=True)
                if explicit
                else toolkit.exploration_continuation()
            )
            with self._condition:
                if (
                    self._toolkit is not toolkit
                    or self._session_state == "switch_pending"
                    or self._interrupt_requested
                    or self._interrupt_in_flight
                    or (self._explore_paused and not explicit)
                ):
                    return
                if message:
                    if not self._accepting_input or self._planner_activity != "idle":
                        return
                    self._explore_paused = False
                    queued = DashboardMessage(
                        message_id=f"msg_{uuid.uuid4().hex}",
                        text=message,
                        status="pending",
                        source="exploration_continuation",
                    )
                    self._exploration_message = queued
                    self._messages.append(queued)
                    self._messages_by_id[queued.message_id] = queued
                elif explicit:
                    raise ValueError(
                        "Continuation refused: inspect status; operator recovery or new evidence is required"
                    )
        except Exception as exc:
            if explicit:
                raise
            with self._condition:
                self._control_error = f"Explore continuation unavailable: {exc}"
        finally:
            with self._condition:
                self._active_primitive_calls.pop(key, None)
                self._interaction_changed_locked()

    def submit_input(
        self, text: str, *, operator_context=None
    ) -> DashboardMessage | TaskRequest | None:
        """Route a local task command or a normal conversation message."""
        if not isinstance(text, str) or not text.strip():
            return self._submit_message(text)
        generation = (
            operator_context.get("generation")
            if isinstance(operator_context, dict)
            else None
        )
        command = text.strip().lower()
        if command in self.dashboard_spec.get("operator_commands", {}):
            guidance = self.dashboard_spec["operator_commands"][command]
            if guidance is not None:
                raise ValueError(guidance)
            self.continue_exploration(explicit=True, generation=generation)
            return {"command": command}
        with self._condition:
            if self.operator is not None and command in {
                "/done",
                "/continue",
                "/success",
                "/failure",
                "/abort",
            }:
                if self._session_state == "fatal":
                    raise InteractionUnavailableError("Dashboard Session is fatal")
                if not isinstance(operator_context, dict):
                    raise ValueError("operator_context must be an object")
                if (
                    generation != self._task_generation
                    or self._session_state == "switch_pending"
                    or self._toolkit is None
                ):
                    raise ValueError("expired operator task")
                pending = self.operator.snapshot()
                request_id = pending["id"] if pending else None
                if operator_context.get("request_id") != request_id:
                    raise ValueError("expired operator request")
                if not self.operator_exploration:
                    if not pending or not (
                        pending["kind"] == "reset"
                        and command in {"/done", "/abort"}
                        or pending["kind"] == "verdict"
                        and command in {"/success", "/failure", "/continue"}
                    ):
                        raise ValueError(
                            "evaluation accepts only a matching pending reset or verdict reply"
                        )
                    self.operator.reply(request_id, command[1:])
                elif command in {"/success", "/failure", "/abort"}:
                    if pending and pending["kind"] == "reset" and command != "/abort":
                        raise ValueError("scene reset is not confirmed")
                    self._finish_operator_locked(command[1:])
                else:
                    self.operator.reply(request_id, command[1:])
                self._control_feedback = [f"{command} accepted"]
                self._interaction_changed_locked()
                return None
        try:
            request = _parse_task(self._task_spec, text)
        except ValueError as exc:
            with self._condition:
                self._control_error = str(exc)
                self._interaction_changed_locked()
            raise
        if request is not None:
            self.request_task(request)
            return request
        with self._condition:
            self._check_generation_locked(generation)
            return self._submit_message(text)

    def request_task(self, request: TaskRequest) -> None:
        """Atomically record the latest desired TaskRun and close old input."""
        with self._condition:
            if self._session_state == "fatal":
                raise InteractionUnavailableError("Dashboard Session is fatal")
            if self._session_state == "starting_shared_services":
                raise InteractionUnavailableError(
                    "Dashboard Session is still starting shared services"
                )

            self._pending_task = dict(request)
            self._control_error = None
            self._control_feedback = []

            active = self._task_state in {"starting", "running"}
            if active:
                self._session_state = "switch_pending"
                self._accepting_input = False
                for message in self._messages:
                    if message.status == "pending":
                        message.status = "unsent"
                        message.error = None
            else:
                self._session_state = "task_starting"
            self._interaction_changed_locked()

    def set_next_model(self, model: str) -> None:
        """Change the model for subsequently claimed tasks, never the active one."""
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        with self._condition:
            self._next_model = model.strip()

    def wait_for_task(self, timeout: float | None = None) -> ClaimedTask | None:
        """Block until the controller can claim the latest pending task."""
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._pending_task is not None
                    or self._shutdown_requested
                    or self._session_state == "fatal"
                ),
                timeout=timeout,
            )
            if self._shutdown_requested or self._session_state == "fatal":
                return None
            if self._pending_task is None:
                return None

            request = self._pending_task
            if self._next_model is not None:
                request = {**request, "model": self._next_model}
            self._pending_task = None
            self._task_generation += 1
            number = self._task_generation
            output_dir = (
                self._session_root
                / "tasks"
                / f"{number:04d}_{self._task_output_slug(request)}"
            )
            self._begin_task_locked(request, output_dir=output_dir)
            return ClaimedTask(
                number=number,
                request=request,
                output_dir=output_dir,
            )

    def complete_task_replacement(self, error: str | None = None) -> None:
        """Seal the old planner at the current scheduling boundary."""
        with self._condition:
            if self._session_state != "switch_pending":
                return
            if error is not None:
                self.fail_session(error)
                return
            self._seal_interaction_locked()
            self._interaction_changed_locked()

    def report_task_warning(self, warning: str) -> None:
        """Expose a non-fatal TaskRun warning without changing run success."""
        with self._condition:
            self._control_feedback.append(str(warning))
            self._interaction_changed_locked()

    def complete_task(
        self,
        *,
        state: Literal["succeeded", "failed", "cancelled"],
        error: BaseException | str | None = None,
    ) -> None:
        """Finish only the current TaskRun and reopen the command channel."""
        if state not in TERMINAL_RUN_STATES:
            raise ValueError(f"invalid terminal run state: {state!r}")
        with self._condition:
            if self._session_state == "fatal":
                return
            if self.operator_verdict is not None and error is None:
                state = {
                    "success": "succeeded",
                    "failure": "failed",
                    "abort": "cancelled",
                }[self.operator_verdict]
            self._task_state = state
            self._error = None if error is None else str(error)
            self._seal_interaction_locked()
            self._reset_unique_components_locked()
            self._session_state = (
                "task_starting" if self._pending_task is not None else "ready"
            )
            if error is not None:
                self._control_error = str(error)
            self._interaction_changed_locked()

    def _begin_task_locked(
        self,
        request: TaskRequest,
        *,
        output_dir: Path,
    ) -> None:
        self._current_task = request
        self.operator = None
        self.operator_verdict = None
        self.operator_exploration = False
        self.video_path = output_dir / "episode.mp4"
        self._session_state = "task_starting"
        self._task_state = "starting"
        self._terminated = False
        self._truncated = False
        self._error = None
        self._usage = {"in": 0, "out": 0, "tool_calls": 0}
        self._planner_usage_base = {"in": 0, "out": 0, "tool_calls": 0}
        self._reset_unique_components_locked()
        self._events = []
        self._timeline = []
        self._frames = {}
        self._frame_idx = -1
        self.env_state = None
        self._state_step_offset = 0
        self._action_video_paths = {}
        self._accepting_input = False
        self._planner_activity = "starting"
        self._interrupt_requested = False
        self._interrupt_in_flight = False
        self._messages = []
        self._messages_by_id = {}
        self._next_pending_message_index = 0
        self._manual_results = []
        self._confirmed_manual_actions = 0
        self._manual_pause_confirmed = False
        self._refresh_manual_observations = self._withdraw_queued = False
        self._message_withdrawals = []
        self._explore_paused = False
        self._exploration_message = None
        self._last_interaction_error = None
        self._control_error = None
        self._control_feedback = []
        self._interaction_changed_locked()

    def _task_output_slug(self, request: TaskRequest) -> str:
        raw = _format_task(self._task_spec, "output_slug", request)
        slug = _UNSAFE_SLUG.sub("_", raw).strip("._")
        if not slug:
            raise ValueError("Dashboard task output slug must not be empty")
        return slug

    @property
    def planner_activity(self) -> PlannerActivity:
        """Return the current planner input activity."""
        with self._lock:
            return self._planner_activity

    @property
    def interaction_version(self) -> int:
        """Monotonic version for bridges waiting on interaction changes."""
        with self._lock:
            return self._interaction_version

    def set_planner_activity(
        self,
        activity: PlannerActivity,
        *,
        accepting_input: bool | None = None,
    ) -> None:
        """Update planner activity from the owning planner bridge.

        The bridge sets ``accepting_input=True`` only after the initial
        ``query()`` succeeds. Once ended, a planner session cannot be reopened.
        """
        if activity not in _PLANNER_ACTIVITIES:
            raise ValueError(f"unknown planner activity: {activity!r}")
        with self._condition:
            if self._planner_activity == "ended" and activity != "ended":
                raise InteractionUnavailableError("Dashboard Session has ended")
            if activity == "ended":
                self._seal_interaction_locked()
                self._interaction_changed_locked()
                return
            changed = self._planner_activity != activity
            self._planner_activity = activity
            if activity == "busy":
                self._manual_pause_confirmed = False
            if accepting_input is not None:
                requested_accepting = bool(accepting_input)
                if self._task_state in TERMINAL_RUN_STATES:
                    requested_accepting = False
                changed = changed or self._accepting_input != requested_accepting
                self._accepting_input = requested_accepting
            if changed:
                self._interaction_changed_locked()

    def begin_planner_session(self, *, video_path: Path | None = None) -> list[str]:
        """Open a fresh planner session and return undelivered manual actions for its handoff."""
        with self._condition:
            if self._session_state == "fatal":
                raise InteractionUnavailableError("Dashboard Session is fatal")
            if self._task_state not in {"starting", "running"}:
                raise InteractionUnavailableError("Dashboard TaskRun is not active")
            if self._session_state == "switch_pending":
                raise InteractionUnavailableError(
                    "Dashboard TaskRun replacement is pending"
                )
            self._seal_interaction_locked()
            previous_actions, self._manual_results = self._manual_results, []
            self._confirmed_manual_actions = 0
            self._exploration_message = None
            self._planner_activity = "starting"
            self._manual_pause_confirmed = False
            self._refresh_manual_observations = self._withdraw_queued = False
            self._messages_by_id.clear()
            self._next_pending_message_index = len(self._messages)
            self._planner_usage_base = dict(self._usage)
            if video_path is not None:
                self.video_path = Path(video_path)
            self._interaction_changed_locked()
            return previous_actions

    def _submit_message(self, text: str) -> DashboardMessage:
        """Create one pending user message and notify the owning bridge."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("message text must not be blank")
        with self._condition:
            if (
                not self._accepting_input
                or self._planner_activity == "ended"
                or self._task_state in TERMINAL_RUN_STATES
            ):
                raise InteractionUnavailableError(
                    "Dashboard Session is not accepting input"
                )
            message = DashboardMessage(
                message_id=f"msg_{uuid.uuid4().hex}",
                text=text,
                status="pending",
                operator_text=text,
            )
            self._messages.append(message)
            self._messages_by_id[message.message_id] = message
            self._interaction_changed_locked()
            return replace(message)

    def withdraw_message(self, message_id: str) -> DashboardMessage:
        """Withdraw pending input or request withdrawal before SDK consumption."""
        with self._condition:
            message = self._message_locked(message_id)
            if message.status == "sending" and message.withdrawable:
                if not message.withdrawal_requested:
                    message.withdrawal_requested = True
                    self._message_withdrawals.append(message_id)
                    self._interaction_changed_locked()
                return replace(message)
            if message.status != "pending":
                raise DashboardMessageConflictError(
                    f"message is {message.status}, not pending"
                )
            message.status = "withdrawn"
            message.error = None
            self._interaction_changed_locked()
            return replace(message)

    def claim_message_withdrawals(self) -> list[str]:
        """Take the SDK withdrawal requests for the driver to acknowledge."""
        with self._condition:
            claimed, self._message_withdrawals = self._message_withdrawals, []
            return claimed

    def complete_message_withdrawal(self, message_id: str, *, withdrawn: bool) -> None:
        """Record the SDK acknowledgement without overriding consumed input."""
        with self._condition:
            message = self._messages_by_id.get(message_id)
            if message is None:
                return
            message.withdrawal_requested = not withdrawn and message.status == "sending"
            message.withdrawable = False
            if withdrawn and message.status == "sending":
                message.status = "withdrawn"
                message.error = None
            elif not withdrawn and message.status == "sent":
                message.error = _ALREADY_CONSUMED
            self._interaction_changed_locked()

    def claim_next_pending_message(self) -> DashboardMessage | None:
        """Claim one message so task replacement can stop later sends."""
        with self._condition:
            if (
                self._planner_activity == "ended"
                or self._session_state == "switch_pending"
                or self._interrupt_requested
                or self._interrupt_in_flight
                or self._active_primitive_calls
            ):
                return None
            if self._manual_results and any(
                m.status == "sending"
                and m.manual_actions_through > self._confirmed_manual_actions
                for m in self._messages_by_id.values()
            ):
                return None
            while self._next_pending_message_index < len(self._messages):
                message = self._messages[self._next_pending_message_index]
                self._next_pending_message_index += 1
                if message.status == "pending":
                    break
            else:
                return None
            toolkit = self._toolkit
            refresh = bool(self._manual_results and self._refresh_manual_observations)
            if refresh:
                if toolkit is None or self._planner_activity != "idle":
                    self._next_pending_message_index -= 1
                    return None
                self._active_primitive_calls[id(toolkit)] = 1
            message.status = "sending"
            message.withdrawable = self._withdraw_queued
            message.error = None
            if not refresh:
                self._interaction_changed_locked()
                return self._prepare_message_locked(message)
            self._projection_changed_locked()

        observation = None
        refresh_error = None
        try:
            observation = toolkit.refresh_observation()
            if observation.is_error:
                refresh_error = observation.to_text()
        except Exception as exc:
            refresh_error = str(exc)
        finally:
            with self._condition:
                self._active_primitive_calls.pop(id(toolkit), None)
                claimed = self._finish_refresh_locked(
                    toolkit, message, observation, refresh_error
                )
                self._interaction_changed_locked()
        return claimed

    def _finish_refresh_locked(
        self,
        toolkit: Toolkit,
        message: DashboardMessage,
        observation: ToolResult | None,
        error: str | None,
    ) -> DashboardMessage | None:
        if self._messages_by_id.get(message.message_id) is not message:
            return None
        if observation is not None and observation.execution_uncertain:
            self.fail_session("Observation refresh reported uncertain execution.")
            return None
        if message.status != "sending":
            return None
        if message.withdrawal_requested:
            status = "withdrawn"
        elif self._toolkit is not toolkit or self.cancellation_requested:
            status = "unsent"
        elif error is not None:
            status = "failed"
        elif observation is not None:
            return self._prepare_message_locked(message, observation=observation)
        else:
            status = "unsent"

        self._transition_sending_message_locked(
            message.message_id,
            status=status,
            error=f"Observation refresh failed: {error}"
            if status == "failed"
            else None,
        )
        return None

    def _prepare_message_locked(
        self, message: DashboardMessage, *, observation: ToolResult | None = None
    ) -> DashboardMessage:
        if self._manual_results:
            if message.operator_text is None:
                message.operator_text = message.text
            if message.source == "user":
                message.source = "dashboard_continuation"
            message.text = (
                "[Manual Dashboard actions completed since your previous observation. "
                "These are execution records, not new commands. Refresh observations "
                "and reconcile actual state before planning; do not replay these actions.]\n"
                + "\n".join(self._manual_results)
                + "\n[User continuation]\n"
                + message.text
            )
            message.manual_actions_through = self._confirmed_manual_actions + len(
                self._manual_results
            )
        return replace(message, observation=observation)

    def _confirm_manual_actions_locked(self, message: DashboardMessage) -> None:
        through = message.manual_actions_through
        if through > self._confirmed_manual_actions:
            del self._manual_results[: through - self._confirmed_manual_actions]
            self._confirmed_manual_actions = through

    def mark_message_sent(self, message_id: str) -> DashboardMessage:
        """Commit one successfully queried message."""
        with self._condition:
            message = self._transition_sending_message_locked(
                message_id,
                status="sent",
                error=None,
            )
            message.withdrawable = False
            message.withdrawal_requested = False
            self._confirm_manual_actions_locked(message)
            self._interaction_changed_locked()
            return replace(message)

    def reconcile_consumed_message(self, message_id: str) -> MessageConsumption | None:
        """Return the first confirmed consumption without reopening an ended run."""
        with self._condition:
            # The index is replaced for each TaskRun; old or foreign IDs cannot
            # mutate a new generation, even when its text happens to match.
            message = self._messages_by_id.get(message_id)
            if message is None or message.status not in {
                "sending",
                "unsent",
                "failed",
            }:
                return None
            # Consumption closes the idle/manual boundary in the same critical
            # section that acknowledges the message. Ended sessions stay sealed.
            if self._planner_activity != "ended":
                self._planner_activity = "busy"
                self._manual_pause_confirmed = False
            previous_status = message.status
            message.status = "sent"
            message.error = _ALREADY_CONSUMED if message.withdrawal_requested else None
            message.withdrawable = False
            message.withdrawal_requested = False
            self._message_withdrawals = [
                item for item in self._message_withdrawals if item != message_id
            ]
            self._confirm_manual_actions_locked(message)
            self._interaction_changed_locked()
            return MessageConsumption(replace(message), previous_status)

    def mark_message_failed(
        self,
        message_id: str,
        error: str,
    ) -> DashboardMessage:
        """Record one failed query without retrying it."""
        error_text = str(error)
        with self._condition:
            message = self._message_locked(message_id)
            if message.status in {"failed", "sent", "unsent", "withdrawn"}:
                return replace(message)
            message = self._transition_sending_message_locked(
                message_id,
                status="failed",
                error=error_text,
            )
            self._interaction_changed_locked()
            return replace(message)

    def mark_message_unsent(self, message_id: str) -> DashboardMessage:
        """Restore one queued backend submission that never started."""
        with self._condition:
            message = self._message_locked(message_id)
            if message.status in {"failed", "sent", "unsent", "withdrawn"}:
                return replace(message)
            message = self._transition_sending_message_locked(
                message_id,
                status="unsent",
                error=None,
            )
            self._interaction_changed_locked()
            return replace(message)

    def _pause_exploration_locked(self) -> None:
        self._explore_paused = True
        if (
            self._exploration_message is not None
            and self._exploration_message.status == "pending"
        ):
            self._exploration_message.status = "withdrawn"

    def _interrupt_available_locked(self) -> bool:
        return (
            self._task_state not in TERMINAL_RUN_STATES
            and self._planner_activity != "ended"
            and (
                self._planner_activity == "busy"
                or bool(self._active_primitive_calls)
                or (
                    self._planner_activity == "idle"
                    and self._refresh_manual_observations
                    and not self._manual_pause_confirmed
                )
            )
        )

    def _check_generation_locked(self, generation: int | None) -> None:
        if generation is not None and generation != self._task_generation:
            raise InteractionUnavailableError(
                "The active task changed. Refresh the page and try again."
            )

    def request_interrupt(
        self, *, generation: int | None = None
    ) -> InterruptRequestResult:
        """Record an Esc request without waiting for the planner backend."""
        with self._condition:
            self._check_generation_locked(generation)
            self._pause_exploration_locked()
            if self._interrupt_requested:
                return "duplicate"
            if not self._interrupt_available_locked():
                return "noop"
            self._interrupt_requested = True
            self._interrupt_in_flight = False
            self._interaction_changed_locked()
            return "accepted"

    def claim_interrupt_request(self) -> bool:
        """Claim a queued interrupt while keeping it visibly requested."""
        with self._condition:
            if not self._interrupt_requested or self._interrupt_in_flight:
                return False
            self._interrupt_in_flight = True
            self._interaction_changed_locked()
            return True

    def complete_interrupt(self, error: str | None = None) -> None:
        """Complete the claimed SDK interrupt, successfully or with an error."""
        with self._condition:
            if self._planner_activity == "ended":
                return
            if not self._interrupt_requested or not self._interrupt_in_flight:
                raise DashboardInteractionError("no interrupt request is in flight")
            self._interrupt_requested = False
            self._interrupt_in_flight = False
            self._manual_pause_confirmed = error is None
            if error is not None:
                self._last_interaction_error = str(error)
            else:
                self._last_interaction_error = None
            self._interaction_changed_locked()

    def seal_interaction(self) -> None:
        """End input and preserve every unfinished message as ``unsent``."""
        with self._condition:
            self._seal_interaction_locked()
            self._interaction_changed_locked()

    def wait_for_interaction_change(
        self,
        since: int,
        timeout: float | None = None,
    ) -> int:
        """Wait for any interaction state change and return its latest version."""
        with self._condition:
            self._condition.wait_for(
                lambda: self._interaction_version != since,
                timeout=timeout,
            )
            return self._interaction_version

    def emit(self, event: DashboardEvent) -> None:
        """Project one structured event into the existing frontend state."""
        if isinstance(event, TranscriptEvent):
            with self._condition:
                self._events.append(event.payload)
                self._projection_changed_locked()
            return
        if isinstance(event, UsageEvent):
            with self._condition:
                self._usage = {
                    "in": self._planner_usage_base["in"] + int(event.inp),
                    "out": self._planner_usage_base["out"] + int(event.out),
                    "tool_calls": (
                        self._planner_usage_base["tool_calls"] + int(event.tool_calls)
                    ),
                }
                self._projection_changed_locked()
            return
        if isinstance(event, RuntimeStatusEvent):
            self._apply_runtime_status(event)
            return
        if isinstance(event, StepRecordEvent):
            with self._lock:
                if event.env_state is not self.env_state:
                    self._state_step_offset = max(0, self._frame_idx + 1)
                    self.env_state = event.env_state
                step_offset = self._state_step_offset
            self.on_step(event.record, step_offset=step_offset)
            return
        if isinstance(event, RunStartedEvent):
            self._start()
            return
        raise TypeError(f"unsupported dashboard event: {type(event).__name__}")

    def _apply_runtime_status(self, event: RuntimeStatusEvent) -> None:
        if event.component not in self._runtime_names:
            raise ValueError(f"unknown runtime component: {event.component!r}")
        if event.status not in RUNTIME_STATUSES:
            raise ValueError(f"unknown runtime status: {event.status!r}")
        with self._condition:
            self._runtime[event.component] = {
                "status": event.status,
                "error": None if event.error is None else str(event.error),
            }
            self._projection_changed_locked()

    def _runtime_snapshot(self) -> dict[str, dict[str, str | None]]:
        """Return a detached copy of runtime status for a locked caller."""
        return {component: dict(status) for component, status in self._runtime.items()}

    def _reset_unique_components_locked(self) -> None:
        for component in self._runtime_components:
            if component["scope"] != "unique":
                continue
            self._runtime[component["name"]] = {
                "status": "pending",
                "error": None,
            }

    def on_step(self, record: StepRecord, *, step_offset: int = 0) -> None:
        """Project one recorded robot step into frames and timeline."""
        display_step = step_offset + record.step_idx
        self._update_step_frames(record, display_step=display_step)
        command = record.command
        if not isinstance(command, dict) or not command.get("action"):
            return
        action_video = min(
            (name for name in record.artifacts if name.endswith(".mp4")),
            default=None,
        )
        item = {
            "step": display_step,
            "action": str(command.get("action")),
            "args": {key: value for key, value in command.items() if key != "action"},
            "result": _to_json_safe(record.result),
            "elapsed_s": record.elapsed_s,
            "terminated": record.terminated,
            "truncated": record.truncated,
            "has_action_video": action_video is not None,
        }
        with self._condition:
            self._timeline.append(item)
            if action_video is not None and self.env_state is not None:
                self._action_video_paths[display_step] = self.env_state.artifact_path(
                    action_video,
                    step=record.step_idx,
                )
            self._terminated = self._terminated or record.terminated
            self._truncated = self._truncated or record.truncated
            self._projection_changed_locked()

    def _update_step_frames(self, record: StepRecord, *, display_step: int) -> None:
        """Load dashboard frame bytes from the step's canonical artifacts."""
        env_state = self.env_state
        if env_state is None:
            return
        frames: dict[str, bytes] = {}
        for artifact in sorted(record.artifacts):
            name = Path(artifact)
            if name.suffix.lower() != ".png":
                continue
            try:
                frames[name.stem] = env_state.load_bytes(artifact, step=record.step_idx)
            except FileNotFoundError:
                continue
        self._update_frames(step=display_step, frames=frames)

    def _update_frames(
        self,
        *,
        step: Any,
        frames: dict[str, bytes],
    ) -> None:
        try:
            frame_idx = int(step)
        except (TypeError, ValueError):
            frame_idx = None
        with self._condition:
            if frame_idx is not None and frame_idx < self._frame_idx:
                return
            self._frames = dict(frames)
            if frame_idx is not None:
                self._frame_idx = frame_idx
            self._projection_changed_locked()

    def _start(self) -> None:
        with self._condition:
            if self._session_state == "fatal":
                return
            self._task_state = "running"
            if self._session_state != "switch_pending":
                self._session_state = "running"
            self._interaction_changed_locked()

    def _transition_sending_message_locked(
        self,
        message_id: str,
        *,
        status: Literal["sent", "failed", "unsent", "withdrawn"],
        error: str | None,
    ) -> DashboardMessage:
        message = self._message_locked(message_id)
        if message.status != "sending":
            raise DashboardMessageConflictError(
                f"message is {message.status}, not sending"
            )
        message.status = status
        message.error = (
            _ALREADY_CONSUMED
            if status == "sent" and message.withdrawal_requested
            else error
        )
        if message.withdrawal_requested:
            self._message_withdrawals = [
                m for m in self._message_withdrawals if m != message_id
            ]
        message.withdrawable = False
        message.withdrawal_requested = False
        return message

    def _message_locked(self, message_id: str) -> DashboardMessage:
        try:
            return self._messages_by_id[message_id]
        except KeyError as exc:
            raise UnknownDashboardMessageError(
                f"unknown Dashboard message: {message_id}"
            ) from exc

    def _seal_interaction_locked(self) -> None:
        self._planner_activity = "ended"
        self._accepting_input = False
        self._interrupt_requested = False
        self._interrupt_in_flight = False
        self._message_withdrawals = []
        for message in self._messages:
            if message.status not in {"pending", "sending"}:
                continue
            message.status = "unsent"
            message.error = None
            message.withdrawable = False
            message.withdrawal_requested = False

    def _interaction_changed_locked(self) -> None:
        self._interaction_version += 1
        self._projection_changed_locked()

    def _projection_changed_locked(self) -> None:
        self._projection_version += 1
        self._condition.notify_all()

    def _interaction_snapshot_locked(self) -> dict[str, Any]:
        return {
            "input_mode": self._input_mode_locked(),
            "planner_activity": self._planner_activity,
            "interrupt_requested": self._interrupt_requested,
            "interrupt_available": self._interrupt_available_locked(),
            "messages": [message.as_dict() for message in self._messages],
            "last_error": self._last_interaction_error,
        }

    def _input_mode_locked(self) -> InputMode:
        if self._session_state in {"starting_shared_services", "fatal"}:
            return "disabled"
        if self._session_state == "running" and self._accepting_input:
            return "conversation"
        return "command_only"

    def _command_snapshot(self, request: TaskRequest | None) -> dict[str, Any] | None:
        if request is None:
            return None
        return {"label": _format_task(self._task_spec, "display", request)}

    def _session_fields_locked(self) -> dict[str, Any]:
        return {
            "session_state": self._session_state,
            "task_generation": self._task_generation,
            "current_task": self._command_snapshot(self._current_task),
            "pending_task": self._command_snapshot(self._pending_task),
            "control_feedback": list(self._control_feedback),
            "control_error": self._control_error,
            "operator": self.operator_snapshot(),
        }

    def _visible_state_locked(self) -> str:
        if self._session_state == "fatal":
            return "failed"
        if self._session_state in {"starting_shared_services", "task_starting"}:
            return "starting"
        return self._task_state or self._session_state

    def events_since(self, since: int) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events[since:])

    def frame(self, kind: str) -> bytes | None:
        with self._lock:
            return self._frames.get(kind)

    def action_video_path(self, step: int) -> Path | None:
        with self._lock:
            path = self._action_video_paths.get(int(step))
        return path if path is not None and path.exists() else None

    def has_video(self) -> bool:
        with self._lock:
            return self._task_state in TERMINAL_RUN_STATES and self.video_path.exists()

    def _frame_snapshot(self) -> tuple[int, dict[str, bool]]:
        return self._frame_idx, dict.fromkeys(self._frames, True)

    def _snapshot_locked(self) -> dict[str, Any]:
        frame_idx, frame_available = self._frame_snapshot()
        return {
            "state": self._visible_state_locked(),
            "terminated": self._terminated,
            "truncated": self._truncated,
            "error": self._error,
            "usage": dict(self._usage),
            "runtime": self._runtime_snapshot(),
            "has_video": (
                self._task_state in TERMINAL_RUN_STATES and self.video_path.exists()
            ),
            "frame_idx": frame_idx,
            "frame_available": frame_available,
            "n_events": len(self._events),
            "n_steps": len(self._timeline),
            "primitives_available": self._primitives_available_locked(),
            "interaction": self._interaction_snapshot_locked(),
            **self._session_fields_locked(),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def wait_for_snapshot(
        self,
        since: int,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        """Wait for a visible projection change and return one fresh snapshot."""
        with self._condition:
            self._condition.wait_for(
                lambda: self._projection_version != since,
                timeout=timeout,
            )
            version = self._projection_version
            if version == since:
                return version, None
            return version, self._snapshot_locked()

    def session_detail(self, *, timeline_since: int = 0) -> dict[str, Any]:
        """Return one snapshot plus the requested incremental timeline suffix."""
        with self._lock:
            since = int(timeline_since)
            if since < 0 or since > len(self._timeline):
                since = 0
            return {
                **self._snapshot_locked(),
                "timeline": list(self._timeline[since:]),
            }
