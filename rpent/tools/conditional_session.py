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

"""Transport-independent conditional background actions for one planner session."""

import threading
from contextlib import nullcontext
from typing import Any

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rpent.dashboard.events import DashboardEventSink, TranscriptEvent
from rpent.session import EnvState, Payload
from rpent.session.env_capture import ToolCallCapture, current_tool_call
from rpent.tools.action_plan import (
    ConditionalActionPlan,
    PredicateOutcome,
    actions_for_result,
    evaluate_result_predicate,
)
from rpent.tools.background import BackgroundJob, BackgroundToolJobs
from rpent.tools.toolkit import Toolkit, ToolResult

BACKGROUND_ACTION_DESCRIPTION = (
    "Start in the background when you can prepare a conditional next action "
    "for success using the current observation and known tool feedback. "
)
BACKGROUND_INSTRUCTIONS = (
    "Use the ordinary action tool when your next decision requires a new "
    "observation. Otherwise, if you can plan a successor for a successful "
    "action, call start_<action> first. While it runs, prepare the success "
    "plan from the current observation and submit it with plan_after_action. "
    "Use a success condition on a known feedback field, such as "
    "log.result.success eq true for pi0_pick or log.result.final_dist_m "
    "lte 0.01 for move_to. Plan the next action. Include up to three only "
    "when each nonfinal action has a proceed_if condition that can verify "
    "success from its own result. If a condition fails or cannot be evaluated, "
    "inspect the returned result and new observation before deciding how "
    "to proceed. Use wait_for_action only if an action is already running "
    "without a usable plan. Never retry an uncertain action automatically."
)


class ConditionalActionError(ValueError):
    """A rejected planner instruction with no action dispatched."""


class _JobInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    job_id: str


class _WaitInput(_JobInput):
    timeout_s: int = Field(default=10, ge=0, le=30)


class _PlanInput(_JobInput):
    plan: ConditionalActionPlan


_CONTROLS = {
    "plan_after_action": (
        _PlanInput,
        "Submit the next actions for confirmed success and collect the resulting observations.",
    ),
    "wait_for_action": (
        _WaitInput,
        "Collect a background action's result without attaching a plan.",
    ),
    "action_status": (_JobInput, "Read the current status of a background action."),
    "cancel_action": (_JobInput, "Cancel a background action that has not started."),
}


class ConditionalToolSession:
    """Own admission, result observation, and dispatch of conditional actions."""

    def __init__(
        self,
        toolkit: Toolkit,
        dashboard_events: DashboardEventSink,
        capture_state: EnvState | None = None,
    ) -> None:
        self.toolkit = toolkit
        self.dashboard_events = dashboard_events
        self.capture_state = capture_state
        self._actions = {d.name: d for d in toolkit.list_tools() if d.background}
        if not self._actions:
            raise ValueError("--async-tools requires a toolkit with background actions")
        self._validators = {
            name: Draft202012Validator(tool.input_schema)
            for name, tool in self._actions.items()
        }
        self._job_lock = threading.Condition()
        self._job: tuple[str, str] | None = None
        self._planning_open = False
        self._initial_result_ready = False
        self._conditional_plan: tuple[ConditionalActionPlan, str | None] | None = None
        self._direct_calls = 0
        self.stopping = threading.Event()
        self.jobs = BackgroundToolJobs(history_limit=2)

    @property
    def awaiting_action_result(self) -> bool:
        """Whether an action result still needs to be collected."""
        with self._job_lock:
            return self._job is not None

    def list_tools(self) -> list[tuple[str, str, dict[str, Any]]]:
        """Return the additional transport declarations."""
        return [
            (
                f"start_{name}",
                f"{BACKGROUND_ACTION_DESCRIPTION}{tool.description}",
                self._validators[name].schema,
            )
            for name, tool in self._actions.items()
        ] + [
            (name, description, schema.model_json_schema())
            for name, (schema, description) in _CONTROLS.items()
        ]

    def is_control(self, name: str) -> bool:
        """Whether this call manages a job rather than executing a Toolkit declaration."""
        return name in _CONTROLS or (
            name.startswith("start_") and name[6:] in self._actions
        )

    def _validate(self, name: str, arguments: dict[str, Any]) -> None:
        if name not in self._validators:
            raise ConditionalActionError(f"{name} cannot run as a conditional action.")
        error = next(self._validators[name].iter_errors(arguments), None)
        if error is not None:
            raise ConditionalActionError(
                f"Invalid arguments for {name}: {error.message}"
            )

    def start(
        self, name: str, arguments: dict[str, Any], source: str | None
    ) -> ToolResult:
        """Submit one action while allowing the planner to keep reasoning."""
        self._validate(name, arguments)
        with self._job_lock:
            if self._job is not None or self._direct_calls or self.stopping.is_set():
                raise ConditionalActionError(
                    "Collect previous work before starting an action."
                )
            self._action_event(name, "queued")
            self._planning_open = True
            self._initial_result_ready = False
            self._conditional_plan = None
            job = self.jobs.submit(self._run_planned_action, name, arguments, source)
            self._job = job.job_id, name
        return ToolResult(data={"job_id": job.job_id, "status": "queued"})

    def plan(
        self, job_id: str, plan: ConditionalActionPlan, source: str | None
    ) -> ToolResult:
        """Attach a conditional plan and collect completed feedback."""
        for step in plan.on_success:
            self._validate(step.tool, step.arguments)
        with self._job_lock:
            if self._job is None or self._job[0] != job_id:
                raise ConditionalActionError("Unknown outstanding action job.")
            accepted = self._planning_open and not self.stopping.is_set()
            if accepted:
                if self._conditional_plan is not None:
                    raise ConditionalActionError(
                        "This action already has a conditional plan."
                    )
                self._conditional_plan = plan, source
                self._job_lock.notify_all()
        return self._collect_action(job_id, None, plan_attached=accepted)

    def status(self, job_id: str) -> ToolResult:
        """Read the job state without collecting the result."""
        with self._job_lock:
            job = self.jobs.get(job_id)
            waiting = (
                self._job is not None
                and self._job[0] == job_id
                and self._initial_result_ready
                and self._planning_open
            )
        if job is None:
            raise ConditionalActionError("Unknown action job.")
        return ToolResult(
            data={
                "job_id": job_id,
                "status": "awaiting_plan" if waiting else self._action_status(job),
            }
        )

    def wait(self, job_id: str, timeout_s: int) -> ToolResult:
        """Forfeit attaching a plan and wait for the action result."""
        if not 0 <= timeout_s <= 30:
            raise ConditionalActionError("timeout_s must be between 0 and 30.")
        with self._job_lock:
            if self._job is not None and self._job[0] == job_id:
                if self._conditional_plan is not None:
                    raise ConditionalActionError(
                        "The attached plan owns result collection."
                    )
                self._planning_open = False
                self._job_lock.notify_all()
        return self._collect_action(job_id, timeout_s)

    def cancel(self, job_id: str) -> ToolResult:
        """Cancel a queued action."""
        with self._job_lock:
            cancelled = (
                self._job is not None
                and self._job[0] == job_id
                and self.jobs.cancel(job_id)
            )
            if cancelled:
                self._planning_open = False
                self._action_event(self._job[1], "cancelled")
        return ToolResult(data={"job_id": job_id, "cancelled": cancelled})

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Dispatch MCP job controls and exclude normal tools while a job is live."""
        capture = current_tool_call.get()
        source = capture.tool_call_id if capture is not None else None
        try:
            if name.startswith("start_") and name[6:] in self._actions:
                return self.start(name[6:], arguments, source)
            if name == "plan_after_action":
                params = _PlanInput.model_validate(arguments)
                return self.plan(params.job_id, params.plan, source)
            if name == "wait_for_action":
                params = _WaitInput.model_validate(arguments)
                return self.wait(params.job_id, params.timeout_s)
            if name == "action_status":
                return self.status(_JobInput.model_validate(arguments).job_id)
            if name == "cancel_action":
                return self.cancel(_JobInput.model_validate(arguments).job_id)
            with self._job_lock:
                if self._job is not None:
                    raise ConditionalActionError(
                        "Collect the background action result before calling this tool."
                    )
                self._direct_calls += 1
            try:
                return self.toolkit.execute_tool(name, arguments)
            finally:
                with self._job_lock:
                    self._direct_calls -= 1
        except (ConditionalActionError, ValidationError) as exc:
            return ToolResult(data={"error": str(exc)})

    def _collect_action(
        self,
        job_id: str,
        timeout_s: int | None,
        *,
        plan_attached: bool | None = None,
    ) -> ToolResult:
        if self.jobs.get(job_id) is None:
            raise ConditionalActionError("Unknown action job.")
        job = self.jobs.wait(job_id, timeout_s)
        data = {"job_id": job_id, "status": self._action_status(job)}
        if plan_attached is not None:
            data["plan_attached"] = plan_attached
        images = []
        if job.status.terminal:
            with self._job_lock:
                if self._job is not None and self._job[0] == job_id:
                    self._job = None
            if job.result is not None:
                data["result"] = job.result.to_dict()
                images = job.result.images
            elif job.error is not None:
                data["error"] = f"{type(job.error).__name__}: {job.error}"
        return ToolResult(data=data, images=images)

    def _run_planned_action(
        self, name: str, arguments: dict[str, Any], source_id: str | None
    ) -> ToolResult:
        try:
            result = self._run_action(name, arguments, source_id)
        except BaseException:
            with self._job_lock:
                self._planning_open = False
                self._conditional_plan = None
            raise
        with self._job_lock:
            self._initial_result_ready = True
            if not self._branch_stopped(result):
                self._job_lock.wait_for(
                    lambda: (
                        not self._planning_open
                        or self._conditional_plan is not None
                        or self.stopping.is_set()
                    )
                )
            self._planning_open = False
            pending = self._conditional_plan
            self._conditional_plan = None
        if pending is None:
            return result
        plan, plan_source = pending
        if self._branch_stopped(result):
            result.data["conditional_plan"] = {"outcome": "stopped", "executed": []}
            return result
        selection = actions_for_result(plan, result.data)
        executed = []
        for step in selection.actions:
            if self.stopping.is_set():
                break
            result = self._run_action(step.tool, step.arguments, plan_source)
            executed.append(step.tool)
            if self._branch_stopped(result):
                break
            if step.proceed_if is not None and (
                evaluate_result_predicate(step.proceed_if, result.data)
                is not PredicateOutcome.MATCH
            ):
                break
        result.data["conditional_plan"] = {
            "outcome": selection.outcome.value,
            "executed": executed,
        }
        return result

    def _branch_stopped(self, result: ToolResult) -> bool:
        return (
            self.stopping.is_set()
            or result.is_error
            or result.execution_uncertain
            or bool(result.data.get("terminated"))
            or bool(result.data.get("truncated"))
        )

    def _action_event(self, name: str, status: str) -> None:
        self.dashboard_events.emit(
            TranscriptEvent(
                {"type": "background_action", "tool": name, "status": status}
            )
        )

    def _run_action(
        self, name: str, arguments: dict[str, Any], source_id: str | None
    ) -> ToolResult:
        self._action_event(name, "running")
        capture = None
        if self.capture_state is not None:
            state = self.capture_state
            capture = ToolCallCapture(
                state,
                state.register_tool_call(
                    planner_id=None,
                    name=name,
                    origin="program",
                    arguments=Payload("rpent.tool_args", arguments),
                    source_ids={"background_submission": source_id}
                    if source_id
                    else {},
                ),
            )
        try:
            with capture.bind() if capture is not None else nullcontext():
                result = self.toolkit.execute_tool(name, arguments)
        except Exception:
            self._action_event(name, "uncertain")
            if capture is not None and not capture.finished:
                capture.finish("failed", "Background execution raised an exception.")
            raise
        status = self._result_status(result)
        if capture is not None and not capture.finished:
            capture.finish("cancelled" if status == "cancelled" else "failed")
        self._action_event(name, status)
        return result

    @staticmethod
    def _result_status(result: ToolResult) -> str:
        if result.execution_uncertain:
            return "uncertain"
        if result.data.get("code") == "tool_cancelled":
            return "cancelled"
        return "failed" if result.is_error else "completed"

    def _action_status(self, job: BackgroundJob) -> str:
        if job.error is not None:
            return "uncertain"
        return (
            self._result_status(job.result)
            if job.result is not None
            else job.status.value
        )

    def cancel_active_and_wait(self) -> None:
        """Stop admitting tools before requesting physical cancellation."""
        with self._job_lock:
            self.stopping.set()
            self._job_lock.notify_all()
            job = self._job
            if job is not None:
                job_id, name = job
                if self.jobs.cancel(job_id):
                    self._action_event(name, "cancelled")
        try:
            self.toolkit.cancel_active_and_wait()
        finally:
            if job is not None:
                self.jobs.wait(job[0])

    def close(self) -> None:
        """Drain physical calls before releasing the background worker."""
        try:
            self.cancel_active_and_wait()
        finally:
            self.jobs.close()

    def resume_calls(self) -> None:
        """Resume Toolkit and background admission after interruption."""
        self.toolkit.resume_calls()
        self.stopping.clear()
