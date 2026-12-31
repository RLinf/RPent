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

"""Planner tools that run one-shot Python cells borrowing an existing robot toolkit."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Collection, Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any

from rpent.code_policy.runtime import (
    TERMINATE_CELL,
    CellCallLimitError,
    CellOutcome,
    CellResult,
    CellRunner,
)
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import Payload
from rpent.session.env_capture import ToolCallCapture, current_tool_call
from rpent.tools.base import (
    FINISH_TOOLS,
    Tool,
    ToolResult,
    ToolValidationError,
    finish_payload,
    tool,
)
from rpent.tools.media import (
    MAX_IMAGE_BYTES,
    MAX_IMAGES,
    CameraMetadata,
    ImageDeliveryPolicy,
    _delivered_indices,
    _select_image_indices,
    reconcile_selected_image_data,
    validate_image_delivery,
)
from rpent.tools.protocol import BatchScopeProvider
from rpent.tools.toolkit import (
    ToolCancelled,
    Toolkit,
    ToolLimitExceeded,
    current_tool_operation,
)
from rpent.utils.logging import get_logger
from rpent.utils.teardown import merge_interrupt

logger = get_logger("code_policy.toolkit")

MEMORY_TOOLS = frozenset({"read_text_file", "write_text_file", "list_dir"})
# Operator requests wait for a person, which can outlast a cell's time limit.
OPERATOR_TOOLS = frozenset({"request_scene_reset", "request_operator_verdict"})
FINISHED_ERROR = "Task already finished; no further python cells allowed"
FINISHED_TOOL_ERROR = "Task already finished; no further tool calls allowed"
_FINISHED_LOCK_CODE = "already_finished"


def _is_interrupted_result(result: ToolResult) -> bool:
    return (
        bool(result.data.get("interrupted"))
        or result.data.get("code") == "tool_cancelled"
    )


@dataclass
class _CellRun:
    calls: list[dict[str, Any]] = field(default_factory=list)
    images: tuple[tuple[bytes, CameraMetadata], ...] = ()
    last_result: dict[str, Any] | None = None
    verdict: dict[str, Any] | None = None


class CodePolicyTools(Toolkit):
    """Expose code execution without taking ownership of the robot toolkit.

    Python cells and operator requests are serialized at this boundary. Robot
    calls acquire only the underlying toolkit's scheduler, so each primitive
    retains its own validation, observation capture and cancellation semantics.
    All mutable control-plane state is protected by ``self._scheduler.condition``.
    """

    _capture_observations = False

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        output_dir: Path | None = None,
        timeout_s: float = 120.0,
        max_calls: int = 100,
        include_images: bool = True,
        image_delivery: ImageDeliveryPolicy | None = None,
        exclude_tools: Collection[str] = (),
        include_operator_tools: bool = True,
        passthrough_tools: Collection[str] = (),
        latch_finish: bool = False,
        python_tool_description: str | None = None,
        python_tool_schema: Mapping[str, Any] | None = None,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("code timeout must be finite and positive")
        if type(max_calls) is not int or max_calls <= 0:
            raise ValueError("code call budget must be a positive integer")
        if image_delivery is not None:
            resolved_delivery = validate_image_delivery(image_delivery)
            if not include_images and resolved_delivery != "none":
                raise ValueError(
                    "Cannot combine include_images=False with "
                    f"image_delivery={resolved_delivery!r}"
                )
        else:
            resolved_delivery = toolkit.image_delivery if include_images else "none"

        excluded = MEMORY_TOOLS | frozenset(exclude_tools)
        declarations = {
            item.name: item
            for item in toolkit.list_tools()
            if item.name not in excluded
        }
        if "python" in declarations:
            raise ValueError("Robot tools conflict with the code-policy API")
        requested_passthrough = tuple(dict.fromkeys(passthrough_tools))
        unknown_passthrough = [
            name for name in requested_passthrough if name not in declarations
        ]
        if unknown_passthrough:
            raise ValueError(
                f"Unknown passthrough tool(s): {unknown_passthrough}; "
                f"available: {sorted(declarations)}"
            )
        forbidden_passthrough = [
            name
            for name in requested_passthrough
            if name in FINISH_TOOLS or name in OPERATOR_TOOLS
        ]
        if forbidden_passthrough:
            raise ValueError(
                f"Cannot expose finish or operator tool(s) as passthrough: "
                f"{forbidden_passthrough}"
            )

        # Freeze the underlying toolkit only after all arguments validate cleanly.
        toolkit.freeze()
        self._toolkit = toolkit
        self._declarations = declarations
        self._include_operator_tools = bool(include_operator_tools)
        self._passthrough_tool_names: frozenset[str] = frozenset(requested_passthrough)
        self._latch_finish = bool(latch_finish)
        self._timeout_s = timeout_s
        self._max_calls = max_calls
        self._output_dir: Path | None = (
            Path(output_dir) / "code_policy" if output_dir is not None else None
        )
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
        # Cross-cell mutable state (guarded by self._scheduler.condition).
        self._memo: dict[str, Any] = {}
        self._finish_result: dict[str, Any] | None = None
        self._execution_uncertain: bool = False
        self._paused_underlying: bool = False
        self._draining_underlying: int = 0
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=toolkit.optional_state,
            memory=None,
            image_delivery=resolved_delivery,
        )
        if python_tool_schema is not None or python_tool_description is not None:
            self.add_tool(
                self.python.wrap(
                    input_schema=python_tool_schema,
                    description=python_tool_description,
                ),
                replace=True,
            )
        self._runner = CellRunner(
            tools=[item.name for item in self.robot_tools()],
            workspace=self._output_dir,
        )

    def _register_common_tools(self) -> None:
        self.add_tool(self.python)
        if self._include_operator_tools:
            for declaration in self._declarations.values():
                if declaration.name in OPERATOR_TOOLS:
                    self.add_tool(
                        declaration.wrap(
                            exclusive=True,
                            lock_group="robot",
                            observation_mode="none",
                        )
                    )
        for name in self._passthrough_tool_names:
            self.add_tool(self._declarations[name])

    def robot_tools(self) -> tuple[Tool, ...]:
        """Return the original declarations available through the Python proxy."""
        return tuple(
            item
            for item in self._declarations.values()
            if item.name not in OPERATOR_TOOLS
        )

    def has_readonly_underlying_tool(self, name: str) -> bool:
        """Return whether ``name`` is registered on the robot toolkit as readonly."""
        declaration = self._toolkit.get_tool(name)
        return declaration is not None and declaration.readonly

    def execute_host_tool(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        """Execute a readonly host-side tool on the underlying toolkit without exposing it to the planner."""
        declaration = self._toolkit.get_tool(name)
        if declaration is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        if not declaration.readonly:
            raise ValueError(
                f"execute_host_tool only permits readonly tools, got {name!r}"
            )
        return self._run_delegated_tool(
            name,
            dict(arguments),
            readonly=True,
            exclusive=declaration.exclusive,
            lock_group=declaration.lock_group,
            count_tool_call=False,
            mark_uncertain_on_exception=False,
            apply_image_delivery=True,
        )

    def initial_observation(self) -> ToolResult | None:
        """Delegate step-0 rollout observation to the borrowed toolkit under this delivery policy."""
        with self._toolkit._override_image_delivery(self._image_delivery):
            obs = self._toolkit.initial_observation()
        if obs is None:
            return None
        if obs.images:
            obs = self._apply_image_delivery(obs, policy=self._image_delivery)
        return self._validate_json_result(obs)

    def episode_status(self) -> dict[str, Any] | None:
        """Delegate native episode status to the borrowed toolkit."""
        return self._toolkit.episode_status()

    def solved(self) -> bool:
        """Delegate native task completion status to the borrowed toolkit."""
        return self._toolkit.solved()

    def _read_observation_tool(self) -> tuple[str, ToolResult] | None:
        """Borrow the robot's reader outside the cell and its call budget."""
        name = self._toolkit.observation_tool()
        if not name:
            return None
        declaration = self._toolkit.get_tool(name)
        return (
            name,
            self._run_delegated_tool(
                name,
                {},
                readonly=declaration.readonly if declaration is not None else True,
                exclusive=declaration.exclusive if declaration is not None else None,
                lock_group=(
                    declaration.lock_group if declaration is not None else "robot"
                ),
                count_tool_call=False,
                mark_uncertain_on_exception=False,
                apply_image_delivery=False,
            ),
        )

    @property
    def finish_result(self) -> dict[str, Any] | None:
        """Return the latched terminal finish verdict, if any."""
        with self._scheduler.condition:
            return (
                dict(self._finish_result) if self._finish_result is not None else None
            )

    @property
    def memo(self) -> dict[str, Any]:
        """Return a deep copy of the committed cross-cell memo state."""
        with self._scheduler.condition:
            return deepcopy(self._memo)

    @property
    def execution_limits(self) -> dict[str, Any]:
        """Return per-cell execution limits."""
        return {
            "timeout_s": float(self._timeout_s),
            "max_act_calls": self._max_calls,
        }

    @property
    def execution_uncertain(self) -> bool:
        """Return whether a non-readonly robot call failed or was interrupted."""
        with self._scheduler.condition:
            return self._execution_uncertain

    def _on_cell_started(self) -> None:
        """Hook invoked at the start of each Python cell."""

    def _on_cell_completed(
        self,
        code: str,
        cell_result: CellResult,
        calls: tuple[dict[str, Any], ...],
        verdict: dict[str, Any] | None,
    ) -> None:
        """Hook invoked after persisting a Python cell result."""

    def _on_cell_exception(
        self,
        code: str,
        cell_before: int,
        calls: tuple[dict[str, Any], ...],
        exc: Exception,
    ) -> None:
        """Hook invoked when executing a Python cell raises an unexpected exception."""

    @tool(observation_mode="none", uncertain_on_error=False)
    def python(self, code: str) -> ToolResult:
        """Execute a one-shot Python cell with the robot API `robo` and transactional JSON `memo`.

        Args:
            code: Python source. Prefer bounded loops with explicit feedback checks.
        """
        operation = current_tool_operation()
        register_cancel = operation.on_cancel if operation is not None else None
        is_cancelled = operation.cancel_event.is_set if operation is not None else None
        run = _CellRun()
        cell_before = self._runner.cell
        self._on_cell_started()
        try:
            with self._scheduler.condition:
                memo_in = deepcopy(self._memo)
            cell_result = self._runner.execute(
                code,
                dispatch=lambda name, arguments: self._dispatch(run, name, arguments),
                memo=memo_in,
                timeout_s=self._timeout_s,
                max_calls=self._max_calls,
                register_cancel=register_cancel,
                is_cancelled=is_cancelled,
            )
            with self._scheduler.condition:
                verdict = run.verdict
                if verdict is not None:
                    self._finish_result = verdict
                if cell_result.outcome is CellOutcome.COMPLETED and isinstance(
                    cell_result.memo, dict
                ):
                    self._memo = deepcopy(cell_result.memo)
                committed_memo = deepcopy(self._memo)
                calls_snapshot = tuple(run.calls)
                last_result = run.last_result
                images = run.images

            payload = cell_result.to_dict()
            payload.update(
                memo=committed_memo,
                primitive_call_count=len(calls_snapshot),
                last_tool_result=last_result,
                finished=verdict is not None,
            )
            if cell_result.cell_id > 0 and self._output_dir is not None:
                result_path = self._output_dir / f"cell_{cell_result.cell_id:06d}.json"
                result_path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False, default=str)
                    + "\n",
                    encoding="utf-8",
                )
            self._on_cell_completed(code, cell_result, calls_snapshot, verdict)
            if verdict is not None:
                # Planners end on the finish payload; later cells are rejected.
                self._scheduler.cancel(close=True)
                payload = verdict
            return ToolResult.from_images(payload, images)
        except Exception as exc:
            calls_snapshot = tuple(run.calls)
            if self._runner.cell > cell_before or calls_snapshot:
                with self._scheduler.condition:
                    self._execution_uncertain = True
            self._on_cell_exception(code, cell_before, calls_snapshot, exc)
            raise

    def execute_readonly_batch(
        self, calls: Sequence[tuple[str, dict[str, Any]]]
    ) -> list[ToolResult]:
        """Execute batched readonly calls in positional order, delegating passthrough tools safely."""
        if not calls:
            return []
        results: list[ToolResult | None] = [None] * len(calls)
        valid_entries: list[
            tuple[int, bool, Tool, str, dict[str, Any], dict[str, Any]]
        ] = []
        with self._scheduler.condition:
            tools_snapshot = dict(self._tools)
            batch_providers = [
                (provider, dict(self._provider_tool_names.get(id(provider), {})))
                for provider in self._providers
                if isinstance(provider, BatchScopeProvider)
            ]
        for index, (name, input_dict) in enumerate(calls):
            declaration = tools_snapshot.get(name)
            if declaration is None:
                results[index] = ToolResult(data={"error": f"unknown tool: {name}"})
                continue
            if not declaration.parallel_batchable:
                results[index] = ToolResult(
                    data={
                        "error": (
                            f"tool {name!r} is not marked parallel_batchable=True "
                            "and cannot run in a readonly batch"
                        )
                    }
                )
                continue
            try:
                kwargs = declaration.validated_kwargs(input_dict)
            except ToolValidationError as exc:
                err_result = exc.to_result()
                if declaration.action_contract is not None:
                    err_result.data.setdefault(
                        "action_contract", declaration.action_contract
                    )
                results[index] = err_result
                continue
            is_passthrough = name in self._passthrough_tool_names
            valid_entries.append(
                (index, is_passthrough, declaration, name, input_dict, kwargs)
            )
        if not valid_entries:
            return [result for result in results if result is not None]

        if self._latch_finish:
            with self._scheduler.condition:
                already_finished = self._finish_result is not None
            if already_finished:
                for index, _, declaration, *_ in valid_entries:
                    finished_data: dict[str, Any] = {
                        "error": FINISHED_TOOL_ERROR,
                        "code": _FINISHED_LOCK_CODE,
                    }
                    if declaration.action_contract is not None:
                        finished_data["action_contract"] = declaration.action_contract
                    results[index] = ToolResult(data=finished_data)
                return [result for result in results if result is not None]

        try:
            for (is_passthrough, lock_group), run_iter in groupby(
                valid_entries, key=lambda item: (item[1], item[2].lock_group)
            ):
                group_entries = list(run_iter)
                with self.readonly_batch_operation(
                    len(group_entries), lock_group=lock_group
                ) as admitted:
                    if admitted > 0:
                        admitted_entries = group_entries[:admitted]
                        if is_passthrough:
                            with self._toolkit._override_image_delivery(
                                self._image_delivery
                            ):
                                delegated = self._toolkit.execute_readonly_batch(
                                    [
                                        (name, input_dict)
                                        for _, _, _, name, input_dict, _ in admitted_entries
                                    ]
                                )
                            for (index, _, _, _, _, _), result in zip(
                                admitted_entries, delegated, strict=True
                            ):
                                if result.execution_uncertain:
                                    with self._scheduler.condition:
                                        self._execution_uncertain = True
                                results[index] = (
                                    self._apply_image_delivery(
                                        result, policy=self._image_delivery
                                    )
                                    if result.images
                                    else result
                                )
                        else:
                            try:
                                with ExitStack() as stack:
                                    for provider, name_map in batch_providers:
                                        provider_calls = [
                                            (name_map[name], kwargs)
                                            for _, _, _, name, _, kwargs in admitted_entries
                                            if name in name_map
                                        ]
                                        if provider_calls:
                                            stack.enter_context(
                                                provider.readonly_batch_scope(
                                                    provider_calls
                                                )
                                            )
                                    for (
                                        index,
                                        _,
                                        declaration,
                                        name,
                                        input_dict,
                                        kwargs,
                                    ) in admitted_entries:
                                        native, _ = self._invoke_handler(
                                            declaration, name, input_dict, kwargs
                                        )
                                        if declaration.action_contract is not None:
                                            native.data.setdefault(
                                                "action_contract",
                                                declaration.action_contract,
                                            )
                                        if native.images:
                                            native = self._apply_image_delivery(
                                                native, policy=self._image_delivery
                                            )
                                        results[index] = self._validate_json_result(
                                            native,
                                            action_contract=declaration.action_contract,
                                        )
                            except ToolCancelled:
                                raise
                            except Exception as exc:
                                logger.exception("Batch scope provider failed")
                                import traceback

                                tb = traceback.format_exc()
                                for index, _, declaration, *_ in admitted_entries:
                                    if results[index] is None:
                                        err_data: dict[str, Any] = {
                                            "error": str(exc),
                                            "traceback": tb,
                                        }
                                        if declaration.action_contract is not None:
                                            err_data["action_contract"] = (
                                                declaration.action_contract
                                            )
                                        results[index] = ToolResult(data=err_data)
                    for index, _, declaration, *_ in group_entries[admitted:]:
                        limit_data: dict[str, Any] = {
                            "error": "RPent tool-call budget exhausted.",
                            "code": "tool_limit",
                        }
                        if declaration.action_contract is not None:
                            limit_data["action_contract"] = declaration.action_contract
                        results[index] = ToolResult(data=limit_data)
        except ToolCancelled as exc:
            for index, _, declaration, *_ in valid_entries:
                if results[index] is None:
                    cancel_data: dict[str, Any] = {
                        "error": str(exc),
                        "code": "tool_cancelled",
                        "interrupted": True,
                    }
                    if declaration.action_contract is not None:
                        cancel_data["action_contract"] = declaration.action_contract
                    results[index] = ToolResult(data=cancel_data)
        return [result for result in results if result is not None]

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Use Toolkit dispatch for python, finish latching, and operator tools."""
        if name == "python" and self._latch_finish:
            python_tool = self.get_tool("python")
            if python_tool is not None:
                try:
                    python_tool.validated_kwargs(input_dict)
                except ToolValidationError:
                    return super().execute_tool(name, input_dict)
            with self._scheduler.condition:
                if self._finish_result is not None:
                    return ToolResult(
                        data={"error": FINISHED_ERROR, "code": _FINISHED_LOCK_CODE}
                    )
        if name in OPERATOR_TOOLS and self.get_tool(name) is not None:
            return self._run_operator_tool(name, input_dict)
        if name in self._passthrough_tool_names and self.get_tool(name) is not None:
            return self._run_passthrough_tool(name, input_dict)
        # Python cells already filter images inside _dispatch() honoring observation_mode="full".
        result = self._execute_tool(
            name,
            input_dict,
            count_tool_call=True,
            apply_image_delivery=(name != "python"),
        )
        if name == "python" and result.execution_uncertain:
            with self._scheduler.condition:
                self._execution_uncertain = True
        return result

    def _run_delegated_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        readonly: bool,
        count_tool_call: bool,
        mark_uncertain_on_exception: bool,
        exclusive: bool | None = None,
        lock_group: str | None = "robot",
        apply_image_delivery: bool = True,
        use_public_dispatch: bool = False,
    ) -> ToolResult:
        declaration = self._toolkit.get_tool(name)
        action_contract = (
            declaration.action_contract if declaration is not None else None
        )
        try:
            with self.tool_operation(
                readonly=readonly,
                exclusive=exclusive,
                lock_group=lock_group,
                count_tool_call=count_tool_call,
            ):
                self.raise_if_cancelled()
                if use_public_dispatch:
                    policy_override: ImageDeliveryPolicy = (
                        self._image_delivery if apply_image_delivery else "all"
                    )
                    with self._toolkit._override_image_delivery(policy_override):
                        result = self._toolkit.execute_tool(name, arguments)
                else:
                    with self._toolkit._override_image_delivery(self._image_delivery):
                        result = self._toolkit._execute_tool(
                            name,
                            arguments,
                            count_tool_call=count_tool_call,
                            apply_image_delivery=apply_image_delivery,
                        )
        except ToolLimitExceeded as exc:
            limit_data: dict[str, Any] = {"error": str(exc), "code": "tool_limit"}
            if action_contract is not None:
                limit_data["action_contract"] = action_contract
            return ToolResult(data=limit_data)
        except ToolCancelled as exc:
            cancel_data: dict[str, Any] = {
                "error": str(exc),
                "code": "tool_cancelled",
                "interrupted": True,
            }
            if action_contract is not None:
                cancel_data["action_contract"] = action_contract
            return ToolResult(data=cancel_data)
        except Exception:
            if mark_uncertain_on_exception:
                with self._scheduler.condition:
                    self._execution_uncertain = True
            raise
        if result.execution_uncertain:
            with self._scheduler.condition:
                self._execution_uncertain = True
        if not apply_image_delivery or not result.images:
            return result
        delivery_policy: ImageDeliveryPolicy = (
            "none"
            if self._image_delivery == "none"
            else (
                "all"
                if declaration is not None and declaration.observation_mode == "full"
                else self._image_delivery
            )
        )
        return self._apply_image_delivery(result, policy=delivery_policy)

    def _run_passthrough_tool(
        self,
        name: str,
        input_dict: dict[str, Any],
    ) -> ToolResult:
        declaration = self.get_tool(name)
        if declaration is None:
            return ToolResult(data={"error": f"unknown tool: {name}"})
        try:
            declaration.validated_kwargs(input_dict)
        except ToolValidationError as exc:
            err_result = exc.to_result()
            if declaration.action_contract is not None:
                err_result.data.setdefault(
                    "action_contract", declaration.action_contract
                )
            return err_result
        if self._latch_finish:
            with self._scheduler.condition:
                if self._finish_result is not None:
                    finished_data: dict[str, Any] = {
                        "error": FINISHED_TOOL_ERROR,
                        "code": _FINISHED_LOCK_CODE,
                    }
                    if declaration.action_contract is not None:
                        finished_data["action_contract"] = declaration.action_contract
                    return ToolResult(data=finished_data)
        return self._run_delegated_tool(
            name,
            input_dict,
            readonly=declaration.readonly,
            exclusive=declaration.exclusive,
            lock_group=declaration.lock_group,
            count_tool_call=True,
            mark_uncertain_on_exception=declaration.may_have_side_effects_on_error,
            use_public_dispatch=True,
        )

    def _run_operator_tool(
        self,
        name: str,
        input_dict: dict[str, Any],
    ) -> ToolResult:
        declaration = self.get_tool(name)
        valid_args = True
        if declaration is not None:
            try:
                declaration.validated_kwargs(input_dict)
            except ToolValidationError:
                valid_args = False
        return self._run_delegated_tool(
            name,
            input_dict,
            readonly=False,
            exclusive=True,
            lock_group="robot",
            count_tool_call=valid_args,
            mark_uncertain_on_exception=(
                declaration is None or declaration.may_have_side_effects_on_error
            ),
            use_public_dispatch=True,
        )

    def _dispatch(self, run: _CellRun, name: str, arguments: dict[str, Any]) -> Any:
        with self._scheduler.condition:
            if self._scheduler.paused or self._scheduler.closed:
                raise ToolCancelled("Code-policy execution was cancelled")
        if len(run.calls) >= self._max_calls:
            raise CellCallLimitError("Primitive call budget exhausted for this cell")
        declaration = self._declarations[name]
        # Only an exclusive robot-domain action invalidates prior camera observations.
        if declaration.lock_group == "robot" and declaration.exclusive:
            run.images = ()
        call_index = len(run.calls) + 1
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "cell": self._runner.cell,
            "call": call_index,
            "tool": name,
            "arguments": arguments,
        }
        try:
            result = self._execute_robot_call(name, arguments)
            raw_result_dict = result.to_dict()
            model_result_dict = raw_result_dict
            if result.images:
                pairs = list(result.iter_images())
                metadata = [meta for _, meta in pairs]
                policy: ImageDeliveryPolicy = (
                    "none"
                    if self._image_delivery == "none"
                    else (
                        "all"
                        if declaration.observation_mode == "full"
                        else self._image_delivery
                    )
                )
                policy_indices = _delivered_indices(metadata, policy)
                policy_pairs = [pairs[idx] for idx in policy_indices]
                selected_rel = _select_image_indices(
                    policy_pairs,
                    max_images=MAX_IMAGES,
                    max_total_image_bytes=MAX_IMAGE_BYTES,
                    prefix_only=True,
                )
                kept_indices = [policy_indices[rel] for rel in selected_rel]
                # Keep full camera metadata for Python cell code & logs; filter
                # only the model-facing last_tool_result to match delivered images.
                model_result_dict = reconcile_selected_image_data(
                    raw_result_dict, metadata, kept_indices
                )
                if kept_indices:
                    run.images = tuple(pairs[idx] for idx in kept_indices)
            entry["result"] = raw_result_dict
            run.last_result = model_result_dict
            verdict = finish_payload(name, result.data, is_error=result.is_error)
            if verdict is not None:
                run.verdict = verdict
                with self._scheduler.condition:
                    self._finish_result = verdict
                return TERMINATE_CELL
            if _is_interrupted_result(result):
                self._scheduler.cancel()
                raise ToolCancelled(
                    str(result.data.get("error") or "tool operation interrupted")
                )
            return raw_result_dict
        except BaseException as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_s"] = time.perf_counter() - started
            run.calls.append(entry)
            if self._output_dir is not None:
                with (self._output_dir / "calls.jsonl").open(
                    "a", encoding="utf-8"
                ) as file:
                    file.write(
                        json.dumps(entry, ensure_ascii=False, default=str) + "\n"
                    )

    def _execute_robot_call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        declaration = self._declarations.get(name) or self._toolkit.get_tool(name)
        uncertain_on_error = (
            declaration is None or declaration.may_have_side_effects_on_error
        )
        try:
            result = self._run_captured_robot_call(name, arguments)
        except BaseException:
            if uncertain_on_error:
                with self._scheduler.condition:
                    self._execution_uncertain = True
            raise
        if result.execution_uncertain or (
            uncertain_on_error and _is_interrupted_result(result)
        ):
            with self._scheduler.condition:
                self._execution_uncertain = True
        return result

    def _run_captured_robot_call(
        self, name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        parent = current_tool_call.get()
        if parent is None:
            with self._toolkit._override_image_delivery("all"):
                return self._toolkit.execute_tool(name, arguments)

        state = parent.state
        child = ToolCallCapture(
            state,
            state.register_tool_call(
                planner_id=None,
                name=name,
                origin="program",
                arguments=Payload(
                    "rpent.tool_args", arguments, completeness="complete"
                ),
                source_ids={"rpent.parent_tool_call_id": parent.tool_call_id},
            ),
        )
        with child.bind():
            try:
                with self._toolkit._override_image_delivery("all"):
                    result = self._toolkit.execute_tool(name, arguments)
            except BaseException as exc:
                if not child.finished:
                    child.finish("failed", f"{type(exc).__name__}: {exc}")
                raise
            if not child.finished:
                child.finish("not_executed", str(result.data.get("error", "")))
            state.update_tool_call(
                child.tool_call_id,
                feedback=Payload(
                    "rpent.tool_result", result.to_dict(), completeness="complete"
                ),
            )
            return result

    def cancel_active_and_wait(self) -> None:
        """Pause admission, cancel Python and underlying robot calls, and wait."""
        with self._scheduler.condition:
            already_finished = (
                self._finish_result is not None
                and not self._scheduler.active
                and not self._scheduler.pending
            )
            if not already_finished:
                self._paused_underlying = True
                self._draining_underlying += 1
        if already_finished:
            self._scheduler.cancel()
            return
        calls: list[Any] = []
        try:
            calls = self._scheduler.cancel()
            self._toolkit.cancel_active_and_wait()
        except BaseException:
            with self._scheduler.condition:
                self._execution_uncertain = True
            raise
        finally:
            try:
                self._scheduler.wait(calls)
            finally:
                with self._scheduler.condition:
                    self._draining_underlying -= 1
                    self._scheduler.condition.notify_all()

    def resume_calls(self) -> None:
        """Wait for active calls, resume underlying if paused by us, then reopen admission."""
        self.wait_for_calls()
        with self._scheduler.condition:
            self._scheduler.condition.wait_for(lambda: self._draining_underlying == 0)
            if self._scheduler.closed:
                return
            should_resume_underlying = self._paused_underlying
        if should_resume_underlying:
            self._toolkit.resume_calls()
            with self._scheduler.condition:
                self._paused_underlying = False
        super().resume_calls()

    def stop_calls(self) -> None:
        """Permanently stop admission, drain active calls, and restore underlying."""
        calls = self._scheduler.cancel(close=True)
        need_drain = bool(calls)
        with self._scheduler.condition:
            if need_drain:
                self._paused_underlying = True
                self._draining_underlying += 1
            need_resume = self._paused_underlying or need_drain
        primary_exc: BaseException | None = None
        if need_drain:
            try:
                self._toolkit.cancel_active_and_wait()
            except BaseException as exc:
                primary_exc = exc
                with self._scheduler.condition:
                    self._execution_uncertain = True
            finally:
                try:
                    self._scheduler.wait(calls)
                except BaseException as exc:
                    primary_exc = merge_interrupt(primary_exc, exc)
                finally:
                    with self._scheduler.condition:
                        self._draining_underlying -= 1
                        self._scheduler.condition.notify_all()
        try:
            for _ in range(2):
                with self._scheduler.condition:
                    self._scheduler.condition.wait_for(
                        lambda: self._draining_underlying == 0
                    )
                    if not (need_resume or self._paused_underlying):
                        break
                    need_resume = False
                    self._paused_underlying = False
                try:
                    self._toolkit.resume_calls()
                except Exception:
                    with self._scheduler.condition:
                        self._paused_underlying = True
                    logger.warning(
                        "Underlying toolkit resume_calls() raised during CodePolicyTools.stop_calls()",
                        exc_info=True,
                    )
                    break
                except BaseException as exc:
                    with self._scheduler.condition:
                        self._paused_underlying = True
                    primary_exc = merge_interrupt(primary_exc, exc)
                    break
        except BaseException as exc:
            primary_exc = merge_interrupt(primary_exc, exc)
        if primary_exc is not None:
            raise primary_exc
