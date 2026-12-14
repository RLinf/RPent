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

"""Stateless-specific ``CodePolicyTools`` subclass for per-cell receipts and terminal gating."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from rpent.code_policy.toolkit import (
    OPERATOR_TOOLS,
    CodePolicyCallLimitError,
    CodePolicyTools,
)
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit


class StatelessCodePolicyTools(CodePolicyTools):
    """Extend ``CodePolicyTools`` with receipt capture, host observation, and terminal gating."""

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        output_dir: Path,
        timeout_s: float = 120.0,
        max_calls: int = 100,
        include_images: bool = True,
        exclude_tools: Iterable[str] = ("observe",),
    ) -> None:
        self._act_call_limit_reached = False
        self._cell_execution_uncertain = False
        self._cell_calls: list[dict[str, Any]] = []
        self._last_cell_calls: list[dict[str, Any]] = []
        self._last_cell_result: dict[str, Any] | None = None
        self._python_run_seq = 0
        super().__init__(
            toolkit,
            output_dir=output_dir,
            timeout_s=timeout_s,
            max_calls=max_calls,
            include_images=include_images,
            exclude_tools=exclude_tools,
        )

    def has_underlying_tool(self, name: str) -> bool:
        """Return whether the borrowed toolkit registers ``name``."""
        return any(item.name == name for item in self._toolkit.list_tools())

    def execute_host_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> ToolResult:
        """Invoke a host-only tool directly on the borrowed underlying toolkit."""
        return self._toolkit.execute_tool(name, dict(arguments or {}))

    @property
    def last_cell_calls(self) -> list[dict[str, Any]]:
        """Return the ordered ``robo.*`` call records from the latest cell."""
        return list(self._last_cell_calls)

    @property
    def last_cell_result(self) -> dict[str, Any] | None:
        """Return the raw execution metadata dictionary from the latest cell."""
        return (
            dict(self._last_cell_result) if self._last_cell_result is not None else None
        )

    @property
    def finish_result(self) -> dict[str, Any] | None:
        """Return the terminal ``_finish`` payload if the session has finished."""
        return dict(self._finish_result) if self._finish_result is not None else None

    @property
    def namespace_epoch(self) -> int:
        """Return how many times the worker namespace has been reset."""
        return self._session.namespace_epoch

    @property
    def timeout_s(self) -> float:
        """Return the per-cell wall-clock limit in seconds."""
        return self._timeout_s

    @property
    def max_calls(self) -> int:
        """Return the per-cell ``robo.*`` call limit."""
        return self._max_calls

    def _terminal_episode_status(self) -> Literal["terminated", "truncated"] | None:
        try:
            state = self.state
        except RuntimeError:
            return None
        latest = state.latest_record()
        if latest is None:
            return None
        if latest.terminated:
            return "terminated"
        if latest.truncated:
            return "truncated"
        return None

    def _run_python_cell(self, code: str) -> ToolResult:
        self._python_run_seq += 1
        self._act_call_limit_reached = False
        self._cell_execution_uncertain = False
        self._cell_calls = []
        self._last_cell_calls = []
        self._last_cell_result = None
        try:
            result = super()._run_python_cell(code)
        finally:
            self._last_cell_calls = list(self._cell_calls)
            if self._last_cell_raw is not None:
                self._last_cell_result = {
                    **self._last_cell_raw,
                    "act_call_limit_reached": self._act_call_limit_reached,
                }
        execution_uncertain = (
            self._cell_execution_uncertain or self._cancel_error is not None
        )
        return replace(result, execution_uncertain=execution_uncertain)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        run_before = self._python_run_seq
        result = super().execute_tool(name, input_dict)
        if name == "python" and self._python_run_seq == run_before:
            self._last_cell_calls = []
            self._last_cell_result = None
        return result

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return super()._dispatch(name, arguments)
        except CodePolicyCallLimitError:
            self._act_call_limit_reached = True
            raise

    def _execute_robot_call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        declaration = self._declarations[name]
        uncertain_on_error = (
            not declaration.readonly
            if declaration.uncertain_on_error is None
            else declaration.uncertain_on_error
        )
        terminal_status = (
            self._terminal_episode_status()
            if (
                not declaration.readonly
                and name != "finish"
                and name not in OPERATOR_TOOLS
            )
            else None
        )
        if terminal_status is not None:
            status_hint = "success" if terminal_status == "terminated" else "failure"
            return ToolResult(
                data={
                    "error": (
                        "Episode already ended; no further motion is allowed. "
                        f"Call finish with status={status_hint!r}."
                    ),
                    "terminated": terminal_status == "terminated",
                    "truncated": terminal_status == "truncated",
                },
                execution_uncertain=False,
            )
        try:
            result = super()._execute_robot_call(name, arguments)
        except Exception:
            if uncertain_on_error:
                self._cell_execution_uncertain = True
            raise
        if result.execution_uncertain:
            self._cell_execution_uncertain = True
        return result

    def _append_call_log(self, entry: dict[str, Any]) -> None:
        self._cell_calls.append(dict(entry))
        super()._append_call_log(entry)
