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

"""Contracts for rpent.tools.batch validation, execution dispatch, and episode status."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner import rollout as rollout_pkg
from rpent.planner.rollout import validation as rollout_validation
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.batch import (
    DEFAULT_MAX_PARALLEL_READ_CALLS,
    EpisodeFault,
    EpisodeOutcome,
    ToolGuard,
    inspect_episode_status,
    validate_schema,
    validate_tool_calls_batch,
)


class _BatchToolkit(Toolkit):
    _capture_observations = False

    def __init__(self, *, status: Mapping[str, Any] | None = None) -> None:
        self._status = status
        self.events: list[tuple[str, Any]] = []
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            memory=None,
            include_common_tools=False,
        )
        self.add_tools((self.peek, self.inspect_only, self.act))

    @tool(readonly=True, parallel_batchable=True)
    def peek(self, target: str) -> ToolResult:
        """Read-only batchable inspection."""
        self.events.append(("peek", target))
        return ToolResult(data={"target": target})

    @tool(readonly=True)
    def inspect_only(self, key: str) -> ToolResult:
        """Read-only non-batchable inspection."""
        self.events.append(("inspect_only", key))
        return ToolResult(data={"key": key})

    @tool
    def act(self, step: int) -> ToolResult:
        """Exclusive action."""
        self.events.append(("act", step))
        return ToolResult(data={"step": step})

    def episode_status(self) -> Mapping[str, Any] | None:
        return self._status


def test_rpent_tools_batch_import_stays_lightweight() -> None:
    code = (
        "import json, sys; "
        "import rpent.tools.batch; "
        "loaded = sorted(m for m in ("
        "'rpent.tools.toolkit', 'rpent.dashboard', 'rpent.session', "
        "'openai', 'pydantic_ai', 'numpy', 'PIL'"
        ") if m in sys.modules); "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert json.loads(proc.stdout) == []


def test_rollout_reexports_rpent_tools_batch_identically() -> None:
    assert (
        rollout_validation.DEFAULT_MAX_PARALLEL_READ_CALLS
        == DEFAULT_MAX_PARALLEL_READ_CALLS
    )
    assert rollout_validation.ToolGuard is ToolGuard
    assert rollout_validation.validate_schema is validate_schema
    assert rollout_validation.validate_tool_calls_batch is validate_tool_calls_batch
    assert rollout_pkg.ToolGuard is ToolGuard
    assert rollout_pkg.validate_tool_calls_batch is validate_tool_calls_batch


def test_toolkit_execute_batch_dispatches_single_and_readonly_batches() -> None:
    kit = _BatchToolkit()
    try:
        assert kit.execute_batch([]) == []

        single = kit.execute_batch([("act", {"step": 1})])
        assert len(single) == 1 and single[0].data == {"step": 1}

        single_ro = kit.execute_batch([("inspect_only", {"key": "k"})])
        assert len(single_ro) == 1 and single_ro[0].data == {"key": "k"}

        batched = kit.execute_batch(
            [("peek", {"target": "a"}), ("peek", {"target": "b"})]
        )
        assert [r.data for r in batched] == [{"target": "a"}, {"target": "b"}]

        # Multi-call batches enforce parallel_batchable via execute_readonly_batch.
        rejected = kit.execute_batch(
            [("peek", {"target": "c"}), ("inspect_only", {"key": "x"})]
        )
        assert rejected[0].data == {"target": "c"}
        assert (
            rejected[1].is_error and "parallel_batchable" in rejected[1].data["error"]
        )
    finally:
        kit.close()


def test_validate_tool_calls_batch_rejects_empty_names_and_enforces_guard() -> None:
    kit = _BatchToolkit()
    try:
        validators = {
            t.name: Draft202012Validator(t.input_schema) for t in kit.list_tools()
        }
        strict = {t.name: t.validated_kwargs for t in kit.list_tools()}

        class _Guard:
            def on_opening(
                self,
                initial_observation_text: str,
                initial_image_cameras: Sequence[str],
                validators: Mapping[str, Draft202012Validator],
                readonly_tools: tuple[str, ...],
                *,
                max_parallel_read_calls: int,
            ) -> None:
                del initial_observation_text, initial_image_cameras
                del validators, readonly_tools, max_parallel_read_calls

            def validate_call(
                self,
                name: str,
                arguments: dict[str, Any],
                *,
                is_readonly: bool,
                batch_size: int,
            ) -> tuple[str, str] | None:
                if is_readonly and batch_size == 2 and arguments.get("target") == "bad":
                    return "tool_guard_rejected", "Blocked by guard."
                return None

            def on_tool_result(
                self, tool_name: str, text: str, *, is_readonly: bool
            ) -> None:
                del tool_name, text, is_readonly

        err, msg, parsed = validate_tool_calls_batch(
            [
                {"name": "peek", "arguments": '{"target": "ok"}'},
                {"name": "peek", "arguments": {"target": "bad"}},
            ],
            validators,
            readonly_tools=kit.parallel_readonly_tools,
            max_parallel_read_calls=2,
            tool_guard=_Guard(),
            strict_validators=strict,
        )
        assert err == "tool_guard_rejected"
        assert msg == "Blocked by guard."
        assert parsed is None

        err, _, parsed = validate_tool_calls_batch(
            [{"name": "act", "arguments": {"step": True}}],
            validators,
            strict_validators=strict,
        )
        assert err == "tool_arguments" and parsed is None
    finally:
        kit.close()


@pytest.mark.parametrize(
    ("status", "results", "init", "expected"),
    [
        (None, (), False, EpisodeOutcome()),
        ({"done": False}, (), False, EpisodeOutcome()),
        (
            {"infrastructure_error": {"execution_uncertain": True}},
            (),
            True,
            EpisodeOutcome(
                fault=EpisodeFault(
                    reason="execution_state_unknown",
                    detail="Simulator initialization failed.",
                    discard_scene=True,
                )
            ),
        ),
        (
            {"infrastructure_error": {"execution_uncertain": False}},
            (),
            False,
            EpisodeOutcome(
                fault=EpisodeFault(
                    reason="tool_infrastructure",
                    detail="Simulator or perception failed. Discard this episode.",
                    discard_scene=True,
                )
            ),
        ),
        (
            {"done": False},
            (ToolResult(data={"error": "timeout"}, execution_uncertain=True),),
            False,
            EpisodeOutcome(
                fault=EpisodeFault(
                    reason="execution_state_unknown",
                    detail="Native action outcome unknown. Discard this episode.",
                    discard_scene=True,
                )
            ),
        ),
        (
            {"service_errors": ["sam3 timeout"]},
            (),
            False,
            EpisodeOutcome(
                fault=EpisodeFault(
                    reason="service_error",
                    detail="External service failed.",
                    discard_scene=False,
                )
            ),
        ),
        (
            {"done": True, "completion": {"status": "error", "error": "sim crash"}},
            (),
            False,
            EpisodeOutcome(
                fault=EpisodeFault(
                    reason="tool_infrastructure",
                    detail="sim crash",
                    discard_scene=True,
                )
            ),
        ),
        (
            {"done": True, "completion": {"reward": float("nan")}},
            (),
            False,
            EpisodeOutcome(
                fault=EpisodeFault(
                    reason="tool_infrastructure",
                    detail="Non-finite terminal reward.",
                    discard_scene=True,
                )
            ),
        ),
        (
            {"done": True, "completion": {"reward": True}},
            (),
            False,
            EpisodeOutcome(
                fault=EpisodeFault(
                    reason="tool_infrastructure",
                    detail="Non-finite terminal reward.",
                    discard_scene=True,
                )
            ),
        ),
        (
            {
                "done": True,
                "success": True,
                "truncated": False,
                "progress": 1.0,
                "completion": {"reward": 1.0},
            },
            (),
            False,
            EpisodeOutcome(
                stop_reason="success",
                verdict={
                    "reward": 1.0,
                    "success": True,
                    "truncated": False,
                    "progress_score": 1.0,
                },
            ),
        ),
        (
            {"done": True, "success": False, "truncated": True, "progress": 0.4},
            (),
            False,
            EpisodeOutcome(
                stop_reason="environment_step_limit",
                verdict={
                    "success": False,
                    "truncated": True,
                    "progress_score": 0.4,
                },
            ),
        ),
        (
            {"done": True, "success": False, "truncated": False},
            (),
            False,
            EpisodeOutcome(
                stop_reason="terminated",
                verdict={
                    "success": False,
                    "truncated": False,
                    "progress_score": None,
                },
            ),
        ),
    ],
)
def test_inspect_episode_status_classifies_faults_and_terminal_outcomes(
    status: Mapping[str, Any] | None,
    results: Sequence[ToolResult],
    init: bool,
    expected: EpisodeOutcome,
) -> None:
    assert inspect_episode_status(status, results, init=init) == expected
    kit = _BatchToolkit(status=status)
    try:
        assert kit.inspect_episode_status(results, init=init) == expected
    finally:
        kit.close()
