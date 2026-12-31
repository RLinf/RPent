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

"""Contracts for rollout batch tool validation and ToolGuard."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.rollout.planner import _tool_schemas
from rpent.planner.rollout.validation import validate_tool_calls_batch
from rpent.tools.base import ToolResult, ToolValidationError, tool
from rpent.tools.toolkit import Toolkit


class _DemoToolkit(Toolkit):
    def __init__(self) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            memory=None,
        )
        self.add_tools((self.measure, self.act))

    def _register_common_tools(self) -> None:
        return

    @tool(readonly=True)
    def measure(self, target: str) -> ToolResult:
        """Measure a target."""
        return ToolResult(data={"target": target})

    @tool
    def act(self, delta: float) -> ToolResult:
        """Move by delta."""
        return ToolResult(data={"delta": delta})


class _RejectTargetGuard:
    def on_opening(
        self,
        initial_observation_text: str,
        initial_image_cameras: Sequence[str],
        validators: Mapping[str, Draft202012Validator],
        readonly_tools: tuple[str, ...],
        *,
        max_parallel_read_calls: int,
    ) -> None:
        del initial_observation_text, initial_image_cameras, validators
        del readonly_tools, max_parallel_read_calls

    def validate_call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        is_readonly: bool,
        batch_size: int,
    ) -> tuple[str, str] | None:
        del is_readonly, batch_size
        if name == "measure" and arguments.get("target") == "forbidden":
            return "tool_unknown_mask_id", "Unknown target. No tool executed."
        if name == "measure" and arguments.get("target") == "bug":
            raise AssertionError("internal guard bug")
        return None

    def on_tool_result(self, tool_name: str, text: str, *, is_readonly: bool) -> None:
        del tool_name, text, is_readonly


def test_validate_tool_calls_batch_rules_strict_schema_and_guard() -> None:
    kit = _DemoToolkit()
    declarations = kit.list_tools()
    schemas = _tool_schemas(declarations)
    validators = {
        s["function"]["name"]: Draft202012Validator(s["function"]["parameters"])
        for s in schemas
    }
    strict_validators = {
        t.name: partial(t.args_schema.model_validate, strict=True) for t in declarations
    }
    readonly = ("measure",)

    # Parallel read-only calls allowed when enabled.
    err, msg, parsed = validate_tool_calls_batch(
        [
            {"name": "measure", "arguments": '{"target": "cup"}'},
            {"name": "measure", "arguments": {"target": "bowl"}},
        ],
        validators,
        readonly_tools=readonly,
        max_parallel_read_calls=2,
        strict_validators=strict_validators,
    )
    assert err is None and msg is None
    assert parsed == [{"target": "cup"}, {"target": "bowl"}]

    # Mixing with non-readonly or exceeding max_parallel_read_calls fails atomically.
    err, _, parsed = validate_tool_calls_batch(
        [
            {"name": "measure", "arguments": {"target": "a"}},
            {"name": "act", "arguments": {"delta": 1.0}},
        ],
        validators,
        readonly_tools=readonly,
        max_parallel_read_calls=2,
    )
    assert err == "tool_parallel_violation" and parsed is None

    err, _, _ = validate_tool_calls_batch(
        [
            {"name": "measure", "arguments": {"target": "a"}},
            {"name": "measure", "arguments": {"target": "b"}},
        ],
        validators,
        readonly_tools=readonly,
        max_parallel_read_calls=1,
    )
    assert err == "tool_parallel_violation"

    # Unknown tool, NaN JSON, schema errors + custom hints, strict_validators, and ToolGuard.
    err, _, _ = validate_tool_calls_batch(
        [{"name": "missing", "arguments": "{}"}], validators
    )
    assert err == "tool_name"

    err, msg, _ = validate_tool_calls_batch(
        [{"name": "act", "arguments": '{"delta": NaN}'}],
        validators,
        argument_hints={"act": "Pass a finite delta."},
    )
    assert err == "tool_arguments"
    assert msg is not None and "Pass a finite delta." in msg

    err, _, parsed = validate_tool_calls_batch(
        [{"name": "measure", "arguments": {"target": "cup", "extra": 1}}],
        validators,
        strict_validators=strict_validators,
    )
    assert err == "tool_arguments" and parsed is None

    def _raise_tool_validation(_args: dict[str, Any]) -> None:
        raise ToolValidationError(
            "measure",
            [{"loc": ("target",), "msg": "Value error, target must be non-empty"}],
        )

    err, msg, parsed = validate_tool_calls_batch(
        [{"name": "measure", "arguments": {"target": "cup"}}],
        validators,
        strict_validators={"measure": _raise_tool_validation},
    )
    assert err == "tool_arguments" and parsed is None
    assert msg is not None and "target: target must be non-empty" in msg

    guard = _RejectTargetGuard()
    err, msg, _ = validate_tool_calls_batch(
        [{"name": "measure", "arguments": {"target": "forbidden"}}],
        validators,
        readonly_tools=readonly,
        tool_guard=guard,
    )
    assert err == "tool_unknown_mask_id"
    assert msg == "Unknown target. No tool executed."

    # Guard bugs propagate instead of being swallowed as tool_arguments.
    with pytest.raises(AssertionError, match="internal guard bug"):
        validate_tool_calls_batch(
            [{"name": "measure", "arguments": {"target": "bug"}}],
            validators,
            readonly_tools=readonly,
            tool_guard=guard,
        )
    kit.close()
