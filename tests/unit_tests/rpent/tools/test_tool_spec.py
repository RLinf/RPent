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

"""Contracts for stateless ToolSpec, pure-Pydantic schemas, wrap codecs, and readonly batching."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import pytest
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from rpent.dashboard.events import NullDashboardEventSink
from rpent.tools import (
    Tool,
    Toolkit,
    ToolResult,
    ToolSpec,
    ToolValidationError,
    tool,
)
from rpent.tools.base import MAX_TOOL_TEXT_BYTES, _ToolJsonSchema
from rpent.tools.docstring import parse_google_docstring

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_rpent_tools_work_without_pydantic_ai_or_planner_extras() -> None:
    """Core tool declaration, validation, serialization, and Toolkit need no planner packages."""
    blocked = {
        "anthropic",
        "fastapi",
        "google",
        "huggingface_hub",
        "httpx",
        "mcp",
        "openai_codex",
        "prompt_toolkit",
        "pydantic_ai",
        "pydantic_ai_harness",
        "scipy",
        "uvicorn",
    }
    script = (
        "import sys\n"
        f"BLOCKED = {blocked!r}\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ModuleNotFoundError(f'blocked {name}', name=name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "from typing import Annotated\n"
        "from pydantic import Field\n"
        "from rpent.tools import ToolResult, ToolSpec, Toolkit, tool\n"
        "@tool(readonly=True)\n"
        "def measure(x: Annotated[float, Field(ge=0.0)]) -> ToolResult:\n"
        "    '''Measure a coordinate.\n\n    Args:\n        x: Value in meters.\n    '''\n"
        "    return ToolResult(data={'x': x})\n"
        "wire = measure.spec.to_wire()\n"
        "rebuilt = ToolSpec.from_wire(wire)\n"
        "assert rebuilt.validate({'x': 1.5}) == {'x': 1.5}\n"
        "assert rebuilt.to_openai_schema()['function']['name'] == 'measure'\n"
        "tk = Toolkit(memory=None, include_common_tools=False)\n"
        "tk.add_tool(measure)\n"
        "assert [t.name for t in tk.list_tools()] == ['measure']\n"
        "assert tk.execute_tool('measure', {'x': 2.0}).data == {'x': 2.0}\n"
        "assert tk.execute_tool('measure', {'x': -1.0}).is_error\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_pure_pydantic_schema_matches_pydantic_ai_parity() -> None:
    """Pure-Pydantic declaration matches pydantic_ai Tool schema and docstring parsing."""
    from pydantic_ai import Tool as PydanticTool

    def sample_action(
        target: Annotated[list[float], Field(min_length=3, max_length=3)],
        mode: Literal["fast", "precise"] = "fast",
        note: Annotated[str, Field(description="Explicit Field description")] = "",
        step: int | SkipJsonSchema[None] = None,
        scale: Annotated[
            float, Field(gt=0, json_schema_extra={"default": 0.05})
        ] = 0.05,
    ) -> ToolResult:
        """Move to a target pose.

        TYPICAL USES:
        - Move above the object before grasping.

        Args:
            target: World XYZ target in meters;
                kept across wrapped lines.
            mode: Control speed profile.
            note: Docstring description overridden by Field(description=...).
            scale: Action gain.
        """
        del target, mode, note, step, scale
        return ToolResult(data={"ok": True})

    declared = tool(json_schema_extra={"additionalProperties": False})(sample_action)
    reference = PydanticTool(
        sample_action,
        takes_ctx=False,
        docstring_format="google",
        schema_generator=_ToolJsonSchema,
    ).tool_def
    expected_schema = dict(reference.parameters_json_schema)
    expected_schema["additionalProperties"] = False

    assert declared.name == reference.name
    assert declared.description == reference.description
    assert declared.input_schema == expected_schema


def test_parse_google_docstring_handles_returns_and_missing_doc() -> None:
    """Google docstring parser handles empty docstrings and Returns blocks."""
    assert parse_google_docstring(None) == ("", {})
    desc, params = parse_google_docstring(
        """Compute distance.

        Args:
            a: First value.
            b (float): Second value.

        Returns:
            Euclidean distance in meters.
        """
    )
    assert params == {"a": "First value.", "b": "Second value."}
    assert desc == (
        "<summary>Compute distance.</summary>\n"
        "<returns>\n<description>Euclidean distance in meters.</description>\n</returns>"
    )


def test_tool_spec_wire_roundtrip_validation_and_openai_schema() -> None:
    """Wire-deserialized ToolSpec enforces JSON Schema constraints, finiteness, and relations."""

    @tool(readonly=True, capture_observation=False, uncertain_on_error=True)
    def query_region(
        camera: Literal["front", "wrist"],
        prompt: str | None = None,
        pixel: Annotated[list[int], Field(min_length=2, max_length=2)] | None = None,
        z_range: Annotated[list[float], Field(min_length=2, max_length=2)]
        | None = None,
    ) -> ToolResult:
        """Query a camera view."""
        return ToolResult(data={"camera": camera, "prompt": prompt, "pixel": pixel})

    strict_schema = query_region.input_schema
    strict_schema["additionalProperties"] = False
    strict_schema["oneOf"] = [
        {
            "required": ["prompt"],
            "properties": {"prompt": {"type": "string", "pattern": r"\S"}},
        },
        {"required": ["pixel"], "properties": {"pixel": {"type": "array"}}},
    ]
    tightened = query_region.with_schema(strict_schema)

    wire = tightened.spec.to_wire()
    rebuilt = ToolSpec.from_wire(wire)

    assert rebuilt.name == "query_region"
    assert rebuilt.readonly is True
    assert rebuilt.capture_observation is False
    assert rebuilt.should_capture_observation is False
    assert rebuilt.may_have_side_effects_on_error is True
    assert rebuilt.to_openai_schema() == {
        "type": "function",
        "function": {
            "name": "query_region",
            "description": "Query a camera view.",
            "parameters": strict_schema,
        },
    }

    def check_z(_name: str, args: dict[str, Any]) -> None:
        z = args.get("z_range")
        if z is not None and z[0] > z[1]:
            raise ValueError("z_range requires low <= high")

    assert rebuilt.validate(
        {"camera": "front", "prompt": "red mug", "z_range": [0.1, 0.5]},
        relation_validator=check_z,
    ) == {"camera": "front", "prompt": "red mug", "z_range": [0.1, 0.5]}

    # Violating oneOf (both prompt and pixel supplied) fails on BOTH local Tool and wire ToolSpec.
    for validator in (tightened.validate_arguments, rebuilt.validate):
        with pytest.raises(ToolValidationError):
            validator({"camera": "front", "prompt": "mug", "pixel": [10, 20]})
        with pytest.raises(ToolValidationError):
            validator({"camera": "front", "prompt": "   "})
        with pytest.raises(ToolValidationError):
            validator({"camera": "front", "prompt": "mug", "extra": 1})
        with pytest.raises(ToolValidationError):
            validator(
                {"camera": "front", "prompt": "mug", "z_range": [float("nan"), 1.0]}
            )
        with pytest.raises(ToolValidationError):
            validator(
                {"camera": "front", "prompt": "mug", "z_range": [0.8, 0.2]},
                relation_validator=check_z,
            )

    # Binding a wire-only spec produces an executable Tool validated by JSON Schema.
    bound = rebuilt.bind(lambda **kwargs: ToolResult(data={"echo": kwargs}))
    assert bound.spec is rebuilt
    assert bound.validate_arguments({"camera": "wrist", "pixel": [5, 6]}) == {
        "camera": "wrist",
        "pixel": [5, 6],
    }
    assert bound(camera="wrist", pixel=[5, 6]).data == {
        "echo": {"camera": "wrist", "pixel": [5, 6]}
    }


def test_tool_wrap_transforms_schema_args_and_result_for_unit_conversion() -> None:
    """Tool.wrap renames schema fields (m <-> cm) and validates against the rewritten schema."""

    @tool
    def move_to(
        xyz_m: Annotated[list[float], Field(min_length=3, max_length=3)],
    ) -> ToolResult:
        """Move TCP to meters target."""
        return ToolResult(data={"final_xyz_m": list(xyz_m)})

    cm_schema = {
        "type": "object",
        "properties": {
            "xyz_cm": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
            }
        },
        "required": ["xyz_cm"],
        "additionalProperties": False,
    }
    cm_tool = move_to.wrap(
        description="Move TCP to centimeters target.",
        input_schema=cm_schema,
        transform_args=lambda args: {
            "xyz_m": [coord / 100.0 for coord in args["xyz_cm"]]
        },
        transform_result=lambda res: ToolResult(
            data={
                "final_xyz_cm": [round(c * 100.0, 2) for c in res.data["final_xyz_m"]]
            },
            images=res.images,
        ),
        capture_observation=False,
    )

    assert cm_tool.args_schema is None
    assert cm_tool.should_capture_observation is False
    toolkit = Toolkit(memory=None, include_common_tools=False)
    toolkit.add_tool(cm_tool)
    ok = toolkit.execute_tool("move_to", {"xyz_cm": [10.0, -20.0, 35.0]})
    assert not ok.is_error
    assert ok.data == {"final_xyz_cm": [10.0, -20.0, 35.0]}
    # Old meter key is rejected by the rewritten schema.
    bad = toolkit.execute_tool("move_to", {"xyz_m": [0.1, -0.2, 0.35]})
    assert bad.is_error

    class _Holder:
        @tool
        def act(self, x: int) -> ToolResult:
            """Unbound method."""
            return ToolResult(data={"x": x})

    with pytest.raises(TypeError, match="Bind an instance tool"):
        _Holder.act.wrap(transform_args=lambda d: d)


def test_tool_result_model_text_and_truncation() -> None:
    """ToolResult.to_text prefers model_text when set and caps oversized strings."""
    concise = ToolResult(data={"error": "bad", "extra": 123}, model_text="Fix x > 0.")
    assert concise.to_text() == "Fix x > 0."
    assert concise.to_dict() == {"error": "bad", "extra": 123}

    huge = ToolResult(data={}, model_text="a" * (MAX_TOOL_TEXT_BYTES + 200))
    rendered = huge.to_text()
    assert rendered.endswith("\n[truncated]")
    assert len(rendered.encode("utf-8")) <= MAX_TOOL_TEXT_BYTES


def test_stateless_toolkit_hooks_capture_opt_out_and_readonly_batch() -> None:
    """Headless Toolkit supports state=None, hooks, capture_observation=False, and readonly batching."""
    barrier = threading.Barrier(2, timeout=3.0)
    capture_calls: list[str] = []
    batch_dispatches: list[list[str]] = []

    class _HeadlessToolkit(Toolkit):
        planner_builtin_tools = False

        def __init__(self) -> None:
            super().__init__(memory=None, include_common_tools=False)
            self.add_tool(self.read_a)
            self.add_tool(self.read_b)
            self.add_tool(self.batch_move)
            self.add_tool(self.normal_move)

        @tool(readonly=True)
        def read_a(self, low: int, high: int) -> ToolResult:
            """Read view A."""
            barrier.wait()
            return ToolResult(data={"view": "a", "span": high - low})

        @tool(readonly=True)
        def read_b(self, tag: str) -> ToolResult:
            """Read view B."""
            barrier.wait()
            return ToolResult(data={"view": "b", "tag": tag})

        @tool(capture_observation=False)
        def batch_move(self, steps: int) -> ToolResult:
            """Run composite actions with self-managed observations."""
            return ToolResult(data={"steps": steps})

        @tool
        def normal_move(self, steps: int) -> ToolResult:
            """Run one action and trigger get_env_state."""
            return ToolResult(data={"steps": steps})

        def validate_tool_relations(self, name: str, arguments: dict[str, Any]) -> None:
            if name == "read_a" and arguments["low"] > arguments["high"]:
                raise ValueError("low must be <= high")

        def format_validation_error(self, error: ToolValidationError) -> ToolResult:
            return error.to_result(hint="Provide valid arguments and retry.")

        def after_tool_result(
            self, tool: Tool, result: ToolResult, *, elapsed_s: float
        ) -> ToolResult:
            assert elapsed_s >= 0.0
            if not result.is_error:
                result.data["tagged_by"] = tool.name
            return result

        def _dispatch_readonly_batch(
            self,
            calls: Sequence[tuple[Tool, dict[str, Any], Mapping[str, Any]]],
        ) -> list[ToolResult]:
            batch_dispatches.append([entry[0].name for entry in calls])
            return super()._dispatch_readonly_batch(calls)

        def get_env_state(
            self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
        ) -> ToolResult:
            del elapsed_s
            capture_calls.append(command["action"])
            return ToolResult(data={"captured": command["action"], "inner": result})

        def solved(self) -> bool:
            return False

    tk = _HeadlessToolkit()
    # Works without init_output_dir(), EnvState, or DashboardEventSink.
    assert [spec.name for spec in tk.list_specs()] == [
        "read_a",
        "read_b",
        "batch_move",
        "normal_move",
    ]
    assert len(tk.to_openai_tools()) == 4
    assert tk.initial_observation() is None
    assert tk.completion_result() is None
    assert tk.finalize_episode() is None

    # capture_observation=False skips get_env_state; default stateful tool runs get_env_state safely with state=None.
    batch_res = tk.execute_tool("batch_move", {"steps": 2})
    assert batch_res.data == {"steps": 2, "tagged_by": "batch_move"}
    assert capture_calls == []

    normal_res = tk.execute_tool("normal_move", {"steps": 1})
    assert normal_res.data["captured"] == "normal_move"
    assert normal_res.data["tagged_by"] == "normal_move"
    assert capture_calls == ["normal_move"]

    # Relational validation failure uses format_validation_error -> concise model_text.
    rel_err = tk.execute_tool("read_a", {"low": 5, "high": 2})
    assert rel_err.is_error
    assert rel_err.model_text is not None
    assert "Provide valid arguments and retry." in rel_err.model_text

    # Concurrent readonly batch isolates invalid/unknown items and runs valid siblings concurrently.
    results = tk.execute_readonly_batch(
        [
            ("read_a", {"low": 1, "high": 4}),
            ("missing_tool", {}),
            ("read_a", {"low": 9, "high": 2}),
            ("read_b", {"tag": "ok"}),
        ]
    )
    assert len(results) == 4
    assert results[0].data == {"view": "a", "span": 3, "tagged_by": "read_a"}
    assert results[1].is_error and "unknown tool" in results[1].data["error"]
    assert results[2].is_error and results[2].model_text is not None
    assert results[3].data == {"view": "b", "tag": "ok", "tagged_by": "read_b"}
    assert batch_dispatches == [["read_a", "read_b"]]

    # Non-readonly tools are rejected by execute_readonly_batch.
    with pytest.raises(ValueError, match="readonly tools"):
        tk.execute_readonly_batch([("normal_move", {"steps": 1})])

    # Tool-call budget applies to readonly batches.
    tk.set_tool_budget(1)

    @tool(readonly=True)
    def ping() -> ToolResult:
        """Ping."""
        return ToolResult(data={"pong": True})

    tk.add_tool(ping)
    assert tk.execute_readonly_batch([("ping", {})])[0].data == {
        "pong": True,
        "tagged_by": "ping",
    }
    exhausted = tk.execute_readonly_batch([("ping", {})])
    assert exhausted[0].data["code"] == "tool_limit"


def test_api_harness_toolkit_respects_planner_builtin_tools_flag(
    tmp_path: Path,
) -> None:
    """_HarnessToolkit omits built-in read_image when planner_builtin_tools is False."""
    from rpent.planner.api_loop import _HarnessToolkit
    from rpent.utils.logging import scoped_output_dir

    class _NoBuiltinToolkit(Toolkit):
        planner_builtin_tools = False

        def __init__(self) -> None:
            super().__init__(memory=None, include_common_tools=False)
            self.add_tool(self.ping)

        @tool(readonly=True)
        def ping(self) -> ToolResult:
            """Ping."""
            return ToolResult(data={"ok": True})

    with scoped_output_dir(tmp_path):
        no_builtin = _HarnessToolkit(
            _NoBuiltinToolkit(),
            dashboard_events=NullDashboardEventSink(),
            no_images=False,
        )
        assert "read_image" not in no_builtin.tools
        assert "ping" in no_builtin.tools

        default_tk = Toolkit(memory=None)
        with_builtin = _HarnessToolkit(
            default_tk,
            dashboard_events=NullDashboardEventSink(),
            no_images=False,
        )
        assert "read_image" in with_builtin.tools
