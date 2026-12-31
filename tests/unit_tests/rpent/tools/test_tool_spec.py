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

"""Contracts for stateless ToolSpec, pure-Pydantic schemas, and headless Toolkit."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.stateless.gate import PYTHON_TOOL_SCHEMA
from rpent.tools import (
    Toolkit,
    ToolResult,
    ToolSpec,
    ToolValidationError,
    tool,
)
from rpent.tools.base import _ToolJsonSchema
from rpent.tools.direct_action import direct_action_tool
from rpent.tools.docstring import parse_google_docstring

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_rpent_tools_work_without_pydantic_ai_or_planner_extras() -> None:
    """Core tool declaration, validation, and Toolkit need no planner packages."""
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
        "assert measure.spec.validate({'x': 1.5}) == {'x': 1.5}\n"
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
    pydantic_ai = pytest.importorskip("pydantic_ai")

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
    reference = pydantic_ai.Tool(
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


@pytest.mark.parametrize(
    ("bad_schema", "payload"),
    [
        ({"type": 123}, {"x": 1}),
        (
            {"type": "object", "properties": {"s": {"type": "string", "pattern": "["}}},
            {"s": "abc"},
        ),
        (
            {
                "type": "object",
                "properties": {"s": {"$ref": "http://127.0.0.1:1/remote.json"}},
            },
            {"s": "abc"},
        ),
    ],
)
def test_malformed_or_remote_ref_schema_raises_validation_error_without_network(
    bad_schema: dict[str, Any], payload: dict[str, Any]
) -> None:
    """Malformed schemas, bad regexes, and remote $ref fail cleanly as ToolValidationError."""
    spec = ToolSpec(
        name="remote",
        description="Remote tool.",
        _input_schema=bad_schema,
        readonly=True,
    )
    with pytest.raises(ToolValidationError) as exc_info:
        spec.validate(payload)
    assert exc_info.value.errors[0]["type"] == "schema_error"

    tk = Toolkit(memory=None, include_common_tools=False)
    tk.add_tool(spec.bind(lambda **kwargs: ToolResult(data=kwargs)))
    result = tk.execute_tool("remote", payload)
    assert result.is_error
    assert result.data["errors"][0]["type"] == "schema_error"


def test_wrap_updates_validator_and_transforms_io() -> None:
    """Tool.wrap drops stale args_schema on structural edits and transforms I/O."""

    @tool(readonly=True)
    def nudge(dx: Annotated[float, Field(ge=-0.1, le=0.1)]) -> ToolResult:
        """Move by dx meters."""
        return ToolResult(data={"dx_m": dx})

    # Description-only schema edit preserves args_schema.
    desc_only = nudge.input_schema
    desc_only["properties"]["dx"]["description"] = "Updated."
    assert nudge.wrap(input_schema=desc_only).args_schema is nudge.args_schema
    assert nudge.wrap(description="Custom text.").description == "Custom text."

    # Same-key rescaled bounds via wrap clears stale args_schema before transform_args.
    cm_same_key = nudge.wrap(
        input_schema={
            "type": "object",
            "properties": {"dx": {"type": "number", "minimum": -10.0, "maximum": 10.0}},
            "required": ["dx"],
            "additionalProperties": False,
        },
        transform_args=lambda args: {"dx": args["dx"] / 100.0},
        transform_result=lambda res: ToolResult(
            data={"dx_cm": round(res.data["dx_m"] * 100.0, 2)}
        ),
    )
    assert cm_same_key.args_schema is None
    tk = Toolkit(memory=None, include_common_tools=False)
    tk.add_tool(cm_same_key)
    assert tk.execute_tool("nudge", {"dx": 5.0}).data == {"dx_cm": 5.0}
    assert tk.execute_tool("nudge", {"dx": 15.0}).is_error
    assert tk.execute_tool("nudge", {"dx": float("nan")}).is_error

    # JSON Schema oneOf/pattern enforced on schema-only ToolSpec.bind.
    bound = ToolSpec(
        name="pick",
        description="Pick target.",
        _input_schema={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "pattern": r"\S"},
                "pixel": {"type": "array", "items": {"type": "integer"}},
            },
            "oneOf": [{"required": ["prompt"]}, {"required": ["pixel"]}],
            "additionalProperties": False,
        },
        readonly=True,
    ).bind(lambda **kwargs: ToolResult(data=kwargs))
    assert bound.validated_kwargs({"prompt": "mug"}) == {"prompt": "mug"}
    with pytest.raises(ToolValidationError):
        bound.validated_kwargs({"prompt": "mug", "pixel": [1, 2]})

    class _Holder:
        @tool
        def act(self, x: int) -> ToolResult:
            """Unbound method."""
            return ToolResult(data={"x": x})

    with pytest.raises(TypeError, match="Bind an instance tool"):
        _Holder.act.wrap(transform_args=lambda d: d)


def test_standard_and_direct_action_tools_skip_redundant_jsonschema_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmodified @tool and direct_action_tool validate via args_schema only."""
    import rpent.tools.base as base_mod

    @tool
    def plain(x: Annotated[int, Field(ge=0)]) -> ToolResult:
        """Plain tool."""
        return ToolResult(data={"x": x})

    direct = direct_action_tool(
        {"default": {"low": [-1.0], "high": [1.0]}},
        lambda **kwargs: ToolResult(data=kwargs),
    )
    real_validator_for = base_mod._validator_for
    calls: list[dict[str, Any]] = []

    def tracking_validator(schema: Mapping[str, Any]):
        calls.append(dict(schema))
        return real_validator_for(schema)

    monkeypatch.setattr(base_mod, "_validator_for", tracking_validator)

    assert plain.validated_kwargs({"x": 3}) == {"x": 3}
    assert direct.validated_kwargs({"values": [0.5]}) == {"values": [0.5]}
    with pytest.raises(ToolValidationError):
        plain.validated_kwargs({"x": -1})
    assert calls == []

    extra_schema = plain.input_schema
    extra_schema["additionalProperties"] = False
    extra_schema["oneOf"] = [{"required": ["x"]}]
    assert plain.wrap(input_schema=extra_schema).validated_kwargs({"x": 3}) == {"x": 3}
    assert len(calls) == 1


def test_headless_toolkit_and_code_policy_empty_code_rejection(tmp_path: Path) -> None:
    """Headless Toolkit works with state=None; PYTHON_TOOL_SCHEMA rejects empty code."""
    capture_calls: list[str] = []

    class _HeadlessToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(memory=None, include_common_tools=False)
            self.add_tool(self.step_env)

        @tool
        def step_env(self, steps: int) -> ToolResult:
            """Advance environment."""
            return ToolResult(data={"steps": steps})

        def get_env_state(
            self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
        ) -> ToolResult:
            del elapsed_s
            capture_calls.append(command["action"])
            return ToolResult(data={"captured": command["action"], "inner": result})

        def solved(self) -> bool:
            return False

    tk = _HeadlessToolkit()
    assert [t.name for t in tk.list_tools()] == ["step_env"]
    assert tk.execute_tool("step_env", {"steps": 1}).data == {
        "captured": "step_env",
        "inner": {"steps": 1},
    }
    assert tk.refresh_observation().data == {
        "captured": "refresh_observation",
        "inner": {},
    }
    assert capture_calls == ["step_env", "refresh_observation"]

    # CodePolicyTools with PYTHON_TOOL_SCHEMA enforces minLength=1 before CellRunner.
    policy = CodePolicyTools(
        tk,
        output_dir=tmp_path,
        python_tool_schema=PYTHON_TOOL_SCHEMA,
    )
    try:
        empty = policy.execute_tool("python", {"code": ""})
        assert empty.is_error
        assert "bad arguments for python" in empty.data["error"]
    finally:
        policy.close()


def test_parallel_batchable_declaration_validation_and_wrap() -> None:
    """Only pure read-only tools may opt into parallel_batchable."""

    @tool(readonly=True, parallel_batchable=True)
    def inspect_view(camera: str) -> ToolResult:
        """Read a camera view."""
        return ToolResult(data={"camera": camera})

    @tool(readonly=True)
    def read_only_single(camera: str) -> ToolResult:
        """Read without parallel batching."""
        return ToolResult(data={"camera": camera})

    @tool(readonly=True, uncertain_on_error=True)
    def write_file(path: str) -> ToolResult:
        """Write a file."""
        return ToolResult(data={"path": path})

    assert inspect_view.parallel_batchable is True
    assert read_only_single.parallel_batchable is False
    assert inspect_view.wrap(readonly=False).parallel_batchable is False
    assert inspect_view.wrap(parallel_batchable=False).parallel_batchable is False
    assert read_only_single.wrap(parallel_batchable=True).parallel_batchable is True

    with pytest.raises(ValueError, match="readonly=False"):
        inspect_view.wrap(readonly=False, parallel_batchable=True)

    with pytest.raises(ValueError, match="uncertain_on_error=True"):
        write_file.wrap(parallel_batchable=True)

    with pytest.raises(ValueError, match="readonly=False"):

        @tool(parallel_batchable=True)
        def mutating(x: int) -> ToolResult:
            return ToolResult(data={"x": x})

    with pytest.raises(ValueError, match="uncertain_on_error=True"):

        @tool(readonly=True, uncertain_on_error=True, parallel_batchable=True)
        def side_effecting(x: int) -> ToolResult:
            return ToolResult(data={"x": x})

    tk = Toolkit(memory=None, include_common_tools=False)
    tk.add_tools((inspect_view, read_only_single, write_file))
    assert tk.parallel_readonly_tools == ("inspect_view",)
    assert tk.argument_hints == {}
    assert tk.initial_observation() is None
    assert tk.episode_status() is None
    tk.close()


def test_tool_spec_from_args_schema_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ToolSpec.from_args_schema derives schema and preserves validation semantics."""
    import rpent.tools.base as base_mod

    real_validator_for = base_mod._validator_for
    calls: list[dict[str, Any]] = []

    def tracking_validator(schema: Mapping[str, Any]):
        calls.append(dict(schema))
        return real_validator_for(schema)

    monkeypatch.setattr(base_mod, "_validator_for", tracking_validator)

    class _MinPropsArgs(BaseModel):
        model_config = ConfigDict(json_schema_extra={"minProperties": 1})
        x: int | None = None

    min_props_spec = ToolSpec.from_args_schema(
        name="min_props",
        description="Requires at least one property.",
        args_schema=_MinPropsArgs,
        readonly=True,
    )
    assert min_props_spec.validate({"x": 1}) == {"x": 1}
    with pytest.raises(ToolValidationError):
        min_props_spec.validate({})
    assert len(calls) >= 1

    calls.clear()

    class _FieldExtraArgs(BaseModel):
        scale: Annotated[float, Field(gt=0, json_schema_extra={"default": 0.05})] = 0.05

    field_extra_spec = ToolSpec.from_args_schema(
        name="field_extra",
        description="Uses field-level json_schema_extra.",
        args_schema=_FieldExtraArgs,
        preserve_result=True,
        requires_action_model=True,
    )
    assert field_extra_spec.validate({}) == {"scale": 0.05}
    assert field_extra_spec.validate({"scale": 0.2}) == {"scale": 0.2}
    with pytest.raises(ToolValidationError):
        field_extra_spec.validate({"scale": "bad"})
    assert calls == []
    assert field_extra_spec.preserve_result is True
    assert field_extra_spec.requires_action_model is True

    bad: Any
    for bad in (dict, None):
        with pytest.raises(TypeError, match="BaseModel"):
            ToolSpec.from_args_schema(
                name="bad",
                description="Invalid schema.",
                args_schema=bad,
            )
