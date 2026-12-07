# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for stateless code-policy prompt rendering and core purity."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from rpent.prompt.stateless_code import (
    QWEN_PYTHON_FORMAT,
    STATELESS_HISTORY_GUIDANCE,
    STATELESS_PERSISTENCE_AND_BUDGET,
    STATELESS_RETURN_CONTRACT,
    STATELESS_RUNTIME_RULES,
    STATELESS_SUBMISSION_PROTOCOL,
    STRUCTURED_FULL_FEEDBACK_HISTORY,
    StatelessCodePrompt,
    StatelessToolPresentation,
    adapt_stateless_system_prompt,
    stateless_code_api_reference,
    stateless_code_json_api_reference,
    system_prompt,
)
from rpent.prompt.utils import format_prompt
from rpent.tools.base import ToolResult, tool


def test_stateless_system_prompt_sections_and_explanation_toggle():
    rendered = format_prompt(system_prompt())
    assert "accepted=true" in rendered
    assert "NEVER included in model feedback" in rendered
    assert "No context or previous_cell is injected." in rendered
    assert "No derived image output is supported." in rendered
    assert "budget.task_cells_remaining" in rendered
    assert "can exceed `max_act_calls` without exhausting the task" in rendered
    assert (
        "finger/contact\nfeedback" in rendered or "finger/contact feedback" in rendered
    )
    assert "act_range=[start,end]" in rendered
    assert "Action explanation" not in rendered

    with_expl = format_prompt(system_prompt({"code_explanation": True}))
    assert "Action explanation" in with_expl
    assert "explanation" in with_expl


def test_prompt_bundle_deduplicates_robot_supplied_explanation_guidance():
    from rpent.robots.prompt_bundle import PromptBundle

    def robot_with_explanation(variables):
        body = "Robot motion rules."
        if (variables or {}).get("code_explanation"):
            body += (
                "\nInclude an ENGLISH explanation keyword argument in every "
                "single-ACT robo method call: state target and expected effect."
            )
        return {"GENERAL": body}

    def robot_without_explanation(variables):
        del variables
        return {"GENERAL": "Robot motion rules only."}

    vars_on = {
        "policy_mode": "code",
        "planner": "stateless",
        "code_explanation": True,
        "code_policy_api": "### robo.finish()",
    }

    bundle_custom = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=robot_with_explanation,
    )
    rendered_custom = bundle_custom.render("system", variables=vars_on)
    assert "Include an ENGLISH explanation keyword argument" in rendered_custom
    assert "Action explanation" not in rendered_custom
    assert rendered_custom.lower().count("explanation keyword argument") == 1

    bundle_generic = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=robot_without_explanation,
    )
    rendered_generic = bundle_generic.render("system", variables=vars_on)
    assert "Action explanation" in rendered_generic
    assert (
        rendered_generic.lower().replace("`", "").count("explanation keyword argument")
        == 1
    )


def test_stateless_api_reference_renders_robo_and_data_tools():
    @tool
    def move_pose(xyz: list[float]) -> ToolResult:
        """Move end-effector to xyz."""
        return ToolResult()

    @tool(readonly=True)
    def data_state() -> ToolResult:
        """Read current cached state."""
        return ToolResult()

    @tool(readonly=True)
    def data_read(ref: str) -> ToolResult:
        """Read an observation array by ref."""
        return ToolResult()

    ref = stateless_code_api_reference(
        [move_pose],
        [data_state, data_read],
    )
    assert "### robo.move_pose(**arguments)" in ref
    assert "### data.state()" in ref
    assert "### data.read(ref)" in ref
    assert "does not consume the per-cell action-call budget" in ref
    assert "### returns" in ref
    assert "completed is not proof of possession or task success" in ref
    assert "A surface point is not a grasp pose." in ref
    assert "Never replay an interrupted cell." in ref


def test_non_lento_stateless_prompt_is_byte_identical_to_c59aa38():
    """Plain PromptNode robots (non-lento) keep exact c59aa38 wording, Markdown API, and limits."""
    from rpent.robots.prompt_bundle import PromptBundle

    @tool
    def move_to(xyz: list[float]) -> ToolResult:
        """Move end-effector to xyz."""
        del xyz
        return ToolResult()

    api_ref = stateless_code_api_reference([move_to], ())
    limits_dict = {
        "timeout_s": 600.0,
        "max_act_calls": 32,
        "max_cells": 120,
        "max_data_bytes": 268435456,
    }
    limits_str = json.dumps(limits_dict, ensure_ascii=False)
    robot_sections = {
        "Observation, perception and motion": "Inspect images before moving.",
        "Grasp strategy": "Use conservative gripper offsets.",
    }
    bundle = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=lambda _: robot_sections,
    )
    rendered = bundle.render(
        "system",
        variables={
            "policy_mode": "code",
            "planner": "stateless",
            "code_api": "default",
            "code_explanation": False,
            "code_policy_api": api_ref,
            "execution_limits": limits_str,
            "_stateless_robot_tools": (move_to,),
            "_stateless_data_tools": (),
            "_stateless_data_prefix": "data_",
            "_stateless_limits": limits_dict,
        },
    )

    expected = format_prompt(
        {
            "Submission and Python session protocol": STATELESS_SUBMISSION_PROTOCOL,
            "Runtime and data access": STATELESS_RUNTIME_RULES,
            "Persistence and task budget": STATELESS_PERSISTENCE_AND_BUDGET,
            "History format": STATELESS_HISTORY_GUIDANCE,
            "Robot operating knowledge": robot_sections,
            "API reference": (
                "### robo.move_to(**arguments)\n"
                "Move end-effector to xyz.\n"
                + json.dumps(move_to.input_schema, ensure_ascii=False)
                + "\n\n### returns\n"
                + json.dumps(STATELESS_RETURN_CONTRACT, ensure_ascii=False)
            ),
            "Execution limits": limits_str,
        },
        variables={},
    )
    assert rendered == expected
    assert "When `data` helpers are listed in the API reference" in rendered
    assert "data.state() reads the current cached" not in rendered
    assert "### robo.move_to(**arguments)" in rendered
    assert '"max_cells": 120' in rendered


def test_prompt_bundle_renders_structured_stateless_code_prompt_in_canonical_order():
    from rpent.robots.prompt_bundle import PromptBundle

    @tool
    def move_pose(
        xyz: list[float],
        explanation: str | None = None,
    ) -> ToolResult:
        """Move end-effector to xyz."""
        del xyz, explanation
        return ToolResult()

    @tool(readonly=True)
    def data_state() -> ToolResult:
        """Read current cached state.

        observation_id: str: current capture ID.
        robot: dict: measured pose.
        """
        return ToolResult()

    def structured_robot_prompt(variables):
        del variables
        return StatelessCodePrompt(
            leading_guidance="Use primary_cam as the visual reference.",
            runtime_rules="Custom runtime contract block.",
            post_budget_guidance="Custom post-budget rotation note.",
            sections={
                "GENERAL": "General robot rules.\n\nInclude an ENGLISH explanation keyword argument in every single-ACT robo method call.",
                "NATIVE_MOTION_DETAILS": "Motion guidance details.",
                "SEMANTIC_MAP": "Map guidance.",
                "CAPABILITIES": "Enabled ACT primitives: finish, move_pose",
            },
            task="place the red block on the mat",
            include_history_section=True,
            history_after="NATIVE_MOTION_DETAILS",
            tool_presentations={
                "move_pose": StatelessToolPresentation(title="Move"),
            },
        )

    bundle = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=structured_robot_prompt,
    )
    limits_dict = {
        "timeout_s": 600.0,
        "max_act_calls": 32,
        "max_cells": 120,
        "max_data_bytes": 268435456,
    }
    rendered = bundle.render(
        "system",
        variables={
            "policy_mode": "code",
            "planner": "stateless",
            "code_explanation": True,
            "pointing_mode": "molmo",
            "code_policy_api": "### unused markdown fallback",
            "execution_limits": json.dumps(limits_dict, ensure_ascii=False),
            "_stateless_robot_tools": (move_pose,),
            "_stateless_data_tools": (data_state,),
            "_stateless_data_prefix": "data_",
            "_stateless_limits": limits_dict,
        },
    )

    assert "═══" not in rendered
    assert "ACTION_EXPLANATION" not in rendered
    markers = [
        "Use primary_cam as the visual reference.\nUse the registered python(code=...) tool",
        "Custom runtime contract block.",
        "Persistence and task budget:",
        "Custom post-budget rotation note.",
        "Full-feedback history is stored once:",
        "GENERAL\nGeneral robot rules.",
        "NATIVE_MOTION_DETAILS\nMotion guidance details.",
        f"HISTORY\n{STRUCTURED_FULL_FEEDBACK_HISTORY}",
        "SEMANTIC_MAP\nMap guidance.",
        "CAPABILITIES\nEnabled ACT primitives: finish, move_pose",
        "\nTASK: place the red block on the mat",
        "\nAPI REFERENCE: {",
        '\nEXECUTION LIMITS: {"timeout_s":600.0,"max_act_calls":32,"max_cells":120,"max_data_bytes":268435456}',
    ]
    positions = [rendered.index(m) for m in markers]
    assert positions == sorted(positions)


def test_stateless_json_api_reference_preserves_remote_mcp_constraints_and_student_toggle():
    from rpent.tools.mcp_tools import _registered_tool
    from rpent.utils.mcp_servers import McpServerSpec

    @tool
    def move_pose(
        xyz: list[float],
        explanation: str | None = None,
    ) -> ToolResult:
        """Move end-effector to xyz."""
        del xyz, explanation
        return ToolResult()

    @tool(readonly=True)
    def data_state() -> ToolResult:
        """Read current cached state.

        observation_id: str: current capture ID.
        robot: dict: measured pose.
        """
        return ToolResult()

    @tool(readonly=True)
    def data_read(ref: str) -> ToolResult:
        """Read an observation array by ref."""
        del ref
        return ToolResult()

    remote_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "target": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "zone": {"type": "string"},
                },
                "required": ["id"],
            }
        },
        "required": ["target"],
    }
    remote_tool = _registered_tool(
        McpServerSpec(
            name="warehouse",
            url="https://warehouse.example/mcp",
            tools=("pick_bin",),
        ),
        SimpleNamespace(
            name="pick_bin",
            description="Pick a bin via remote warehouse MCP.",
            inputSchema=remote_schema,
        ),
        published_name="warehouse__pick_bin",
        sync_with_robot=True,
    )

    # Even if a presentation entry matches the remote tool's name, remote MCP
    # schemas must stay verbatim and never be rebuilt from _args_model.
    presentations = {
        "move_pose": StatelessToolPresentation(title="Move"),
        "warehouse__pick_bin": StatelessToolPresentation(title="ShouldBeIgnored"),
    }
    ref_teacher = stateless_code_json_api_reference(
        [move_pose, remote_tool],
        [data_state, data_read],
        pointing_mode="molmo",
        include_explanation=True,
        tool_presentations=presentations,
    )
    parsed = json.loads(ref_teacher)
    assert set(parsed) == {"methods", "$defs", "pointing_mode", "data", "returns"}
    assert parsed["pointing_mode"] == "molmo"
    assert parsed["methods"]["move_pose"]["title"] == "Move"
    assert list(parsed["methods"]["move_pose"]["properties"])[0] == "explanation"

    # Remote MCP tool preserves authoritative schema constraints verbatim.
    remote_rendered = parsed["methods"]["warehouse__pick_bin"]
    assert remote_rendered["additionalProperties"] is False
    assert remote_rendered["required"] == ["target"]
    assert remote_rendered["properties"]["target"]["required"] == ["id"]
    assert remote_rendered["properties"]["target"]["additionalProperties"] is False
    assert remote_rendered["description"] == "Pick a bin via remote warehouse MCP."
    assert "title" not in remote_rendered

    assert parsed["data"]["state()"] == {
        "returns": "Read current cached state.",
        "observation_id": "str: current capture ID.",
        "robot": "dict: measured pose.",
    }
    assert parsed["data"]["read(ref)"] == "Read an observation array by ref."

    # Student mode strips explanation from opted-in local tool schemas.
    ref_student = stateless_code_json_api_reference(
        [move_pose, remote_tool],
        [data_state, data_read],
        include_explanation=False,
        tool_presentations=presentations,
    )
    parsed_student = json.loads(ref_student)
    assert "pointing_mode" not in parsed_student
    assert "explanation" not in parsed_student["methods"]["move_pose"]["properties"]
    assert parsed_student["methods"]["warehouse__pick_bin"]["properties"]["target"][
        "required"
    ] == ["id"]


def test_adapt_stateless_system_prompt_for_codex_qwen_and_protected_sections():
    base = "Use the registered `python(code=...)` tool to submit a cell."
    codex_text = adapt_stateless_system_prompt(
        base, transport="codex", model="gpt-6-astra"
    )
    assert "`tools.mcp__rpent__python(code=...)`" in codex_text

    qwen_text = adapt_stateless_system_prompt(
        base, transport="api", model="Qwen3.5-27B-student"
    )
    assert "`python(code=...)`" in qwen_text
    assert QWEN_PYTHON_FORMAT.strip() in qwen_text

    other_api = adapt_stateless_system_prompt(base, transport="api", model="gpt-5")
    assert other_api == base

    mcp_text = "Use the registered tools.mcp__rpent__python(code=...) tool to submit."
    norm_api = adapt_stateless_system_prompt(mcp_text, transport="api", model="gpt-5")
    assert norm_api == "Use the registered python(code=...) tool to submit."

    # Full prompt: only the fixed submission sentence changes; TASK and API REFERENCE
    # stay verbatim even when they contain python(code=...), my_python(code=...), or
    # tools.mcp__rpent__python(code=...).
    full_prompt = (
        "Use agentview.\n"
        "Use the registered python(code=...) tool to submit\n"
        "exactly ONE complete Python cell.\n"
        "TASK: preserve my_python(code=...), python(code=...), and tools.mcp__rpent__python(code=...)\n"
        'API REFERENCE: {"note": "python(code=...) / my_python(code=...) / tools.mcp__rpent__python(code=...)"}'
        '\nEXECUTION LIMITS: {"max_cells":120}'
    )
    codex_full = adapt_stateless_system_prompt(
        full_prompt, transport="codex", model="gpt-6-astra"
    )
    assert (
        "Use the registered tools.mcp__rpent__python(code=...) tool to submit"
        in codex_full
    )
    assert (
        "\nTASK: preserve my_python(code=...), python(code=...), and tools.mcp__rpent__python(code=...)\n"
        in codex_full
    )
    assert (
        'API REFERENCE: {"note": "python(code=...) / my_python(code=...) / tools.mcp__rpent__python(code=...)"}'
        in codex_full
    )
    # Idempotent under repeated codex adaptation.
    assert (
        adapt_stateless_system_prompt(
            codex_full, transport="codex", model="gpt-6-astra"
        )
        == codex_full
    )

    api_full = adapt_stateless_system_prompt(
        codex_full, transport="api", model="Qwen3.8-27B"
    )
    assert "Use the registered python(code=...) tool to submit" in api_full
    assert (
        "\nTASK: preserve my_python(code=...), python(code=...), and tools.mcp__rpent__python(code=...)\n"
        in api_full
    )
    assert (
        'API REFERENCE: {"note": "python(code=...) / my_python(code=...) / tools.mcp__rpent__python(code=...)"}'
        in api_full
    )
    assert api_full.endswith(
        '\nEXECUTION LIMITS: {"max_cells":120}' + QWEN_PYTHON_FORMAT
    )


def test_stateless_core_modules_contain_zero_robot_names():
    repo_root = Path(__file__).resolve().parents[4]
    forbidden = (
        "libero",
        "vlabench",
        "robotwin",
        "robocasa",
        "robopaint",
        "franka",
        "panda",
    )
    paths = [
        repo_root / "rpent" / "prompt" / "stateless_code.py",
        repo_root / "rpent" / "robots" / "prompt_bundle.py",
        repo_root / "rpent" / "cli" / "stateless.py",
        *sorted((repo_root / "rpent" / "stateless").glob("*.py")),
    ]
    assert len(paths) >= 8
    for path in paths:
        lower = path.read_text(encoding="utf-8").lower()
        for name in forbidden:
            assert name not in lower, f"robot name {name!r} leaked into {path}"


def test_adapt_prompt_never_rewrites_task_and_is_idempotent() -> None:
    from rpent.prompt.stateless_code import adapt_stateless_system_prompt

    head = "Use the registered python(code=...) tool to submit\nexactly ONE cell."
    task = (
        "\nTASK: quote Use the registered python(code=...) tool to submit and "
        "Use the registered tools.mcp__rpent__python(code=...) tool to submit"
    )
    text = head + task
    codex = adapt_stateless_system_prompt(text, transport="codex")
    assert codex.startswith(
        "Use the registered tools.mcp__rpent__python(code=...) tool to submit"
    )
    assert codex.endswith(task)
    assert adapt_stateless_system_prompt(codex, transport="codex") == codex
    api = adapt_stateless_system_prompt(codex, transport="api")
    assert api == text
    # No protocol sentence at all: nothing is rewritten.
    plain = "Call `python(code=...)` and tools.mcp__rpent__python(code=...) freely."
    assert adapt_stateless_system_prompt(plain, transport="codex") == plain
    assert adapt_stateless_system_prompt(plain, transport="api") == plain


def test_verbatim_schema_namespaces_conflicting_defs() -> None:
    from rpent.prompt.stateless_code import _render_verbatim_tool_schema

    class _Decl:
        def __init__(self, name: str, schema: dict) -> None:
            self.name = name
            self.description = ""
            self.input_schema = schema

    def _schema(required: list[str]) -> dict:
        return {
            "type": "object",
            "properties": {"target": {"$ref": "#/$defs/Target"}},
            "$defs": {"Target": {"type": "object", "required": required}},
        }

    definitions: dict = {}
    first = _render_verbatim_tool_schema(_Decl("a", _schema(["id"])), definitions)
    second = _render_verbatim_tool_schema(_Decl("b", _schema(["query"])), definitions)
    assert first["properties"]["target"]["$ref"] == "#/$defs/Target"
    assert second["properties"]["target"]["$ref"] == "#/$defs/b__Target"
    assert definitions["Target"]["required"] == ["id"]
    assert definitions["b__Target"]["required"] == ["query"]


def test_stateless_code_prompt_full_feedback_layout_opt_in_and_bundle_resolution() -> (
    None
):
    import pytest

    from rpent.robots.prompt_bundle import PromptBundle
    from rpent.stateless.feedback_layout import FULL_FEEDBACK_LAYOUT
    from rpent.stateless.history import (
        HISTORY_FIRST_INPUT_GUIDANCE,
        LEGACY_HISTORY_INPUT_GUIDANCE,
    )

    with pytest.raises(ValueError, match="unsupported full_feedback_layout"):
        StatelessCodePrompt(sections={}, full_feedback_layout="bad.layout")

    default_prompt = StatelessCodePrompt(sections={"GENERAL": "Rules."})
    opted_in_prompt = StatelessCodePrompt(
        sections={"GENERAL": "Rules."},
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
    )

    bundle_default = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=lambda _: default_prompt,
    )
    bundle_opted_in = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=lambda _: opted_in_prompt,
    )
    bundle_plain = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=lambda _: {"GENERAL": "Plain robot rules."},
    )

    stateless_vars = {
        "policy_mode": "code",
        "planner": "stateless",
        "code_policy_api": "### robo.finish()",
        "execution_limits": '{"max_cells": 120}',
    }
    assert bundle_default.stateless_full_feedback_layout(stateless_vars) is None
    assert (
        bundle_opted_in.stateless_full_feedback_layout(stateless_vars)
        == FULL_FEEDBACK_LAYOUT
    )
    assert bundle_plain.stateless_full_feedback_layout(stateless_vars) is None
    assert (
        bundle_opted_in.stateless_full_feedback_layout(
            {"policy_mode": "code", "planner": "api"}
        )
        is None
    )

    rendered_default = bundle_default.render("system", variables=stateless_vars)
    assert LEGACY_HISTORY_INPUT_GUIDANCE in rendered_default
    assert FULL_FEEDBACK_LAYOUT not in rendered_default

    rendered_opted_in = bundle_opted_in.render("system", variables=stateless_vars)
    assert HISTORY_FIRST_INPUT_GUIDANCE in rendered_opted_in
    assert FULL_FEEDBACK_LAYOUT in rendered_opted_in


def test_stateless_prompt_and_feedback_layout_have_no_circular_import() -> None:
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[4]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    for stmt in (
        "import rpent.prompt.stateless_code",
        "import rpent.stateless.feedback_layout",
        "import rpent.stateless.history",
        "import rpent.stateless",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, f"{stmt!r} failed:\n{proc.stderr}"
