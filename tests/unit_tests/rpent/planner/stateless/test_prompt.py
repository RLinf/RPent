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

"""Offline unit tests for stateless code-policy prompt rendering and core purity."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from rpent.prompt.stateless_code import (
    PYTHON_TOOL_FORMAT_GUIDANCE,
    adapt_stateless_system_prompt,
    stateless_code_api_reference,
    system_prompt,
)
from rpent.prompt.utils import format_prompt
from rpent.robots.prompt_bundle import PromptBundle
from rpent.tools.base import ToolResult, tool


def test_stateless_system_prompt_and_api_reference() -> None:
    rendered = format_prompt(system_prompt())
    for required in (
        "accepted=true",
        "NEVER included in model feedback",
        "budget.task_cells_remaining",
        "act_range=[start,end]",
    ):
        assert required in rendered

    @tool
    def move_pose(xyz: list[float]) -> ToolResult:
        """Move end-effector to xyz."""
        del xyz
        return ToolResult()

    api_ref = stateless_code_api_reference([move_pose])
    assert "### robo.move_pose(**arguments)" in api_ref


def test_prompt_bundle_routes_stateless_flag() -> None:
    bundle = PromptBundle(
        system=lambda _: "tools",
        user=lambda _: "user",
        code_system=lambda _: {"GENERAL": "Robot motion rules only."},
    )
    rendered = bundle.render(
        "system",
        variables={
            "policy_mode": "code",
            "stateless": True,
            "code_policy_api": "api",
            "execution_limits": '{"max_cells": 120}',
        },
    )
    assert "Robot motion rules only." in rendered and '"max_cells": 120' in rendered
    ordinary = bundle.render(
        "system", variables={"policy_mode": "code", "code_policy_api": "api"}
    )
    assert "Execution limits" not in ordinary and "accepted=true" not in ordinary


def test_adapt_stateless_system_prompt_appends_tool_format_once() -> None:
    full = 'Protocol.\nEXECUTION LIMITS: {"max_cells":120}'
    assert adapt_stateless_system_prompt(full, python_tool_format=False) == full
    api_fmt = adapt_stateless_system_prompt(full, python_tool_format=True)
    assert api_fmt == full + PYTHON_TOOL_FORMAT_GUIDANCE
    assert adapt_stateless_system_prompt(api_fmt, python_tool_format=True) == api_fmt


def test_stateless_core_purity_and_lazy_import() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    forbidden = (
        "libero",
        "vlabench",
        "robotwin",
        "robocasa",
        "robopaint",
        "franka",
        "metaworld",
        "robodojo",
        "robolab",
        "yam",
        "panda",
    )
    core_paths = [
        repo_root / "rpent/prompt/stateless_code.py",
        repo_root / "rpent/robots/prompt_bundle.py",
        repo_root / "rpent/cli/policy.py",
        *sorted((repo_root / "rpent/planner/stateless").rglob("*.py")),
    ]
    for path in core_paths:
        lower = path.read_text(encoding="utf-8").lower()
        for name in forbidden:
            assert name not in lower, f"{name!r} leaked into {path}"
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    for stmt in (
        "import rpent.prompt.stateless_code",
        "import rpent.planner.stateless",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
