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

"""Unit tests for ``rpent-tool-eval`` and ``rpent-tool-cases`` CLI entry points."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.cli import tool_cases as tool_cases_cli
from rpent.cli import tool_eval as tool_eval_cli
from rpent.evaluation import (
    CaseResult,
    EvalCase,
    EvalInfrastructureError,
    EvalRuntime,
    ToolEvalSpec,
)
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig


def _make_fake_robot(name: str = "demo") -> RobotSpec:
    return RobotSpec(
        name=name,
        prompts=PromptBundle(system=lambda **_: "", user=lambda **_: ""),
        add_cli_args=lambda p, _d: p.add_argument("--robot-flag", default="default"),
        parse_config=lambda _a: RunConfig("demo", Path("out"), {}, {}),
        init_runtime=lambda *_a: ([], {}),
    )


@pytest.mark.parametrize(
    ("cli", "command", "option"),
    [
        (tool_eval_cli, "rpent-tool-eval", "--cases"),
        (tool_cases_cli, "rpent-tool-cases", "--input"),
    ],
)
def test_core_only_help_uses_the_selected_command(
    cli, command, option, monkeypatch, capsys
):
    monkeypatch.setitem(sys.modules, "components", None)
    monkeypatch.setitem(sys.modules, "robots", None)
    for args, status in [([], 2), (["--help"], 0)]:
        assert cli.main(args) == status
        out = capsys.readouterr().out
        assert f"usage: {command} <tool>" in out
        assert "move_to" in out

    with pytest.raises(SystemExit) as exc:
        cli.main(["move_to", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert f"usage: {command} move_to" in out
    assert option in out


@pytest.mark.parametrize("cli", [tool_eval_cli, tool_cases_cli])
@pytest.mark.parametrize(
    ("name", "message"),
    [("bad-name", "invalid tool name"), ("unknown_tool", "unknown tool")],
)
def test_tool_name_errors_return_usage_status(cli, name, message, monkeypatch, capsys):
    monkeypatch.setattr(tool_eval_cli, "available_eval_tools", lambda: ("move_to",))
    assert cli.main([name]) == 2
    assert f"{message} {name!r}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "message"),
    [(None, "cases file not found"), ("{", "property name"), ("[]", "JSON object")],
)
def test_tool_eval_rejects_missing_or_invalid_cases(tmp_path, content, message, capsys):
    path = tmp_path / "cases.json"
    if content is not None:
        path.write_text(content)
    assert tool_eval_cli.main(["move_to", "--cases", str(path)]) == 2
    assert message in capsys.readouterr().err


@pytest.fixture
def empty_move_to_bundle(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "move_to",
                "robot": "libero",
                "episodes": {},
                "cases": [],
            }
        )
    )
    return path


@pytest.mark.parametrize(
    ("option", "expected_type"), [("--output", "file"), ("--log-dir", "directory")]
)
def test_tool_eval_rejects_wrong_path_type_before_running(
    option, expected_type, empty_move_to_bundle, monkeypatch, capsys
):
    path = empty_move_to_bundle.parent if option == "--output" else empty_move_to_bundle
    monkeypatch.setattr(
        tool_eval_cli, "run_tool_eval", lambda *a, **kw: pytest.fail("runner started")
    )
    assert (
        tool_eval_cli.main(
            ["move_to", "--cases", str(empty_move_to_bundle), option, str(path)]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert option in error and expected_type in error and str(path) in error


def test_tool_eval_reports_write_failure(
    empty_move_to_bundle, tmp_path, monkeypatch, capsys
):
    output = tmp_path / "report.json"

    def fail_replace(source, destination):
        assert destination == output
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    assert (
        tool_eval_cli.main(
            ["move_to", "--cases", str(empty_move_to_bundle), "--output", str(output)]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "rpent-tool-eval: disk full" in captured.err
    assert not captured.out


def test_tool_cases_reports_export_failure(tmp_path, capsys):
    output = tmp_path / "cases.json"
    args = [
        "move_to",
        "--input",
        str(tmp_path),
        "--output",
        str(output),
        "--good-sample",
        "-1",
    ]
    assert tool_cases_cli.main(args) == 1
    assert "good_sample" in capsys.readouterr().err
    assert not output.exists()


def test_core_only_commands_explain_how_to_install_robots(
    empty_move_to_bundle, tmp_path, monkeypatch, capsys
) -> None:
    real_import = importlib.import_module

    def without_robots(name, package=None):
        if name == "robots.libero":
            raise ModuleNotFoundError("No module named 'robots'", name="robots")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", without_robots)
    output = tmp_path / "export.json"
    for cli, args in [
        (tool_eval_cli, ["--cases", str(empty_move_to_bundle)]),
        (tool_eval_cli, ["--robot", "libero", "--help"]),
        (
            tool_cases_cli,
            ["--robot", "libero", "--input", str(tmp_path), "--output", str(output)],
        ),
    ]:
        assert cli.main(["move_to", *args]) == 1
        captured = capsys.readouterr()
        assert "./rpent-install.sh install robot-<name>" in captured.err
        assert not captured.out
    assert not output.exists()


def test_robot_dependency_error_preserves_the_missing_module(monkeypatch):
    def missing_dependency(name):
        raise ModuleNotFoundError("No module named 'robosuite'", name="robosuite")

    monkeypatch.setattr(tool_eval_cli, "get_robot_spec", missing_dependency)
    with pytest.raises(ModuleNotFoundError, match="robosuite"):
        tool_eval_cli.main(["move_to", "--robot", "robocasa", "--help"])


def test_tool_cases_dispatches_exporter_and_rejects_non_exportable_tool(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exportable = ToolEvalSpec(
        tool_name="demo_tool",
        description="demo",
        create_evaluator=lambda _r, _a: SimpleNamespace(),  # type: ignore[return-value]
        add_export_args=lambda p: p.add_argument("--tag", required=True),
        export_cases=lambda args: {"tool_name": "demo_tool", "tag": args.tag},
    )
    readonly = ToolEvalSpec(
        tool_name="readonly_tool",
        description="readonly",
        create_evaluator=lambda _r, _a: SimpleNamespace(),  # type: ignore[return-value]
    )
    monkeypatch.setattr(
        tool_eval_cli, "available_eval_tools", lambda: ("demo_tool", "readonly_tool")
    )
    monkeypatch.setattr(
        tool_eval_cli,
        "load_eval_spec",
        lambda tool: exportable if tool == "demo_tool" else readonly,
    )

    assert tool_cases_cli.main(["readonly_tool"]) == 2
    assert "does not define a case exporter" in capsys.readouterr().err

    assert tool_cases_cli.main(["demo_tool", "--tag", "run1"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "tool_name": "demo_tool",
        "tag": "run1",
    }


def test_tool_eval_forwards_robot_and_tool_flags_and_handles_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, Any] = {}

    class _Eval:
        tool_name = "demo_tool"

        def __init__(self, fail_infra: bool) -> None:
            self._fail_infra = fail_infra

        def metadata(self) -> dict[str, Any]:
            return {}

        def evaluate_case(self, case: EvalCase, _rt: EvalRuntime) -> CaseResult:
            if self._fail_infra:
                raise EvalInfrastructureError("sim died")
            return CaseResult(case_id=case.case_id, success=True)

    spec = ToolEvalSpec(
        tool_name="demo_tool",
        description="demo",
        add_run_args=lambda p: p.add_argument("--fail-infra", action="store_true"),
        create_evaluator=lambda _r, a: (
            seen.update({"robot_flag": a.robot_flag}),
            _Eval(a.fail_infra),
        )[1],
        runtime_components=(),
    )
    monkeypatch.setattr(tool_eval_cli, "available_eval_tools", lambda: ("demo_tool",))
    monkeypatch.setattr(tool_eval_cli, "load_eval_spec", lambda _t: spec)
    monkeypatch.setattr(tool_eval_cli, "get_robot_spec", _make_fake_robot)

    bundle = tmp_path / "cases.json"
    bundle.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "demo_tool",
                "robot": "demo",
                "episodes": {},
                "cases": [{"case_id": "c1", "tool_args": {}}],
            }
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"
    log_dir = tmp_path / "logs" / "run-a"

    assert (
        tool_eval_cli.main(
            [
                "demo_tool",
                "--cases",
                str(bundle),
                "--output",
                str(report_path),
                "--log-dir",
                str(log_dir),
                "--robot-flag",
                "custom",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["succeeded"] == 1
    assert log_dir.is_dir()
    assert seen["robot_flag"] == "custom" and report_path.is_file()

    assert (
        tool_eval_cli.main(["demo_tool", "--cases", str(bundle), "--robot", "other"])
        == 2
    )
    assert "does not match bundle robot" in capsys.readouterr().err

    assert (
        tool_eval_cli.main(["demo_tool", "--cases", str(bundle), "--fail-infra"]) == 1
    )
    assert "sim died" in capsys.readouterr().err
