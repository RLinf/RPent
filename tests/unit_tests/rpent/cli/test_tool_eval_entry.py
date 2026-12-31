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

"""CLI behavior for exporting cases and running evaluations."""

import importlib
import json
import os
import sys
from dataclasses import replace

import pytest

from rpent.cli import entry, tool_cases, tool_eval
from rpent.evaluation.motion import get_move_to_eval_spec
from rpent.robots import get_robot_spec


@pytest.fixture
def bundle(tmp_path):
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
    "cli,command,option",
    [
        (tool_eval, "tool-eval", "--cases"),
        (tool_cases, "tool-cases", "--input"),
    ],
)
def test_core_only_help(cli, command, option, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "components", None)
    monkeypatch.setitem(sys.modules, "robots", None)
    for args, status in [([], 2), (["--help"], 0)]:
        assert cli.main(args) == status
        out = capsys.readouterr().out
        assert f"usage: rpent {command} <tool>" in out and "move_to" in out
        assert entry.main([command, *args]) == status
        assert capsys.readouterr().out == out

    with pytest.raises(SystemExit) as exc:
        cli.main(["move_to", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert f"usage: rpent {command} move_to" in out and option in out


@pytest.mark.parametrize(
    "name,message",
    [("bad-name", "invalid tool name"), ("unknown_tool", "unknown tool")],
)
def test_tool_name_errors(name, message, capsys):
    assert tool_eval.main([name]) == 2
    assert f"{message} {name!r}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content,message",
    [(None, "cases file not found"), ("{", "property name"), ("[]", "JSON object")],
)
def test_invalid_cases(tmp_path, content, message, capsys):
    path = tmp_path / "cases.json"
    if content is not None:
        path.write_text(content)
    assert tool_eval.main(["move_to", "--cases", str(path)]) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "option,message",
    [("--output", "file"), ("--log-dir", "directory"), ("--robot", "does not match")],
)
def test_rejects_invalid_run_options(bundle, option, message, capsys):
    values = {"--output": bundle.parent, "--log-dir": bundle, "--robot": "robotwin"}
    args = ["move_to", "--cases", str(bundle), option, str(values[option])]
    assert tool_eval.main(args) == 2
    error = capsys.readouterr().err
    assert option in error and message in error and str(values[option]) in error


def test_write_failure_does_not_print_success(bundle, monkeypatch, capsys):
    def fail_replace(*_):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    output = bundle.with_name("report.json")
    assert (
        tool_eval.main(["move_to", "--cases", str(bundle), "--output", str(output)])
        == 1
    )
    captured = capsys.readouterr()
    assert "rpent tool-eval: disk full" in captured.err
    assert not captured.out and not output.exists()


@pytest.mark.parametrize(
    "options,message",
    [
        (["--good-sample", "-1"], "good_sample"),
        (["--robot", "librro"], "unknown robot: 'librro'"),
    ],
)
def test_export_rejects_invalid_options(tmp_path, options, message, capsys):
    output = tmp_path / "cases.json"
    args = ["move_to", "--input", str(tmp_path), "--output", str(output)]
    assert tool_cases.main([*args, *options]) == 1
    assert message in capsys.readouterr().err and not output.exists()


def test_missing_robot_package_explains_installation(bundle, monkeypatch, capsys):
    real_import = importlib.import_module

    def without_robots(name, package=None):
        if name == "robots.libero":
            raise ModuleNotFoundError("No module named 'robots'", name="robots")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", without_robots)
    output = bundle.with_name("export.json")
    for cli, args in [
        (tool_eval, ["--cases", str(bundle)]),
        (tool_eval, ["--robot", "libero", "--help"]),
        (
            tool_cases,
            [
                "--robot",
                "libero",
                "--input",
                str(bundle.parent),
                "--output",
                str(output),
            ],
        ),
    ]:
        assert cli.main(["move_to", *args]) == 1
        captured = capsys.readouterr()
        assert "rpent install --robot <name>" in captured.err
        assert not captured.out
    assert not output.exists()


def test_missing_robot_dependency_keeps_its_name(monkeypatch):
    def missing_dependency(name):
        raise ModuleNotFoundError("No module named 'robosuite'", name="robosuite")

    monkeypatch.setattr(tool_eval, "get_robot_spec", missing_dependency)
    with pytest.raises(ModuleNotFoundError, match="robosuite"):
        tool_eval.main(["move_to", "--robot", "robocasa", "--help"])


def test_non_exportable_tool(monkeypatch, capsys):
    spec = replace(get_move_to_eval_spec(), classify_call=None)
    monkeypatch.setattr(tool_eval, "load_eval_spec", lambda _: spec)
    assert tool_cases.main(["move_to"]) == 2
    assert "does not define a case exporter" in capsys.readouterr().err


def test_runtime_receives_robot_and_tool_options(bundle, monkeypatch, capsys):
    logs = bundle.parent / "logs"

    def start(args, workdir, *_):
        assert args.seed == 17 and args.custom == "value"
        assert workdir.is_relative_to(logs)
        raise ConnectionError("sim died")

    robot = replace(get_robot_spec("libero"), init_runtime=start)
    spec = replace(
        get_move_to_eval_spec(), add_run_args=lambda p: p.add_argument("--custom")
    )
    monkeypatch.setattr(tool_eval, "get_robot_spec", lambda _: robot)
    monkeypatch.setattr(tool_eval, "load_eval_spec", lambda _: spec)
    data = json.loads(bundle.read_text())
    data["episodes"] = {"ep": {}}
    data["cases"] = [{"case_id": "c1", "episode_id": "ep"}]
    bundle.write_text(json.dumps(data))
    args = ["move_to", "--cases", str(bundle), "--log-dir", str(logs)]
    assert tool_eval.main([*args, "--seed", "17", "--custom", "value"]) == 1
    assert "sim died" in capsys.readouterr().err
