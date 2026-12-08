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

"""``rpent-flywheel`` delegates to the ``tool-flywheel`` component."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from rpent.cli import flywheel as flywheel_cli
from rpent.install.require import MissingComponentError


def test_flywheel_entry_runs_the_component_cli(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple] = []
    required: list[tuple[str, str]] = []

    def component_main(*args):
        calls.append(args)
        return 3

    def fake_require(component: str, module: str):
        required.append((component, module))
        return SimpleNamespace(main=component_main)

    monkeypatch.setattr(sys, "argv", ["rpent-flywheel", "--input-root", "/tmp/run"])
    monkeypatch.setattr(flywheel_cli, "require", fake_require)

    assert flywheel_cli.main() == 3
    assert required == [
        ("tool-flywheel", "components.tools.flywheel.cli"),
    ]
    # The component parses ``sys.argv`` itself.
    assert calls == [()]


def test_help_works_without_the_component_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(sys, "argv", ["rpent-flywheel", "--help"])

    def unexpected(component, module):
        raise AssertionError("help must not consult the environment")

    monkeypatch.setattr(flywheel_cli, "require", unexpected)

    with pytest.raises(SystemExit) as exit_info:
        flywheel_cli.main()

    assert exit_info.value.code == 0
    assert "usage: rpent-flywheel" in capsys.readouterr().out


def test_help_survives_a_wheel_without_the_component(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    import builtins

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] == "components":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(sys, "argv", ["rpent-flywheel", "--help"])

    assert flywheel_cli.main() == 0

    output = capsys.readouterr().out
    assert "usage: rpent-flywheel" in output
    # A wheel has no manifests, so the command the help names must be one that
    # works from a checkout instead of the `rpent-install` script whose
    # checkout guard rejects a wheel's root.
    assert "./rpent-install.sh install tool-flywheel" in output


def test_flywheel_entry_reports_a_missing_component(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    def missing(component, module):
        raise MissingComponentError(
            f"component {component!r} requires {module!r}, which is not importable"
        )

    monkeypatch.setattr(flywheel_cli, "require", missing)

    assert flywheel_cli.main() == 1
    assert "component 'tool-flywheel' requires" in capsys.readouterr().err


def test_tool_cases_subcommand_skips_lerobot_and_dispatches(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    required: list[tuple[str, str]] = []

    def fake_require(component: str, module: str):
        required.append((component, module))
        if module == "lerobot":
            raise AssertionError("tool-cases must not require lerobot")
        return __import__(module, fromlist=["main"])

    monkeypatch.setattr(flywheel_cli, "require", fake_require)
    monkeypatch.setattr(
        sys, "argv", ["rpent-flywheel", "tool-cases", "move_to", "--help"]
    )
    with pytest.raises(SystemExit) as exit_info:
        flywheel_cli.main()
    assert exit_info.value.code == 0
    assert "usage: rpent-flywheel tool-cases move_to" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["rpent-flywheel", "tool-cases", "unknown_tool"])
    assert flywheel_cli.main() == 2
    assert required == [("tool-flywheel", "components.tools.flywheel.cli")]
    assert "unknown tool 'unknown_tool'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("mode_args", "missing_module"),
    [
        ([], "lerobot"),
        (["--vla"], "lerobot"),
    ],
)
def test_flywheel_entry_reports_missing_mode_dependency(
    mode_args: list[str],
    missing_module: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.setitem(sys.modules, missing_module, None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent-flywheel",
            *mode_args,
            "--input-root",
            str(tmp_path / "in"),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )

    assert flywheel_cli.main() == 1
    assert f"component 'tool-flywheel' requires {missing_module!r}" in caplog.text
