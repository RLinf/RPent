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

"""``rpent-mapping`` delegates to the ``tool-mapping`` component."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from rpent.cli import mapping as mapping_cli
from rpent.install.require import MissingComponentError


def test_mapping_entry_runs_the_component_cli(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple] = []

    def component_main(*args):
        calls.append(args)
        return 3

    monkeypatch.setattr(sys, "argv", ["rpent-mapping", "init-template"])
    monkeypatch.setattr(
        mapping_cli,
        "require",
        lambda component, module: SimpleNamespace(main=component_main),
    )

    assert mapping_cli.main() == 3
    assert calls == [()]


@pytest.mark.parametrize("args", [[], ["refine-depth"]])
def test_help_works_without_the_component_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str]
):
    monkeypatch.setattr(sys, "argv", ["rpent-mapping", *args, "--help"])
    for name in ("torch", "mdm", "xformers"):
        monkeypatch.setitem(sys.modules, name, None)

    def unexpected(component, module):
        raise AssertionError("help must not consult the environment")

    monkeypatch.setattr(mapping_cli, "require", unexpected)

    with pytest.raises(SystemExit) as exit_info:
        mapping_cli.main()

    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "usage: rpent-mapping" in output
    assert "refine-depth" in output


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
    monkeypatch.setattr(sys, "argv", ["rpent-mapping", "--help"])

    assert mapping_cli.main() == 0

    output = capsys.readouterr().out
    assert "usage: rpent-mapping" in output
    assert "./rpent-install.sh install tool-mapping --venv .venv-mapping" in output
    assert "refine-depth" in output
    assert "install tool-mapping_lingbot" in output


@pytest.mark.parametrize(
    ("command", "target"),
    [("init-template", "tool-mapping"), ("refine-depth", "tool-mapping_lingbot")],
)
def test_mapping_entry_reports_a_missing_component(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command, target
):
    monkeypatch.setattr(sys, "argv", ["rpent-mapping", command])

    def missing(component, module):
        raise MissingComponentError(
            f"component {component!r} requires {module!r}, which is not importable"
        )

    monkeypatch.setattr(mapping_cli, "require", missing)

    assert mapping_cli.main() == 1
    assert f"component {target!r} requires" in capsys.readouterr().err
