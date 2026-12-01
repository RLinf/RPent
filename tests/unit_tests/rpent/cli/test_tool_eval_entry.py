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

"""``rpent-tool-eval`` dispatches dynamically to ``components.tools.<tool>.eval``."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.cli import tool_eval as tool_eval_cli
from rpent.install.require import MissingComponentError


def test_tool_eval_dispatches_explicit_tool_and_infers_from_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, list[str], str]] = []

    def fake_require(component: str, module: str):
        def fake_main(argv, *, prog: str):
            calls.append((component, module, list(argv), prog))
            return 0

        return SimpleNamespace(main=fake_main)

    monkeypatch.setattr(tool_eval_cli, "require", fake_require)

    assert tool_eval_cli.main(["move_to", "--cases", "a.json", "--no-progress"]) == 0
    assert calls[-1] == (
        "tool-move_to",
        "components.tools.move_to.eval",
        ["--cases", "a.json", "--no-progress"],
        "rpent-tool-eval move_to",
    )

    bundle = tmp_path / "bundle.json"
    bundle.write_text(
        json.dumps({"tool_name": "move_to", "robot": "libero"}), encoding="utf-8"
    )
    assert tool_eval_cli.main(["--cases", str(bundle), "--no-progress"]) == 0
    assert calls[-1] == (
        "tool-move_to",
        "components.tools.move_to.eval",
        ["--cases", str(bundle), "--no-progress"],
        "rpent-tool-eval move_to",
    )


def test_tool_eval_help_and_error_paths(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert tool_eval_cli.main(["--help"]) == 0
    assert "Available tools: move_to" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exit_info:
        tool_eval_cli.main(["move_to", "--help"])
    assert exit_info.value.code == 0
    help_out = capsys.readouterr().out
    assert "usage: rpent-tool-eval move_to" in help_out
    assert "--include-unreachable" not in help_out

    assert tool_eval_cli.main(["no_such_tool"]) == 2
    assert "unknown tool 'no_such_tool'" in capsys.readouterr().err

    # Core-only wheel degrades cleanly on --help and reports missing component on run.
    real_import = builtins.__import__

    def no_components(name, *args, **kwargs):
        if name.split(".")[0] == "components":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_components)
    assert tool_eval_cli.main(["--help"]) == 0
    assert "./rpent-install.sh install tool-<name>" in capsys.readouterr().out

    monkeypatch.setattr(
        tool_eval_cli,
        "require",
        lambda component, module: (_ for _ in ()).throw(
            MissingComponentError(f"component {component!r} requires {module!r}")
        ),
    )
    assert tool_eval_cli.main(["move_to", "--cases", "a.json"]) == 1
    assert "component 'tool-move_to' requires" in capsys.readouterr().err
