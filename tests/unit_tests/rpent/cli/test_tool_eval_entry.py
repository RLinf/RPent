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

"""``rpent-tool-eval`` discovers ``components.tools.<tool>.eval_spec`` and runs ``ToolEvalRunner``."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.cli import tool_eval as tool_eval_cli
from rpent.install.require import MissingComponentError


def test_tool_eval_dispatch_inference_and_missing_component(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert tool_eval_cli.main(["--help"]) == 0
    assert "Available tools: move_to" in capsys.readouterr().out
    assert tool_eval_cli.main(["no_such_tool"]) == 2
    assert "unknown tool 'no_such_tool'" in capsys.readouterr().err

    calls: list[tuple[str, str, object, list[str], str]] = []
    sentinel_spec = object()
    requested: list[tuple[str, str]] = []

    def fake_require(component: str, module: str):
        requested.append((component, module))
        return SimpleNamespace(get_eval_spec=lambda: sentinel_spec)

    class FakeRunner:
        def __init__(self, spec: object) -> None:
            self.spec = spec

        def run(self, argv: list[str], *, prog: str) -> int:
            component, module = requested[-1]
            calls.append((component, module, self.spec, list(argv), prog))
            return 0

    monkeypatch.setattr(tool_eval_cli, "require", fake_require)
    monkeypatch.setattr(tool_eval_cli, "ToolEvalRunner", FakeRunner)
    assert tool_eval_cli.main(["move_to", "--cases", "a.json"]) == 0
    assert calls[-1] == (
        "tool-move_to",
        "components.tools.move_to.eval_spec",
        sentinel_spec,
        ["--cases", "a.json"],
        "rpent-tool-eval move_to",
    )

    bundle = tmp_path / "bundle.json"
    bundle.write_text(json.dumps({"tool_name": "move_to"}), encoding="utf-8")
    assert tool_eval_cli.main(["--cases", str(bundle)]) == 0
    assert (
        calls[-1][0] == "tool-move_to"
        and calls[-1][2] is sentinel_spec
        and calls[-1][4] == "rpent-tool-eval move_to"
    )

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
