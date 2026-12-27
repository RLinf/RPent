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

from __future__ import annotations

import datetime
import runpy
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
code_check = runpy.run_path(str(REPO_ROOT / ".agents/skills/code/check.py"))
route = runpy.run_path(str(REPO_ROOT / ".agents/skills/route.py"))


def test_check_init_detects_missing_init_and_passes_repo(tmp_path):
    assert code_check["check_init"](REPO_ROOT) == []

    pkg = tmp_path / "rpent" / "new_pkg"
    pkg.mkdir(parents=True)
    (pkg / "mod.py").write_text("x = 1\n", encoding="utf-8")
    findings = code_check["check_init"](tmp_path)
    assert len(findings) == 1
    assert findings[0].rule == "code/init"
    assert findings[0].path == "rpent/new_pkg"


def test_check_header_validates_rpent_copyright_and_year(tmp_path):
    year = datetime.date.today().year
    good = tmp_path / "good.py"
    good.write_text(f"# Copyright {year} The RPent Authors.\n", encoding="utf-8")
    assert code_check["check_header"]("good.py", tmp_path) == []

    old = tmp_path / "old.py"
    old.write_text("# Copyright 2020 The RPent Authors.\n", encoding="utf-8")
    old_findings = code_check["check_header"]("old.py", tmp_path)
    assert len(old_findings) == 1
    assert old_findings[0].severity == "minor"

    missing = tmp_path / "missing.py"
    missing.write_text("x = 1\n", encoding="utf-8")
    missing_findings = code_check["check_header"]("missing.py", tmp_path)
    assert len(missing_findings) == 1
    assert missing_findings[0].severity == "major"


def test_check_test_layout_flags_top_level_unit_test_file():
    Change = route["Change"]
    top = code_check["check_test_layout"](Change("A", "tests/unit_tests/test_stray.py"))
    assert len(top) == 1
    assert top[0].rule == "code/test-layout"

    nested = code_check["check_test_layout"](
        Change("A", "tests/unit_tests/rpent/cli/test_foo.py")
    )
    assert nested == []


def test_check_shell_syntax_detects_broken_bash_script(tmp_path):
    ok = tmp_path / "ok.sh"
    ok.write_text("#!/usr/bin/env bash\necho hi\n", encoding="utf-8")
    assert code_check["check_shell_syntax"]("ok.sh", tmp_path) == []

    bad = tmp_path / "bad.sh"
    bad.write_text("#!/usr/bin/env bash\nif [[ true; then\n", encoding="utf-8")
    findings = code_check["check_shell_syntax"]("bad.sh", tmp_path)
    assert len(findings) == 1
    assert findings[0].severity == "critical"
    assert findings[0].rule == "code/shell-syntax"


def test_check_defensive_attr_probes_flags_self_and_exempts_args_namespace(tmp_path):
    mod = tmp_path / "rpent" / "demo.py"
    mod.parent.mkdir(parents=True)
    mod.write_text(
        "class Foo:\n"
        "    def bar(self, obj, args):\n"
        "        a = hasattr(self, 'x')\n"
        "        b = getattr(self, 'y', None)\n"
        "        c = getattr(obj, 'z', None)\n"
        "        d = getattr(args, 'planner', None)\n"
        "        return (a, b, c, d)\n",
        encoding="utf-8",
    )
    sel = route["Selection"]("main", (route["Change"]("A", "rpent/demo.py"),), True)
    findings = code_check["check_defensive_attr_probes"](sel, tmp_path)
    by_line = {f.line: f for f in findings}
    assert sorted(by_line) == [3, 4, 5]
    assert by_line[3].severity == "major"
    assert by_line[4].severity == "major"
    assert by_line[5].severity == "minor"
    assert all(f.rule == "code/defensive-attr-probe" for f in findings)


def test_check_no_print_flags_runtime_and_allows_cli_and_main_guard(tmp_path):
    runtime_mod = tmp_path / "rpent" / "planner" / "demo.py"
    runtime_mod.parent.mkdir(parents=True)
    runtime_mod.write_text(
        "def run():\n"
        "    print('bad')\n"
        "    print('ok noqa')  # noqa: T201\n"
        "    print('ok bare noqa')  # noqa\n"
        "    print(\n"
        "        'ok multiline',\n"
        "    )  # noqa: T201\n"
        "    print('wrong code')  # noqa: E501\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    print('ok in main')\n",
        encoding="utf-8",
    )
    cli_mod = tmp_path / "rpent" / "cli" / "demo_cli.py"
    cli_mod.parent.mkdir(parents=True)
    cli_mod.write_text("def main():\n    print('ok in cli')\n", encoding="utf-8")

    exempt_rel_paths = (
        "rpent/install/installer.py",
        "rpent/tools/human_in_the_loop.py",
        "rpent/utils/logging.py",
        "rpent/utils/rpc/rpc_facade.py",
    )
    for rel in exempt_rel_paths:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            "def emit():\n    print('ok terminal io')\n", encoding="utf-8"
        )

    sel = route["Selection"](
        "main",
        (
            route["Change"]("A", "rpent/planner/demo.py"),
            route["Change"]("A", "rpent/cli/demo_cli.py"),
            *(route["Change"]("A", rel) for rel in exempt_rel_paths),
        ),
        True,
    )
    findings = code_check["check_no_print"](sel, tmp_path)
    assert [(f.path, f.line, f.severity, f.rule) for f in findings] == [
        ("rpent/planner/demo.py", 2, "major", "code/no-print"),
        ("rpent/planner/demo.py", 8, "major", "code/no-print"),
    ]


def test_check_layout_passes_real_repo():
    assert code_check["check_layout"](REPO_ROOT) == []


def test_code_check_runs_layout_for_changed_non_package_file(monkeypatch):
    sel = route["Selection"](
        "main",
        (route["Change"]("M", "tests/unit_tests/skills/test_route.py"),),
        False,
    )
    called: list[str] = []
    globals_ = code_check["main"].__globals__
    monkeypatch.setattr(globals_["route"], "select", lambda area, args: sel)
    monkeypatch.setitem(
        globals_, "check_pre_commit", lambda paths, *, fix=False: ([], False)
    )
    monkeypatch.setitem(globals_, "check_init", lambda: called.append("init") or [])
    monkeypatch.setitem(globals_, "check_layout", lambda: called.append("layout") or [])
    monkeypatch.setitem(globals_, "check_defensive_attr_probes", lambda selection: [])
    monkeypatch.setitem(globals_, "check_no_print", lambda selection: [])
    assert code_check["main"]([]) == 0
    assert called == ["layout"]


def test_check_pre_commit_is_readonly_by_default_and_fixes_only_with_flag(monkeypatch):
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(code_check["shutil"], "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(code_check["subprocess"], "run", fake_run)

    # Default mode must never invoke pre-commit or --fix; it runs read-only ruff checks.
    findings, ran_pre_commit = code_check["check_pre_commit"](["rpent/demo.py"])
    assert findings == []
    assert ran_pre_commit is False
    assert seen_cmds == [
        ["ruff", "check", "--preview", "rpent/demo.py"],
        ["ruff", "format", "--check", "rpent/demo.py"],
    ]

    # Explicit fix=True invokes pre-commit when available.
    seen_cmds.clear()
    findings, ran_pre_commit = code_check["check_pre_commit"](
        ["rpent/demo.py"], fix=True
    )
    assert findings == []
    assert ran_pre_commit is True
    assert seen_cmds == [["pre-commit", "run", "--files", "rpent/demo.py"]]


def test_code_check_ci_runs_init_and_layout():
    assert code_check["main"](["--ci"]) == 0
