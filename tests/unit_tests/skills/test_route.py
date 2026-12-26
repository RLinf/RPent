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

import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ROUTE_SCRIPT = REPO_ROOT / ".agents/skills/route.py"
SHARED_AST_SCRIPT = REPO_ROOT / ".agents/skills/_shared_ast.py"
route = runpy.run_path(str(ROUTE_SCRIPT))
shared_ast = runpy.run_path(str(SHARED_AST_SCRIPT))


def test_load_areas_discovers_all_rpent_area_skills():
    areas = {a.name: a for a in route["load_areas"]()}
    assert set(areas) == {"code", "docs", "robots"}
    assert areas["code"].owns("rpent/cli/main.py")
    assert areas["code"].owns("tests/unit_tests/skills/test_route.py")
    assert areas["code"].owns("rpent-install.sh")
    assert areas["code"].owns("MANIFEST.in")
    assert areas["code"].owns(".pre-commit-config.yaml")
    assert areas["docs"].owns("docs/source-en/rst_source/simulators/libero.rst")
    assert areas["docs"].owns("README.zh-CN.md")
    assert areas["docs"].owns("CONTRIBUTING.md")
    assert areas["robots"].owns("robots/libero/robot_spec.py")
    assert areas["robots"].owns("rpent/install/manifest.py")
    assert areas["robots"].owns("rpent/cli/checkout.py")
    assert areas["robots"].owns("rpent/cli/entry.py")
    assert areas["robots"].owns("cli/pyproject.toml")
    assert areas["robots"].owns("requirements/install.sh")
    assert areas["robots"].owns("rpent-install.sh")
    assert areas["robots"].owns("setup.py")
    assert areas["robots"].owns("MANIFEST.in")
    assert areas["robots"].owns("tests/tooling/layout.py")
    assert areas["robots"].owns("pyproject.toml")
    assert areas["robots"].owns(".github/workflows/embodied-gpu-e2e.yml")
    assert areas["robots"].owns(".github/workflows/optin-gpu-e2e.yml")
    assert areas["robots"].owns(".github/workflows/package.yml")
    assert not areas["docs"].owns("rpent/cli/main.py")


def test_route_source_does_not_hardcode_area_names():
    source = ROUTE_SCRIPT.read_text(encoding="utf-8")
    assert re.search(r'["\'](?:docs|robots)["\']', source) is None


def test_ci_targets_global_files_are_routed_by_robots_skill():
    ci_targets = runpy.run_path(str(REPO_ROOT / "tests/tooling/ci_targets.py"))
    areas = {a.name: a for a in route["load_areas"]()}
    robots = areas["robots"]
    for rel in (
        *ci_targets["_INSTALL_GLOBAL_FILES"],
        *ci_targets["_RUNTIME_GLOBAL_FILES"],
    ):
        assert robots.owns(rel), f"robots skill paths: missing CI target file {rel}"
    for prefix in ci_targets["_INSTALL_GLOBAL_PREFIXES"]:
        for sample in (f"{prefix}sample.py", f"{prefix}pyproject.toml"):
            assert robots.owns(sample), (
                f"robots skill paths: missing CI target prefix {prefix!r}"
            )


def test_read_paths_handles_comments_and_rejects_inline_lists(tmp_path):
    skill = tmp_path / "SKILL.md"
    skill.write_text(
        "---\n"
        "name: sample\n"
        "paths:\n"
        "  # block comment inside list\n"
        "  - rpent/**  # inline comment\n"
        '  - "foo#bar/**"  # quoted hash preserved\n'
        "  - '**/*.py'\n"
        "---\n",
        encoding="utf-8",
    )
    assert route["read_paths"](skill) == ("rpent/**", "foo#bar/**", "**/*.py")

    bad_skill = tmp_path / "BAD.md"
    bad_skill.write_text("---\nname: bad\npaths: [rpent/**]\n---\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="must be a YAML block list"):
        route["read_paths"](bad_skill)


def test_strip_yaml_comment_handles_escaped_double_quotes():
    assert route["_strip_yaml_comment"]('"a\\"b # c" # real') == '"a\\"b # c"'
    assert route["_strip_yaml_comment"]("plain # comment") == "plain"


def test_select_rejects_path_outside_repo_root(tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    args = route["check_parser"]("test").parse_args(["--base", "HEAD", str(outside)])
    with pytest.raises(SystemExit, match="lies outside repository root"):
        route["select"]("code", args)


def test_git_reports_actionable_error_on_partial_clone_missing_blob(monkeypatch):
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            128,
            stdout="",
            stderr="fatal: could not fetch abcdef from promisor remote\n",
        )

    monkeypatch.setattr(route["subprocess"], "run", fake_run)
    with pytest.raises(SystemExit, match="partial clone.*git fetch"):
        route["git"]("diff", "HEAD")


def test_skill_tables_in_agents_md_and_skills_readme_match_discovered_skills():
    skills_dir = REPO_ROOT / ".agents/skills"
    discovered = sorted(p.parent.name for p in skills_dir.glob("*/SKILL.md"))
    area_names = {a.name for a in route["load_areas"]()}
    assert set(discovered) >= area_names

    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    readme_text = (skills_dir / "README.md").read_text(encoding="utf-8")
    for name in discovered:
        assert f"| `{name}` |" in agents_text, (
            f"AGENTS.md Skills table is missing skill {name!r}"
        )
        assert f"| [{name}]({name}/SKILL.md) |" in readme_text, (
            f".agents/skills/README.md table is missing skill {name!r}"
        )


def test_skill_frontmatter_names_and_relative_links_are_valid():
    skills_dir = REPO_ROOT / ".agents/skills"
    link_re = re.compile(r"\[[^\]]+\]\(([^)#]+?)(?:#[^)]*)?\)")
    for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
        text = skill_md.read_text(encoding="utf-8")
        name_match = re.search(r"^name:\s*(\S+)\s*$", text, re.MULTILINE)
        assert name_match is not None, f"{skill_md} missing frontmatter name"
        assert name_match.group(1) == skill_md.parent.name

    for md in sorted(skills_dir.rglob("*.md")):
        text = md.read_text(encoding="utf-8")
        for match in link_re.finditer(text):
            target = match.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md.parent / target).resolve()
            assert resolved.exists(), f"broken link {target!r} in {md}"


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        ("rpent/**", "rpent/cli/main.py", True),
        ("rpent/**", "robots/libero/robot_spec.py", False),
        ("**/*.py", "top.py", True),
        ("**/*.py", "a/b/c.py", True),
        ("*.py", "a/b.py", False),
        (
            ".github/workflows/embodied-gpu-e2e*.yml",
            ".github/workflows/embodied-gpu-e2e-extra.yml",
            True,
        ),
        ("docs/source-?/index.rst", "docs/source-e/index.rst", True),
    ],
)
def test_glob_regex_matches_single_and_recursive_globs(pattern, path, expected):
    assert bool(route["glob_regex"](pattern).match(path)) is expected


def test_finding_validation_and_report_exit_codes(capsys):
    Finding = route["Finding"]
    with pytest.raises(ValueError, match="severity must be one of"):
        Finding("invalid", "x.py", 1, "code/x", "msg")

    minor = Finding("minor", "x.py", 10, "code/style", "minor note")
    major = Finding("major", "a.py", None, "code/init", "missing init")
    assert route["report"]("code", [minor]) == 0
    assert "code: 1 minor" in capsys.readouterr().out

    assert route["report"]("code", [minor, major, major]) == 1
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    # Most severe first and deduplicated.
    assert lines[0] == "major a.py code/init: missing init"
    assert lines[1] == "minor x.py:10 code/style: minor note"
    assert lines[2] == "code: 1 major, 1 minor"


def test_selection_filters_modified_lines_but_keeps_added_files(tmp_path, monkeypatch):
    subprocess.run(
        ["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    tracked = tmp_path / "mod.py"
    tracked.write_text("line1\nline2\n", encoding="utf-8")
    subprocess.run(["git", "add", "mod.py"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True
    )

    tracked.write_text("line1\nline2\nline3\n", encoding="utf-8")
    (tmp_path / "new.py").write_text("new_line\n", encoding="utf-8")

    monkeypatch.setitem(route["git"].__globals__, "REPO_ROOT", tmp_path)
    route["_added_lines_for"].cache_clear()

    Change = route["Change"]
    Finding = route["Finding"]
    Selection = route["Selection"]
    sel = Selection("main", (Change("M", "mod.py"), Change("A", "new.py")), False)
    findings = [
        Finding("minor", "mod.py", 1, "r/old", "old line"),
        Finding("minor", "mod.py", 3, "r/new", "added line"),
        Finding("minor", "new.py", 1, "r/added", "untracked file"),
        Finding("major", "mod.py", None, "r/file", "file-level"),
        Finding("major", "untouched.py", 5, "r/untouched-line", "pre-existing line"),
        Finding("major", "untouched.py", None, "r/untouched-file", "package-level"),
    ]
    kept = sel.relevant(findings)
    assert [f.rule for f in kept] == [
        "r/new",
        "r/added",
        "r/file",
        "r/untouched-file",
    ]

    all_sel = Selection("main", (Change("M", "mod.py"), Change("A", "new.py")), True)
    assert len(all_sel.relevant(findings)) == len(findings)


def test_selection_tracks_renames_without_flagging_unchanged_lines(
    tmp_path, monkeypatch
):
    subprocess.run(
        ["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    old_doc = tmp_path / "docs" / "old.rst"
    old_doc.parent.mkdir(parents=True)
    old_doc.write_text(
        "Title\n=====\n\nLine four.\nLine five.\nLine six.\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "docs/old.rst"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True
    )

    subprocess.run(
        ["git", "mv", "docs/old.rst", "docs/new.rst"], cwd=tmp_path, check=True
    )
    monkeypatch.setitem(route["git"].__globals__, "REPO_ROOT", tmp_path)
    route["_added_lines_for"].cache_clear()

    changed = route["changes"]("main")
    assert changed == [route["Change"]("R", "docs/new.rst", "docs/old.rst")]
    assert route["added_lines"]("main", "docs/new.rst", "docs/old.rst") == frozenset()

    Finding = route["Finding"]
    sel = route["Selection"]("main", tuple(changed), False)
    preexisting = [Finding("major", "docs/new.rst", 4, "docs/code-name", "old line")]
    assert sel.relevant(preexisting) == []

    # Adding one line to the moved file flags only the added line, including via select().
    new_doc = tmp_path / "docs" / "new.rst"
    new_doc.write_text(
        "Title\n=====\n\nLine four.\nLine five.\nLine six.\nLine seven.\n",
        encoding="utf-8",
    )
    route["_added_lines_for"].cache_clear()
    args = route["check_parser"]("test").parse_args(["--base", "main", str(new_doc)])
    selected = route["select"]("docs", args)
    assert selected.changes == (route["Change"]("R", "docs/new.rst", "docs/old.rst"),)
    kept = selected.relevant(
        [
            Finding("major", "docs/new.rst", 4, "docs/code-name", "old line"),
            Finding("major", "docs/new.rst", 7, "docs/code-name", "added line"),
        ]
    )
    assert [f.line for f in kept] == [7]


def test_session_once_deduplicates_within_session_only(tmp_path, monkeypatch):
    monkeypatch.delenv("RPENT_ROUTE_SESSION_DIR", raising=False)
    assert route["session_once"]("layout:repo") is True
    assert route["session_once"]("layout:repo") is True

    monkeypatch.setenv("RPENT_ROUTE_SESSION_DIR", str(tmp_path))
    assert route["session_once"]("layout:repo") is True
    assert route["session_once"]("layout:repo") is False
    assert route["session_once"]("bash-n:repo:run.sh") is True


def test_run_layout_check_falls_back_when_root_lacks_layout_module(tmp_path):
    bad_pkg = tmp_path / "rpent" / "proj_v1"
    bad_pkg.mkdir(parents=True)
    (bad_pkg / "__init__.py").write_text("", encoding="utf-8")
    findings = route["run_layout_check"]("code/layout", tmp_path)
    assert len(findings) == 1
    assert findings[0].rule == "code/layout"
    assert "rpent/proj_v1" in findings[0].message


def test_run_layout_check_skips_when_optional_dependency_or_python39(
    tmp_path, monkeypatch, capsys
):
    def fake_run_missing_mod(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="",
            stderr="Traceback (most recent call last):\nModuleNotFoundError: No module named 'tomli'\n",
        )

    monkeypatch.setattr(route["subprocess"], "run", fake_run_missing_mod)
    assert route["run_layout_check"]("code/layout", tmp_path) == []
    assert "skipped: layout check needs tomli" in capsys.readouterr().out

    def fake_run_py39(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="",
            stderr="AttributeError: module 'sys' has no attribute 'stdlib_module_names'\n",
        )

    monkeypatch.setattr(route["subprocess"], "run", fake_run_py39)
    assert route["run_layout_check"]("code/layout", tmp_path) == []
    assert "skipped: layout check requires Python >=3.10" in capsys.readouterr().out


def test_iter_defensive_attr_probes_matches_multiline_continuation_lines():
    source = (
        "class Service:\n"
        "    def run(self, obj):\n"
        "        return getattr(\n"
        "            self,\n"
        "            'attr',\n"
        "            None,\n"
        "        )\n"
    )
    # Only continuation line 6 (the default argument) is in allowed_lines.
    probes = shared_ast["iter_defensive_attr_probes"](
        source, "rpent/demo.py", allowed_lines=frozenset({6})
    )
    assert len(probes) == 1
    assert probes[0][0] == 3
    assert probes[0][1] is True


def test_route_check_dispatches_generic_ci_gates_and_ci_triggers(monkeypatch):
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(route["subprocess"], "run", fake_run)
    monkeypatch.setitem(
        route["main"].__globals__, "merge_base", lambda base: "abcdef123456"
    )
    monkeypatch.setitem(
        route["main"].__globals__,
        "changes",
        lambda base: [route["Change"]("M", "components/tools/rgbd/observation.py")],
    )

    assert route["main"](["check", "--base", "main"]) == 0
    # Product .py change triggers docs --ci via frontmatter ci_triggers:, without naming areas in route.py.
    assert any(cmd[1].endswith("/docs/check.py") and "--ci" in cmd for cmd in seen_cmds)
    assert not any(
        cmd[1].endswith("/robots/check.py") and "--ci" in cmd for cmd in seen_cmds
    )

    seen_cmds.clear()
    assert route["main"](["check", "--ci", "--base", "main"]) == 0
    for area_name in ("code", "docs", "robots"):
        assert any(
            cmd[1].endswith(f"/{area_name}/check.py") and "--ci" in cmd
            for cmd in seen_cmds
        )


def test_route_ci_triggers_skips_repo_wide_gate_when_area_already_routed(monkeypatch):
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(route["subprocess"], "run", fake_run)
    monkeypatch.setitem(
        route["main"].__globals__, "merge_base", lambda base: "abcdef123456"
    )
    monkeypatch.setitem(
        route["main"].__globals__,
        "changes",
        lambda base: [
            route["Change"]("M", "components/tools/rgbd/observation.py"),
            route["Change"]("M", "docs/source-en/rst_source/guides/demo.rst"),
        ],
    )

    assert route["main"](["check", "--base", "main"]) == 0
    docs_cmds = [cmd for cmd in seen_cmds if cmd[1].endswith("/docs/check.py")]
    assert len(docs_cmds) == 1
    assert "--ci" not in docs_cmds[0]


def test_find_venv_python_and_route_test_command(tmp_path, monkeypatch, capsys):
    main_repo = tmp_path / "main-repo"
    worktree = tmp_path / "worktree"
    (main_repo / ".git").mkdir(parents=True)
    shared_py = main_repo / ".venv-unit-cpu" / "bin" / "python"
    shared_py.parent.mkdir(parents=True)
    shared_py.write_text("", encoding="utf-8")
    # Empty local venv dir without bin/python must be skipped in favor of main worktree.
    (worktree / ".venv-unit-cpu").mkdir(parents=True)

    seen_pytest_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["git", "rev-parse", "--git-common-dir"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"{main_repo / '.git'}\n", stderr=""
            )
        if len(cmd) >= 3 and cmd[1] == "-c" and "pytest" in cmd[2]:
            # Both shared_py and sys.executable support pytest; shared_py must win
            # over system sys.executable so project deps are preferred.
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if len(cmd) >= 3 and cmd[1:3] == ["-m", "pytest"]:
            seen_pytest_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.delenv("RPENT_TEST_VENV", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setattr(route["_shared_venv"].subprocess, "run", fake_run)
    monkeypatch.setattr(route["subprocess"], "run", fake_run)
    monkeypatch.setitem(route["main"].__globals__, "REPO_ROOT", worktree)

    assert route["main"](["test", "--help"]) == 0
    assert "--print-python" in capsys.readouterr().out

    found = route["_shared_venv"].find_venv_python(
        (".venv-unit-cpu", ".venv-dev", ".venv"),
        modules=("pytest",),
        root=worktree,
        explicit_env="RPENT_TEST_VENV",
        allow_current=True,
    )
    assert found == shared_py

    assert route["main"](["test", "--print-python"]) == 0
    assert capsys.readouterr().out.strip() == str(shared_py)

    assert route["main"](["test", "tests/unit_tests/skills", "-k", "demo", "-x"]) == 0
    assert seen_pytest_cmds == [
        [str(shared_py), "-m", "pytest", "tests/unit_tests/skills", "-k", "demo", "-x"]
    ]

    # Leading '--' separator is stripped before forwarding to pytest; extra args with --print-python fail.
    seen_pytest_cmds.clear()
    assert route["main"](["test", "--", "-k", "demo"]) == 0
    assert seen_pytest_cmds == [[str(shared_py), "-m", "pytest", "-k", "demo"]]
    assert route["main"](["test", "--print-python", "tests/unit_tests/skills"]) == 2
    assert "does not accept extra" in capsys.readouterr().err

    # Flags before 'test' must error cleanly instead of falling through into 'check'.
    with pytest.raises(SystemExit) as exc_info:
        route["main"](["--base", "main", "test"])
    assert exc_info.value.code == 2

    # When no environment has pytest, route.py test exits 2 with an actionable hint.
    monkeypatch.setattr(
        route["subprocess"],
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="No module named pytest"
        ),
    )
    assert route["main"](["test"]) == 2
    assert "pytest not found" in capsys.readouterr().err


def test_find_venv_python_handles_symlinked_venvs_and_explicit_env_fail_closed(
    tmp_path, monkeypatch
):
    # Two distinct venvs whose bin/python symlinks share the same base sys.executable
    # must NOT be collapsed by resolve() deduplication.
    base_py = Path(sys.executable)
    venv_a = tmp_path / ".venv-unit-cpu" / "bin"
    venv_b = tmp_path / ".venv-dev" / "bin"
    venv_a.mkdir(parents=True)
    venv_b.mkdir(parents=True)
    py_a = venv_a / "python"
    py_b = venv_b / "python"
    py_a.symlink_to(base_py)
    py_b.symlink_to(base_py)

    probed: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["git", "rev-parse", "--git-common-dir"]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
        if len(cmd) >= 3 and cmd[1] == "-c":
            probed.append(cmd[0])
            # First symlinked venv fails; second symlinked venv succeeds.
            rc = 0 if cmd[0] == str(py_b) else 1
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.delenv("RPENT_TEST_VENV", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    found = route["_shared_venv"].find_venv_python(
        (".venv-unit-cpu", ".venv-dev"),
        modules=("pytest",),
        root=tmp_path,
        explicit_env="RPENT_TEST_VENV",
        allow_current=False,
        run=fake_run,
    )
    assert found == py_b
    assert probed == [str(py_a), str(py_b)]

    # Explicit RPENT_TEST_VENV pointing to a venv without pytest must fail closed
    # instead of silently falling back to .venv-dev.
    probed.clear()
    monkeypatch.setenv("RPENT_TEST_VENV", str(tmp_path / ".venv-unit-cpu"))
    assert (
        route["_shared_venv"].find_venv_python(
            (".venv-unit-cpu", ".venv-dev"),
            modules=("pytest",),
            root=tmp_path,
            explicit_env="RPENT_TEST_VENV",
            allow_current=True,
            run=fake_run,
        )
        is None
    )
    assert probed == [str(py_a)]


def test_route_check_surfaces_skipped_checks_in_final_summary(monkeypatch, capsys):
    monkeypatch.setitem(
        route["main"].__globals__, "merge_base", lambda base: "abcdef123456"
    )
    monkeypatch.setitem(
        route["main"].__globals__,
        "changes",
        lambda base: [route["Change"]("M", "docs/source-en/rst_source/guides/cli.rst")],
    )

    def fake_run_with_skip(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=(
                "skipped: Sphinx build needs .docs-venv\n"
                "skipped: Sphinx build needs .docs-venv\n"
                "docs: no findings\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(route["subprocess"], "run", fake_run_with_skip)
    assert route["main"](["check", "--base", "main"]) == 0
    out = capsys.readouterr().out
    assert "Skipped checks (1):" in out
    assert "- docs: Sphinx build needs .docs-venv" in out
    assert "No critical or major findings (1 skipped)." in out

    # When a child fails alongside a skipped check, both failure and skipped count show.
    def fake_run_fail_and_skip(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="skipped: docutils missing\nmajor docs/x.rst docs/r: fail\n",
            stderr="",
        )

    monkeypatch.setattr(route["subprocess"], "run", fake_run_fail_and_skip)
    assert route["main"](["check", "--base", "main"]) == 1
    fail_out = capsys.readouterr().out
    assert "Skipped checks (1):" in fail_out
    assert "Checks with critical or major findings: docs (1 skipped)" in fail_out

    # Clean run with no skipped lines omits the skipped section cleanly.
    monkeypatch.setattr(
        route["subprocess"],
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )
    assert route["main"](["check", "--base", "main"]) == 0
    clean_out = capsys.readouterr().out
    assert "Skipped checks" not in clean_out
    assert "No critical or major findings." in clean_out
