#!/usr/bin/env python3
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

"""Check changed RPent code: lint, layout, headers, AST guards, test layout, shell syntax.

Usage::

    python3 .agents/skills/code/check.py            # files changed against main
    python3 .agents/skills/code/check.py FILE ...

``pre-commit`` runs Ruff with ``--fix``, so it may rewrite files in place; run
the check again after it does.
"""

from __future__ import annotations

import ast
import datetime
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import route  # noqa: E402

HEADER = re.compile(r"# Copyright (\d{4}) The RPent Authors\.")
PACKAGE_ROOTS = ("rpent", "robots", "components")
STANDALONE_SCRIPT_DIRS = frozenset({"robots/dual_franka/calibration"})
NAMESPACE_TARGET_NAMES = frozenset({"args", "ns", "namespace", "parsed_args"})


def check_pre_commit(paths: list[str]) -> tuple[list[route.Finding], bool]:
    """Run pre-commit (or ruff fallback) on the changed files.

    Returns ``(findings, ran_pre_commit)`` so the caller knows whether the
    pre-commit ``check-layout`` hook already ran.
    """
    if shutil.which("pre-commit"):
        result = subprocess.run(
            ["pre-commit", "run", "--files", *paths],
            cwd=route.REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return [], True
        print(result.stdout + result.stderr)
        return [
            route.Finding(
                "major",
                ".pre-commit-config.yaml",
                None,
                "code/pre-commit",
                "pre-commit failed on the changed files (output above); fix what it reports",
            )
        ], True

    py_paths = [p for p in paths if p.endswith(".py")]
    if py_paths and shutil.which("ruff"):
        findings: list[route.Finding] = []
        check_res = subprocess.run(
            ["ruff", "check", "--preview", *py_paths],
            cwd=route.REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if check_res.returncode != 0:
            print(check_res.stdout + check_res.stderr)
            findings.append(
                route.Finding(
                    "major",
                    "pyproject.toml",
                    None,
                    "code/pre-commit",
                    "ruff check --preview failed on changed Python files (output above)",
                )
            )
        fmt_res = subprocess.run(
            ["ruff", "format", "--check", *py_paths],
            cwd=route.REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if fmt_res.returncode != 0:
            print(fmt_res.stdout + fmt_res.stderr)
            findings.append(
                route.Finding(
                    "major",
                    "pyproject.toml",
                    None,
                    "code/pre-commit",
                    "ruff format --check failed on changed Python files (output above)",
                )
            )
        return findings, False

    print(
        "skipped: pre-commit (and ruff) not installed (uv pip install pre-commit==4.6.2)"
    )
    return [], False


def check_layout(root: Path | None = None) -> list[route.Finding]:
    """Run ``tests.tooling.layout`` component, import-boundary, and lazy-entry checks."""
    base = (root or route.REPO_ROOT).resolve()
    layout_file = base / "tests" / "tooling" / "layout.py"
    if not layout_file.is_file():
        return []
    result = subprocess.run(
        [sys.executable, "-m", "tests.tooling.layout", "--root", str(base)],
        cwd=base,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return []
    findings: list[route.Finding] = []
    for line in result.stdout.splitlines():
        match = re.match(r"^([^:]+?)(?::(\d+))?: (error|warning): (.+)$", line)
        if not match:
            continue
        rel, raw_line, level, message = match.groups()
        findings.append(
            route.Finding(
                "major" if level == "error" else "minor",
                rel,
                int(raw_line) if raw_line else None,
                "code/layout",
                message,
            )
        )
    if not findings:
        detail = (result.stderr.strip() or result.stdout.strip())[:300]
        findings.append(
            route.Finding(
                "major",
                "tests/tooling/layout.py",
                None,
                "code/layout",
                detail or f"layout check exited {result.returncode}",
            )
        )
    return findings


def check_init(root: Path | None = None) -> list[route.Finding]:
    """Every directory with Python files under rpent/, robots/, components/ needs __init__.py."""
    base = root or route.REPO_ROOT
    findings: list[route.Finding] = []
    for pkg in PACKAGE_ROOTS:
        pkg_dir = base / pkg
        if not pkg_dir.is_dir():
            continue
        for directory in sorted(
            [pkg_dir, *(p for p in pkg_dir.rglob("*") if p.is_dir())]
        ):
            if "__pycache__" in directory.parts:
                continue
            rel_dir = directory.relative_to(base).as_posix()
            if rel_dir in STANDALONE_SCRIPT_DIRS:
                continue
            if (
                any(directory.glob("*.py"))
                and not (directory / "__init__.py").is_file()
            ):
                findings.append(
                    route.Finding(
                        "major",
                        rel_dir,
                        None,
                        "code/init",
                        "has Python files but no __init__.py",
                    )
                )
    return findings


def check_header(path: str, root: Path | None = None) -> list[route.Finding]:
    """Check Apache-2.0 RPent copyright header on a new Python file."""
    base = root or route.REPO_ROOT
    head = (base / path).read_text(encoding="utf-8").splitlines()[:5]
    years = [m[1] for line in head if (m := HEADER.match(line))]
    if not years:
        return [
            route.Finding(
                "major",
                path,
                1,
                "code/license",
                "new file without '# Copyright <year> The RPent Authors.'; "
                "a vendored file keeps its upstream header",
            )
        ]
    year = str(datetime.date.today().year)
    if years[0] != year:
        return [
            route.Finding(
                "minor",
                path,
                1,
                "code/license",
                f"new file carries {years[0]}; use {year} unless it moved from another path",
            )
        ]
    return []


def check_defensive_attr_probes(
    selection: route.Selection, root: Path | None = None
) -> list[route.Finding]:
    """Flag added ``hasattr`` or 3-arg ``getattr`` calls in product code under ``rpent/``."""
    base = root or route.REPO_ROOT
    findings: list[route.Finding] = []
    for change in selection.changes:
        if (
            change.status == "D"
            or not change.path.startswith("rpent/")
            or not change.path.endswith(".py")
        ):
            continue
        path = base / change.path
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=change.path)
        except SyntaxError:
            continue
        lines = selection.lines(change)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            is_hasattr = node.func.id == "hasattr" and len(node.args) >= 2
            is_getattr_default = node.func.id == "getattr" and len(node.args) >= 3
            if not (is_hasattr or is_getattr_default):
                continue
            if lines is not None and node.lineno not in lines:
                continue
            target = node.args[0]
            if (
                is_getattr_default
                and isinstance(target, ast.Name)
                and target.id in NAMESPACE_TARGET_NAMES
            ):
                continue
            snippet = " ".join(
                (ast.get_source_segment(source, node) or node.func.id).split()
            )
            if isinstance(target, ast.Name) and target.id == "self":
                findings.append(
                    route.Finding(
                        "major",
                        change.path,
                        node.lineno,
                        "code/defensive-attr-probe",
                        f"defensive `{snippet}` probes `self`; initialize the attribute in "
                        "`__init__` and access it directly instead of working around "
                        "mock/partial-init tests",
                    )
                )
            else:
                findings.append(
                    route.Finding(
                        "minor",
                        change.path,
                        node.lineno,
                        "code/defensive-attr-probe",
                        f"added `{snippet}`; access RPent objects directly instead of "
                        "guarding for mocks/stubs (keep only for optional external or "
                        "runtime-version APIs)",
                    )
                )
    return findings


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq) or len(test.comparators) != 1:
        return False
    left, right = test.left, test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )


def _main_guard_lines(tree: ast.Module) -> set[int]:
    guarded: set[int] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.If) and _is_main_guard(stmt):
            for child in ast.walk(stmt):
                lineno = getattr(child, "lineno", None)
                if isinstance(lineno, int):
                    guarded.add(lineno)
    return guarded


def check_no_print(
    selection: route.Selection, root: Path | None = None
) -> list[route.Finding]:
    """Flag added ``print(...)`` calls in runtime ``rpent/`` modules outside ``rpent/cli/``."""
    base = root or route.REPO_ROOT
    findings: list[route.Finding] = []
    for change in selection.changes:
        if (
            change.status == "D"
            or not change.path.startswith("rpent/")
            or change.path.startswith("rpent/cli/")
            or not change.path.endswith(".py")
        ):
            continue
        path = base / change.path
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=change.path)
        except SyntaxError:
            continue
        lines = selection.lines(change)
        guarded = _main_guard_lines(tree)
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                continue
            if node.lineno in guarded:
                continue
            if lines is not None and node.lineno not in lines:
                continue
            findings.append(
                route.Finding(
                    "major",
                    change.path,
                    node.lineno,
                    "code/no-print",
                    "use rpent.utils.logging.get_logger() instead of print() in runtime code",
                )
            )
    return findings


def check_test_layout(change: route.Change) -> list[route.Finding]:
    """New unit tests should mirror module layout instead of sitting directly in tests/unit_tests/."""
    if change.status == "A" and re.fullmatch(
        r"tests/unit_tests/test_\w+\.py", change.path
    ):
        return [
            route.Finding(
                "minor",
                change.path,
                None,
                "code/test-layout",
                "new test file directly under tests/unit_tests/; mirror the component "
                "under tests/unit_tests/{rpent,robots,components,installs,tooling,skills}/",
            )
        ]
    return []


def check_shell_syntax(path: str, root: Path | None = None) -> list[route.Finding]:
    """Verify changed shell scripts parse cleanly under bash -n."""
    base = root or route.REPO_ROOT
    result = subprocess.run(
        ["bash", "-n", path], cwd=base, capture_output=True, text=True
    )
    if result.returncode == 0:
        return []
    return [
        route.Finding(
            "critical", path, None, "code/shell-syntax", result.stderr.strip()
        )
    ]


def main(argv: list[str] | None = None) -> int:
    args = route.check_parser(__doc__.splitlines()[0]).parse_args(argv)
    selection = route.select("code", args)
    changes = selection.changes
    present = [c for c in changes if c.status != "D"]
    if present:
        findings, ran_pre_commit = check_pre_commit([c.path for c in present])
    else:
        findings, ran_pre_commit = [], False

    touches_pkg = any(
        c.path.startswith(tuple(f"{r}/" for r in PACKAGE_ROOTS)) for c in changes
    )
    if touches_pkg:
        findings += check_init()
        if not ran_pre_commit:
            findings += check_layout()
    for change in present:
        if change.status == "A" and change.path.endswith(".py"):
            findings += check_header(change.path)
        findings += check_test_layout(change)
        if change.path.endswith(".sh"):
            findings += check_shell_syntax(change.path)
    findings += check_defensive_attr_probes(selection)
    findings += check_no_print(selection)
    return route.report("code", findings)


if __name__ == "__main__":
    raise SystemExit(main())
