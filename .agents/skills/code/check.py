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

    python3 .agents/skills/code/check.py            # read-only checks on files changed against main
    python3 .agents/skills/code/check.py --fix      # auto-fix via pre-commit / ruff --fix + format
    python3 .agents/skills/code/check.py --ci       # repo-wide static checks (init + layout)
    python3 .agents/skills/code/check.py FILE ...

Default mode is strictly read-only and never rewrites working-tree files. Pass
``--fix`` when you explicitly want ``pre-commit`` or ``ruff --fix`` to rewrite
files in place.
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

import _shared_ast  # noqa: E402
import route  # noqa: E402

HEADER = re.compile(r"# Copyright (\d{4}) The RPent Authors\.")
PACKAGE_ROOTS = ("rpent", "robots", "components")
STANDALONE_SCRIPT_DIRS = frozenset({"robots/dual_franka/calibration"})


def _run_ruff_readonly(paths: list[str]) -> list[route.Finding]:
    """Run read-only Ruff lint and format checks on Python files."""
    py_paths = [p for p in paths if p.endswith(".py")]
    if not py_paths:
        return []
    if not shutil.which("ruff"):
        print(
            "skipped: ruff not installed (install infra-dev or run 'uv pip install ruff')"
        )
        return []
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
    return findings


def _run_fix_tools(paths: list[str]) -> tuple[list[route.Finding], bool]:
    """Run auto-fixing pre-commit (or ruff --fix + format) when ``--fix`` is requested."""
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
    if not py_paths:
        return [], False
    if not shutil.which("ruff"):
        print(
            "skipped: pre-commit (and ruff) not installed (uv pip install pre-commit==4.6.2)"
        )
        return [], False
    findings: list[route.Finding] = []
    check_res = subprocess.run(
        ["ruff", "check", "--preview", "--fix", *py_paths],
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
                "ruff check --preview --fix failed on changed Python files (output above)",
            )
        )
    fmt_res = subprocess.run(
        ["ruff", "format", *py_paths],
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
                "ruff format failed on changed Python files (output above)",
            )
        )
    return findings, False


def check_pre_commit(
    paths: list[str], *, fix: bool = False
) -> tuple[list[route.Finding], bool]:
    """Run read-only Ruff checks by default, or auto-fixing pre-commit under ``fix=True``.

    Returns ``(findings, ran_pre_commit)`` so the caller knows whether the
    pre-commit ``check-layout`` hook already ran.
    """
    if fix:
        return _run_fix_tools(paths)
    return _run_ruff_readonly(paths), False


def check_layout(root: Path | None = None) -> list[route.Finding]:
    """Run ``tests.tooling.layout`` component, import-boundary, and lazy-entry checks."""
    return route.run_layout_check("code/layout", root)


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
        probes = _shared_ast.iter_defensive_attr_probes(
            source, change.path, allowed_lines=selection.lines(change)
        )
        for lineno, is_self, snippet in probes:
            if is_self:
                findings.append(
                    route.Finding(
                        "major",
                        change.path,
                        lineno,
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
                        lineno,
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


NO_PRINT_EXEMPT_PATHS = frozenset(
    {
        "rpent/install/installer.py",
        "rpent/tools/human_in_the_loop.py",
        "rpent/utils/logging.py",
        "rpent/utils/rpc/rpc_facade.py",
    }
)
NOQA_T201 = re.compile(r"#\s*noqa(?:\s*:\s*[^#\n]*\bT201\b|\s*$)", re.IGNORECASE)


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
            or change.path in NO_PRINT_EXEMPT_PATHS
            or not change.path.endswith(".py")
        ):
            continue
        path = base / change.path
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        source_lines = source.splitlines()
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
            end_lineno = node.end_lineno or node.lineno
            if lines is not None and not any(
                ln in lines for ln in range(node.lineno, end_lineno + 1)
            ):
                continue
            if any(
                NOQA_T201.search(source_lines[ln - 1])
                for ln in range(node.lineno, min(end_lineno, len(source_lines)) + 1)
            ):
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


def check_unconsumed_new_symbols(
    selection: route.Selection, root: Path | None = None
) -> list[route.Finding]:
    """Warn (minor) on newly added public product symbols with zero non-test callers."""
    base_dir = root or route.REPO_ROOT
    product_prefixes = tuple(f"{r}/" for r in PACKAGE_ROOTS)
    product_py = sorted(
        c.path
        for c in selection.changes
        if c.status != "D"
        and c.path.endswith(".py")
        and c.path.startswith(product_prefixes)
    )
    if not product_py:
        return []
    # Include old_path and deleted product modules so git -M pairs renames and
    # preserves -def/-class lines when symbols move across files.
    diff_paths: set[str] = set(product_py)
    for c in selection.changes:
        if (
            c.status == "D"
            and c.path.endswith(".py")
            and c.path.startswith(product_prefixes)
        ):
            diff_paths.add(c.path)
        if (
            c.old_path
            and c.old_path.endswith(".py")
            and c.old_path.startswith(product_prefixes)
        ):
            diff_paths.add(c.old_path)

    mb = subprocess.run(
        ["git", "merge-base", selection.base, "HEAD"],
        cwd=base_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if mb.returncode != 0 or not mb.stdout.strip():
        return []
    diff = subprocess.run(
        ["git", "diff", "-U0", "-M", mb.stdout.strip(), "--", *sorted(diff_paths)],
        cwd=base_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    raw_diff = diff.stdout if diff.returncode == 0 and diff.stdout else ""
    untracked_candidates = [
        c.path for c in selection.changes if c.status == "A" and c.path in product_py
    ]
    diff_text = _shared_ast.append_untracked_product_diffs(
        base_dir, untracked_candidates, raw_diff
    )
    if not diff_text.strip():
        return []
    unconsumed = _shared_ast.find_unconsumed_new_symbols(base_dir, diff_text, head=None)
    return [
        route.Finding(
            "minor",
            item["path"],
            None,
            "code/unconsumed-symbol",
            f"new public symbol {item['symbol']!r} has no non-test caller; wire a "
            f"production caller, make it private (_{item['symbol']}), or explain the "
            "consumer PR in the PR description",
        )
        for item in unconsumed
    ]


def main(argv: list[str] | None = None) -> int:
    parser = route.check_parser(__doc__.splitlines()[0])
    parser.add_argument(
        "--fix",
        action="store_true",
        help="rewrite files in place with pre-commit (or ruff --fix + format)",
    )
    args = parser.parse_args(argv)
    if args.ci:
        return route.report("code", check_init() + check_layout())

    selection = route.select("code", args)
    changes = selection.changes
    present = [c for c in changes if c.status != "D"]
    if present:
        findings, ran_pre_commit = check_pre_commit(
            [c.path for c in present], fix=args.fix
        )
    else:
        findings, ran_pre_commit = [], False

    touches_pkg = any(
        c.path.startswith(tuple(f"{r}/" for r in PACKAGE_ROOTS)) for c in changes
    )
    if touches_pkg:
        findings += check_init()
    if (touches_pkg or present) and not ran_pre_commit:
        findings += check_layout()
    repo_resolved = route.REPO_ROOT.resolve()
    for change in present:
        if change.status == "A" and change.path.endswith(".py"):
            findings += check_header(change.path)
        findings += check_test_layout(change)
        if change.path.endswith(".sh") and route.session_once(
            f"bash-n:{repo_resolved}:{change.path}"
        ):
            findings += check_shell_syntax(change.path)
    findings += check_defensive_attr_probes(selection)
    findings += check_no_print(selection)
    findings += check_unconsumed_new_symbols(selection)
    return route.report("code", findings)


if __name__ == "__main__":
    raise SystemExit(main())
