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

"""Map the files a change touches to the area skills that own them.

Each area skill lists the files it owns under ``paths:`` in its ``SKILL.md``
frontmatter and ships a ``check.py``. A change is the difference between the
merge base of ``--base`` and the working tree, so uncommitted and untracked
files count. The contract is described in ``README.md`` next to this file;
area checks import this module for the change and for the finding format.

The skills come from the checkout that holds this script, and the repository
under check is the one the current directory is in. A review can therefore run
the current skills inside a worktree of a PR that predates them.

Usage::

    python3 .agents/skills/route.py list          # touched areas and their files
    python3 .agents/skills/route.py check         # run each touched area's check
    python3 .agents/skills/route.py check --ci    # also run repo-wide CI static gates

Both take ``--base REF``; the default is ``main`` of the RPent remote.
``check`` exits 1 when any area's check reports a critical or major finding.
"""

from __future__ import annotations

import argparse
import ast
import functools
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

SKILLS_DIR = Path(__file__).resolve().parent
RPENT_REMOTE = re.compile(r"github\.com[:/]RLinf/RPent(?:\.git)?\s+\(fetch\)")
SEVERITIES = ("critical", "major", "minor")
HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
NAMESPACE_TARGET_NAMES = frozenset({"args", "ns", "namespace", "parsed_args"})
LEGACY_EXTRA_INSTALL = re.compile(
    r"\b(?:uv\s+)?pip\s+install\b[^\n]*?(?:-e\s+)?[\"']?\.\[([^\]]+)\][\"']?"
)
LEGACY_INSTALL_EXEMPT_SUFFIX = "/get_started/installation.rst"


def _toplevel() -> Path:
    found = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True
    )
    if found.returncode:
        raise SystemExit(
            f"error: run this inside an RPent checkout ({found.stderr.strip()})"
        )
    return Path(found.stdout.strip())


REPO_ROOT = _toplevel()


def shown(path: Path) -> str:
    """A skills path as the agent reads it: ``.agents/skills/...``."""
    return path.relative_to(SKILLS_DIR.parents[1]).as_posix()


def git(*args: str) -> str:
    """Run git in the repository under check and return stdout."""
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout


def glob_regex(pattern: str) -> re.Pattern[str]:
    """Compile a path glob: ``*`` stays in one directory, ``**`` spans them."""
    parts, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(parts) + r"\Z")


@dataclass(frozen=True)
class Area:
    """An area skill: its name, the globs it owns, and its check script."""

    name: str
    patterns: tuple[str, ...]

    @property
    def skill(self) -> Path:
        return SKILLS_DIR / self.name / "SKILL.md"

    @property
    def check(self) -> Path:
        return SKILLS_DIR / self.name / "check.py"

    def owns(self, path: str) -> bool:
        return any(glob_regex(p).match(path) for p in self.patterns)


def read_paths(skill: Path) -> tuple[str, ...]:
    """Return the ``paths:`` block list from a SKILL.md frontmatter."""
    lines = skill.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "---":
        return ()
    patterns: list[str] = []
    in_paths = False
    for line in lines[1:]:
        if line == "---":
            break
        if line.startswith("paths:"):
            in_paths = True
        elif in_paths and line.lstrip().startswith("- "):
            patterns.append(line.lstrip()[2:].strip().strip("\"'"))
        elif in_paths and line.strip():
            in_paths = False
    return tuple(patterns)


def load_areas() -> list[Area]:
    """Every skill that declares ``paths:`` is an area and must have a check."""
    areas = []
    for skill in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        patterns = read_paths(skill)
        if not patterns:
            continue
        area = Area(skill.parent.name, patterns)
        if not area.check.is_file():
            raise SystemExit(
                f"error: {shown(area.skill)} declares paths: "
                f"but {shown(area.check)} does not exist"
            )
        areas.append(area)
    return areas


def _ref_timestamp(ref: str, root: Path | None = None) -> int | None:
    found = subprocess.run(
        ["git", "log", "-1", "--format=%ct", ref, "--"],
        cwd=root or REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if found.returncode == 0 and found.stdout.strip():
        return int(found.stdout.strip())
    return None


def default_base(root: Path | None = None) -> str:
    """Return ``<remote>/main`` for the newest RPent remote, else ``origin/main`` or ``main``."""
    target = root or REPO_ROOT
    remote_out = subprocess.run(
        ["git", "remote", "-v"],
        cwd=target,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    remotes = {
        line.split()[0] for line in remote_out.splitlines() if RPENT_REMOTE.search(line)
    }
    candidates = []
    for remote in remotes:
        ref = f"{remote}/main"
        ts = _ref_timestamp(ref, target)
        if ts is not None:
            candidates.append((ts, ref))
    if candidates:
        return max(candidates)[1]
    for fallback in ("origin/main", "main"):
        if _ref_timestamp(fallback, target) is not None:
            return fallback
    return "origin/main"


def merge_base(base: str) -> str:
    return git("merge-base", base, "HEAD").strip()


@dataclass(frozen=True)
class Change:
    """One changed file: git status letter (A, C, D, M, R, T), path, and old path on renames."""

    status: str
    path: str
    old_path: str | None = None


def changes(base: str) -> list[Change]:
    """Files that differ between the merge base of ``base`` and the working tree."""
    found: dict[str, Change] = {}
    for line in git("diff", "--name-status", "-M", merge_base(base)).splitlines():
        status, *paths = line.split("\t")
        old_path = paths[0] if len(paths) > 1 else None
        found[paths[-1]] = Change(status[0], paths[-1], old_path)
    for path in git("ls-files", "--others", "--exclude-standard").splitlines():
        found[path] = Change("A", path)
    return sorted(found.values(), key=lambda c: c.path)


def area_changes(name: str, base: str) -> list[Change]:
    """The changed files that the area called ``name`` owns."""
    area = next((a for a in load_areas() if a.name == name), None)
    if area is None:
        raise SystemExit(f"error: no area skill called {name!r} declares paths:")
    return [c for c in changes(base) if area.owns(c.path)]


@dataclass(frozen=True)
class Finding:
    """One problem a check reports, in the format every check prints."""

    severity: str
    path: str
    line: int | None
    rule: str
    message: str

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(
                f"severity must be one of {SEVERITIES}, got {self.severity!r}"
            )

    def __str__(self) -> str:
        where = f"{self.path}:{self.line}" if self.line else self.path
        return f"{self.severity} {where} {self.rule}: {self.message}"


def report(area: str, findings: list[Finding]) -> int:
    """Print findings most severe first; return 1 if any is critical or major."""
    findings = sorted(
        set(findings),
        key=lambda f: (SEVERITIES.index(f.severity), f.path, f.line or 0, f.rule),
    )
    for finding in findings:
        print(finding)
    counts = {s: sum(f.severity == s for f in findings) for s in SEVERITIES}
    summary = ", ".join(f"{n} {s}" for s, n in counts.items() if n)
    print(f"{area}: {summary or 'no findings'}")
    return 1 if counts["critical"] or counts["major"] else 0


def parse_added_lines(diff: str) -> frozenset[int]:
    """Extract 1-based added line numbers from a ``git diff -U0`` output."""
    lines: set[int] = set()
    for hunk in HUNK.finditer(diff):
        start = int(hunk[1])
        count = int(hunk[2]) if hunk[2] is not None else 1
        lines.update(range(start, start + count))
    return frozenset(lines)


def run_layout_check(rule: str, root: Path | None = None) -> list[Finding]:
    """Run ``tests.tooling.layout`` and map violations to ``Finding`` items."""
    base = (root or REPO_ROOT).resolve()
    runner_root = base
    if not (runner_root / "tests" / "tooling" / "layout.py").is_file():
        fallback_root = SKILLS_DIR.parents[1].resolve()
        if not (fallback_root / "tests" / "tooling" / "layout.py").is_file():
            return []
        runner_root = fallback_root
    result = subprocess.run(
        [sys.executable, "-m", "tests.tooling.layout", "--root", str(base)],
        cwd=runner_root,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return []
    findings: list[Finding] = []
    for line in result.stdout.splitlines():
        match = re.match(r"^([^:]+?)(?::(\d+))?: (error|warning): (.+)$", line)
        if not match:
            continue
        rel, raw_line, level, message = match.groups()
        findings.append(
            Finding(
                "major" if level == "error" else "minor",
                rel,
                int(raw_line) if raw_line else None,
                rule,
                message,
            )
        )
    if not findings:
        missing = re.search(
            r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]",
            result.stderr,
        )
        if missing:
            print(f"skipped: layout check needs {missing.group(1)}")
            return []
        detail = (result.stderr.strip() or result.stdout.strip())[:300]
        findings.append(
            Finding(
                "major",
                "tests/tooling/layout.py",
                None,
                rule,
                detail or f"layout check exited {result.returncode}",
            )
        )
    return findings


_CI_TARGET_FALLBACKS: dict[str, tuple[str, ...]] = {
    "install_prefixes": ("rpent/install/", "cli/"),
    "install_files": (
        "MANIFEST.in",
        "pyproject.toml",
        "requirements/install.sh",
        "rpent-install.sh",
        "rpent/cli/checkout.py",
        "rpent/cli/entry.py",
        "rpent/cli/install.py",
        "setup.py",
        "tests/e2e_tests/run_gpu_suite.sh",
        ".github/workflows/embodied-gpu-e2e.yml",
    ),
    "runtime_files": (
        "tests/tooling/ci_targets.py",
        "tests/tooling/gpu_slots.py",
        ".github/workflows/optin-gpu-e2e.yml",
    ),
}


def _extract_string_collection(node: ast.AST) -> tuple[str, ...] | None:
    """Extract a tuple of string literals from a tuple/list/set or frozenset(...) AST node."""
    target = node
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"frozenset", "set", "tuple", "list"}
        and not node.keywords
    ):
        if len(node.args) == 0:
            return ()
        if len(node.args) == 1:
            target = node.args[0]
        else:
            return None
    if not isinstance(target, (ast.Tuple, ast.List, ast.Set)):
        return None
    values: list[str] = []
    for elt in target.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            values.append(elt.value)
        else:
            return None
    return tuple(values)


def load_ci_target_paths(root: Path | None = None) -> dict[str, tuple[str, ...]]:
    """Read global install/runtime CI target paths from ``tests/tooling/ci_targets.py`` via AST.

    Parsing via AST avoids executing ``ci_targets.py`` or requiring ``tomli`` on
    Python 3.10 while keeping ``robots/check.py`` and ``review-pr/preflight.py``
    aligned with the single authoritative source in ``tests/tooling/ci_targets.py``.
    """
    base = root or REPO_ROOT
    target = base / "tests" / "tooling" / "ci_targets.py"
    if not target.is_file():
        return dict(_CI_TARGET_FALLBACKS)
    try:
        tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    except (OSError, SyntaxError):
        return dict(_CI_TARGET_FALLBACKS)

    name_map = {
        "_INSTALL_GLOBAL_PREFIXES": "install_prefixes",
        "_INSTALL_GLOBAL_FILES": "install_files",
        "_RUNTIME_GLOBAL_FILES": "runtime_files",
    }
    extracted: dict[str, tuple[str, ...]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            lhs = stmt.targets[0]
            if isinstance(lhs, ast.Name) and lhs.id in name_map:
                vals = _extract_string_collection(stmt.value)
                if vals is not None:
                    extracted[name_map[lhs.id]] = vals
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            lhs = stmt.target
            if isinstance(lhs, ast.Name) and lhs.id in name_map:
                vals = _extract_string_collection(stmt.value)
                if vals is not None:
                    extracted[name_map[lhs.id]] = vals
    return {
        key: extracted.get(key, fallback)
        for key, fallback in _CI_TARGET_FALLBACKS.items()
    }


def iter_defensive_attr_probes(
    source: str,
    filename: str = "<string>",
    *,
    allowed_lines: frozenset[int] | None = None,
) -> list[tuple[int, bool, str]]:
    """Return ``(lineno, is_self_probe, snippet)`` for ``hasattr``/3-arg ``getattr`` calls."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return []
    probes: list[tuple[int, bool, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        is_hasattr = node.func.id == "hasattr" and len(node.args) >= 2
        is_getattr_default = node.func.id == "getattr" and len(node.args) >= 3
        if not (is_hasattr or is_getattr_default):
            continue
        end_lineno = node.end_lineno or node.lineno
        if allowed_lines is not None and not any(
            line in allowed_lines for line in range(node.lineno, end_lineno + 1)
        ):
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
        is_self = isinstance(target, ast.Name) and target.id == "self"
        probes.append((node.lineno, is_self, snippet))
    return probes


def find_legacy_extra_install(line: str, path: str = "") -> str | None:
    """Return the legacy non-``planner`` pyproject extra in ``line``, if any."""
    if path.endswith(LEGACY_INSTALL_EXEMPT_SUFFIX):
        return None
    match = LEGACY_EXTRA_INSTALL.search(line)
    if not match:
        return None
    extra = match.group(1).strip()
    return None if extra == "planner" else extra


@functools.cache
def _added_lines_for(
    root: Path, base: str, path: str, old_path: str | None = None
) -> frozenset[int]:
    """1-based line numbers of ``path`` that are new since the merge base."""
    if old_path:
        diff = git("diff", "-U0", "-M", merge_base(base), "--", old_path, path)
    else:
        diff = git("diff", "-U0", merge_base(base), "--", path)
    return parse_added_lines(diff)


def added_lines(base: str, path: str, old_path: str | None = None) -> frozenset[int]:
    """1-based line numbers of ``path`` that are new since the merge base."""
    return _added_lines_for(REPO_ROOT, base, path, old_path)


@dataclass(frozen=True)
class Selection:
    """What an area check looks at: the base, the files, and the lines that count.

    Line findings count only on lines the change adds, so a check reports what
    the change introduces rather than what ``main`` already has. ``all_lines``
    counts every line of the selected files.
    """

    base: str
    changes: tuple[Change, ...]
    all_lines: bool

    def lines(self, change: Change) -> frozenset[int] | None:
        """The lines of a file whose findings count, or None for all of them."""
        if self.all_lines or change.status == "A":
            return None
        return added_lines(self.base, change.path, change.old_path)

    def relevant(self, findings: list[Finding]) -> list[Finding]:
        """Findings that have no line, or sit on a line that counts."""
        by_path = {c.path: c for c in self.changes}
        kept = []
        for finding in findings:
            if not finding.line or self.all_lines:
                kept.append(finding)
                continue
            change = by_path.get(finding.path)
            if change is None:
                continue
            lines = self.lines(change)
            if lines is None or finding.line in lines:
                kept.append(finding)
        return kept


def check_parser(description: str) -> argparse.ArgumentParser:
    """The command line every area check accepts; a check may add options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--base", help="compare against this ref (default: RPent main)")
    parser.add_argument(
        "--all-lines",
        action="store_true",
        help="report findings on every line of the files, not only on new lines",
    )
    parser.add_argument("files", nargs="*", help="files to check (default: changed)")
    return parser


def select(area: str, args: argparse.Namespace) -> Selection:
    """The given files, or the area's changed files when none are given.

    A given file keeps its status from the change, and is ``M`` otherwise.
    """
    base = args.base or default_base()
    if not args.files:
        return Selection(base, tuple(area_changes(area, base)), args.all_lines)
    by_path = {c.path: c for c in changes(base)}
    paths = [
        Path(f).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        for f in args.files
    ]
    selected = tuple(by_path.get(p, Change("M", p)) for p in paths)
    return Selection(base, selected, args.all_lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("list", "check"))
    parser.add_argument("--base", help="compare against this ref (default: RPent main)")
    parser.add_argument(
        "--ci",
        action="store_true",
        help="with 'check', also run repo-wide CI static gates (robots --ci-static and all-docs critical/major)",
    )
    args = parser.parse_args(argv)
    base = args.base or default_base()

    areas = load_areas()
    touched = changes(base)
    print(f"Base: {base} (merge base {merge_base(base)[:9]})\n")
    routed = {a.name: [c for c in touched if a.owns(c.path)] for a in areas}
    unrouted = [c for c in touched if not any(a.owns(c.path) for a in areas)]

    if args.command == "list":
        for area in areas:
            if routed[area.name]:
                print(f"{area.name}: read {shown(area.skill)}")
                for change in routed[area.name]:
                    print(f"  {change.status} {change.path}")
        if unrouted:
            print("unrouted (no area owns these):")
            for change in unrouted:
                print(f"  {change.status} {change.path}")
        if not touched:
            print("No changes against the base.")
        return 0

    failed = []
    for area in areas:
        files = [c.path for c in routed[area.name]]
        if not files:
            continue
        print(f"== {area.name} ({len(files)} file(s))", flush=True)
        result = subprocess.run(
            [sys.executable, str(area.check), "--base", base, *files], cwd=REPO_ROOT
        )
        if result.returncode:
            failed.append(area.name)
        print(flush=True)

    # Mirror CI's repo-wide docs/code-name gate when product Python files change
    # (e.g. a new `def` matching a user-facing field in untouched guides), or under --ci.
    product_py_changed = any(
        c.path.endswith(".py")
        and c.path.startswith(("rpent/", "robots/", "components/"))
        for c in touched
    )
    docs_area = next((a for a in areas if a.name == "docs"), None)
    if docs_area is not None and (args.ci or product_py_changed):
        doc_roots = [
            d for d in ("docs/source-en", "docs/source-zh") if (REPO_ROOT / d).is_dir()
        ]
        if doc_roots:
            print("== docs (repo-wide CI gate)", flush=True)
            res = subprocess.run(
                [
                    sys.executable,
                    str(docs_area.check),
                    "--no-build",
                    "--all-lines",
                    "--errors-only",
                    "--base",
                    base,
                    *doc_roots,
                ],
                cwd=REPO_ROOT,
            )
            if res.returncode and "docs" not in failed:
                failed.append("docs")
            print(flush=True)

    robots_area = next((a for a in areas if a.name == "robots"), None)
    if args.ci and robots_area is not None:
        print("== robots (--ci-static)", flush=True)
        res = subprocess.run(
            [sys.executable, str(robots_area.check), "--ci-static"],
            cwd=REPO_ROOT,
        )
        if res.returncode and "robots" not in failed:
            failed.append("robots")
        print(flush=True)

    if unrouted:
        print("unrouted (no area check covers these):")
        for change in unrouted:
            print(f"  {change.status} {change.path}")
    if failed:
        print(f"Checks with critical or major findings: {', '.join(failed)}")
        return 1
    print(
        "No critical or major findings."
        if (touched or args.ci)
        else "No changes against the base."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
