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
frontmatter and ships a ``check.py``. An area may also declare ``ci_triggers:``
to run its ``--ci`` static gate when matching files change outside its own
``paths:`` and no change is routed to that area (so its diff check and repo-wide
gate do not run twice). A change is the difference between the merge base of ``--base`` and
the working tree, so uncommitted and untracked files count. The contract is
described in ``README.md`` next to this file; area checks import this module for
the change and for the finding format.

The skills come from the checkout that holds this script, and the repository
under check is the one the current directory is in. A review can therefore run
the current skills inside a worktree of a PR that predates them.

Usage::

    python3 .agents/skills/route.py list              # touched areas and their files
    python3 .agents/skills/route.py check             # run each touched area's check
    python3 .agents/skills/route.py check --ci        # also run every area's repo-wide CI gate
    python3 .agents/skills/route.py test [pytest...]  # run pytest in local or main-worktree venv

``list`` and ``check`` take ``--base REF``; the default is ``main`` of the RPent remote.
``check`` exits 1 when any area's check reports a critical or major finding.
``test`` discovers an existing Python with ``pytest`` (never invoking ``uv``) and exits 2 if none is available.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

SKILLS_DIR = Path(__file__).resolve().parent
if str(SKILLS_DIR) not in sys.path:
    sys.path.insert(0, str(SKILLS_DIR))

import _shared_venv  # noqa: E402

RPENT_REMOTE = re.compile(r"github\.com[:/]RLinf/RPent(?:\.git)?\s+\(fetch\)")
SEVERITIES = ("critical", "major", "minor")
HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
_SESSION_DIR_ENV = "RPENT_ROUTE_SESSION_DIR"
_PARTIAL_CLONE_MARKERS = (
    "promisor remote",
    "could not fetch",
    "missing blob",
    "unable to read",
)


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
    result = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        lower_err = result.stderr.lower()
        if any(marker in lower_err for marker in _PARTIAL_CLONE_MARKERS):
            raise SystemExit(
                f"error: git {' '.join(args)} failed because required objects are "
                "missing in this partial clone; run 'git fetch' or pass a local "
                f"--base ref ({result.stderr.strip()})"
            )
        raise subprocess.CalledProcessError(
            result.returncode,
            result.args,
            output=result.stdout,
            stderr=result.stderr,
        )
    return result.stdout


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
    """An area skill: its name, the globs it owns, optional CI triggers, and its check script."""

    name: str
    patterns: tuple[str, ...]
    ci_triggers: tuple[str, ...] = ()

    @property
    def skill(self) -> Path:
        return SKILLS_DIR / self.name / "SKILL.md"

    @property
    def check(self) -> Path:
        return SKILLS_DIR / self.name / "check.py"

    def owns(self, path: str) -> bool:
        return any(glob_regex(p).match(path) for p in self.patterns)

    def triggers_ci(self, path: str) -> bool:
        return any(glob_regex(p).match(path) for p in self.ci_triggers)


def _strip_yaml_comment(value: str) -> str:
    """Strip an unquoted inline ``# ...`` YAML comment from a scalar value."""
    in_quote: str | None = None
    idx = 0
    while idx < len(value):
        ch = value[idx]
        if in_quote:
            if in_quote == '"' and ch == "\\":
                idx += 2
                continue
            if ch == in_quote:
                in_quote = None
        elif ch in ("'", '"'):
            in_quote = ch
        elif ch == "#" and (idx == 0 or value[idx - 1].isspace()):
            return value[:idx].rstrip()
        idx += 1
    return value.rstrip()


def _read_frontmatter_list(skill: Path, key: str) -> tuple[str, ...]:
    """Read a YAML block list named ``key:`` from a ``SKILL.md`` frontmatter."""
    lines = skill.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return ()
    patterns: list[str] = []
    in_key = False
    prefix = f"{key}:"
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith(prefix):
            inline = _strip_yaml_comment(line[len(prefix) :]).strip()
            if inline:
                raise SystemExit(
                    f"error: {skill}: `{prefix}` must be a YAML block list, "
                    f"got inline value {inline!r}"
                )
            in_key = True
        elif in_key:
            stripped = line.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("- "):
                item = _strip_yaml_comment(stripped[2:]).strip()
                if len(item) >= 2 and item[0] == item[-1] and item[0] in ("'", '"'):
                    item = item[1:-1]
                if item:
                    patterns.append(item)
            else:
                in_key = False
    return tuple(patterns)


def read_paths(skill: Path) -> tuple[str, ...]:
    """Return the ``paths:`` block list from a SKILL.md frontmatter."""
    return _read_frontmatter_list(skill, "paths")


def read_ci_triggers(skill: Path) -> tuple[str, ...]:
    """Return the optional ``ci_triggers:`` block list from a SKILL.md frontmatter."""
    return _read_frontmatter_list(skill, "ci_triggers")


def load_areas() -> list[Area]:
    """Every skill that declares ``paths:`` is an area and must have a check."""
    areas = []
    for skill in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        patterns = read_paths(skill)
        if not patterns:
            continue
        area = Area(skill.parent.name, patterns, read_ci_triggers(skill))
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
    for fallback in ("upstream/main", "origin/main", "main"):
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


def session_once(key: str) -> bool:
    """Claim ``key`` once within a ``route.py check`` session.

    Returns ``True`` when running standalone (outside ``route.py check``) or on
    the first claim within a session, and ``False`` if an earlier area check in
    the same ``route.py check`` invocation already ran the shared check.
    """
    session_dir = os.environ.get(_SESSION_DIR_ENV)
    if not session_dir:
        return True
    marker = Path(session_dir) / hashlib.sha256(key.encode("utf-8")).hexdigest()
    try:
        fd = os.open(str(marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    except OSError:
        return True
    os.close(fd)
    return True


def run_layout_check(rule: str, root: Path | None = None) -> list[Finding]:
    """Run ``tests.tooling.layout`` and map violations to ``Finding`` items."""
    if sys.version_info < (3, 10):
        print(
            "skipped: layout check requires Python >=3.10 "
            f"(running {sys.version_info.major}.{sys.version_info.minor})"
        )
        return []
    base = (root or REPO_ROOT).resolve()
    if not session_once(f"layout:{base}"):
        return []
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
        if "stdlib_module_names" in result.stderr:
            print("skipped: layout check requires Python >=3.10")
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
    parser.add_argument(
        "--ci",
        action="store_true",
        help="run this area's repo-wide CI static gate",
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
    repo_resolved = REPO_ROOT.resolve()
    paths: list[str] = []
    for raw in args.files:
        resolved = Path(raw).resolve()
        try:
            paths.append(resolved.relative_to(repo_resolved).as_posix())
        except ValueError as exc:
            raise SystemExit(
                f"error: {raw} lies outside repository root {REPO_ROOT}"
            ) from exc
    selected = tuple(by_path.get(p, Change("M", p)) for p in paths)
    return Selection(base, selected, args.all_lines)


def _run_test_command(test_args: list[str]) -> int:
    """Run ``pytest`` using a discovered local or main-worktree venv."""
    if test_args in (["-h"], ["--help"]):
        print(
            "usage: route.py test [--print-python] [--] [pytest_args ...]\n\n"
            "Run pytest using RPENT_TEST_VENV, VIRTUAL_ENV, a local/main-worktree\n"
            "venv (.venv-unit-cpu, .venv-dev, .venv), or the active Python.\n"
            "Exits 2 without invoking uv when no environment provides pytest."
        )
        return 0
    print_only = False
    forwarded = list(test_args)
    if forwarded and forwarded[0] == "--print-python":
        print_only = True
        forwarded = forwarded[1:]
        if forwarded:
            print(
                "error: --print-python does not accept extra pytest arguments",
                file=sys.stderr,
            )
            return 2
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]

    py = _shared_venv.find_venv_python(
        (".venv-unit-cpu", ".venv-dev", ".venv"),
        modules=("pytest",),
        root=REPO_ROOT,
        explicit_env="RPENT_TEST_VENV",
        allow_current=True,
        run=subprocess.run,
    )
    if py is None:
        explicit = os.environ.get("RPENT_TEST_VENV")
        if explicit:
            print(
                f"error: pytest not found in RPENT_TEST_VENV={explicit!r}; "
                "point RPENT_TEST_VENV to a Python or venv with pytest installed",
                file=sys.stderr,
            )
        else:
            print(
                "error: pytest not found in active Python or local/main-worktree venvs "
                "(.venv-unit-cpu, .venv-dev, .venv); install via "
                "./rpent-install.sh install infra-unit_cpu --venv .venv-unit-cpu",
                file=sys.stderr,
            )
        return 2
    if print_only:
        print(py)
        return 0

    pytest_args = forwarded or ["tests/unit_tests", "-v"]
    print(f"Running pytest with {py}", flush=True)
    return subprocess.run(
        [str(py), "-m", "pytest", *pytest_args],
        cwd=REPO_ROOT,
    ).returncode


def _run_check_script(
    area_name: str, cmd: list[str], env: dict[str, str]
) -> tuple[int, list[str]]:
    """Run one area check script, forward output, and extract ``skipped:`` entries."""
    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if result.stdout:
        sys.stdout.write(result.stdout)
        sys.stdout.flush()
    if result.stderr:
        sys.stderr.write(result.stderr)
        sys.stderr.flush()
    skipped: list[str] = []
    for stream in (result.stdout, result.stderr):
        if not stream:
            continue
        for line in stream.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("skipped:"):
                reason = stripped[len("skipped:") :].strip() or "unspecified"
                entry = f"{area_name}: {reason}"
                if entry not in skipped:
                    skipped.append(entry)
    return result.returncode, skipped


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "test":
        return _run_test_command(raw_argv[1:])

    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        usage=(
            "%(prog)s [-h] [--base BASE] [--ci] {list,check} | "
            "%(prog)s test [--print-python] [--] [pytest_args ...]"
        ),
    )
    parser.add_argument("command", choices=("list", "check"))
    parser.add_argument("--base", help="compare against this ref (default: RPent main)")
    parser.add_argument(
        "--ci",
        action="store_true",
        help="with 'check', also run every area's repo-wide CI static gate",
    )
    args = parser.parse_args(raw_argv)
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

    failed: list[str] = []
    skipped: list[str] = []
    with tempfile.TemporaryDirectory(prefix="rpent-route-") as session_dir:
        child_env = {**os.environ, _SESSION_DIR_ENV: session_dir}

        for area in areas:
            files = [c.path for c in routed[area.name]]
            if not files:
                continue
            print(f"== {area.name} ({len(files)} file(s))", flush=True)
            rc, area_skipped = _run_check_script(
                area.name,
                [sys.executable, str(area.check), "--base", base, *files],
                child_env,
            )
            if rc:
                failed.append(area.name)
            for item in area_skipped:
                if item not in skipped:
                    skipped.append(item)
            print(flush=True)

        for area in areas:
            triggered = args.ci or (
                not routed[area.name] and any(area.triggers_ci(c.path) for c in touched)
            )
            if not triggered:
                continue
            print(f"== {area.name} (repo-wide CI gate)", flush=True)
            rc, area_skipped = _run_check_script(
                area.name,
                [sys.executable, str(area.check), "--ci", "--base", base],
                child_env,
            )
            if rc and area.name not in failed:
                failed.append(area.name)
            for item in area_skipped:
                if item not in skipped:
                    skipped.append(item)
            print(flush=True)

    if unrouted:
        print("unrouted (no area check covers these):")
        for change in unrouted:
            print(f"  {change.status} {change.path}")
    if skipped:
        print(f"Skipped checks ({len(skipped)}):")
        for item in skipped:
            print(f"  - {item}")
    skipped_suffix = f" ({len(skipped)} skipped)" if skipped else ""
    if failed:
        print(
            f"Checks with critical or major findings: {', '.join(failed)}{skipped_suffix}"
        )
        return 1
    print(
        f"No critical or major findings{skipped_suffix}."
        if (touched or args.ci)
        else "No changes against the base."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
