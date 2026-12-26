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

"""Build a compact pre-review contract graph and blast-radius brief for an RPent PR.

Computes deterministic artifacts against ``--base`` in seconds before any LLM
review pass starts:

1. File partition by concern (shared infra, feature code, robots/components,
   workflows/install, tests, docs, skills) and ``blind_pass_required`` gating.
2. High-signal AST design structure signals on changed Python modules.
3. Untouched-consumer, untouched-sibling, and untouched-subclass sweeps:
   extracts removed public symbols, CLI flags, scripts, and env vars from the
   diff, flags untouched robot/planner siblings when multiple peers change, and
   discovers untouched product subclasses of modified shared-infra base classes.
4. Recent ``main`` git history on touched core/shared files to flag prior fixes
   and invariants at risk of regression.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

SKILLS_DIR = Path(__file__).resolve().parents[1]
if str(SKILLS_DIR) not in sys.path:
    sys.path.insert(0, str(SKILLS_DIR))

import _shared_ast  # noqa: E402
import route  # noqa: E402

SHARED_INFRA_PREFIXES = (
    "rpent/robots/",
    "rpent/tools/",
    "rpent/planner/",
    "rpent/session/",
    "rpent/components/",
    "rpent/code_policy/",
    "rpent/spatial/",
    "rpent/utils/rpc/",
    "rpent/cli/main.py",
    "rpent/__init__.py",
)


def _load_ci_paths(repo_root: Path | None = None):
    """Load ``tests/tooling/ci_paths.py`` from ``repo_root`` or the skills checkout."""
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(repo_root / "tests" / "tooling" / "ci_paths.py")
    fallback = SKILLS_DIR.parents[1] / "tests" / "tooling" / "ci_paths.py"
    if fallback not in candidates:
        candidates.append(fallback)
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("_rpent_ci_paths", path)
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
    raise FileNotFoundError(
        f"Could not locate tests/tooling/ci_paths.py (checked: {', '.join(str(p) for p in candidates)})"
    )


def _workflow_install_scope(
    repo_root: Path | None = None,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """Derive workflow/install/CI-runtime partition rules from ``tests/tooling/ci_paths.py``."""
    ci_paths = _load_ci_paths(repo_root)
    prefixes = (*ci_paths.INSTALL_GLOBAL_PREFIXES, ".github/")
    files = frozenset((*ci_paths.INSTALL_GLOBAL_FILES, *ci_paths.RUNTIME_GLOBAL_FILES))
    return prefixes, files


WORKFLOW_INSTALL_PREFIXES, WORKFLOW_INSTALL_FILES = _workflow_install_scope()

REMOVED_DEF_RE = re.compile(
    r"^-(?:(?:async\s+)?(?:def|class)| {4}(?:async\s+)?def)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)


def _script_ref_regex(install_files: frozenset[str]) -> re.Pattern[str]:
    scripts = sorted(
        {
            p
            for p in install_files
            if p.endswith(".sh") and not p.startswith("tests/e2e_tests/")
        }
        | {"rpent-install.sh", "requirements/install.sh", "tests/tooling/run.sh"}
    )
    escaped = "|".join(re.escape(s) for s in scripts)
    return re.compile(rf"\b(?:{escaped}|tests/e2e_tests/[A-Za-z0-9_/-]+\.sh)\b")


SCRIPT_REF_RE = _script_ref_regex(WORKFLOW_INSTALL_FILES)
ENV_VAR_RE = re.compile(
    r"\b((?:RPENT|MUJOCO|PYOPENGL)_[A-Z0-9_]{2,}|"
    r"[A-Z0-9_]+(?:_CHECKPOINT_PATH|_ENDPOINT|_ASSETS_ROOT))\b"
)
CLI_FLAG_RE = re.compile(r"['\"](--[a-z][a-z0-9-]{2,})['\"]")
IGNORE_SYMBOLS = frozenset(
    {"main", "setup", "teardown", "test", "run", "init", "forward", "close", "stop"}
)
FEATURE_SWITCH_RE = re.compile(
    r"\b(?:robot|robot_name|planner|planner_name|am_backend|policy_mode|libero_type|backend|suite)\b|"
    r"['\"][a-z0-9_-]+['\"]\s+in\s+[A-Za-z0-9_.]*(?:name|robot|planner|backend|mode|suite)"
)


def _git(repo_root: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return Path(out)


def _elif_chain_len(node: ast.If) -> int:
    depth = 1
    cur = node
    while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
        depth += 1
        cur = cur.orelse[0]
    return depth


def _is_mutable_literal(node: ast.AST | None) -> bool:
    if isinstance(node, (ast.Dict, ast.List, ast.Set)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id in {"dict", "list", "set", "defaultdict"}
    return False


def _read_source(repo_root: Path, head: str | None, path: str) -> str:
    if head is None:
        target = repo_root / path
        if not target.is_file():
            return ""
        return target.read_text(encoding="utf-8", errors="ignore")
    return _git(repo_root, "show", f"{head}:{path}", check=False)


def _scan_design_structure(
    repo_root: Path, head: str | None, py_files: list[str]
) -> list[dict[str, object]]:
    """Compute high-signal OOP, global-state, and branching design signals via AST."""
    signals: list[dict[str, object]] = []
    for path in sorted(py_files):
        if path.startswith(("tests/", ".agents/", "docs/")) or path.endswith(
            "__init__.py"
        ):
            continue
        source = _read_source(repo_root, head, path)
        if not source.strip():
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        top_classes = 0
        top_funcs = 0
        total_globals = 0
        mutable_globals = 0
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                top_classes += 1
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_funcs += 1
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                total_globals += 1
                if _is_mutable_literal(stmt.value):
                    mutable_globals += 1

        nested_elifs: set[int] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.If)
                and len(node.orelse) == 1
                and isinstance(node.orelse[0], ast.If)
            ):
                nested_elifs.add(id(node.orelse[0]))

        long_elifs = 0
        max_elif = 0
        feature_switches = 0
        defensive_guards = len(_shared_ast.iter_defensive_attr_probes(source, path))
        bypass_kwargs = 0
        daemon_threads = 0
        max_class_locks = 0

        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                class_locks = 0
                for item in stmt.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        for sub in ast.walk(item):
                            if (
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Attribute)
                                and sub.func.attr in ("Lock", "RLock", "Condition")
                            ):
                                class_locks += 1
                if class_locks > max_class_locks:
                    max_class_locks = class_locks

        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                if id(node) not in nested_elifs:
                    depth = _elif_chain_len(node)
                    if depth > max_elif:
                        max_elif = depth
                    if depth >= 3:
                        long_elifs += 1
                test_src = ast.get_source_segment(source, node.test) or ""
                if FEATURE_SWITCH_RE.search(test_src):
                    feature_switches += 1
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in [*node.args.args, *node.args.kwonlyargs]:
                    if arg.arg.startswith(("ignore_", "skip_", "allow_")):
                        bypass_kwargs += 1
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "Thread"
                    and any(
                        kw.arg == "daemon"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in node.keywords
                    )
                ):
                    daemon_threads += 1
            elif isinstance(node, ast.ExceptHandler):
                if node.type is None or (
                    isinstance(node.type, ast.Name) and node.type.id == "Exception"
                ):
                    defensive_guards += 1

        flags: list[str] = []
        if mutable_globals >= 2:
            flags.append("mutable-globals")
        if max_elif >= 4 or long_elifs >= 2:
            flags.append("if-elif-dispatch")
        if feature_switches >= 2:
            flags.append("feature-switch")
        if max_class_locks >= 4:
            flags.append("lock-sprawl")
        if bypass_kwargs >= 3:
            flags.append("bypass-kwargs")
        if daemon_threads >= 3:
            flags.append("daemon-thread-sprawl")

        if flags:
            signals.append(
                {
                    "path": path,
                    "lines": len(source.splitlines()),
                    "classes": top_classes,
                    "top_funcs": top_funcs,
                    "globals": total_globals,
                    "mutable_globals": mutable_globals,
                    "long_elifs": long_elifs,
                    "max_elif": max_elif,
                    "feature_switches": feature_switches,
                    "defensive_guards": defensive_guards,
                    "max_class_locks": max_class_locks,
                    "bypass_kwargs": bypass_kwargs,
                    "daemon_threads": daemon_threads,
                    "flags": flags,
                }
            )
    return signals


def _classify_file(
    path: str,
    *,
    workflow_install_prefixes: tuple[str, ...] = WORKFLOW_INSTALL_PREFIXES,
    workflow_install_files: frozenset[str] = WORKFLOW_INSTALL_FILES,
) -> str:
    if path.startswith((".agents/", ".claude/")):
        return "skills"
    if path.startswith("docs/") or path in (
        "README.md",
        "README.zh-CN.md",
        "CONTRIBUTING.md",
        "CONTRIBUTING_zh.md",
    ):
        return "docs"
    if path.startswith(workflow_install_prefixes) or path in workflow_install_files:
        return "workflows_install"
    if path.startswith("tests/"):
        return "tests"
    if path.startswith(SHARED_INFRA_PREFIXES):
        return "shared_infra"
    if path.startswith(("robots/", "components/")):
        return "robots_components"
    if path.startswith("rpent/"):
        return "feature_code"
    return "other"


def _extract_contract_tokens(
    diff_text: str,
    *,
    script_ref_re: re.Pattern[str] = SCRIPT_REF_RE,
) -> list[tuple[str, str]]:
    """Extract high-signal replaced/removed contract tokens from unified diff."""
    removed_defs: set[str] = set()
    added_defs: set[str] = set()
    removed_flags: set[str] = set()
    added_flags: set[str] = set()
    removed_scripts: set[str] = set()
    added_scripts: set[str] = set()
    removed_envs: set[str] = set()
    added_envs: set[str] = set()
    in_tests = False

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            m_file = re.search(r" b/(.+)$", line)
            in_tests = bool(m_file and m_file.group(1).startswith("tests/"))
            continue
        if line.startswith(("---", "+++", "@@")):
            continue
        if line.startswith("-"):
            if not in_tests:
                m = REMOVED_DEF_RE.match(line)
                if (
                    m
                    and not m.group(1).startswith(("_", "test_", "Test"))
                    and m.group(1) not in IGNORE_SYMBOLS
                ):
                    removed_defs.add(m.group(1))
            for sm in script_ref_re.findall(line):
                removed_scripts.add(sm)
            for fm in CLI_FLAG_RE.findall(line):
                removed_flags.add(fm)
            for em in ENV_VAR_RE.findall(line):
                removed_envs.add(em)
        elif line.startswith("+"):
            if not in_tests:
                m = re.match(
                    r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                    line,
                )
                if m:
                    added_defs.add(m.group(1))
            for sm in script_ref_re.findall(line):
                added_scripts.add(sm)
            for fm in CLI_FLAG_RE.findall(line):
                added_flags.add(fm)
            for em in ENV_VAR_RE.findall(line):
                added_envs.add(em)

    tokens: list[tuple[str, str]] = []
    for s in sorted(removed_scripts - added_scripts):
        tokens.append(("script", s))
    for sym in sorted(removed_defs - added_defs):
        tokens.append(("removed_symbol", sym))
    for flg in sorted(removed_flags - added_flags):
        tokens.append(("removed_flag", flg))
    for env_key in sorted(removed_envs - added_envs):
        tokens.append(("env_var", env_key))
    return tokens


_CONSUMER_KIND_CAPS = {
    "script": 10,
    "removed_symbol": 12,
    "removed_flag": 10,
    "env_var": 10,
}


def _find_untouched_consumers(
    repo_root: Path,
    head: str | None,
    changed_files: set[str],
    tokens: list[tuple[str, str]],
    max_per_token: int = 8,
) -> list[dict[str, object]]:
    """Return files outside ``changed_files`` that reference contract tokens."""
    results: list[dict[str, object]] = []
    counts_by_kind: dict[str, int] = {}
    prefix = f"{head}:" if head is not None else ""
    for kind, token in tokens:
        cap = _CONSUMER_KIND_CAPS.get(kind, 10)
        if counts_by_kind.get(kind, 0) >= cap:
            continue
        grep_args = ["grep", "-l", "-F"]
        if kind in {"removed_symbol", "env_var"}:
            grep_args.append("-w")
        grep_args.extend(["-e", token])
        if head is not None:
            grep_args.append(head)
        out = _git(repo_root, *grep_args, check=False)
        if not out.strip():
            continue
        untouched = []
        for raw in out.splitlines():
            path = raw[len(prefix) :] if prefix and raw.startswith(prefix) else raw
            if path and path not in changed_files:
                untouched.append(path)
        if not untouched:
            continue
        untouched.sort(
            key=lambda p: (
                0
                if p.startswith((".agents/", ".github/"))
                else 1
                if p.startswith(("rpent/", "robots/", "components/", "tests/"))
                else 2,
                p,
            )
        )
        counts_by_kind[kind] = counts_by_kind.get(kind, 0) + 1
        results.append(
            {
                "kind": kind,
                "token": token,
                "total_untouched": len(untouched),
                "sample": untouched[:max_per_token],
            }
        )
    return results


_PLANNER_SHARED_ENTRIES = frozenset(
    {"__init__", "base", "check", "stop", "context", "utils"}
)


def _discover_python_robots(repo_root: Path, head: str | None) -> set[str]:
    """Return Python robot package names under ``robots/<name>/__init__.py``."""
    if head is not None:
        out = _git(
            repo_root, "ls-tree", "-r", "--name-only", head, "--", "robots", check=False
        )
        return {
            parts[1]
            for line in out.splitlines()
            if len(parts := line.split("/")) == 3
            and parts[0] == "robots"
            and parts[2] == "__init__.py"
            and not parts[1].startswith((".", "_"))
        }
    robots_dir = repo_root / "robots"
    if not robots_dir.is_dir():
        return set()
    return {
        child.name
        for child in robots_dir.iterdir()
        if child.is_dir()
        and not child.name.startswith((".", "_"))
        and (child / "__init__.py").is_file()
    }


def _planner_backend_name(rel_path: str) -> str | None:
    """Map a path under ``rpent/planner/`` to its concrete planner backend name, if any."""
    if not rel_path.startswith("rpent/planner/"):
        return None
    parts = rel_path.split("/")
    if len(parts) < 3:
        return None
    entry = parts[2]
    if entry.startswith((".", "_")):
        return None
    if len(parts) == 3 and entry.endswith(".py"):
        stem = entry[:-3]
        if stem in _PLANNER_SHARED_ENTRIES:
            return None
        return "api" if stem == "api_loop" else stem
    if len(parts) >= 4 and entry not in _PLANNER_SHARED_ENTRIES:
        return entry
    return None


def _discover_planner_backends(repo_root: Path, head: str | None) -> set[str]:
    """Return concrete planner backend names under ``rpent/planner/``."""
    if head is not None:
        out = _git(
            repo_root,
            "ls-tree",
            "-r",
            "--name-only",
            head,
            "--",
            "rpent/planner",
            check=False,
        )
        paths = out.splitlines()
    else:
        planner_dir = repo_root / "rpent" / "planner"
        if not planner_dir.is_dir():
            return set()
        paths = [
            p.relative_to(repo_root).as_posix()
            for p in planner_dir.rglob("*.py")
            if "__pycache__" not in p.parts
        ]
    return {name for path in paths if (name := _planner_backend_name(path)) is not None}


def _find_untouched_siblings(
    repo_root: Path,
    head: str | None,
    changed_files: set[str],
) -> dict[str, list[str]]:
    """Flag untouched robot or planner siblings when a diff updates >=2 peers."""
    untouched: dict[str, list[str]] = {}

    all_robots = _discover_python_robots(repo_root, head)
    touched_robots = {
        parts[1]
        for path in changed_files
        if path.startswith("robots/")
        and len(parts := path.split("/")) >= 3
        and parts[1] in all_robots
    }
    if len(touched_robots) >= 2:
        missing_robots = sorted(all_robots - touched_robots)
        if missing_robots:
            untouched["robots"] = missing_robots

    all_planners = _discover_planner_backends(repo_root, head)
    touched_planners = {
        name
        for path in changed_files
        if (name := _planner_backend_name(path)) is not None and name in all_planners
    }
    if len(touched_planners) >= 2:
        missing_planners = sorted(all_planners - touched_planners)
        if missing_planners:
            untouched["planners"] = missing_planners

    return untouched


def _parse_changed_line_ranges(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Map ``b/<path>`` to 1-based new-side hunk line ranges from ``git diff -U0``."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    current_path: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            m_file = re.search(r" b/(.+)$", line)
            current_path = m_file.group(1).strip() if m_file else None
            continue
        if line.startswith("+++ b/"):
            current_path = line[6:].strip()
            continue
        if line.startswith("+++ /dev/null"):
            current_path = None
            continue
        if current_path is None or not line.startswith("@@ "):
            continue
        match = route.HUNK.match(line)
        if not match:
            continue
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        end = start if count == 0 else start + count - 1
        ranges.setdefault(current_path, []).append((start, end))
    return ranges


def _base_expr_matches(node: ast.expr, base_name: str) -> bool:
    if isinstance(node, ast.Subscript):
        return _base_expr_matches(node.value, base_name)
    if isinstance(node, ast.Name):
        return node.id == base_name
    if isinstance(node, ast.Attribute):
        return node.attr == base_name
    return False


def _shadows_or_imports_externally(tree: ast.Module, base_name: str) -> bool:
    """Return True if ``tree`` defines ``base_name`` locally or imports it from a non-RPent package."""
    rpent_roots = ("rpent", "robots", "components")
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == base_name:
            return True
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0:
            module = stmt.module or ""
            is_rpent = (
                module == "rpent"
                or module.startswith(tuple(f"{root}." for root in rpent_roots))
                or module in rpent_roots
            )
            if not is_rpent and any(
                (alias.asname or alias.name) == base_name for alias in stmt.names
            ):
                return True
    return False


def _touched_shared_base_classes(
    repo_root: Path,
    head: str | None,
    shared_infra_py: list[str],
    diff_text: str,
) -> list[str]:
    """Return public class names whose definitions overlap diff hunks in shared infra."""
    changed_ranges = _parse_changed_line_ranges(diff_text)
    found: list[str] = []
    seen: set[str] = set()
    for path in sorted(shared_infra_py):
        if path.endswith("__init__.py"):
            continue
        source = _read_source(repo_root, head, path)
        if not source.strip():
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        ranges = changed_ranges.get(path)
        for stmt in tree.body:
            if not isinstance(stmt, ast.ClassDef) or stmt.name.startswith("_"):
                continue
            start_line = min([stmt.lineno, *(d.lineno for d in stmt.decorator_list)])
            end_line = stmt.end_lineno or stmt.lineno
            if ranges and not any(s <= end_line and e >= start_line for s, e in ranges):
                continue
            if stmt.name not in seen:
                seen.add(stmt.name)
                found.append(stmt.name)
    return found


def _find_untouched_subclasses(
    repo_root: Path,
    head: str | None,
    changed_files: set[str],
    shared_infra_py: list[str],
    diff_text: str,
    *,
    max_hops: int = 3,
) -> dict[str, list[str]]:
    """Find untouched product subclasses (up to ``max_hops``) of modified shared-infra bases."""
    base_names = _touched_shared_base_classes(
        repo_root, head, shared_infra_py, diff_text
    )
    if not base_names:
        return {}
    prefix = f"{head}:" if head is not None else ""
    product_prefixes = ("rpent/", "robots/", "components/")
    ast_cache: dict[str, ast.Module | None] = {}

    def _parsed(path: str) -> ast.Module | None:
        if path in ast_cache:
            return ast_cache[path]
        source = _read_source(repo_root, head, path)
        if not source.strip():
            ast_cache[path] = None
            return None
        try:
            tree = ast.parse(source)
        except SyntaxError:
            tree = None
        ast_cache[path] = tree
        return tree

    untouched: dict[str, list[str]] = {}
    for base_name in base_names:
        matches: set[str] = set()
        frontier = [base_name]
        seen_bases = {base_name}
        for _ in range(max_hops):
            next_frontier: list[str] = []
            for cur_base in frontier:
                grep_args = ["grep", "-l", "-w", "-e", cur_base]
                if head is not None:
                    grep_args.append(head)
                out = _git(repo_root, *grep_args, check=False)
                if not out.strip():
                    continue
                for raw in out.splitlines():
                    path = (
                        raw[len(prefix) :] if prefix and raw.startswith(prefix) else raw
                    )
                    if (
                        not path
                        or not path.endswith(".py")
                        or not path.startswith(product_prefixes)
                    ):
                        continue
                    tree = _parsed(path)
                    if tree is None or _shadows_or_imports_externally(tree, cur_base):
                        continue
                    for stmt in tree.body:
                        if isinstance(stmt, ast.ClassDef) and any(
                            _base_expr_matches(b, cur_base) for b in stmt.bases
                        ):
                            if path not in changed_files:
                                matches.add(f"{path}:{stmt.name}")
                            if (
                                not stmt.name.startswith("_")
                                and stmt.name not in seen_bases
                            ):
                                seen_bases.add(stmt.name)
                                next_frontier.append(stmt.name)
            frontier = next_frontier
            if not frontier:
                break
        if matches:
            untouched[base_name] = sorted(matches)
    return untouched


def _recent_history(
    repo_root: Path, base: str, files: list[str], limit: int = 12
) -> dict[str, list[str]]:
    history: dict[str, list[str]] = {}
    for path in files[:limit]:
        out = _git(
            repo_root, "log", "-n", "3", "--oneline", base, "--", path, check=False
        ).strip()
        if out:
            history[path] = out.splitlines()
    return history


def _parse_numstat_z(raw: str) -> list[tuple[int, int, str, str | None]]:
    """Parse NUL-delimited ``git diff --numstat -M -z`` output without path corruption."""
    tokens = raw.split("\0")
    entries: list[tuple[int, int, str, str | None]] = []
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if not entry:
            continue
        parts = entry.split("\t", 2)
        if len(parts) < 3:
            continue
        ins, dels, rest = parts
        added = int(ins) if ins.isdigit() else 0
        deleted = int(dels) if dels.isdigit() else 0
        if rest == "":
            if idx + 1 >= len(tokens):
                break
            old_path = tokens[idx]
            new_path = tokens[idx + 1]
            idx += 2
            entries.append((added, deleted, new_path, old_path))
        else:
            entries.append((added, deleted, rest, None))
    return entries


def _is_ancestor(repo_root: Path, ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=repo_root,
        capture_output=True,
    )
    return result.returncode == 0


def _round2_selected_paths(
    repo_root: Path, base: str, head_ref: str, since: str
) -> set[str]:
    """Select files touched by Round 2+ PR commits (including conflict resolutions in merges)."""
    commits = _git(
        repo_root,
        "rev-list",
        "--first-parent",
        head_ref,
        f"^{base}",
        f"^{since}",
        check=False,
    ).splitlines()
    selected: set[str] = set()
    for sha in commits:
        sha = sha.strip()
        if not sha:
            continue
        parents = _git(repo_root, "show", "-s", "--format=%P", sha, check=False).split()
        if len(parents) > 1:
            # Combined diff (--cc) lists only files modified during conflict resolution.
            out = _git(
                repo_root,
                "diff-tree",
                "--cc",
                "--no-commit-id",
                "--name-only",
                "-r",
                sha,
                check=False,
            )
        else:
            out = _git(
                repo_root,
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                sha,
                check=False,
            )
        selected.update(line.strip() for line in out.splitlines() if line.strip())
    return selected


def build_brief(
    repo_root: Path,
    base: str | None = None,
    head: str | None = None,
    *,
    since: str | None = None,
) -> dict[str, object]:
    """Assemble the preflight contract-graph and blast-radius brief."""
    resolved_base = base or route.default_base(repo_root)
    head_ref = head or "HEAD"
    merge_base = _git(repo_root, "merge-base", resolved_base, head_ref).strip()
    since_warning: str | None = None
    selected_filter: set[str] | None = None

    # Local working-tree mode when neither --head nor --since is specified.
    local_worktree = head is None and since is None
    if local_worktree:
        diff_range = [merge_base]
    elif since:
        if not _is_ancestor(repo_root, since, head_ref):
            since_warning = (
                f"rebased PR ({since[:12]} is not an ancestor of {head_ref}); "
                "fell back to full PR diff from merge-base"
            )
            diff_range = [f"{merge_base}..{head_ref}"]
        else:
            has_merge = bool(
                _git(
                    repo_root,
                    "rev-list",
                    "--merges",
                    f"{since}..{head_ref}",
                    check=False,
                ).strip()
            )
            if has_merge:
                selected_filter = _round2_selected_paths(
                    repo_root, resolved_base, head_ref, since
                )
                diff_range = [f"{merge_base}..{head_ref}"]
            else:
                diff_range = [f"{since}..{head_ref}"]
    else:
        diff_range = [f"{merge_base}..{head_ref}"]

    partitions: dict[str, list[str]] = {
        "shared_infra": [],
        "feature_code": [],
        "robots_components": [],
        "workflows_install": [],
        "tests": [],
        "docs": [],
        "skills": [],
        "other": [],
    }
    changed_files: set[str] = set()
    rename_map: dict[str, str] = {}
    total_added = 0
    total_deleted = 0
    product_added = 0
    product_deleted = 0
    workflow_install_prefixes, workflow_install_files = _workflow_install_scope(
        repo_root
    )
    script_ref_re = _script_ref_regex(workflow_install_files)
    non_product_buckets = frozenset({"docs", "tests", "skills"})

    if selected_filter is None or selected_filter:
        numstat_cmd = ["diff", "--numstat", "-M", "-z", *diff_range]
        numstat = _git(repo_root, *numstat_cmd, check=False)
        for added_n, deleted_n, path, old_path in _parse_numstat_z(numstat):
            if (
                selected_filter is not None
                and path not in selected_filter
                and (old_path is None or old_path not in selected_filter)
            ):
                continue
            if old_path:
                rename_map[path] = old_path
            changed_files.add(path)
            total_added += added_n
            total_deleted += deleted_n
            bucket = _classify_file(
                path,
                workflow_install_prefixes=workflow_install_prefixes,
                workflow_install_files=workflow_install_files,
            )
            if bucket not in non_product_buckets:
                product_added += added_n
                product_deleted += deleted_n

    untracked_files: list[str] = []
    if local_worktree:
        untracked = _git(
            repo_root, "ls-files", "--others", "--exclude-standard", check=False
        ).splitlines()
        for path in untracked:
            path = path.strip()
            if not path or path in changed_files:
                continue
            file_path = repo_root / path
            if not file_path.is_file():
                continue
            changed_files.add(path)
            untracked_files.append(path)
            added_n = len(
                file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            )
            total_added += added_n
            bucket = _classify_file(
                path,
                workflow_install_prefixes=workflow_install_prefixes,
                workflow_install_files=workflow_install_files,
            )
            if bucket not in non_product_buckets:
                product_added += added_n

    for path in sorted(changed_files):
        partitions[
            _classify_file(
                path,
                workflow_install_prefixes=workflow_install_prefixes,
                workflow_install_files=workflow_install_files,
            )
        ].append(path)

    if selected_filter is not None:
        scoped_non_doc = sorted(
            p
            for p in (changed_files | set(rename_map.values()))
            if not p.startswith("docs/") and not p.endswith((".svg", ".png"))
        )
        diff_text = (
            _git(
                repo_root,
                "diff",
                "-U0",
                "-M",
                *diff_range,
                "--",
                *scoped_non_doc,
                check=False,
            )
            if scoped_non_doc
            else ""
        )
    else:
        diff_text = _git(
            repo_root,
            "diff",
            "-U0",
            "-M",
            *diff_range,
            "--",
            ":!docs/",
            ":!*.svg",
            ":!*.png",
            check=False,
        )

    if local_worktree and untracked_files:
        diff_text = _shared_ast.append_untracked_product_diffs(
            repo_root, untracked_files, diff_text
        )

    tokens = _extract_contract_tokens(diff_text, script_ref_re=script_ref_re)
    grep_head = None if local_worktree else head_ref
    untouched = _find_untouched_consumers(
        repo_root, grep_head, changed_files | set(rename_map.values()), tokens
    )
    new_unconsumed = _shared_ast.find_unconsumed_new_symbols(
        repo_root, diff_text, head=grep_head
    )
    untouched_siblings = _find_untouched_siblings(repo_root, grep_head, changed_files)
    untouched_subclasses = _find_untouched_subclasses(
        repo_root,
        grep_head,
        changed_files,
        [f for f in partitions["shared_infra"] if f.endswith(".py")],
        diff_text,
    )

    core_for_history = (
        partitions["shared_infra"]
        + partitions["workflows_install"]
        + partitions["robots_components"]
        + partitions["feature_code"]
    )
    history = _recent_history(repo_root, merge_base, core_for_history, limit=12)
    changed_py = [f for f in changed_files if f.endswith(".py")]
    design_signals = _scan_design_structure(repo_root, grep_head, changed_py)

    product_changed_lines = product_added + product_deleted
    blind_pass_required = bool(
        partitions["shared_infra"]
        or partitions["workflows_install"]
        or len(changed_files) > 15
        or product_changed_lines > 500
    )

    head_label = (
        "WORKTREE"
        if local_worktree
        else _git(repo_root, "rev-parse", "--short=12", head_ref).strip()
    )
    return {
        "base": resolved_base,
        "since": since,
        "since_warning": since_warning,
        "merge_base": merge_base[:12],
        "head": head_label,
        "total_files": len(changed_files),
        "total_added": total_added,
        "total_deleted": total_deleted,
        "product_changed_lines": product_changed_lines,
        "blind_pass_required": blind_pass_required,
        "partitions": {k: sorted(v) for k, v in partitions.items() if v},
        "design_signals": design_signals,
        "untouched_consumers": untouched,
        "new_unconsumed_symbols": new_unconsumed,
        "untouched_siblings": untouched_siblings,
        "untouched_subclasses": untouched_subclasses,
        "recent_main_history": history,
    }


def _render_text(brief: dict[str, object]) -> str:
    since_note = f" (delta since {brief['since']})" if brief.get("since") else ""
    lines = [
        f"Preflight brief: head {brief['head']} vs {brief['base']} (merge-base {brief['merge_base']}){since_note}",
        f"Scope: {brief['total_files']} files (+{brief['total_added']}/-{brief['total_deleted']} lines, {brief['product_changed_lines']} product) · blind_pass_required={brief['blind_pass_required']}",
    ]
    if brief.get("since_warning"):
        lines.append(f"Warning: {brief['since_warning']}")
    lines.extend(["", "Partitions:"])
    partitions: dict[str, list[str]] = brief["partitions"]  # type: ignore[assignment]
    for bucket, files in partitions.items():
        preview = ", ".join(files[:6])
        suffix = f" (+{len(files) - 6} more)" if len(files) > 6 else ""
        lines.append(f"  - {bucket} ({len(files)}): {preview}{suffix}")

    design_signals: list[dict[str, object]] = brief["design_signals"]  # type: ignore[assignment]
    if design_signals:
        lines.append("")
        lines.append(
            f"Design structure signals (AST audit of changed .py files, {len(design_signals)} flagged):"
        )
        for sig in design_signals:
            flags = ", ".join(sig["flags"])  # type: ignore[arg-type]
            lines.append(
                f"  - {sig['path']} ({sig['lines']}L): "
                f"classes={sig['classes']}, top_funcs={sig['top_funcs']}, "
                f"globals={sig['globals']} (mutable={sig['mutable_globals']}), "
                f"elif>=3={sig['long_elifs']} (max={sig['max_elif']}), "
                f"feature_switches={sig['feature_switches']}, "
                f"locks={sig['max_class_locks']}, "
                f"bypass_kwargs={sig['bypass_kwargs']}, "
                f"daemon_threads={sig['daemon_threads']} -> [{flags}]"
            )

    untouched: list[dict[str, object]] = brief["untouched_consumers"]  # type: ignore[assignment]
    if untouched:
        lines.append("")
        lines.append(
            f"Untouched-consumer sweep ({len(untouched)} contract tokens still referenced outside diff):"
        )
        for item in untouched:
            sample = ", ".join(item["sample"])  # type: ignore[arg-type]
            more = int(item["total_untouched"]) - len(item["sample"])  # type: ignore[arg-type]
            suffix = f" (+{more} more)" if more > 0 else ""
            lines.append(f"  - [{item['kind']}] `{item['token']}` -> {sample}{suffix}")

    new_unconsumed: list[dict[str, str]] = brief.get("new_unconsumed_symbols", [])  # type: ignore[assignment]
    if new_unconsumed:
        lines.append("")
        lines.append(
            f"New public symbols with no non-test callers ({len(new_unconsumed)}):"
        )
        for item in new_unconsumed:
            lines.append(f"  - `{item['symbol']}` ({item['path']})")

    untouched_siblings: dict[str, list[str]] = brief.get("untouched_siblings", {})  # type: ignore[assignment]
    if untouched_siblings:
        lines.append("")
        lines.append("Parallel-path siblings untouched by this diff:")
        for kind, names in untouched_siblings.items():
            lines.append(f"  - {kind}: {', '.join(names)}")

    untouched_subclasses: dict[str, list[str]] = brief.get("untouched_subclasses", {})  # type: ignore[assignment]
    if untouched_subclasses:
        lines.append("")
        lines.append("Untouched subclasses of modified base classes:")
        for base_name, subs in untouched_subclasses.items():
            preview = ", ".join(subs[:15])
            suffix = f" (+{len(subs) - 15} more)" if len(subs) > 15 else ""
            lines.append(f"  - {base_name}: {preview}{suffix}")

    history: dict[str, list[str]] = brief["recent_main_history"]  # type: ignore[assignment]
    if history:
        lines.append("")
        lines.append("Recent main history on touched core files:")
        for path, commits in history.items():
            lines.append(f"  - {path}: {' | '.join(commits)}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base",
        default=None,
        help="Base ref (default: route.default_base(), i.e. RPent remote main)",
    )
    parser.add_argument(
        "--head",
        default=None,
        help="Head ref (default: local working tree including uncommitted changes)",
    )
    parser.add_argument(
        "--since",
        default=None,
        help="Optional prior reviewed SHA for Round 2+ delta scoping",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    repo_root = _repo_root()
    brief = build_brief(repo_root, args.base, args.head, since=args.since)
    if args.json:
        print(json.dumps(brief, indent=2))
    else:
        print(_render_text(brief))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
