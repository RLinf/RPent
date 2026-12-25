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
   workflows/install, tests, docs, skills).
2. AST design structure signals and added ``hasattr``/3-arg ``getattr`` probes
   under ``rpent/``.
3. Untouched-consumer sweep: extracts removed public symbols, CLI flags,
   scripts, and env vars from the diff, greps the repository at HEAD, and
   reports files **outside** the diff that still reference them.
4. Simulator CI impact via ``tests/tooling/ci_targets.py:plan_ci`` plus legacy
   extra-install bypass and EN/ZH docs signals.
5. Recent ``main`` git history on touched core/shared files to flag prior fixes
   and invariants at risk of regression.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

SKILLS_DIR = Path(__file__).resolve().parents[1]
if str(SKILLS_DIR) not in sys.path:
    sys.path.insert(0, str(SKILLS_DIR))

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
WORKFLOW_INSTALL_PREFIXES = (
    "rpent/install/",
    "rpent/cli/install.py",
    "rpent-install.sh",
    "pyproject.toml",
    "setup.py",
    "MANIFEST.in",
    ".github/",
)

REMOVED_DEF_RE = re.compile(
    r"^-\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
SCRIPT_REF_RE = re.compile(
    r"\b(?:rpent-install\.sh|tests/tooling/run\.sh|"
    r"tests/e2e_tests/[A-Za-z0-9_/-]+\.sh)\b"
)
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
UTILITY_PATH_RE = re.compile(r"(?:^|/)(?:utils?|helpers?|common)(?:/|_|\.py$)")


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


def _scan_design_structure(
    repo_root: Path, head: str, py_files: list[str]
) -> list[dict[str, object]]:
    """Compute objective OOP, global-state, and branching design signals via AST."""
    signals: list[dict[str, object]] = []
    for path in sorted(py_files):
        if path.startswith(("tests/", ".agents/", "docs/")) or path.endswith(
            "__init__.py"
        ):
            continue
        source = _git(repo_root, "show", f"{head}:{path}", check=False)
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
        defensive_guards = 0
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
                if isinstance(node.func, ast.Name) and (
                    node.func.id == "hasattr"
                    or (
                        node.func.id == "getattr"
                        and len(node.args) >= 3
                        and not (
                            isinstance(node.args[0], ast.Name)
                            and node.args[0].id in route.NAMESPACE_TARGET_NAMES
                        )
                    )
                ):
                    defensive_guards += 1
                elif (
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
        is_util = bool(UTILITY_PATH_RE.search(path))
        if not is_util and top_funcs >= 5 and top_funcs > top_classes * 3:
            flags.append("procedural-non-util")
        if mutable_globals >= 2:
            flags.append("mutable-globals")
        if total_globals >= 6:
            flags.append("global-sprawl")
        if max_elif >= 4 or long_elifs >= 2:
            flags.append("if-elif-dispatch")
        if feature_switches >= 2:
            flags.append("feature-switch")
        if defensive_guards >= 3:
            flags.append("defensive-guards")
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


def _scan_added_attr_probes(
    repo_root: Path,
    commit_ranges: list[tuple[str, str]],
    head: str,
    py_files: list[str],
    rename_map: dict[str, str],
) -> list[dict[str, object]]:
    """List every added hasattr() or 3-arg getattr() call in product rpent/ code."""
    probes: list[dict[str, object]] = []
    for path in sorted(py_files):
        if not path.startswith("rpent/") or not path.endswith(".py"):
            continue
        source = _git(repo_root, "show", f"{head}:{path}", check=False)
        if not source.strip():
            continue
        old_path = rename_map.get(path)
        path_args = [old_path, path] if old_path else [path]
        added_lines: set[int] = set()
        for start_ref, end_ref in commit_ranges:
            diff = _git(
                repo_root,
                "diff",
                "-U0",
                "-M",
                f"{start_ref}..{end_ref}",
                "--",
                *path_args,
                check=False,
            )
            added_lines.update(route.parse_added_lines(diff))
        if not added_lines:
            continue
        for lineno, is_self, snippet in route.iter_defensive_attr_probes(
            source, path, allowed_lines=frozenset(added_lines)
        ):
            probes.append(
                {
                    "path": path,
                    "line": lineno,
                    "self_probe": is_self,
                    "snippet": snippet,
                }
            )
    return probes


def _scan_legacy_install_signals(
    repo_root: Path,
    commit_ranges: list[tuple[str, str]],
    changed_files: set[str],
    rename_map: dict[str, str],
) -> list[dict[str, object]]:
    """Flag added lines in docs, workflows, or tests that use legacy pyproject extras."""
    targets = sorted(
        f
        for f in changed_files
        if (
            f.startswith(("docs/", ".github/workflows/", "tests/e2e_tests/"))
            or f in ("README.md", "README.zh-CN.md", "CONTRIBUTING.md", "AGENTS.md")
        )
        and not f.endswith(route.LEGACY_INSTALL_EXEMPT_SUFFIX)
    )
    hits: list[dict[str, object]] = []
    seen_hits: set[tuple[str, int, str]] = set()
    for path in targets:
        old_path = rename_map.get(path)
        path_args = [old_path, path] if old_path else [path]
        for start_ref, end_ref in commit_ranges:
            diff = _git(
                repo_root,
                "diff",
                "-U0",
                "-M",
                f"{start_ref}..{end_ref}",
                "--",
                *path_args,
                check=False,
            )
            cur_line = 0
            for raw in diff.splitlines():
                if raw.startswith("@@"):
                    m = re.search(r"\+(\d+)", raw)
                    cur_line = int(m.group(1)) if m else 0
                    continue
                if not raw.startswith("+") or raw.startswith("+++"):
                    continue
                text = raw[1:].strip()
                lineno = cur_line
                cur_line += 1
                if not text or text.startswith("#"):
                    continue
                extra = route.find_legacy_extra_install(text, path)
                if extra is not None:
                    key = (path, lineno, extra)
                    if key not in seen_hits:
                        seen_hits.add(key)
                        hits.append(
                            {
                                "path": path,
                                "line": lineno,
                                "extra": extra,
                                "snippet": text[:120],
                            }
                        )
    return hits[:20]


def _scan_docs_signals(
    repo_root: Path, head: str, changed_files: set[str]
) -> dict[str, object]:
    """Summarize docs parity and dense-paragraph signals."""
    doc_files = sorted(
        f
        for f in changed_files
        if f.startswith("docs/")
        or f
        in ("README.md", "README.zh-CN.md", "CONTRIBUTING.md", "CONTRIBUTING_zh.md")
    )
    if not doc_files:
        return {}

    en_docs = [
        f
        for f in doc_files
        if f.startswith("docs/source-en/") or f in ("README.md", "CONTRIBUTING.md")
    ]
    zh_docs = [
        f
        for f in doc_files
        if f.startswith("docs/source-zh/")
        or f in ("README.zh-CN.md", "CONTRIBUTING_zh.md")
    ]
    index_docs = [
        f for f in doc_files if f.endswith(("index.rst", "conf.py")) or "/_" in f
    ]

    dense_pages: list[dict[str, object]] = []
    for path in doc_files:
        if not path.endswith(".rst"):
            continue
        src = _git(repo_root, "show", f"{head}:{path}", check=False)
        max_para_words = 0
        cur_words = 0
        for raw in src.splitlines():
            stripped = raw.strip()
            if (
                not stripped
                or stripped.startswith(("..", "*", "|", ":", "#"))
                or raw.startswith("   ")
            ):
                max_para_words = max(max_para_words, cur_words)
                cur_words = 0
            else:
                cur_words += len(stripped.split())
        max_para_words = max(max_para_words, cur_words)
        if max_para_words >= 120:
            dense_pages.append({"path": path, "max_para_words": max_para_words})

    dense_pages.sort(key=lambda x: -int(x["max_para_words"]))  # type: ignore[arg-type]
    return {
        "en_count": len(en_docs),
        "zh_count": len(zh_docs),
        "index_or_config_touched": index_docs[:8],
        "dense_pages": dense_pages[:8],
    }


def _scan_ci_plan(repo_root: Path, changed_files: set[str]) -> dict[str, object]:
    """Compute affected Simulator CI install and eval jobs via ``ci_targets.plan_ci``."""
    ci_script = repo_root / "tests" / "tooling" / "ci_targets.py"
    if not ci_script.is_file() or not changed_files:
        return {}
    root_str = str(repo_root)
    added = False
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
        added = True
    try:
        from tests.tooling.ci_targets import plan_ci

        plan = plan_ci(sorted(changed_files), repo_root)
    except Exception:  # noqa: BLE001
        return {}
    finally:
        if added and root_str in sys.path:
            sys.path.remove(root_str)
    return {
        "suites": plan.get("suites", []),
        "install_jobs": [j["component"] for j in plan.get("install_jobs", [])],
        "eval_jobs": [
            f"{j['id']}({j['venv_mode']})" for j in plan.get("eval_jobs", [])
        ],
    }


def _classify_file(path: str) -> str:
    if path.startswith((".agents/", ".claude/")):
        return "skills"
    if path.startswith("docs/") or path in (
        "README.md",
        "README.zh-CN.md",
        "CONTRIBUTING.md",
        "CONTRIBUTING_zh.md",
    ):
        return "docs"
    if path.startswith("tests/"):
        return "tests"
    if path.startswith(WORKFLOW_INSTALL_PREFIXES):
        return "workflows_install"
    if path.startswith(SHARED_INFRA_PREFIXES):
        return "shared_infra"
    if path.startswith(("robots/", "components/")):
        return "robots_components"
    if path.startswith("rpent/"):
        return "feature_code"
    return "other"


def _extract_contract_tokens(diff_text: str) -> list[tuple[str, str]]:
    """Extract high-signal replaced/removed contract tokens from unified diff."""
    removed_defs: set[str] = set()
    added_defs: set[str] = set()
    removed_flags: set[str] = set()
    added_flags: set[str] = set()
    removed_scripts: set[str] = set()
    added_scripts: set[str] = set()
    touched_envs: set[str] = set()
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
            for sm in SCRIPT_REF_RE.findall(line):
                removed_scripts.add(sm)
            for fm in CLI_FLAG_RE.findall(line):
                removed_flags.add(fm)
            for em in ENV_VAR_RE.findall(line):
                touched_envs.add(em)
        elif line.startswith("+"):
            if not in_tests:
                m = re.match(
                    r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                    line,
                )
                if m:
                    added_defs.add(m.group(1))
            for sm in SCRIPT_REF_RE.findall(line):
                added_scripts.add(sm)
            for fm in CLI_FLAG_RE.findall(line):
                added_flags.add(fm)
            for em in ENV_VAR_RE.findall(line):
                touched_envs.add(em)

    tokens: list[tuple[str, str]] = []
    for s in sorted(removed_scripts - added_scripts):
        tokens.append(("script", s))
    for sym in sorted(removed_defs - added_defs):
        tokens.append(("removed_symbol", sym))
    for flg in sorted(removed_flags - added_flags):
        tokens.append(("removed_flag", flg))
    for env_key in sorted(touched_envs):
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
    head: str,
    changed_files: set[str],
    tokens: list[tuple[str, str]],
    max_per_token: int = 8,
) -> list[dict[str, object]]:
    """Return files outside ``changed_files`` that reference contract tokens."""
    results: list[dict[str, object]] = []
    counts_by_kind: dict[str, int] = {}
    prefix = f"{head}:"
    for kind, token in tokens:
        cap = _CONSUMER_KIND_CAPS.get(kind, 10)
        if counts_by_kind.get(kind, 0) >= cap:
            continue
        out = _git(repo_root, "grep", "-l", "-F", "-e", token, head, check=False)
        if not out.strip():
            continue
        untouched = []
        for raw in out.splitlines():
            path = raw[len(prefix) :] if raw.startswith(prefix) else raw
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


def build_brief(
    repo_root: Path, base: str, head: str, *, since: str | None = None
) -> dict[str, object]:
    """Assemble the preflight contract-graph and blast-radius brief."""
    merge_base = _git(repo_root, "merge-base", base, head).strip()
    since_warning: str | None = None
    commit_ranges: list[tuple[str, str]]
    if since:
        if not _is_ancestor(repo_root, since, head):
            since_warning = (
                f"rebased PR ({since[:12]} is not an ancestor of {head}); "
                "fell back to full PR diff from merge-base"
            )
            commit_ranges = [(merge_base, head)]
        else:
            has_merge = bool(
                _git(
                    repo_root,
                    "rev-list",
                    "--merges",
                    f"{since}..{head}",
                    check=False,
                ).strip()
            )
            if has_merge:
                round2 = _git(
                    repo_root,
                    "rev-list",
                    "--first-parent",
                    "--no-merges",
                    head,
                    f"^{base}",
                    f"^{since}",
                    check=False,
                ).splitlines()
                commit_ranges = [
                    (f"{sha}^", sha) for sha in reversed(round2) if sha.strip()
                ]
            else:
                commit_ranges = [(since, head)]
    else:
        commit_ranges = [(merge_base, head)]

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
    non_product_buckets = frozenset({"docs", "tests", "skills"})

    for start_ref, end_ref in commit_ranges:
        numstat = _git(
            repo_root,
            "diff",
            "--numstat",
            "-M",
            "-z",
            f"{start_ref}..{end_ref}",
            check=False,
        )
        for added_n, deleted_n, path, old_path in _parse_numstat_z(numstat):
            if old_path:
                # Chain renames across commits (a -> b -> c keeps a -> c).
                origin_old = rename_map.pop(old_path, old_path)
                rename_map[path] = origin_old
                changed_files.discard(old_path)
            changed_files.add(path)
            total_added += added_n
            total_deleted += deleted_n
            bucket = _classify_file(path)
            if bucket not in non_product_buckets:
                product_added += added_n
                product_deleted += deleted_n

    for path in sorted(changed_files):
        partitions[_classify_file(path)].append(path)

    diff_chunks: list[str] = []
    for start_ref, end_ref in commit_ranges:
        chunk = _git(
            repo_root,
            "diff",
            "-U0",
            "-M",
            f"{start_ref}..{end_ref}",
            "--",
            ":!docs/",
            ":!*.svg",
            ":!*.png",
            check=False,
        )
        if chunk:
            diff_chunks.append(chunk)
    diff_text = "\n".join(diff_chunks)
    tokens = _extract_contract_tokens(diff_text)
    untouched = _find_untouched_consumers(
        repo_root, head, changed_files | set(rename_map.values()), tokens
    )

    core_for_history = (
        partitions["shared_infra"]
        + partitions["workflows_install"]
        + partitions["robots_components"]
        + partitions["feature_code"]
    )
    history = _recent_history(repo_root, merge_base, core_for_history, limit=12)
    changed_py = [f for f in changed_files if f.endswith(".py")]
    design_signals = _scan_design_structure(repo_root, head, changed_py)
    added_attr_probes = _scan_added_attr_probes(
        repo_root, commit_ranges, head, changed_py, rename_map
    )
    legacy_install = _scan_legacy_install_signals(
        repo_root, commit_ranges, changed_files, rename_map
    )
    docs_signals = _scan_docs_signals(repo_root, head, changed_files)
    ci_plan = _scan_ci_plan(repo_root, changed_files | set(rename_map.values()))

    product_changed_lines = product_added + product_deleted
    blind_pass_required = bool(
        partitions["shared_infra"]
        or partitions["workflows_install"]
        or len(changed_files) > 15
        or product_changed_lines > 500
    )

    return {
        "base": base,
        "since": since,
        "since_warning": since_warning,
        "merge_base": merge_base[:12],
        "head": _git(repo_root, "rev-parse", "--short=12", head).strip(),
        "total_files": len(changed_files),
        "total_added": total_added,
        "total_deleted": total_deleted,
        "product_changed_lines": product_changed_lines,
        "blind_pass_required": blind_pass_required,
        "partitions": {k: sorted(v) for k, v in partitions.items() if v},
        "design_signals": design_signals,
        "added_attr_probes": added_attr_probes,
        "legacy_install_signals": legacy_install,
        "docs_signals": docs_signals,
        "ci_plan": ci_plan,
        "untouched_consumers": untouched,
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

    ci_plan: dict[str, object] = brief.get("ci_plan", {})  # type: ignore[assignment]
    if ci_plan and (ci_plan.get("install_jobs") or ci_plan.get("eval_jobs")):
        lines.append("")
        lines.append("Simulator CI impact (tests/tooling/ci_targets.py):")
        lines.append(
            f"  - install_jobs: {', '.join(ci_plan['install_jobs']) or 'none'}"  # type: ignore[arg-type]
        )
        lines.append(
            f"  - eval_jobs: {', '.join(ci_plan['eval_jobs'][:12]) or 'none'}"  # type: ignore[index]
        )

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
                f"defensive_guards={sig['defensive_guards']}, "
                f"locks={sig['max_class_locks']}, "
                f"bypass_kwargs={sig['bypass_kwargs']}, "
                f"daemon_threads={sig['daemon_threads']} -> [{flags}]"
            )

    added_attr_probes: list[dict[str, object]] = brief.get("added_attr_probes", [])  # type: ignore[assignment]
    if added_attr_probes:
        lines.append("")
        lines.append(
            f"Added hasattr/getattr probes in rpent/ ({len(added_attr_probes)} — audit against mock-appeasing guards):"
        )
        for item in added_attr_probes[:20]:
            tag = " [self-probe]" if item["self_probe"] else ""
            lines.append(f"  - {item['path']}:{item['line']}{tag}: `{item['snippet']}`")
        if len(added_attr_probes) > 20:
            lines.append(f"  - (+{len(added_attr_probes) - 20} more)")

    legacy_install: list[dict[str, object]] = brief.get("legacy_install_signals", [])  # type: ignore[assignment]
    if legacy_install:
        lines.append("")
        lines.append(
            f"Legacy pyproject extra installs ({len(legacy_install)} — use ./rpent-install.sh):"
        )
        for item in legacy_install:
            lines.append(
                f"  - {item['path']}:{item['line']} [.{item['extra']}]: `{item['snippet']}`"
            )

    docs_signals: dict[str, object] = brief.get("docs_signals", {})  # type: ignore[assignment]
    if docs_signals:
        lines.append("")
        lines.append(
            f"Docs signals: EN={docs_signals['en_count']}, ZH={docs_signals['zh_count']}"
        )
        if docs_signals.get("index_or_config_touched"):
            lines.append(
                f"  - index/config touched: {', '.join(docs_signals['index_or_config_touched'])}"  # type: ignore[arg-type]
            )
        for dp in docs_signals.get("dense_pages", []):  # type: ignore[union-attr]
            lines.append(
                f"  - dense prose: {dp['path']} (max paragraph ~{dp['max_para_words']} words)"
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
        "--base", default="origin/main", help="Base ref (default: origin/main)"
    )
    parser.add_argument("--head", default="HEAD", help="Head ref (default: HEAD)")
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
