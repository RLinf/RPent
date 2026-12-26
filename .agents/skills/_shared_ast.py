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

"""Shared stdlib AST helpers for code and PR-review skills."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

sys.dont_write_bytecode = True

NAMESPACE_TARGET_NAMES = frozenset({"args", "ns", "namespace", "parsed_args"})
_HUNK_HEADER_RE = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@")
_DEF_LINE_RE = re.compile(
    r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_REMOVED_DEF_RE = re.compile(
    r"^-\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_ALL_LINE_RE = re.compile(
    r"^\s*__all__\b|^\s*[\"'][A-Za-z_][A-Za-z0-9_]*[\"']\s*,?\s*$"
)
_PRODUCT_ROOTS = ("rpent/", "robots/", "components/")
_IGNORE_NEW_SYMBOLS = frozenset(
    {"main", "setup", "teardown", "test", "run", "init", "forward", "close", "stop"}
)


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


def append_untracked_product_diffs(
    repo_root: Path,
    candidate_paths: Iterable[str],
    existing_diff: str,
) -> str:
    """Append synthetic unified diffs for untracked product ``.py`` files absent from ``existing_diff``."""
    chunks: list[str] = [existing_diff] if existing_diff else []
    for rel in sorted(set(candidate_paths)):
        if not rel.startswith(_PRODUCT_ROOTS) or not rel.endswith(".py"):
            continue
        if f" b/{rel}\n" in existing_diff:
            continue
        target = repo_root / rel
        if not target.is_file():
            continue
        file_lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
        if not file_lines:
            continue
        body = "\n".join(f"+{line}" for line in file_lines)
        chunks.append(
            f"diff --git a/{rel} b/{rel}\n@@ -0,0 +1,{len(file_lines)} @@\n{body}\n"
        )
    return "\n".join(chunks)


def _read_repo_file(repo_root: Path, head: str | None, rel_path: str) -> str | None:
    if head is None:
        target = repo_root / rel_path
        if not target.is_file():
            return None
        return target.read_text(encoding="utf-8", errors="ignore")
    proc = subprocess.run(
        ["git", "show", f"{head}:{rel_path}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else None


def _ast_def_positions(source: str, filename: str) -> set[tuple[int, str]] | None:
    """Return ``{(lineno, name), ...}`` for all real AST ``def``/``class`` definitions."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return None
    defs: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs.add((node.lineno, node.name))
    return defs


def find_unconsumed_new_symbols(
    repo_root: Path,
    diff_text: str,
    *,
    head: str | None = None,
    cap: int = 12,
) -> list[dict[str, str]]:
    """Find newly added public product ``def``/``class`` symbols with no non-test callers.

    Verifies candidate definitions against the parsed Python AST so ``def`` or
    ``class`` snippets inside docstrings and multiline strings are ignored.
    """
    raw_added: list[tuple[str, int | None, str]] = []
    removed_syms: set[str] = set()
    cur_file = ""
    cur_lineno: int | None = None
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            m_file = re.search(r" b/(.+)$", line)
            cur_file = m_file.group(1) if m_file else ""
            cur_lineno = None
            continue
        if not cur_file.startswith(_PRODUCT_ROOTS) or not cur_file.endswith(".py"):
            continue
        if line.startswith("@@ "):
            m_hunk = _HUNK_HEADER_RE.match(line)
            cur_lineno = int(m_hunk.group(1)) if m_hunk else None
            continue
        if line.startswith(("---", "+++")):
            continue
        if line.startswith("-"):
            m = _REMOVED_DEF_RE.match(line)
            if m:
                removed_syms.add(m.group(1))
        elif line.startswith("+"):
            lineno = cur_lineno
            if cur_lineno is not None:
                cur_lineno += 1
            m = re.match(
                r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                line,
            )
            if (
                m
                and not m.group(1).startswith(("_", "test_", "Test"))
                and m.group(1) not in _IGNORE_NEW_SYMBOLS
            ):
                raw_added.append((cur_file, lineno, m.group(1)))
        elif cur_lineno is not None:
            cur_lineno += 1

    ast_cache: dict[str, set[tuple[int, str]] | None] = {}

    def _defs_for(path: str) -> set[tuple[int, str]] | None:
        if path not in ast_cache:
            src = _read_repo_file(repo_root, head, path)
            ast_cache[path] = _ast_def_positions(src, path) if src is not None else None
        return ast_cache[path]

    added_by_sym: dict[str, str] = {}
    for path, lineno, sym in raw_added:
        defs = _defs_for(path)
        if defs is not None:
            if lineno is not None:
                if (lineno, sym) not in defs:
                    continue
            elif not any(name == sym for _, name in defs):
                continue
        added_by_sym.setdefault(sym, path)

    candidates = [
        (sym, path)
        for sym, path in sorted(added_by_sym.items())
        if sym not in removed_syms
    ]
    if not candidates:
        return []

    prefix = f"{head}:" if head is not None else ""
    unconsumed: list[dict[str, str]] = []
    for sym, def_path in candidates:
        if len(unconsumed) >= cap:
            break
        grep_args = ["git", "grep", "-n", "-w", "-F", "-e", sym]
        if head is not None:
            grep_args.append(head)
        else:
            grep_args.insert(2, "--untracked")
        grep_args.extend(
            ["--", "rpent", "robots", "components", "cli", ".agents", ".github"]
        )
        proc = subprocess.run(
            grep_args,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if not proc.stdout.strip():
            continue
        def_positions = _defs_for(def_path)
        has_consumer = False
        for raw in proc.stdout.splitlines():
            trimmed = raw[len(prefix) :] if prefix and raw.startswith(prefix) else raw
            parts = trimmed.split(":", 2)
            if len(parts) < 3:
                continue
            hit_path, lineno_str, text = parts
            stripped = text.strip()
            if stripped.startswith("#"):
                continue
            if hit_path != def_path:
                has_consumer = True
                break
            if (
                def_positions is not None
                and lineno_str.isdigit()
                and (int(lineno_str), sym) in def_positions
            ):
                continue
            m_def = _DEF_LINE_RE.match(text)
            if def_positions is None and m_def and m_def.group(1) == sym:
                continue
            if _ALL_LINE_RE.match(text):
                continue
            has_consumer = True
            break
        if not has_consumer:
            unconsumed.append({"symbol": sym, "path": def_path})
    return unconsumed
