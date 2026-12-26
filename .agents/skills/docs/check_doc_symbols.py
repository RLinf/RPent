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

"""Check that every identifier RPent development docs put in code font exists in code.

The Sphinx build checks markup and ``:doc:`` targets, not whether an API class,
hook, or module name still exists. This script scans single-word inline literals
on Concepts & Development pages and reports names that appear nowhere in the
shipped codebase.

Genuinely illustrative names (such as ``MyRobot`` or ``my_robot`` in an extension
tutorial) go in ``ALLOWED`` below or in ``--allow``.

Usage::

    python3 .agents/skills/docs/check_doc_symbols.py           # all development docs
    python3 .agents/skills/docs/check_doc_symbols.py FILE...   # subset
    python3 .agents/skills/docs/check_doc_symbols.py --allow Foo

Exit code is 1 when any unknown name is reported, 0 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def repo_root() -> Path:
    """The RPent checkout containing the working directory, or this script's repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        )
        return Path(out.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return Path(__file__).resolve().parents[3]


ROOT = repo_root()

#: Pages that document RPent's own APIs and extension contracts.
DOC_ROOTS = tuple(f"docs/source-{lang}/rst_source/development" for lang in ("en", "zh"))

#: Shipped code, tooling contracts, configs, and docs config where valid names may appear.
CODE_ROOTS = (
    "rpent",
    "robots",
    "components",
    "tests/tooling/layout.py",
    "tests/e2e_tests/suites",
    "pyproject.toml",
    ".github/workflows",
    "docs/source-en/conf.py",
    "docs/source-zh/conf.py",
)

CODE_SUFFIXES = {".py", ".yaml", ".yml", ".sh", ".toml", ".cfg", ".txt", ".md", ".json"}

#: Illustrative names invented in tutorials and snippets.
ALLOWED: set[str] = {
    "EnvClient",  # generic client name in add_robot.rst
    "MyEnvFacade",
    "MyPlanner",
    "MyRobot",
    "MyRobotPrimitives",
    "MyToolkit",
    "execute_action_chunk_of_length_20",  # counter-example tool name in add_primitive.rst
    "my_planner",
    "my_robot",
    "my_tool",
    "myrobot",
    "r2",  # illustrative version suffix in architecture.rst
}

#: External project, OS, and protocol identifiers referenced in integration pages.
EXTERNAL: set[str] = {
    "AsyncOpenAI",  # OpenAI Python SDK client
    "CUDA_HOME",
    "CUDA_VISIBLE_DEVICES",
    "Cosmos3SGLangAdapter",  # RLinf SGLang adapter
    "FunctionModel",  # pydantic_ai testing model
    "PYTHONPATH",
    "SessionServer",  # external RL trainer server
    "concat",  # external Fast-WAM config field
    "flock",  # POSIX file locking utility
    "http",
    "manylinux_2_31",
    "manylinux_2_35",
    "predict_action_batch",  # RLinf Fast-WAM API
    "prepare_actions_for_libero",  # RLinf LIBERO action helper
    "socket",
    "thought_level",  # ACP protocol config category
    "video_size",  # external Fast-WAM config field
}

#: Known drift waiting to be fixed in docs; delete entries once fixed.
KNOWN_DRIFT: set[str] = set()

IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")
LITERAL = re.compile(r"``([^`\n]+)``")
WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def _extract_assign_targets(
    target: ast.expr, known: set[str], *, include_names: bool = True
) -> None:
    if isinstance(target, ast.Name):
        if include_names:
            known.add(target.id)
    elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        if target.value.id in ("self", "cls"):
            known.add(target.attr)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _extract_assign_targets(elt, known, include_names=include_names)


def _collect_assigned_names(
    node: ast.AST, known: set[str], *, allow_names: bool
) -> None:
    """Collect assignment names in module/class scope; in functions only self/cls attrs."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for child in node.body:
            _collect_assigned_names(child, known, allow_names=False)
        return
    if isinstance(node, ast.ClassDef):
        for child in node.body:
            _collect_assigned_names(child, known, allow_names=True)
        return
    if isinstance(node, ast.Assign):
        is_all = allow_names and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        )
        if is_all and isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
            for elt in node.value.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    known.add(elt.value)
        for target in node.targets:
            _extract_assign_targets(target, known, include_names=allow_names)
        return
    if isinstance(node, ast.AnnAssign):
        _extract_assign_targets(node.target, known, include_names=allow_names)
        return
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case)):
            _collect_assigned_names(child, known, allow_names=allow_names)


def _python_symbols(path: Path, source: str) -> set[str]:
    """Extract defined Python identifiers from AST without scanning comments/docstrings."""
    known: set[str] = {path.stem}
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return known

    for stmt in tree.body:
        _collect_assigned_names(stmt, known, allow_names=True)

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            known.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            known.add(node.name)
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ):
                known.add(arg.arg)
            if node.args.vararg is not None:
                known.add(node.args.vararg.arg)
            if node.args.kwarg is not None:
                known.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                if IDENTIFIER.match(name):
                    known.add(name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                name = alias.asname or alias.name
                if IDENTIFIER.match(name):
                    known.add(name)
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and IDENTIFIER.match(key.value)
                ):
                    known.add(key.value)
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in ("get", "getenv", "setdefault", "pop")
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and IDENTIFIER.match(node.args[0].value)
            ):
                known.add(node.args[0].value)
            elif (
                isinstance(node.func, ast.Name)
                and node.func.id == "dict"
                and node.keywords
            ):
                for kw in node.keywords:
                    if kw.arg is not None:
                        known.add(kw.arg)
            for kw in node.keywords:
                if (
                    kw.arg == "name"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and IDENTIFIER.match(kw.value.value)
                ):
                    known.add(kw.value.value)
        elif isinstance(node, ast.Subscript):
            is_literal = (
                isinstance(node.value, ast.Name) and node.value.id == "Literal"
            ) or (
                isinstance(node.value, ast.Attribute) and node.value.attr == "Literal"
            )
            if is_literal:
                items = (
                    node.slice.elts
                    if isinstance(node.slice, ast.Tuple)
                    else [node.slice]
                )
                for item in items:
                    if (
                        isinstance(item, ast.Constant)
                        and isinstance(item.value, str)
                        and IDENTIFIER.match(item.value)
                    ):
                        known.add(item.value)
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
            known.add(node.name.id)
    return known


def vocabulary(root: Path) -> set[str]:
    """Defined identifiers in RPent's shipped Python code and config keys."""
    known: set[str] = set(dir(builtins))
    for entry in CODE_ROOTS:
        target = root / entry
        if target.is_file():
            files = [target]
        elif target.is_dir():
            files = [
                path
                for path in target.rglob("*")
                if path.is_file() and path.suffix in CODE_SUFFIXES
            ]
        else:
            continue
        for path in files:
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            if path.suffix == ".py":
                known.update(_python_symbols(path, text))
                if target.is_dir():
                    for part in path.relative_to(root).parts[:-1]:
                        if IDENTIFIER.match(part):
                            known.add(part)
            else:
                known.update(WORD.findall(text))
    return known


def literals(path: Path) -> list[tuple[int, str]]:
    """Every single-word inline literal on a page, with its 1-based line number."""
    found = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        for token in LITERAL.findall(line):
            token = token.strip()
            if IDENTIFIER.match(token):
                found.append((number, token))
    return found


def collect(targets: list[str], root: Path | None = None) -> list[Path]:
    base = root or ROOT
    paths: list[Path] = []
    for target in targets:
        candidate = Path(target)
        if not candidate.is_absolute():
            candidate = base / candidate
        if candidate.is_dir():
            paths.extend(sorted(candidate.rglob("*.rst")))
        elif candidate.is_file():
            paths.append(candidate)
        else:
            print(f"warning: {target} does not exist", file=sys.stderr)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "targets",
        nargs="*",
        default=list(DOC_ROOTS),
        help="RST files or directories (default: development docs)",
    )
    parser.add_argument(
        "--allow",
        action="append",
        default=[],
        metavar="NAME",
        help="a name that is illustrative rather than real; repeatable",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    known = vocabulary(root) | ALLOWED | EXTERNAL | KNOWN_DRIFT | set(args.allow)
    pages = collect(args.targets or list(DOC_ROOTS), root)

    unknown: list[str] = []
    for page in pages:
        rel = page.relative_to(root) if page.is_relative_to(root) else page
        for number, token in literals(page):
            if token not in known:
                unknown.append(f"{rel}:{number}: {token}")

    for line in unknown:
        print(line)

    if unknown:
        print(
            f"\n{len(unknown)} name(s) in code font that the repository does not "
            "define. Rename, delete, or add to ALLOWED if illustrative.",
            file=sys.stderr,
        )
        return 1
    print(f"Every name in code font across {len(pages)} pages exists in the code.")
    if KNOWN_DRIFT:
        print(
            f"{len(KNOWN_DRIFT)} name(s) are known drift waiting to be fixed: "
            f"{', '.join(sorted(KNOWN_DRIFT))}."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
