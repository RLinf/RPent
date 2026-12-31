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

"""Writing rules that a script can check on RPent docs, applied by page type.

Each page's type comes from where it lives (``rules/base.md``). These rules
catch the mechanical forms of the mistakes in ``rules/mistakes.md``: internal
code names on user-facing pages, missing simulator sections, unfinished TODOs,
nested tab-sets, legacy ``pyproject.toml`` extra installs, broken repo paths,
redundant ``.. contents::``, code in headings, and English and Chinese phrasing
that the language rules ban. ``docs/check.py`` runs them on added lines.
"""

from __future__ import annotations

import ast
import json
import re
import sys
import unicodedata
from pathlib import Path, PurePosixPath

sys.dont_write_bytecode = True

import check_rst_markup  # noqa: E402
import route  # noqa: E402

TYPE_PREFIXES = (
    ("get_started/", "guide"),
    ("simulators/", "simulator"),
    ("real_world_robots/", "simulator"),
    ("real_world_demos/", "guide"),
    ("guides/", "guide"),
    ("toolkits/", "guide"),
    ("development/", "development"),
    ("leaderboard/", "reference"),
    ("resources/", "other"),
)
SIMULATOR_PAGE = re.compile(
    r"docs/source-(en|zh)/rst_source/simulators/(?!index\.rst|_)[^/]+\.rst"
)
SIMULATOR_REQUIRED = {
    "en": ("Overview", "Tasks", "Observation and Action", "Run a Task", "View Results"),
    "zh": ("概览", "任务", "观测与动作", "运行一个任务", "查看结果"),
}
SIMULATOR_INSTALL = {
    "en": ("Installation", "Installation and Resources"),
    "zh": ("安装", "安装与资源准备"),
}

#: Severity of an internal code name, by page type; other types are not checked.
CODE_NAME_SEVERITY = {"simulator": "major", "guide": "major"}

LITERAL = re.compile(r"``([^`\n]+)``")
SPHINX_API_ROLE = re.compile(
    r":(?:py:)?(?:meth|func|class|mod|attr|obj|data|exc):`([^`\n]+)`"
)
ROLE_TARGET = re.compile(r"<([^>]+)>")
#: A name that reads as code rather than a word or product: CamelCase with an
#: inner capital, or snake_case, at least four characters long.
CODE_LIKE = re.compile(
    r"^(?=.{4,})(?:[A-Za-z0-9]*[a-z][A-Z][A-Za-z0-9]*|[a-z0-9]+(?:_[a-z0-9]+)+)$"
)
FILE_NAME = re.compile(r"\.[A-Za-z]{1,12}$")
DEFINITION = re.compile(r"^\s*(?:class|def)\s+([A-Za-z_]\w*)", re.MULTILINE)
YAML_KEY = re.compile(r"^\s*([A-Za-z_]\w*)\s*:", re.MULTILINE)
UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
MARKUP = re.compile(r"``[^`]*``|:\w+:`[^`]*`|`[^`]*`_{0,2}|\*\*|\|")

TODO_MARKER = re.compile(r"\b(?:TODO|TBD|FIXME)\b")
CONTENTS_DIRECTIVE = re.compile(r"^\s*\.\.\s+contents::")
TAB_SET_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+tab-set::\s*$")
REPO_PATH_LITERAL = re.compile(
    r"``((?:rpent|robots|components|tests)/[A-Za-z0-9_./-]+\.(?:py|yaml|yml|sh|toml|json|rst))``"
)
ILLUSTRATIVE_PATH = re.compile(
    r"(?:myrobot|my_|example_|your_|new_|(?:^|/)demo(?:_|\b)|foo|bar|placeholder|exports/|<|>)"
)
LEGACY_EXTRA_INSTALL = re.compile(
    r"\b(?:uv\s+)?pip\s+install\b[^\n]*?(?:-e\s+)?[\"']?\.\[([^\]]+)\][\"']?"
)
LEGACY_INSTALL_EXEMPT_SUFFIX = "/get_started/installation.rst"


def find_legacy_extra_install(line: str, path: str = "") -> str | None:
    """Return the legacy non-``planner`` pyproject extra in ``line``, if any."""
    if path.endswith(LEGACY_INSTALL_EXEMPT_SUFFIX):
        return None
    match = LEGACY_EXTRA_INSTALL.search(line)
    if not match:
        return None
    extra = match.group(1).strip()
    return None if extra == "planner" else extra


JARGON_RE = re.compile(
    r"(?:冒烟测试|\bsmoke\s+(?:tests?|checks?)\b|采数|(?<![参函多])数采|遥操(?!作))",
    re.IGNORECASE,
)

#: User-facing tool and planner names that appear legitimately in user guides.
USER_FACING_NAMES = frozenset(
    {
        "claude_code",
        "gemini_cli",
        "opencode",
        "move_to",
        "move_to_pose",
        "set_gripper",
        "get_image",
        "get_state",
        "back_project",
        "segment",
        "geometry",
        "world_xyz",
        "wam_act",
        "efe_submit",
        "efe_reset",
        "RPentEfeAgent",
        "history_length",
        "task_progress",
        "skills",
        "finish",
        "terminated",
    }
)

EN_PHRASES = re.compile(
    r"\b(simply|easily|obviously|basically|seamless(?:ly)?|powerful|robust|"
    r"comprehensive|cutting-edge|state-of-the-art|leverag(?:e|es|ed|ing)|crucial|"
    r"pivotal|delve|showcases?|empowers?|it is worth noting|please note|note that|"
    r"in order to|allows you to|enables you to|a wide range of|currently|not just)\b",
    re.IGNORECASE,
)
HAN = r"\u4e00-\u9fff"
ZH_PATTERNS = (
    (re.compile("您"), "address the reader as 你, or omit the subject"),
    (re.compile("[「」]"), "use “” for quotes"),
    (
        re.compile("值得注意的是|需要注意的是"),
        "state the fact, or move it into a note or warning",
    ),
    (re.compile("进行"), "use the verb directly: 进行训练 → 训练"),
    (
        re.compile("当[^，。；：！？]{1,30}时"),
        "drop 当……时 where ……后 or ……时 alone reads naturally",
    ),
    (
        re.compile("(?:不是|并非)[^。！？\n]{1,40}而是"),
        "state directly what it is instead of framing it as 不是……而是……",
    ),
    (
        re.compile(f"(?<=[{HAN}\u3001-\u301f\uff01-\uff5e])[,;:!?](?=\\s|$|[{HAN}])"),
        "use full-width punctuation in a Chinese sentence",
    ),
    (
        re.compile(f"[{HAN}][A-Za-z0-9]|[A-Za-z0-9][{HAN}]"),
        "put a space between Chinese and English or digits",
    ),
)


def page_type(rel: str) -> str | None:
    """The page type of a docs source file, from the section it lives in."""
    match = re.match(r"docs/source-(?:en|zh)/rst_source/(.+\.rst)$", rel)
    if not match:
        return None
    sub = match[1]
    name = sub.rsplit("/", 1)[-1]
    if name == "index.rst" or name.endswith("_index.rst"):
        return "index"
    if sub == "guides/cli.rst":
        return "reference"
    return next(
        (kind for prefix, kind in TYPE_PREFIXES if sub.startswith(prefix)), "other"
    )


def _decorator_is_tool(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id == "tool"
    if isinstance(target, ast.Attribute):
        return target.attr == "tool"
    return False


def _apply_sequence_bindings(
    base: dict[str, ast.List | ast.Tuple], stmts: list[ast.stmt]
) -> dict[str, ast.List | ast.Tuple]:
    """Extend ``base`` with direct name-to-list/tuple assignments in ``stmts``."""
    updated = dict(base)
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    if isinstance(stmt.value, (ast.List, ast.Tuple)):
                        updated[target.id] = stmt.value
                    else:
                        updated.pop(target.id, None)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.value is not None:
                if isinstance(stmt.value, (ast.List, ast.Tuple)):
                    updated[stmt.target.id] = stmt.value
                else:
                    updated.pop(stmt.target.id, None)
    return updated


def _target_names(target: ast.expr) -> set[str]:
    """Return simple variable names bound by a loop target expression."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for elt in target.elts:
            names.update(_target_names(elt))
        return names
    return set()


def _drop_bound_names(
    names: set[str],
    iter_vars: dict[str, frozenset[str]],
    iter_attrs: dict[tuple[str, str], frozenset[str]],
) -> tuple[dict[str, frozenset[str]], dict[tuple[str, str], frozenset[str]]]:
    """Remove shadowed variable names from active loop-binding maps."""
    if not names:
        return iter_vars, iter_attrs
    return (
        {k: v for k, v in iter_vars.items() if k not in names},
        {k: v for k, v in iter_attrs.items() if k[0] not in names},
    )


def _bind_loop(
    target: ast.expr,
    iter_expr: ast.expr,
    seq_bindings: dict[str, ast.List | ast.Tuple],
    iter_vars: dict[str, frozenset[str]],
    iter_attrs: dict[tuple[str, str], frozenset[str]],
) -> tuple[dict[str, frozenset[str]], dict[tuple[str, str], frozenset[str]]]:
    """Resolve string literal loop bindings from a tuple/list sequence."""
    new_vars, new_attrs = _drop_bound_names(
        _target_names(target), iter_vars, iter_attrs
    )
    seq: ast.List | ast.Tuple | None = None
    if isinstance(iter_expr, (ast.List, ast.Tuple)):
        seq = iter_expr
    elif isinstance(iter_expr, ast.Name):
        seq = seq_bindings.get(iter_expr.id)
    if seq is None:
        return new_vars, new_attrs

    if isinstance(target, ast.Name):
        collected_attrs: dict[tuple[str, str], set[str]] = {}
        for elt in seq.elts:
            if not isinstance(elt, ast.Call):
                continue
            for kw in elt.keywords:
                if (
                    kw.arg is not None
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    collected_attrs.setdefault((target.id, kw.arg), set()).add(
                        kw.value.value
                    )
        for key, vals in collected_attrs.items():
            new_attrs[key] = frozenset(vals)
    elif isinstance(target, (ast.Tuple, ast.List)):
        collected_vars: dict[str, set[str]] = {}
        for elt in seq.elts:
            if not isinstance(elt, (ast.Tuple, ast.List)) or len(elt.elts) != len(
                target.elts
            ):
                continue
            for tgt_elt, val_elt in zip(target.elts, elt.elts):
                if (
                    isinstance(tgt_elt, ast.Name)
                    and isinstance(val_elt, ast.Constant)
                    and isinstance(val_elt.value, str)
                ):
                    collected_vars.setdefault(tgt_elt.id, set()).add(val_elt.value)
        for var_name, vals in collected_vars.items():
            new_vars[var_name] = frozenset(vals)
    return new_vars, new_attrs


def _resolve_tool_name_expr(
    expr: ast.expr,
    iter_vars: dict[str, frozenset[str]],
    iter_attrs: dict[tuple[str, str], frozenset[str]],
    *,
    allow_bare_symbol: bool = False,
) -> set[str]:
    """Resolve string tool names from a literal, loop variable, or ``var.attr``."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return {expr.value}
    if isinstance(expr, ast.Name):
        if expr.id in iter_vars:
            return set(iter_vars[expr.id])
        return {expr.id} if allow_bare_symbol else set()
    if isinstance(expr, ast.Attribute):
        if isinstance(expr.value, ast.Name):
            bound = iter_attrs.get((expr.value.id, expr.attr))
            if bound:
                return set(bound)
        return {expr.attr} if allow_bare_symbol else set()
    return set()


def _callee_tail(expr: ast.expr) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ""


def _tool_call_names(
    node: ast.Call,
    iter_vars: dict[str, frozenset[str]],
    iter_attrs: dict[tuple[str, str], frozenset[str]],
) -> set[str]:
    """Return tool names declared by a ``Tool``, ``ToolSpec``, or ``ActionModelProvider`` call."""
    callee = _callee_tail(node.func)
    if callee == "ActionModelProvider":
        found: set[str] = set()
        for kw in node.keywords:
            if kw.arg == "tool_name":
                found.update(_resolve_tool_name_expr(kw.value, iter_vars, iter_attrs))
        return found

    is_tool_spec_factory = (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_args_schema"
        and _callee_tail(node.func.value) == "ToolSpec"
    )
    if callee not in {"Tool", "ToolSpec"} and not is_tool_spec_factory:
        return set()

    for kw in node.keywords:
        if kw.arg == "name":
            return _resolve_tool_name_expr(kw.value, iter_vars, iter_attrs)
    if node.args:
        return _resolve_tool_name_expr(
            node.args[0], iter_vars, iter_attrs, allow_bare_symbol=True
        )
    return set()


def _function_param_names(args: ast.arguments) -> set[str]:
    """Return parameter names declared on a function signature."""
    names = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _extract_python_code_and_tool_names(
    source: str, filename: str
) -> tuple[set[str], set[str]]:
    """Extract ``(defined_names, tool_names)`` from one Python file in a single AST pass."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return set(DEFINITION.findall(source)), set()
    defined: set[str] = set()
    tools: set[str] = set()

    def _visit(
        node: ast.AST,
        seq_bindings: dict[str, ast.List | ast.Tuple],
        iter_vars: dict[str, frozenset[str]],
        iter_attrs: dict[tuple[str, str], frozenset[str]],
    ) -> None:
        if isinstance(node, ast.ClassDef):
            defined.add(node.name)
            for child in ast.iter_child_nodes(node):
                _visit(child, seq_bindings, iter_vars, iter_attrs)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not any(_is_property_decorator(dec) for dec in node.decorator_list):
                defined.add(node.name)
            for dec in node.decorator_list:
                if _decorator_is_tool(dec):
                    explicit: str | None = None
                    if isinstance(dec, ast.Call):
                        for kw in dec.keywords:
                            if (
                                kw.arg == "name"
                                and isinstance(kw.value, ast.Constant)
                                and isinstance(kw.value.value, str)
                            ):
                                explicit = kw.value.value
                    tools.add(explicit or node.name)
                _visit(dec, seq_bindings, iter_vars, iter_attrs)
            _visit(node.args, seq_bindings, iter_vars, iter_attrs)
            if node.returns is not None:
                _visit(node.returns, seq_bindings, iter_vars, iter_attrs)
            func_seq = _apply_sequence_bindings(seq_bindings, node.body)
            func_vars, func_attrs = _drop_bound_names(
                _function_param_names(node.args), iter_vars, iter_attrs
            )
            for stmt in node.body:
                _visit(stmt, func_seq, func_vars, func_attrs)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            _visit(node.target, seq_bindings, iter_vars, iter_attrs)
            _visit(node.iter, seq_bindings, iter_vars, iter_attrs)
            body_vars, body_attrs = _bind_loop(
                node.target, node.iter, seq_bindings, iter_vars, iter_attrs
            )
            for stmt in node.body:
                _visit(stmt, seq_bindings, body_vars, body_attrs)
            for stmt in node.orelse:
                _visit(stmt, seq_bindings, iter_vars, iter_attrs)
            return
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            comp_vars, comp_attrs = iter_vars, iter_attrs
            for gen in node.generators:
                _visit(gen.iter, seq_bindings, comp_vars, comp_attrs)
                comp_vars, comp_attrs = _bind_loop(
                    gen.target, gen.iter, seq_bindings, comp_vars, comp_attrs
                )
                for if_clause in gen.ifs:
                    _visit(if_clause, seq_bindings, comp_vars, comp_attrs)
            if isinstance(node, ast.DictComp):
                _visit(node.key, seq_bindings, comp_vars, comp_attrs)
                _visit(node.value, seq_bindings, comp_vars, comp_attrs)
            else:
                _visit(node.elt, seq_bindings, comp_vars, comp_attrs)
            return
        if isinstance(node, ast.Call):
            tools.update(_tool_call_names(node, iter_vars, iter_attrs))
        for child in ast.iter_child_nodes(node):
            _visit(child, seq_bindings, iter_vars, iter_attrs)

    module_seq = _apply_sequence_bindings({}, tree.body)
    for stmt in tree.body:
        _visit(stmt, module_seq, {}, {})
    return defined, tools


def _tool_names(root: Path) -> set[str]:
    """Registered user-facing tool names declared with ``@tool``, ``Tool``, ``ToolSpec``, or ``ActionModelProvider``."""
    tools: set[str] = set()
    for folder in ("rpent", "robots", "components"):
        target = root / folder
        if not target.is_dir():
            continue
        for path in target.rglob("*.py"):
            _, file_tools = _extract_python_code_and_tool_names(
                path.read_text(encoding="utf-8", errors="ignore"), str(path)
            )
            tools.update(file_tools)
    return tools


def _json_keys(obj: object) -> set[str]:
    """Recursively collect string object keys from parsed JSON data."""
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                keys.add(k)
            keys.update(_json_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_json_keys(item))
    return keys


def _is_property_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Name):
        return dec.id in {"property", "cached_property"}
    if isinstance(dec, ast.Attribute):
        return dec.attr in {"property", "cached_property"}
    return False


def _defined_code_names(source: str, filename: str) -> set[str]:
    """Extract class and function names, excluding ``@property`` attribute accessors."""
    defined, _ = _extract_python_code_and_tool_names(source, filename)
    return defined


def code_names(root: Path) -> frozenset[str]:
    """Classes and functions under ``rpent/``, ``robots/``, ``components/``, minus config/user names."""
    defined: set[str] = set()
    tools: set[str] = set()
    keys: set[str] = set()
    for folder in ("rpent", "robots", "components"):
        target = root / folder
        if not target.is_dir():
            continue
        for path in target.rglob("*.py"):
            file_defined, file_tools = _extract_python_code_and_tool_names(
                path.read_text(encoding="utf-8", errors="ignore"), str(path)
            )
            defined.update(file_defined)
            tools.update(file_tools)
        for pattern in ("*.yaml", "*.yml"):
            for path in target.rglob(pattern):
                keys.update(
                    YAML_KEY.findall(path.read_text(encoding="utf-8", errors="ignore"))
                )
        for path in target.rglob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            except json.JSONDecodeError:
                continue
            keys.update(_json_keys(data))
    allowed = keys | USER_FACING_NAMES | tools
    return frozenset(n for n in defined - allowed if CODE_LIKE.match(n))


def headings(non_verbatim: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """``(line, title)`` of every section title outside verbatim blocks and comments."""
    found = []
    for (num1, title), (num2, under) in zip(non_verbatim, non_verbatim[1:]):
        if num2 != num1 + 1:
            continue
        text = title.strip()
        if (
            text
            and not text.startswith("..")
            and UNDERLINE.match(under)
            and len(under.strip()) >= len(text) // 2
        ):
            found.append((num1, text))
    return found


_CMD_BLOCK_RE = re.compile(
    r"^\s*\.\.\s+code-block::\s*(?:bash|sh|shell|console|zsh)?\s*$"
)
_REPO_PATH_RE = re.compile(r"\b(?:rpent|robots|components)/[A-Za-z0-9_./-]+")


def _command_block_paths(source: str) -> tuple[set[str], set[str]]:
    """Return ``(exact_paths, directories)`` referenced in shell command blocks."""
    exact: set[str] = set()
    dirs: set[str] = set()
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        if not _CMD_BLOCK_RE.match(lines[i]):
            i += 1
            continue
        header_indent = len(lines[i]) - len(lines[i].lstrip(" "))
        i += 1
        while i < len(lines):
            line = lines[i]
            stripped = line.lstrip(" ")
            if stripped and (len(line) - len(stripped)) <= header_indent:
                break
            if stripped.startswith(":"):
                i += 1
                continue
            for match in _REPO_PATH_RE.findall(line):
                cleaned = match.rstrip(".,;:)'\"")
                exact.add(cleaned)
                dirs.add(cleaned.rstrip("/"))
                parent = PurePosixPath(cleaned).parent.as_posix()
                if parent != ".":
                    dirs.add(parent)
            i += 1
    return exact, dirs


def prose_rows(source: str) -> list[tuple[int, str]]:
    """Every prose line with its 1-based line number, skipping verbatim blocks."""
    rows = []
    for block in check_rst_markup.prose_blocks(source):
        rows += list(zip(block.lines, block.text.split("\n")))
    return rows


def _cjk_equiv_len(text: str) -> float:
    return sum(
        1.0 if unicodedata.east_asian_width(ch) in ("W", "F") else 0.5 for ch in text
    )


def _check_nested_tabsets(non_verbatim: list[tuple[int, str]]) -> list[int]:
    """Return 1-based line numbers of nested ``.. tab-set::`` directives."""
    nested: list[int] = []
    active_indents: list[int] = []
    for number, line in non_verbatim:
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip(" "))
        while active_indents and indent <= active_indents[-1]:
            active_indents.pop()
        if TAB_SET_DIRECTIVE.match(line):
            if active_indents:
                nested.append(number)
            active_indents.append(indent)
    return nested


def check_page(
    path: Path,
    rel: str,
    names: frozenset[str],
    new: bool,
    root: Path | None = None,
) -> list[route.Finding]:
    """The writing rules for one page, given its type and whether it is new."""
    kind = page_type(rel)
    lang = "zh" if rel.startswith("docs/source-zh/") else "en"
    source = path.read_text(encoding="utf-8")
    non_verbatim = check_rst_markup.non_verbatim_lines(source)
    non_comment = check_rst_markup.non_comment_lines(source)
    blocks = check_rst_markup.prose_blocks(source)
    rows = prose_rows(source)
    findings: list[route.Finding] = []

    def add(severity: str, line: int | None, rule: str, message: str) -> None:
        findings.append(route.Finding(severity, rel, line, rule, message))

    for number in _check_nested_tabsets(non_verbatim):
        add(
            "major",
            number,
            "docs/nested-tabset",
            "nested .. tab-set:: directive creates stacked tab bars; flatten into one tab-set",
        )

    for number, line in non_verbatim:
        if CONTENTS_DIRECTIVE.match(line):
            add(
                "major",
                number,
                "docs/heading-consistency",
                "redundant .. contents:: directive; the theme already renders the page TOC",
            )
        if TODO_MARKER.search(line):
            add(
                "major",
                number,
                "docs/no-todo",
                "unfinished TODO/TBD/FIXME marker in published docs",
            )

    for number, line in non_comment:
        extra_val = find_legacy_extra_install(line, rel)
        if extra_val is not None:
            add(
                "major",
                number,
                "docs/legacy-install",
                f"legacy pyproject extra install '.[{extra_val}]'; use "
                "'rpent install --robot <name>' (or --sim/--model/--tool/--infra) instead",
            )

    if root is not None and (root / "rpent").is_dir():
        for number, text in rows:
            for match in REPO_PATH_LITERAL.finditer(text):
                cand = match.group(1)
                if ILLUSTRATIVE_PATH.search(cand):
                    continue
                if not (root / cand).exists():
                    add(
                        "major",
                        number,
                        "docs/path-exists",
                        f"cited repository path ``{cand}`` does not exist on disk",
                    )

    if kind in CODE_NAME_SEVERITY:
        cmd_paths, cmd_dirs = _command_block_paths(source)
        for number, text in rows:
            for token in LITERAL.findall(text):
                token = token.strip().removesuffix("()")
                in_cmd_context = token in cmd_paths or (
                    not token.endswith(".py")
                    and (
                        token.rstrip("/") in cmd_dirs
                        or PurePosixPath(token).parent.as_posix() in cmd_dirs
                    )
                )
                internal = (
                    token.startswith(("rpent/", "robots/", "components/"))
                    and ":" not in token
                    and not token.endswith((".yaml", ".yml", ".json"))
                    and not in_cmd_context
                ) or (
                    "/" not in token
                    and not FILE_NAME.search(token)
                    and any(part in names for part in token.split("."))
                )
                if internal:
                    add(
                        CODE_NAME_SEVERITY[kind],
                        number,
                        "docs/code-name",
                        f"``{token}`` is RPent internal code that a reader never "
                        "touches on this page; describe the CLI or user-visible behavior instead",
                    )
            for raw_role in SPHINX_API_ROLE.findall(text):
                match = ROLE_TARGET.search(raw_role)
                target = (
                    (match[1] if match else raw_role)
                    .strip()
                    .lstrip("~")
                    .removesuffix("()")
                )
                if target.startswith(("rpent.", "robots.", "components.")) or any(
                    part in names for part in target.split(".")
                ):
                    add(
                        CODE_NAME_SEVERITY[kind],
                        number,
                        "docs/code-name",
                        f"Sphinx API role targeting ``{target}`` exposes RPent internal "
                        "code on this page; describe the CLI or user-visible behavior instead",
                    )

    if kind not in ("reference", "development"):
        for number, title in headings(non_verbatim):
            if "``" in title:
                add(
                    "minor",
                    number,
                    "docs/heading",
                    "name the task or idea, not a code identifier",
                )
            if lang == "en" and len(title) > 64:
                add(
                    "minor",
                    number,
                    "docs/heading-length",
                    f"heading is {len(title)} chars (> 64); shorten for sidebar readability",
                )
            elif lang == "zh" and _cjk_equiv_len(title) > 26:
                add(
                    "minor",
                    number,
                    "docs/heading-length",
                    "中文标题偏长（> 26 个汉字宽）；请精简以便侧边栏扫描",
                )

    if new and SIMULATOR_PAGE.match(rel):
        titles = {title for _, title in headings(non_verbatim)}
        missing = [s for s in SIMULATOR_REQUIRED[lang] if s not in titles]
        if not any(opt in titles for opt in SIMULATOR_INSTALL[lang]):
            missing.append(" / ".join(SIMULATOR_INSTALL[lang]))
        if missing:
            add(
                "major",
                None,
                "docs/structure",
                f"a simulator guide needs the sections: {', '.join(missing)}",
            )

    if kind in ("simulator", "guide"):
        for block in blocks:
            first_line = block.text.lstrip()
            if first_line.startswith(("* -", "-", "*", "+", ":", "|", "=")):
                continue
            plain_para = MARKUP.sub(" ", block.text).strip()
            if lang == "en" and len(plain_para.split()) > 140:
                add(
                    "minor",
                    block.lines[0],
                    "docs/long-paragraph",
                    f"paragraph has {len(plain_para.split())} words (> 140); split or trim for scanning",
                )
            elif lang == "zh" and len(re.sub(r"\s+", "", plain_para)) > 300:
                add(
                    "minor",
                    block.lines[0],
                    "docs/long-paragraph",
                    "段落超过 300 字；请拆分或精简以便阅读",
                )

    for number, text in rows:
        if JARGON_RE.search(text):
            add(
                "minor",
                number,
                "docs/jargon",
                "avoid testing jargon or informal shorthand (smoke test/冒烟测试/采数/遥操); "
                "describe the concrete check or action directly",
            )
        if lang == "en":
            for match in EN_PHRASES.finditer(text):
                add(
                    "minor",
                    number,
                    "docs/en-style",
                    f"cut or replace {match[0]!r} (rules/english.md)",
                )
        else:
            plain = MARKUP.sub(" ", text)
            for pattern, advice in ZH_PATTERNS:
                if pattern.search(plain):
                    add(
                        "minor",
                        number,
                        "docs/zh-style",
                        f"{advice} (rules/chinese.md)",
                    )
    return findings
