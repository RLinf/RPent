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

"""AST-whitelisted, instrumented in-process Python cell executor."""

from __future__ import annotations

import ast
import json
import math
import re
import threading
from collections.abc import Callable
from typing import Any

MAX_SOURCE_BYTES = 64 * 1024
MAX_AST_NODES = 4000
MAX_AST_DEPTH = 32
MAX_PAREN_DEPTH = 64
MAX_STEPS = 100_000
MAX_SEQ_LEN = 65_536
MAX_INT_BITS = 4096
MAX_CALL_DEPTH = 64
MAX_FORMAT_WIDTH = 64
MAX_SLEEP_S = 5.0
MAX_OUTPUT_BYTES = 24 * 1024
MAX_MEMO_BYTES = 64 * 1024

_SAFE_FORMAT_SPEC_RE = re.compile(r"^[<>=^]?([0-9]{0,2})(?:\.[0-9]{1,2})?[fdeEgGs%]?$")

SAFE_EXCEPTION_TYPES: dict[str, type[Exception]] = {
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
    "RuntimeError": RuntimeError,
    "AssertionError": AssertionError,
    "LookupError": LookupError,
    "ArithmeticError": ArithmeticError,
}
SAFE_EXCEPTION_NAMES = frozenset(SAFE_EXCEPTION_TYPES)

SAFE_MATH_ATTRS = frozenset(
    {
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "ceil",
        "copysign",
        "cos",
        "cosh",
        "degrees",
        "dist",
        "e",
        "erf",
        "erfc",
        "exp",
        "expm1",
        "fabs",
        "floor",
        "fmod",
        "frexp",
        "fsum",
        "hypot",
        "inf",
        "isclose",
        "isfinite",
        "isinf",
        "isnan",
        "lcm",
        "ldexp",
        "log",
        "log10",
        "log1p",
        "log2",
        "modf",
        "nan",
        "pi",
        "pow",
        "radians",
        "remainder",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "tau",
        "trunc",
        "gcd",
    }
)
_FORBIDDEN_MATH_ATTRS = frozenset({"factorial", "comb", "perm", "prod"})

_SAFE_ISINSTANCE_TYPES = (bool, int, float, str, list, dict, tuple, set)


class CellPolicyError(BaseException):
    """Raised when cell code violates static or runtime sandbox policy."""


class CellResourceError(BaseException):
    """Raised when cell code exceeds step, depth, integer, or sequence budgets."""


class _CellTerminated(BaseException):
    """Internal signal raised when a terminal robot call ends the cell."""


class _CellAborted(BaseException):
    """Internal signal raised when cancellation or timeout interrupts the cell."""


class _CellCallLimit(BaseException):
    """Internal signal raised when dispatch exhausts the primitive call budget."""


def json_value(value: Any) -> Any:
    """Convert numpy scalars/arrays to JSON-serializable primitives lazily."""
    if type(value).__module__.split(".", 1)[0] == "numpy":
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    raise TypeError(f"Tool arguments cannot serialize {type(value).__name__}")


def validate_memo(value: Any) -> dict[str, Any]:
    """Validate and normalize a JSON-serializable memo dictionary."""
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise TypeError("memo must be a dict with string keys")
    encoded = json.dumps(value, allow_nan=False, default=json_value).encode("utf-8")
    if len(encoded) > MAX_MEMO_BYTES:
        raise ValueError(f"memo exceeds the {MAX_MEMO_BYTES} byte limit")
    return json.loads(encoded)


class CellOutput:
    """Thread-safe bounded text buffer for cell ``print`` output."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._parts: list[str] = []
        self._remaining = MAX_OUTPUT_BYTES
        self._truncated = False

    def write(self, text: str) -> int:
        encoded = text.encode("utf-8", errors="replace")
        with self._lock:
            if len(encoded) > self._remaining:
                self._truncated = True
            if self._remaining:
                self._parts.append(
                    encoded[: self._remaining].decode("utf-8", errors="ignore")
                )
                self._remaining -= min(self._remaining, len(encoded))
        return len(text)

    def getvalue(self) -> str:
        with self._lock:
            return "".join(self._parts) + (
                "\n[output truncated]" if self._truncated else ""
            )


class _RobotProxy:
    """In-process proxy exposing registered robot tools on ``robo``."""

    def __init__(
        self,
        tools: frozenset[str],
        invoke: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._tools = tools
        self._invoke = invoke

    def lookup(self, name: str) -> Callable[..., dict[str, Any]]:
        if name not in self._tools or name.startswith("_"):
            raise AttributeError(f"No Python robot tool {name!r}")

        def call(**arguments: Any) -> dict[str, Any]:
            return self._invoke(name, arguments)

        return call


def _check_nesting_depth(code: str) -> None:
    """Reject deeply nested brackets/parens before CPython's recursive parser runs."""
    depth = 0
    quote: str | None = None
    triple = False
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if triple:
                if code[i : i + 3] == quote * 3:
                    quote = None
                    triple = False
                    i += 3
                    continue
            elif ch == quote or ch == "\n":
                quote = None
            i += 1
            continue
        if ch == "#":
            nl = code.find("\n", i)
            if nl == -1:
                break
            i = nl + 1
            continue
        if ch in ("'", '"'):
            if code[i : i + 3] == ch * 3:
                quote = ch
                triple = True
                i += 3
            else:
                quote = ch
                triple = False
                i += 1
            continue
        if ch in "([{":
            depth += 1
            if depth > MAX_PAREN_DEPTH:
                raise CellPolicyError(
                    f"Expression nesting exceeds the {MAX_PAREN_DEPTH} level limit"
                )
        elif ch in ")]}":
            depth = max(0, depth - 1)
        i += 1


_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Return,
    ast.FunctionDef,
    ast.Assert,
    ast.Raise,
    ast.Delete,
    ast.Try,
    ast.ExceptHandler,
    ast.Import,
    ast.ImportFrom,
    ast.Lambda,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.IfExp,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Subscript,
    ast.Slice,
    ast.Starred,
    ast.Name,
    ast.Attribute,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.keyword,
    ast.alias,
    ast.arguments,
    ast.arg,
    ast.Load,
    ast.Store,
    ast.Del,
    ast.And,
    ast.Or,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
    ast.Invert,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)


def _validate_identifier(name: str, *, allow_throwaway: bool = False) -> None:
    if name.startswith("__rpent_"):
        raise CellPolicyError(f"Identifier {name!r} is reserved")
    if name.startswith("_"):
        if allow_throwaway and name == "_":
            return
        raise CellPolicyError(f"Private identifier {name!r} is forbidden")


def _extract_static_format_spec(spec: ast.AST | None) -> str:
    if spec is None:
        return ""
    if not isinstance(spec, ast.JoinedStr):
        raise CellPolicyError("Dynamic format specs are forbidden")
    parts: list[str] = []
    for item in spec.values:
        if not isinstance(item, ast.Constant) or not isinstance(item.value, str):
            raise CellPolicyError("Dynamic format specs are forbidden")
        parts.append(item.value)
    joined = "".join(parts)
    match = _SAFE_FORMAT_SPEC_RE.fullmatch(joined)
    if match is None:
        raise CellPolicyError(f"Unsupported format spec {joined!r}")
    width_str = match.group(1)
    if width_str and int(width_str) > MAX_FORMAT_WIDTH:
        raise CellPolicyError(
            f"Format width {width_str} exceeds the {MAX_FORMAT_WIDTH} char limit"
        )
    return joined


def _validate_ast(tree: ast.Module) -> None:
    node_count = 0

    def visit(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise CellPolicyError(
                f"AST node count exceeds the {MAX_AST_NODES} node limit"
            )
        if depth > MAX_AST_DEPTH:
            raise CellPolicyError(f"AST depth exceeds the {MAX_AST_DEPTH} level limit")
        if not isinstance(node, _ALLOWED_NODES):
            raise CellPolicyError(
                f"Syntax {type(node).__name__} is not allowed in code-policy cells"
            )

        if isinstance(node, ast.Constant):
            if type(node.value) is int and node.value.bit_length() > MAX_INT_BITS:
                raise CellPolicyError(
                    f"Integer literal exceeds the {MAX_INT_BITS}-bit limit"
                )
            if (
                isinstance(node.value, (str, bytes))
                and len(node.value) > MAX_SEQ_LEN
            ):
                raise CellPolicyError(
                    f"Literal exceeds the {MAX_SEQ_LEN} element limit"
                )
        elif isinstance(node, ast.Name):
            _validate_identifier(
                node.id, allow_throwaway=isinstance(node.ctx, ast.Store)
            )
        elif isinstance(node, ast.Attribute):
            if not isinstance(node.ctx, ast.Load):
                raise CellPolicyError("Attribute assignment and deletion are forbidden")
            _validate_identifier(node.attr)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if not isinstance(target, (ast.Subscript, ast.Name)):
                    raise CellPolicyError("Only variables and subscripts can be deleted")
        elif isinstance(node, ast.FunctionDef):
            _validate_identifier(node.name)
            if node.decorator_list:
                raise CellPolicyError("Function decorators are not allowed")
        elif isinstance(node, ast.arg):
            _validate_identifier(node.arg, allow_throwaway=True)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name != "math":
                    raise CellPolicyError(
                        f"Import {alias.name!r} is forbidden; only 'math' may be imported"
                    )
                if alias.asname is not None:
                    _validate_identifier(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module != "math":
                raise CellPolicyError(
                    f"Import from {node.module!r} is forbidden; only 'from math import ...' is allowed"
                )
            for alias in node.names:
                if alias.name == "*":
                    raise CellPolicyError("Wildcard imports are forbidden")
                _validate_identifier(alias.name)
                if alias.asname is not None:
                    _validate_identifier(alias.asname)
        elif isinstance(node, ast.Try):
            if node.finalbody:
                raise CellPolicyError("'finally' blocks are not allowed")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                raise CellPolicyError(
                    "Bare 'except:' is forbidden; catch a specific exception type"
                )
            if node.name is not None:
                _validate_identifier(node.name, allow_throwaway=True)
            if isinstance(node.type, ast.Name):
                names = [node.type.id]
            elif isinstance(node.type, ast.Tuple) and all(
                isinstance(el, ast.Name) for el in node.type.elts
            ):
                names = [el.id for el in node.type.elts if isinstance(el, ast.Name)]
            else:
                raise CellPolicyError(
                    "Exception handler must name allowed exception classes"
                )
            for exc_name in names:
                if exc_name.startswith("_") or exc_name not in SAFE_EXCEPTION_NAMES:
                    raise CellPolicyError(
                        f"Exception type {exc_name!r} cannot be caught; allowed: {', '.join(sorted(SAFE_EXCEPTION_NAMES))}"
                    )
        elif isinstance(node, ast.FormattedValue):
            _extract_static_format_spec(node.format_spec)

        for child in ast.iter_child_nodes(node):
            visit(child, depth + 1)

    visit(tree, 0)


_GUARDED_BINOPS: dict[type[ast.operator], str] = {
    ast.Pow: "__rpent_pow__",
    ast.Mult: "__rpent_mul__",
    ast.LShift: "__rpent_lshift__",
    ast.Add: "__rpent_add__",
    ast.BitOr: "__rpent_bitor__",
    ast.BitAnd: "__rpent_bitand__",
    ast.BitXor: "__rpent_bitxor__",
    ast.Sub: "__rpent_sub__",
}


def _call_helper(name: str, *args: ast.expr) -> ast.Call:
    return ast.Call(
        func=ast.Name(id=name, ctx=ast.Load()),
        args=list(args),
        keywords=[],
    )


def _step_expr() -> ast.Call:
    return _call_helper("__rpent_step__")


def _step_stmt() -> ast.Expr:
    return ast.Expr(value=_step_expr())


class _CellTransformer(ast.NodeTransformer):
    """Instrument validated AST with step checks, safe ops, and attribute guards."""

    def visit_Import(self, node: ast.Import) -> list[ast.stmt]:
        stmts: list[ast.stmt] = []
        for alias in node.names:
            target = alias.asname or alias.name
            stmts.append(
                ast.Assign(
                    targets=[ast.Name(id=target, ctx=ast.Store())],
                    value=ast.Name(id="__rpent_math__", ctx=ast.Load()),
                )
            )
        return stmts

    def visit_ImportFrom(self, node: ast.ImportFrom) -> list[ast.stmt]:
        stmts: list[ast.stmt] = []
        for alias in node.names:
            target = alias.asname or alias.name
            stmts.append(
                ast.Assign(
                    targets=[ast.Name(id=target, ctx=ast.Store())],
                    value=_call_helper(
                        "__rpent_getattr__",
                        ast.Name(id="__rpent_math__", ctx=ast.Load()),
                        ast.Constant(value=alias.name),
                    ),
                )
            )
        return stmts

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        obj = self.visit(node.value)
        return _call_helper("__rpent_getattr__", obj, ast.Constant(value=node.attr))

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body = [_step_stmt(), *node.body]
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body = [_step_stmt(), *node.body]
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = [
            ast.Try(
                body=[
                    ast.Expr(value=_call_helper("__rpent_enter__")),
                    _step_stmt(),
                    *node.body,
                ],
                handlers=[],
                orelse=[],
                finalbody=[ast.Expr(value=_call_helper("__rpent_exit__"))],
            )
        ]
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        self.generic_visit(node)
        return _call_helper("__rpent_lambda_wrap__", node)

    def _instrument_comprehension(self, generators: list[ast.comprehension]) -> None:
        step_guard = ast.BoolOp(
            op=ast.Or(),
            values=[_step_expr(), ast.Constant(value=True)],
        )
        for gen in generators:
            gen.ifs = [step_guard, *gen.ifs]

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        self.generic_visit(node)
        self._instrument_comprehension(node.generators)
        return node

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        self.generic_visit(node)
        self._instrument_comprehension(node.generators)
        return node

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        self.generic_visit(node)
        self._instrument_comprehension(node.generators)
        return node

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        self.generic_visit(node)
        self._instrument_comprehension(node.generators)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        return ast.Subscript(
            value=ast.Tuple(elts=[_step_expr(), node], ctx=ast.Load()),
            slice=ast.Constant(value=1),
            ctx=ast.Load(),
        )

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        helper = _GUARDED_BINOPS.get(type(node.op))
        if helper is None:
            return node
        return _call_helper(helper, node.left, node.right)

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        helper = _GUARDED_BINOPS.get(type(node.op))
        if helper is None:
            return node
        if isinstance(node.target, ast.Name):
            return ast.Assign(
                targets=[node.target],
                value=_call_helper(
                    helper,
                    ast.Name(id=node.target.id, ctx=ast.Load()),
                    node.value,
                ),
            )
        if isinstance(node.target, ast.Subscript):
            slc = node.target.slice
            if isinstance(slc, ast.Slice):
                slc_expr: ast.expr = _call_helper(
                    "__rpent_slice__",
                    slc.lower if slc.lower is not None else ast.Constant(value=None),
                    slc.upper if slc.upper is not None else ast.Constant(value=None),
                    slc.step if slc.step is not None else ast.Constant(value=None),
                )
            else:
                slc_expr = slc
            return ast.Expr(
                value=_call_helper(
                    "__rpent_aug_sub__",
                    node.target.value,
                    slc_expr,
                    ast.Constant(value=helper),
                    node.value,
                )
            )
        raise CellPolicyError("Unsupported augmented assignment target")

    def visit_FormattedValue(self, node: ast.FormattedValue) -> ast.AST:
        spec = _extract_static_format_spec(node.format_spec)
        value = self.visit(node.value)
        return ast.FormattedValue(
            value=_call_helper(
                "__rpent_fmt__",
                value,
                ast.Constant(value=node.conversion),
                ast.Constant(value=spec),
            ),
            conversion=-1,
            format_spec=None,
        )

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
        self.generic_visit(node)
        return _call_helper("__rpent_fstr__", node)


def compile_cell(code: str, filename: str) -> Any:
    """Validate and instrument ``code``, returning a compiled code object."""
    if not isinstance(code, str) or len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("Python source must be a string no larger than 64 KiB")
    _check_nesting_depth(code)
    try:
        tree = ast.parse(code, filename=filename, mode="exec")
    except (RecursionError, MemoryError) as exc:
        raise CellPolicyError(f"Code could not be parsed safely: {exc}") from exc
    _validate_ast(tree)
    transformed = _CellTransformer().visit(tree)
    ast.fix_missing_locations(transformed)
    try:
        return compile(transformed, filename, "exec")
    except (RecursionError, MemoryError) as exc:
        raise CellPolicyError(f"Code could not be compiled safely: {exc}") from exc


def _check_int_bits(value: int) -> int:
    if value.bit_length() > MAX_INT_BITS:
        raise CellResourceError(f"Integer exceeds the {MAX_INT_BITS}-bit limit")
    return value


def _check_seq_len(seq: Any) -> Any:
    if len(seq) > MAX_SEQ_LEN:
        raise CellResourceError(f"Container exceeds the {MAX_SEQ_LEN} element limit")
    return seq


def _safe_pow(a: Any, b: Any) -> Any:
    if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool):
        if b < 0:
            return a**b
        if b > MAX_INT_BITS or (a not in (-1, 0, 1) and a.bit_length() * b > MAX_INT_BITS):
            raise CellResourceError(f"Power result exceeds the {MAX_INT_BITS}-bit limit")
    return a**b


def _safe_mul(a: Any, b: Any) -> Any:
    if isinstance(a, (str, bytes, list, tuple)) and isinstance(b, int):
        if b > 0 and len(a) * b > MAX_SEQ_LEN:
            raise CellResourceError(f"Sequence exceeds the {MAX_SEQ_LEN} element limit")
    elif isinstance(b, (str, bytes, list, tuple)) and isinstance(a, int):
        if a > 0 and len(b) * a > MAX_SEQ_LEN:
            raise CellResourceError(f"Sequence exceeds the {MAX_SEQ_LEN} element limit")
    res = a * b
    if type(res) is int:
        _check_int_bits(res)
    return res


def _safe_lshift(a: Any, b: Any) -> Any:
    if isinstance(a, int) and isinstance(b, int):
        if b < 0:
            raise ValueError("negative shift count")
        if b > MAX_INT_BITS or (a != 0 and a.bit_length() + b > MAX_INT_BITS):
            raise CellResourceError(f"Shift result exceeds the {MAX_INT_BITS}-bit limit")
    return a << b


def _safe_add(a: Any, b: Any) -> Any:
    if isinstance(a, (str, bytes, list, tuple)) and isinstance(
        b, (str, bytes, list, tuple)
    ):
        if len(a) + len(b) > MAX_SEQ_LEN:
            raise CellResourceError(f"Sequence exceeds the {MAX_SEQ_LEN} element limit")
    elif isinstance(a, int) and isinstance(b, int):
        if max(a.bit_length(), b.bit_length()) + 1 > MAX_INT_BITS:
            _check_int_bits(a)
            _check_int_bits(b)
            res = a + b
            return _check_int_bits(res)
    res = a + b
    if type(res) is int:
        _check_int_bits(res)
    return res


def _guarded_set_dict_op(op: Callable[[Any, Any], Any], a: Any, b: Any) -> Any:
    res = op(a, b)
    if isinstance(res, (dict, set)):
        _check_seq_len(res)
    return res


def _safe_bitor(a: Any, b: Any) -> Any:
    return _guarded_set_dict_op(lambda x, y: x | y, a, b)


def _safe_bitand(a: Any, b: Any) -> Any:
    return _guarded_set_dict_op(lambda x, y: x & y, a, b)


def _safe_bitxor(a: Any, b: Any) -> Any:
    return _guarded_set_dict_op(lambda x, y: x ^ y, a, b)


def _safe_sub(a: Any, b: Any) -> Any:
    return _guarded_set_dict_op(lambda x, y: x - y, a, b)


_AUG_OPS: dict[str, Callable[[Any, Any], Any]] = {
    "__rpent_pow__": _safe_pow,
    "__rpent_mul__": _safe_mul,
    "__rpent_lshift__": _safe_lshift,
    "__rpent_add__": _safe_add,
    "__rpent_bitor__": _safe_bitor,
    "__rpent_bitand__": _safe_bitand,
    "__rpent_bitxor__": _safe_bitxor,
    "__rpent_sub__": _safe_sub,
}


def _aug_sub(container: Any, key: Any, op_name: str, value: Any) -> None:
    container[key] = _AUG_OPS[op_name](container[key], value)


def _safe_fmt(value: Any, conversion: int, spec: str) -> str:
    if conversion == 114:  # !r
        rendered: Any = repr(value)
    elif conversion == 115:  # !s
        rendered = str(value)
    elif conversion == 97:  # !a
        rendered = ascii(value)
    else:
        rendered = value
    out = format(rendered, spec) if spec else str(rendered)
    if len(out) > MAX_SEQ_LEN:
        raise CellResourceError(f"Formatted string exceeds the {MAX_SEQ_LEN} char limit")
    return out


def _safe_fstr(value: str) -> str:
    if len(value) > MAX_SEQ_LEN:
        raise CellResourceError(f"Formatted string exceeds the {MAX_SEQ_LEN} char limit")
    return value


def _guarded_list_append(lst: list[Any]) -> Callable[[Any], None]:
    def append(item: Any) -> None:
        if len(lst) >= MAX_SEQ_LEN:
            raise CellResourceError(f"List exceeds the {MAX_SEQ_LEN} element limit")
        lst.append(item)

    return append


def _guarded_list_insert(lst: list[Any]) -> Callable[[int, Any], None]:
    def insert(index: int, item: Any) -> None:
        if len(lst) >= MAX_SEQ_LEN:
            raise CellResourceError(f"List exceeds the {MAX_SEQ_LEN} element limit")
        lst.insert(index, item)

    return insert


def _guarded_list_extend(lst: list[Any]) -> Callable[[Any], None]:
    def extend(items: Any) -> None:
        materialized = list(items)
        if len(lst) + len(materialized) > MAX_SEQ_LEN:
            raise CellResourceError(f"List exceeds the {MAX_SEQ_LEN} element limit")
        lst.extend(materialized)

    return extend


def _guarded_dict_update(d: dict[Any, Any]) -> Callable[..., None]:
    def update(*args: Any, **kwargs: Any) -> None:
        d.update(*args, **kwargs)
        _check_seq_len(d)

    return update


def _guarded_dict_setdefault(d: dict[Any, Any]) -> Callable[..., Any]:
    def setdefault(key: Any, default: Any = None) -> Any:
        if key not in d and len(d) >= MAX_SEQ_LEN:
            raise CellResourceError(f"Dict exceeds the {MAX_SEQ_LEN} element limit")
        return d.setdefault(key, default)

    return setdefault


def _guarded_set_add(s: set[Any]) -> Callable[[Any], None]:
    def add(item: Any) -> None:
        if item not in s and len(s) >= MAX_SEQ_LEN:
            raise CellResourceError(f"Set exceeds the {MAX_SEQ_LEN} element limit")
        s.add(item)

    return add


def _guarded_set_update(s: set[Any]) -> Callable[..., None]:
    def update(*others: Any) -> None:
        for other in others:
            s.update(other)
            _check_seq_len(s)

    return update


def _guarded_set_union(s: set[Any]) -> Callable[..., set[Any]]:
    def union(*others: Any) -> set[Any]:
        res = s.union(*others)
        _check_seq_len(res)
        return res

    return union


def _guarded_str_join(sep: str) -> Callable[[Any], str]:
    def join(items: Any) -> str:
        res = sep.join(items)
        if len(res) > MAX_SEQ_LEN:
            raise CellResourceError(f"Joined string exceeds the {MAX_SEQ_LEN} char limit")
        return res

    return join


def _guarded_str_replace(s: str) -> Callable[..., str]:
    def replace(old: str, new: str, count: int = -1) -> str:
        res = s.replace(old, new, count)
        if len(res) > MAX_SEQ_LEN:
            raise CellResourceError(
                f"Replaced string exceeds the {MAX_SEQ_LEN} char limit"
            )
        return res

    return replace


_DICT_METHODS = frozenset({"clear", "copy", "get", "items", "keys", "pop", "popitem", "values"})
_LIST_METHODS = frozenset({"clear", "copy", "count", "index", "pop", "remove", "reverse", "sort"})
_SET_METHODS = frozenset(
    {"clear", "copy", "difference", "discard", "intersection", "isdisjoint", "issubset", "issuperset", "pop", "remove", "symmetric_difference"}
)
_TUPLE_METHODS = frozenset({"count", "index"})
_STR_METHODS = frozenset(
    {
        "capitalize",
        "casefold",
        "count",
        "endswith",
        "find",
        "index",
        "isalnum",
        "isalpha",
        "isascii",
        "isdecimal",
        "isdigit",
        "isidentifier",
        "islower",
        "isnumeric",
        "isprintable",
        "isspace",
        "istitle",
        "isupper",
        "lower",
        "lstrip",
        "partition",
        "removeprefix",
        "removesuffix",
        "rfind",
        "rindex",
        "rpartition",
        "rsplit",
        "rstrip",
        "split",
        "splitlines",
        "startswith",
        "strip",
        "swapcase",
        "title",
        "upper",
    }
)


def _safe_getattr(obj: Any, name: str, *default: Any) -> Any:
    if len(default) > 1:
        raise TypeError(f"getattr expected at most 3 arguments, got {2 + len(default)}")
    if not isinstance(name, str):
        raise CellPolicyError("Attribute name must be a string")
    if name.startswith("_"):
        raise CellPolicyError(f"Access to private attribute {name!r} is forbidden")

    if isinstance(obj, _RobotProxy):
        try:
            return obj.lookup(name)
        except AttributeError:
            if default:
                return default[0]
            raise

    if obj is math:
        if name in SAFE_MATH_ATTRS:
            return getattr(math, name)
        if name in _FORBIDDEN_MATH_ATTRS:
            raise CellPolicyError(f"math.{name} is forbidden")
        if default:
            return default[0]
        raise AttributeError(f"module 'math' has no attribute {name!r}")

    obj_type = type(obj)
    if obj_type is dict:
        if name == "update":
            return _guarded_dict_update(obj)
        if name == "setdefault":
            return _guarded_dict_setdefault(obj)
        if name in _DICT_METHODS:
            return getattr(obj, name)
    elif obj_type is list:
        if name == "append":
            return _guarded_list_append(obj)
        if name == "insert":
            return _guarded_list_insert(obj)
        if name == "extend":
            return _guarded_list_extend(obj)
        if name in _LIST_METHODS:
            return getattr(obj, name)
    elif obj_type is set:
        if name == "add":
            return _guarded_set_add(obj)
        if name == "update":
            return _guarded_set_update(obj)
        if name == "union":
            return _guarded_set_union(obj)
        if name in _SET_METHODS:
            return getattr(obj, name)
    elif obj_type is tuple:
        if name in _TUPLE_METHODS:
            return getattr(obj, name)
    elif obj_type is str:
        if name == "join":
            return _guarded_str_join(obj)
        if name == "replace":
            return _guarded_str_replace(obj)
        if name in _STR_METHODS:
            return getattr(obj, name)

    raise CellPolicyError(
        f"Attribute {obj_type.__name__}.{name} is not allowed in code-policy cells"
    )


def _safe_range(*args: int) -> range:
    r = range(*args)
    try:
        length = len(r)
    except OverflowError as exc:
        raise CellResourceError(f"range exceeds the {MAX_SEQ_LEN} element limit") from exc
    if length > MAX_SEQ_LEN:
        raise CellResourceError(f"range exceeds the {MAX_SEQ_LEN} element limit")
    return r


def _safe_int(*args: Any, **kwargs: Any) -> int:
    res = int(*args, **kwargs)
    return _check_int_bits(res)


def _safe_repr(obj: Any) -> str:
    res = repr(obj)
    if len(res) > MAX_SEQ_LEN:
        return res[:MAX_SEQ_LEN] + "..."
    return res


def _safe_isinstance(obj: Any, class_or_tuple: Any) -> bool:
    if isinstance(class_or_tuple, tuple):
        if not all(t in _SAFE_ISINSTANCE_TYPES for t in class_or_tuple):
            raise CellPolicyError("isinstance only supports primitive/container types")
    elif class_or_tuple not in _SAFE_ISINSTANCE_TYPES:
        raise CellPolicyError("isinstance only supports primitive/container types")
    return isinstance(obj, class_or_tuple)


def build_execution_namespace(
    *,
    tools: frozenset[str],
    invoke: Callable[[str, dict[str, Any]], dict[str, Any]],
    memo: dict[str, Any],
    output: CellOutput,
    is_cancelled: Callable[[], bool],
    wait_cancel: Callable[[float], bool],
) -> dict[str, Any]:
    """Construct the isolated globals namespace for one cell execution."""
    steps = 0
    call_depth = 0

    def _step() -> None:
        nonlocal steps
        if is_cancelled():
            raise _CellAborted()
        steps += 1
        if steps > MAX_STEPS:
            raise CellResourceError(f"Cell exceeded the {MAX_STEPS} execution step limit")

    def _enter() -> None:
        nonlocal call_depth
        call_depth += 1
        if call_depth > MAX_CALL_DEPTH:
            raise CellResourceError(
                f"Call depth exceeded the {MAX_CALL_DEPTH} level limit"
            )

    def _exit() -> None:
        nonlocal call_depth
        call_depth = max(0, call_depth - 1)

    def _lambda_wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            _enter()
            try:
                _step()
                return fn(*args, **kwargs)
            finally:
                _exit()

        return wrapped

    def _safe_print(*args: Any, sep: str = " ", end: str = "\n", file: Any = None, flush: bool = False) -> None:
        if file is not None:
            raise CellPolicyError("print(..., file=...) is forbidden")
        text = sep.join(str(arg) for arg in args) + end
        output.write(text)

    def _safe_sleep(seconds: float) -> None:
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
            raise TypeError("sleep() duration must be a number")
        if not math.isfinite(seconds) or seconds < 0 or seconds > MAX_SLEEP_S:
            raise CellResourceError(
                f"sleep() duration must be between 0 and {MAX_SLEEP_S:g} seconds"
            )
        if wait_cancel(seconds):
            raise _CellAborted()

    safe_builtins: dict[str, Any] = {
        "False": False,
        "None": None,
        "True": True,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "chr": chr,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "getattr": _safe_getattr,
        "int": _safe_int,
        "isinstance": _safe_isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "ord": ord,
        "print": _safe_print,
        "range": _safe_range,
        "repr": _safe_repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sleep": _safe_sleep,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        **SAFE_EXCEPTION_TYPES,
    }

    return {
        "__name__": "__policy__",
        "__builtins__": safe_builtins,
        "robo": _RobotProxy(tools, invoke),
        "memo": memo,
        "math": math,
        "__rpent_math__": math,
        "__rpent_step__": _step,
        "__rpent_enter__": _enter,
        "__rpent_exit__": _exit,
        "__rpent_lambda_wrap__": _lambda_wrap,
        "__rpent_getattr__": _safe_getattr,
        "__rpent_pow__": _safe_pow,
        "__rpent_mul__": _safe_mul,
        "__rpent_lshift__": _safe_lshift,
        "__rpent_add__": _safe_add,
        "__rpent_bitor__": _safe_bitor,
        "__rpent_bitand__": _safe_bitand,
        "__rpent_bitxor__": _safe_bitxor,
        "__rpent_sub__": _safe_sub,
        "__rpent_aug_sub__": _aug_sub,
        "__rpent_slice__": slice,
        "__rpent_fmt__": _safe_fmt,
        "__rpent_fstr__": _safe_fstr,
    }
