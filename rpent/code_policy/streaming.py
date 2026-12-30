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

"""Incremental JSON and Python statement parsing for streaming code execution.

Ordered top-down: public facade (``CodeStreamParser``), statement batching and
parsing, then the low-level JSON ``"code"`` string extractor and AST helpers.
Depends only on the Python standard library.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

_CONTINUATION_RE = re.compile(r"^\s*(?:elif\b|else\s*:|except\b|finally\s*:|case\b)")
_BLOCK_HEADER_RE = re.compile(
    r"^\s*(?:if|elif|else|for|async\s+for|while|with|async\s+with|try|except|finally|def|async\s+def|class|match|case)\b"
)
_DECORATOR_RE = re.compile(r"^\s*@")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


# ---------------------------------------------------------------------------
# High-level facade
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedStatement:
    """One complete top-level statement batch ready for sandbox execution."""

    source: str
    calls_robo: bool


class CodeStreamParser:
    """Turn streamed tool-call JSON deltas into executable ``robo.*`` batches."""

    def __init__(self) -> None:
        self._decoder = IncrementalJsonCodeDecoder()
        self._parser = IncrementalStatementParser()
        self._coalescer = StatementCoalescer()

    @property
    def decoded_text(self) -> str:
        """Return the ``"code"`` prefix decoded so far."""
        return self._decoder.decoded_text

    def feed_json(self, chunk: str) -> list[ParsedStatement]:
        """Consume a JSON argument delta and emit ready ``robo.*`` batches."""
        text = self._decoder.feed(chunk)
        if not text:
            return []
        return self._coalescer.push(self._parser.feed(text))

    def finish(self, full_code: str) -> list[ParsedStatement] | None:
        """Flush trailing statements, or return ``None`` on prefix mismatch."""
        prefix = self._decoder.decoded_text
        if not full_code.startswith(prefix):
            return None
        parsed = self._parser.feed(full_code[len(prefix) :])
        parsed.extend(self._parser.flush())
        batches = self._coalescer.push(parsed)
        batches.extend(self._coalescer.flush())
        return batches


# ---------------------------------------------------------------------------
# Statement batching and incremental top-level parsing
# ---------------------------------------------------------------------------


class StatementCoalescer:
    """Batch pure-Python setup statements into the next ``robo.*`` boundary."""

    def __init__(self) -> None:
        self._pending: list[str] = []

    def push(self, stmts: list[ParsedStatement]) -> list[ParsedStatement]:
        """Accept parsed statements and emit a batch at each ``robo.*`` call."""
        out: list[ParsedStatement] = []
        for stmt in stmts:
            self._pending.append(stmt.source)
            if stmt.calls_robo:
                out.append(self._drain(calls_robo=True))
        return out

    def flush(self) -> list[ParsedStatement]:
        """Emit any trailing setup-only statements."""
        return [self._drain(calls_robo=False)] if self._pending else []

    def _drain(self, *, calls_robo: bool) -> ParsedStatement:
        joined = "".join(
            src if src.endswith("\n") else src + "\n" for src in self._pending
        )
        self._pending.clear()
        return ParsedStatement(source=joined, calls_robo=calls_robo)


class IncrementalStatementParser:
    """Incrementally emit complete top-level Python statements from a text stream."""

    def __init__(self) -> None:
        self._line_buf = ""
        self._stmt_lines: list[str] = []

    def feed(self, chunk: str) -> list[ParsedStatement]:
        """Consume streamed Python source text and return completed statements."""
        if not chunk:
            return []
        self._line_buf += chunk
        out: list[ParsedStatement] = []
        while "\n" in self._line_buf:
            line, self._line_buf = self._line_buf.split("\n", 1)
            self._handle_line(line + "\n", out)
        return out

    def flush(self) -> list[ParsedStatement]:
        """Finalize any trailing partial line and buffered statement."""
        out: list[ParsedStatement] = []
        if self._line_buf:
            self._stmt_lines.append(self._line_buf)
            self._line_buf = ""
        self._try_emit(out, final=True)
        return out

    def _handle_line(self, line: str, out: list[ParsedStatement]) -> None:
        if not line.strip():
            if self._stmt_lines:
                self._stmt_lines.append(line)
            return
        if line.lstrip().startswith("#"):
            if self._stmt_lines:
                self._stmt_lines.append(line)
            return
        if self._stmt_lines and not line[0].isspace():
            if _CONTINUATION_RE.match(line):
                self._stmt_lines.append(line)
                return
            self._try_emit(out, final=False)
        self._stmt_lines.append(line)
        if not _is_compound(self._stmt_lines):
            self._try_emit(out, final=False)

    def _try_emit(self, out: list[ParsedStatement], *, final: bool) -> None:
        if not self._stmt_lines:
            return
        raw = "".join(self._stmt_lines)
        tree, has_error = _parse_source(raw)
        if tree is not None:
            normalized = raw if raw.endswith("\n") else raw + "\n"
            out.append(ParsedStatement(source=normalized, calls_robo=_calls_robo(tree)))
            self._stmt_lines.clear()
        elif not has_error:
            if final:
                self._stmt_lines.clear()
        elif final:
            if raw.strip():
                normalized = raw if raw.endswith("\n") else raw + "\n"
                out.append(ParsedStatement(source=normalized, calls_robo=False))
            self._stmt_lines.clear()


# ---------------------------------------------------------------------------
# Low-level JSON "code" string extractor and AST helpers
# ---------------------------------------------------------------------------


class IncrementalJsonCodeDecoder:
    """Extract the ``"code"`` string value incrementally from streamed JSON args."""

    def __init__(self, key: str = "code") -> None:
        self._target_key = key
        self._state = "wait_obj"
        self._depth = 0
        self._str = _JsonStringDecoder()
        self._current_key = ""
        self._decoded: list[str] = []

    @property
    def decoded_text(self) -> str:
        """Return the cumulative decoded ``"code"`` value so far."""
        return "".join(self._decoded)

    @property
    def done(self) -> bool:
        """Return whether extraction finished."""
        return self._state == "done"

    def feed(self, chunk: str) -> str:
        """Feed a partial JSON fragment and return newly decoded ``"code"`` text."""
        if not chunk or self._state == "done":
            return ""
        emitted: list[str] = []
        i = 0
        n = len(chunk)
        while i < n and self._state != "done":
            st = self._state
            ch = chunk[i]
            if st == "wait_obj":
                if ch == "{":
                    self._state = "wait_key"
                i += 1
            elif st == "wait_key":
                if ch == '"':
                    self._str.reset()
                    self._state = "in_key"
                elif ch == "}":
                    self._state = "done"
                i += 1
            elif st == "in_key":
                text, finished, i = self._str.feed(chunk, i)
                if text:
                    self._current_key += text
                if finished:
                    self._state = "wait_colon"
            elif st == "wait_colon":
                if ch == ":":
                    self._state = "wait_value"
                i += 1
            elif st == "wait_value":
                if ch.isspace():
                    i += 1
                elif self._current_key == self._target_key and ch == '"':
                    self._str.reset()
                    self._state = "in_code"
                    i += 1
                elif ch == '"':
                    self._str.reset()
                    self._state = "skip_str"
                    i += 1
                elif ch in "{[":
                    self._depth = 1
                    self._state = "skip_nested"
                    i += 1
                else:
                    self._state = "skip_prim"
            elif st == "in_code":
                text, finished, i = self._str.feed(chunk, i)
                if text:
                    self._decoded.append(text)
                    emitted.append(text)
                if finished:
                    self._state = "done"
            elif st == "skip_str":
                _, finished, i = self._str.feed(chunk, i)
                if finished:
                    self._state = "after_value"
            elif st == "skip_nested":
                if ch == '"':
                    self._str.reset()
                    self._state = "skip_nested_str"
                elif ch in "{[":
                    self._depth += 1
                elif ch in "}]":
                    self._depth -= 1
                    if self._depth == 0:
                        self._state = "after_value"
                i += 1
            elif st == "skip_nested_str":
                _, finished, i = self._str.feed(chunk, i)
                if finished:
                    self._state = "skip_nested"
            elif st == "skip_prim":
                if ch in ",}":
                    self._current_key = ""
                    self._state = "wait_key" if ch == "," else "done"
                i += 1
            elif st == "after_value":
                if ch == ",":
                    self._current_key = ""
                    self._state = "wait_key"
                elif ch == "}":
                    self._state = "done"
                i += 1
        return "".join(emitted)


class _JsonStringDecoder:
    """Shared incremental JSON string decoder handling escapes and surrogates."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._esc = False
        self._uni: str | None = None
        self._high: int | None = None

    def feed(self, chunk: str, start: int) -> tuple[str, bool, int]:
        out: list[str] = []
        i = start
        n = len(chunk)
        while i < n:
            ch = chunk[i]
            i += 1
            if self._uni is not None:
                if ch not in _HEX_DIGITS:
                    self._flush_high(out)
                    out.append("\\u" + self._uni)
                    self._uni = None
                    i -= 1
                    continue
                self._uni += ch
                if len(self._uni) == 4:
                    codepoint = int(self._uni, 16)
                    self._uni = None
                    out.append(self._decode_codepoint(codepoint))
                continue
            if self._esc:
                self._esc = False
                if ch == "u":
                    self._uni = ""
                    continue
                self._flush_high(out)
                out.append(_SIMPLE_ESCAPES.get(ch, ch))
                continue
            if ch == "\\":
                self._esc = True
                continue
            if ch == '"':
                self._flush_high(out)
                return "".join(out), True, i
            self._flush_high(out)
            out.append(ch)
        return "".join(out), False, i

    def _decode_codepoint(self, codepoint: int) -> str:
        if self._high is not None:
            high, self._high = self._high, None
            if 0xDC00 <= codepoint <= 0xDFFF:
                return chr(0x10000 + ((high - 0xD800) << 10) + (codepoint - 0xDC00))
            return chr(high) + chr(codepoint)
        if 0xD800 <= codepoint <= 0xDBFF:
            self._high = codepoint
            return ""
        return chr(codepoint)

    def _flush_high(self, out: list[str]) -> None:
        if self._high is not None:
            out.append(chr(self._high))
            self._high = None


def _parse_source(source: str) -> tuple[ast.Module | None, bool]:
    """Return ``(tree, has_syntax_error)``; empty comment-only code gives ``(None, False)``."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None, True
    return (tree, False) if tree.body else (None, False)


def _calls_robo(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id == "robo":
                    return True
            elif isinstance(func, ast.Name) and func.id == "robo":
                return True
    return False


def _first_code_line(lines: list[str]) -> str | None:
    for line in lines:
        stripped = line.lstrip()
        if stripped and not stripped.startswith("#"):
            return line
    return None


def _is_compound(lines: list[str]) -> bool:
    first = _first_code_line(lines)
    return first is not None and bool(
        _DECORATOR_RE.match(first) or _BLOCK_HEADER_RE.match(first)
    )
