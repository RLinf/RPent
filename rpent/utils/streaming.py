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

"""Incremental Python statement parser, JSON code decoder, and coalescer."""

from __future__ import annotations

import ast
import io
import json
import keyword
import re
import tokenize
from dataclasses import dataclass

_CONT = frozenset({"elif", "else", "except", "finally"})
_XML_ENVELOPE_TAGS = frozenset(
    {
        "<tool_call>",
        "</tool_call>",
        "<function=python>",
        "</function>",
        "<parameter=code>",
        "</parameter>",
    }
)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_INTERRUPT_TAG = "<interrupt>"
_PREFETCH_RE = re.compile(
    r"robo\.(segment|ground|locate)\(\s*"
    r"(?:(?:prompt|query|target)\s*=\s*)?(['\"])([^'\"\n]{2,120})\2"
    r"(?:[^()\n]{0,80}?camera\s*=\s*(['\"])([A-Za-z0-9_]+)\4)?"
    r"[^()\n]{0,80}\)"
)
_COMPOUND = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Match,
)


@dataclass(frozen=True)
class ParsedStatement:
    """One complete top-level Python statement emitted from a token stream."""

    index: int
    source: str
    start_t: float | None = None
    done_t: float | None = None


@dataclass(frozen=True)
class PrefetchHint:
    """Speculative read-only perception hint detected inside streamed code."""

    method: str
    prompt: str
    camera: str | None = None


class IncrementalStatementParser:
    """Emit complete top-level Python statements from streaming LLM text deltas.

    Strips ``<think>...</think>`` reasoning blocks and Qwen XML ``python(code)``
    envelope tags, latches ``<interrupt>`` control tags across arbitrary chunk
    boundaries, preserves Python ``<`` comparisons, and extracts deduplicated
    speculative ``PrefetchHint`` events for ``robo.segment/ground/locate``.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._lines: list[str] = []
        self._start_t: float | None = None
        self._held: list[str] | None = None
        self._held_t: float | None = None
        self._in_fence = self._seen_fence = False
        self._in_think = False
        self._interrupt_pending = False
        self._tag_buf = ""
        self._thinking_chunks: list[str] = []
        self._prefetch_text = ""
        self._prefetch_pos = 0
        self._seen_prefetch: set[tuple[str, str | None, str]] = set()
        self._pending_hints: list[PrefetchHint] = []
        self._idx = 0

    @property
    def thinking_text(self) -> str:
        """Return accumulated reasoning text extracted from ``<think>...</think>`` blocks."""
        return "".join(self._thinking_chunks)

    @property
    def unparsed_tail(self) -> str:
        """Return any buffered text not yet emitted as a statement."""
        parts = (
            list(self._held or []) + self._lines + ([self._buf] if self._buf else [])
        )
        return "".join(parts)

    def consume_interrupt(self) -> bool:
        """Return and clear whether an ``<interrupt>`` control tag was observed."""
        if not self._interrupt_pending:
            return False
        self._interrupt_pending = False
        return True

    def drain_prefetch_hints(self) -> list[PrefetchHint]:
        """Return and clear newly detected speculative perception hints."""
        if not self._pending_hints:
            return []
        hints = list(self._pending_hints)
        self._pending_hints.clear()
        return hints

    def feed(self, delta: str, *, now: float | None = None) -> list[ParsedStatement]:
        """Feed an incremental text delta and return newly completed statements."""
        if not delta:
            return []
        visible = self._filter_control_tags(delta)
        if not visible:
            return []
        self._scan_prefetch_hints(visible)
        out: list[ParsedStatement] = []
        for ch in visible:
            self._buf += ch
            if ch != "\n" and self._start_t is None and not ch.isspace():
                self._start_t = now
            if ch == "\n":
                line, self._buf = self._buf, ""
                out.extend(self._process(line, now))
        return out

    def flush(
        self, *, now: float | None = None, strict: bool = False
    ) -> list[ParsedStatement]:
        """Flush trailing buffered lines at end-of-stream."""
        if self._tag_buf:
            if self._in_think:
                self._thinking_chunks.append(self._tag_buf)
            else:
                self._buf += self._tag_buf
            self._tag_buf = ""
        out: list[ParsedStatement] = []
        if self._buf:
            tail, self._buf = self._buf + "\n", ""
            self._scan_prefetch_hints(tail)
            out.extend(self._process(tail, now))
        if self._held is not None:
            out.extend(self._pop_held(now))
        if self._lines:
            src = "".join(self._lines)
            if not src.strip():
                self._lines, self._start_t = [], None
            elif self._parse(self._lines) is not None:
                out.extend(self._pop_stmt(now))
            elif strict:
                ast.parse(src, mode="exec")
        return out

    # ------------------------------------------------------------------
    # Control-tag state machine (<think>, <interrupt>, XML tool tags)
    # ------------------------------------------------------------------

    def _filter_control_tags(self, delta: str) -> str:
        """Strip ``<think>...</think>`` & XML envelope tags; latch ``<interrupt>``."""
        out: list[str] = []
        for ch in delta:
            targets = (
                (_THINK_CLOSE,)
                if self._in_think
                else (_THINK_OPEN, _INTERRUPT_TAG, *_XML_ENVELOPE_TAGS)
            )
            if self._tag_buf:
                cand = self._tag_buf + ch
                low = cand.lower()
                if any(t.startswith(low) for t in targets):
                    self._tag_buf = cand
                    if low == _THINK_CLOSE and self._in_think:
                        self._in_think = False
                        self._tag_buf = ""
                    elif low == _THINK_OPEN and not self._in_think:
                        self._in_think = True
                        self._tag_buf = ""
                    elif low == _INTERRUPT_TAG and not self._in_think:
                        self._interrupt_pending = True
                        self._tag_buf = ""
                    elif low in _XML_ENVELOPE_TAGS and not self._in_think:
                        self._tag_buf = ""
                        out.append("\n")
                    continue
                if self._in_think:
                    self._thinking_chunks.append(self._tag_buf)
                else:
                    out.append(self._tag_buf)
                self._tag_buf = ""
            if ch == "<":
                self._tag_buf = "<"
            elif self._in_think:
                self._thinking_chunks.append(ch)
            else:
                out.append(ch)
        return "".join(out)

    def _scan_prefetch_hints(self, text: str) -> None:
        self._prefetch_text += text
        scan_start = max(0, self._prefetch_pos - 220)
        for match in _PREFETCH_RE.finditer(self._prefetch_text, scan_start):
            method = match.group(1)
            prompt = match.group(3).strip()
            camera = match.group(5) or None
            key = (method, camera, prompt)
            if prompt and key not in self._seen_prefetch:
                self._seen_prefetch.add(key)
                self._pending_hints.append(
                    PrefetchHint(method=method, prompt=prompt, camera=camera)
                )
        self._prefetch_pos = len(self._prefetch_text)

    # ------------------------------------------------------------------
    # Incremental AST statement framing
    # ------------------------------------------------------------------

    def _process(self, line: str, now: float | None) -> list[ParsedStatement]:
        s = line.strip()
        if s.startswith("```"):
            return self._toggle_fence(now)
        if self._seen_fence and not self._in_fence:
            return []
        if s.lower() in _XML_ENVELOPE_TAGS:
            return []
        if (
            not self._lines
            and self._held is None
            and not self._in_fence
            and s.isidentifier()
            and not keyword.iskeyword(s)
        ):
            self._start_t = None
            return []
        if not s or s.startswith("#"):
            if self._lines:
                self._lines.append(line)
                return self._eval(now, saw_blank=not s)
            self._start_t = None
            return self._pop_held(now) if self._held is not None and not s else []

        out: list[ParsedStatement] = []
        if self._held is not None:
            if _is_cont(line):
                self._lines, self._start_t = self._held + [line], self._held_t
                self._held = self._held_t = None
                return self._eval(now, saw_blank=False)
            out.extend(self._pop_held(now))
        if self._lines and len(line) == len(line.lstrip()) and not _is_cont(line):
            if self._parse(self._lines) is not None:
                out.extend(self._pop_stmt(now))
        if not self._lines and self._start_t is None:
            self._start_t = now
        self._lines.append(line)
        out.extend(self._eval(now, saw_blank=False))
        return out

    def _toggle_fence(self, now: float | None) -> list[ParsedStatement]:
        if not self._in_fence:
            self._lines, self._start_t = [], None
            self._held, self._held_t = None, None
            self._in_fence = self._seen_fence = True
            return []
        self._in_fence = False
        out: list[ParsedStatement] = []
        if self._held is not None:
            out.extend(self._pop_held(now))
        if self._lines and self._parse(self._lines) is not None:
            out.extend(self._pop_stmt(now))
        return out

    def _eval(self, now: float | None, *, saw_blank: bool) -> list[ParsedStatement]:
        tree = self._parse(self._lines)
        if tree is None:
            return []
        last = tree.body[-1]
        if isinstance(last, _COMPOUND) and not saw_blank:
            return []
        if _needs_lookahead(last):
            self._held, self._held_t = list(self._lines), self._start_t
            self._lines, self._start_t = [], None
            return []
        return self._pop_stmt(now)

    def _parse(self, lines: list[str]) -> ast.Module | None:
        src = "".join(lines)
        if not src.strip() or _open_multiline(src):
            return None
        try:
            tree = ast.parse(src, mode="exec")
        except SyntaxError:
            return None
        return tree if tree.body else None

    def _pop_held(self, dt: float | None) -> list[ParsedStatement]:
        assert self._held is not None
        ls, st, self._held, self._held_t = self._held, self._held_t, None, None
        return self._emit_many("".join(ls), st, dt)

    def _pop_stmt(self, dt: float | None) -> list[ParsedStatement]:
        ls, st, self._lines, self._start_t = self._lines, self._start_t, [], None
        return self._emit_many("".join(ls), st, dt)

    def _emit_many(
        self, src: str, st: float | None, dt: float | None
    ) -> list[ParsedStatement]:
        inner = _unwrap_tool_call_code(src)
        if inner is None:
            return [self._emit(src, st, dt)]
        sub = IncrementalStatementParser()
        stmts = sub.feed(inner, now=st) + sub.flush(now=dt)
        return [self._emit(x.source, st, dt) for x in stmts if x.source.strip()]

    def _emit(self, src: str, st: float | None, dt: float | None) -> ParsedStatement:
        stmt = ParsedStatement(self._idx, src.strip(), st, dt)
        self._idx += 1
        return stmt


_JSON_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class IncrementalJsonCodeDecoder:
    """Incrementally unescape ``"code"`` from streamed OpenAI tool-call JSON arguments.

    Feeds decoded Python characters live into ``parser`` so statements execute
    before the closing JSON brace arrives.
    """

    def __init__(self, parser: IncrementalStatementParser | None = None) -> None:
        self.parser = parser or IncrementalStatementParser()
        self._state = "SEEK_OBJ"
        self._key_chars: list[str] = []
        self._uni_buf = ""
        self._high_surrogate: int | None = None
        self._skip_depth = 0
        self._skip_in_str = False
        self._skip_esc = False
        self.code_closed = False

    def feed(self, fragment: str, *, now: float | None = None) -> list[ParsedStatement]:
        """Feed one JSON arguments delta and return newly completed statements."""
        if not fragment or self._state == "DONE":
            return []
        decoded: list[str] = []
        out: list[ParsedStatement] = []

        def _flush_decoded() -> None:
            if decoded:
                out.extend(self.parser.feed("".join(decoded), now=now))
                decoded.clear()

        for ch in fragment:
            st = self._state
            if st == "SEEK_OBJ":
                if ch.isspace():
                    continue
                self._state = "SEEK_KEY" if ch == "{" else "DONE"
            elif st == "SEEK_KEY":
                if ch == '"':
                    self._key_chars.clear()
                    self._state = "IN_KEY"
                elif ch == "}":
                    self._state = "DONE"
            elif st == "IN_KEY":
                if ch == '"':
                    self._state = "SEEK_COLON"
                elif ch == "\\":
                    self._state = "IN_KEY_ESC"
                else:
                    self._key_chars.append(ch)
            elif st == "IN_KEY_ESC":
                if ch == "u":
                    self._uni_buf = ""
                    self._state = "IN_KEY_UNI"
                else:
                    self._key_chars.append(_JSON_SIMPLE_ESCAPES.get(ch, ch))
                    self._state = "IN_KEY"
            elif st == "IN_KEY_UNI":
                self._uni_buf += ch
                if len(self._uni_buf) == 4:
                    self._key_chars.append(self._decode_hex(self._uni_buf))
                    self._state = "IN_KEY"
            elif st == "SEEK_COLON":
                if ch == ":":
                    key = "".join(self._key_chars)
                    self._state = "SEEK_CODE_VAL" if key == "code" else "SKIP_VAL"
                    self._skip_depth = 0
                    self._skip_in_str = False
                    self._skip_esc = False
            elif st == "SEEK_CODE_VAL":
                if ch.isspace():
                    continue
                self._state = "IN_CODE" if ch == '"' else "SKIP_VAL"
            elif st == "IN_CODE":
                if ch == '"':
                    if sur := self._flush_surrogate():
                        decoded.append(sur)
                    _flush_decoded()
                    self.code_closed = True
                    self._state = "SEEK_KEY"
                elif ch == "\\":
                    self._state = "IN_CODE_ESC"
                else:
                    if sur := self._flush_surrogate():
                        decoded.append(sur)
                    decoded.append(ch)
            elif st == "IN_CODE_ESC":
                if ch == "u":
                    self._uni_buf = ""
                    self._state = "IN_CODE_UNI"
                else:
                    if sur := self._flush_surrogate():
                        decoded.append(sur)
                    decoded.append(_JSON_SIMPLE_ESCAPES.get(ch, ch))
                    self._state = "IN_CODE"
            elif st == "IN_CODE_UNI":
                self._uni_buf += ch
                if len(self._uni_buf) == 4:
                    decoded.append(self._decode_hex(self._uni_buf))
                    self._state = "IN_CODE"
            elif st == "SKIP_VAL":
                if self._skip_in_str:
                    if self._skip_esc:
                        self._skip_esc = False
                    elif ch == "\\":
                        self._skip_esc = True
                    elif ch == '"':
                        self._skip_in_str = False
                else:
                    if ch == '"':
                        self._skip_in_str = True
                    elif ch in "{[":
                        self._skip_depth += 1
                    elif ch in "}]":
                        if self._skip_depth == 0:
                            self._state = "DONE" if ch == "}" else "SEEK_KEY"
                        else:
                            self._skip_depth -= 1
                    elif ch == "," and self._skip_depth == 0:
                        self._state = "SEEK_KEY"
        _flush_decoded()
        return out

    def flush(self, *, now: float | None = None) -> list[ParsedStatement]:
        """Flush trailing buffered code once the tool-call stream finishes."""
        if sur := self._flush_surrogate():
            self.parser.feed(sur, now=now)
        return self.parser.flush(now=now)

    def _decode_hex(self, raw: str) -> str:
        try:
            unit = int(raw, 16)
        except ValueError:
            return raw
        if self._high_surrogate is not None:
            hi, self._high_surrogate = self._high_surrogate, None
            if 0xDC00 <= unit <= 0xDFFF:
                return chr(0x10000 + ((hi - 0xD800) << 10) + (unit - 0xDC00))
            return chr(hi) + chr(unit)
        if 0xD800 <= unit <= 0xDBFF:
            self._high_surrogate = unit
            return ""
        return chr(unit)

    def _flush_surrogate(self) -> str:
        if self._high_surrogate is None:
            return ""
        hi, self._high_surrogate = self._high_surrogate, None
        return chr(hi)


class StatementCoalescer:
    """Batch consecutive pure-Python statements into the next ``robo.*`` boundary."""

    def __init__(self) -> None:
        self._buf: list[ParsedStatement] = []
        self._next_idx = 0
        self.coalesced_count = 0

    def push(self, stmt: ParsedStatement) -> list[ParsedStatement]:
        """Buffer pure-Python setup statements; emit merged chunk on ``robo.*``."""
        if _calls_robo(stmt.source):
            return [self._merge(self._buf + [stmt])]
        self._buf.append(stmt)
        return []

    def flush(self) -> list[ParsedStatement]:
        """Emit any trailing pure-Python statements at end-of-turn."""
        if not self._buf:
            return []
        return [self._merge(self._buf)]

    def _merge(self, items: list[ParsedStatement]) -> ParsedStatement:
        self._buf = []
        if len(items) > 1:
            self.coalesced_count += len(items) - 1
        starts = [s.start_t for s in items if s.start_t is not None]
        dones = [s.done_t for s in items if s.done_t is not None]
        idx = self._next_idx
        self._next_idx += 1
        return ParsedStatement(
            index=idx,
            source="\n".join(s.source for s in items),
            start_t=min(starts) if starts else None,
            done_t=max(dones) if dones else None,
        )


def _calls_robo(source: str) -> bool:
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "robo"
        ):
            return True
    return False


# ----------------------------------------------------------------------
# Pure syntax helpers
# ----------------------------------------------------------------------


def _is_cont(line: str) -> bool:
    if len(line) != len(line.lstrip()):
        return False
    i = 0
    while i < len(line) and (line[i].isalnum() or line[i] == "_"):
        i += 1
    return line[:i] in _CONT


def _open_multiline(source: str) -> bool:
    depth = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.OP:
                if tok.string in "([{":
                    depth += 1
                elif tok.string in ")]}":
                    depth = max(0, depth - 1)
    except (tokenize.TokenError, IndentationError):
        return True
    return depth > 0


def _needs_lookahead(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.If):
        return not stmt.orelse or (
            len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If)
        )
    if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
        return not stmt.orelse
    return isinstance(stmt, ast.Try) and not stmt.finalbody


def _unwrap_tool_call_code(src: str) -> str | None:
    """Extract inner Python source from JSON tool-call dicts or ``python(code=...)`` calls."""
    s = src.strip()
    if s.startswith(("python(", "python (")):
        try:
            expr = ast.parse(s, mode="eval").body
        except SyntaxError:
            return None
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "python"
        ):
            for kw in expr.keywords:
                if (
                    kw.arg == "code"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    return kw.value.value
            if (
                len(expr.args) == 1
                and isinstance(expr.args[0], ast.Constant)
                and isinstance(expr.args[0].value, str)
            ):
                return expr.args[0].value
        return None
    if not (s.startswith("{") and s.endswith("}")):
        return None
    obj: object = None
    try:
        obj = json.loads(s)
    except ValueError:
        try:
            obj = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(obj, dict):
        return None
    name = str(obj.get("tool") or obj.get("name") or "").strip().lower()
    if name not in ("python", "code", "run_python"):
        return None
    payload = (
        obj.get("input") if isinstance(obj.get("input"), dict) else obj.get("arguments")
    )
    if isinstance(payload, dict) and isinstance(payload.get("code"), str):
        return payload["code"]
    return None
