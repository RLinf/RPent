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

"""Check RST inline markup against the docutils recognition rules.

docutils only recognises inline markup when the start-string is preceded by
whitespace, an *opener* or a *delimiter*, and the end-string is followed by
whitespace, a *closer* or a *delimiter*. Full-width CJK punctuation splits
across those classes in ways that are easy to get wrong:

    （《        openers  -> fine before markup, NOT allowed after it
    ）》”’      closers  -> fine after markup
    ，、：；。—  delimiters -> fine on either side

So a Chinese page that writes `` ``KEY``（说明） `` produces

    WARNING: Inline literal start-string without end-string. [docutils]

which fails the build because both Read the Docs projects set
``fail_on_warning: true``. When a later end-string candidate in the same
paragraph satisfies the suffix rule, docutils closes the literal there and
silently swallows the intervening prose into the code span.

This script reports both, plus start-strings that CJK text renders inert
(``通常**并不是**`` renders as literal asterisks). The fix in every case is an
escaped space — ``\\ `` — between the markup and the adjacent character.

Usage::

    python3 .agents/skills/docs/check_rst_markup.py            # all docs
    python3 .agents/skills/docs/check_rst_markup.py FILE...    # subset
    python3 .agents/skills/docs/check_rst_markup.py --errors-only

Exit code is 1 when any ERROR is reported, 0 otherwise (warnings pass).
"""

from __future__ import annotations

import argparse
import functools
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

DEFAULT_ROOTS = ("docs/source-en", "docs/source-zh")

LITERAL_DIRECTIVES = frozenset(
    {
        "code",
        "code-block",
        "highlight",
        "literalinclude",
        "math",
        "parsed-literal",
        "raw",
        "sourcecode",
    }
)
_DIRECTIVE_RE = re.compile(r"^\.\.\s+(?:\|[^|]+\|\s+)?([A-Za-z0-9_.-]+)::(?:\s|$)")


@functools.cache
def _character_classes() -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Build the character classes docutils uses around inline markup."""
    try:
        from docutils.utils import punctuation_chars as pc
    except ImportError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "docutils is required for RST markup checks; run 'pip install docutils'",
            name="docutils",
        ) from exc

    prefix = re.compile("[\\s%s%s]" % (pc.openers, pc.delimiters))
    suffix = re.compile(
        "[\\s\x00%s%s%s]" % (pc.closing_delimiters, pc.delimiters, pc.closers)
    )
    return prefix, suffix


def _has_valid_prefix(char: str) -> bool:
    prefix, _ = _character_classes()
    return prefix.match(char) is not None


@dataclass
class Finding:
    path: Path
    line: int
    level: str  # "ERROR" or "WARNING"
    marker: str
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: {self.level}: {self.message}"


@dataclass
class Block:
    """A paragraph of prose, flattened to one string with a line map."""

    text: str
    starts: list[int]
    lines: list[int]

    def line_of(self, index: int) -> int:
        line = self.lines[0]
        for start, number in zip(self.starts, self.lines):
            if start > index:
                break
            line = number
        return line


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _iter_filtered_lines(source: str, *, skip_literal: bool) -> list[tuple[int, str]]:
    """Return ``(1-based lineno, line)`` skipping RST comments and optionally literal blocks."""
    lines = source.splitlines()
    kept: list[tuple[int, str]] = []
    skip_above: int | None = None
    pending_literal = False

    for number, line in enumerate(lines, start=1):
        stripped = line.strip()

        if skip_above is not None:
            if not stripped or _indent(line) > skip_above:
                continue
            skip_above = None

        if not stripped:
            if pending_literal:
                skip_above = _indent(lines[number - 2]) if number >= 2 else 0
                pending_literal = False
            kept.append((number, line))
            continue

        if stripped.startswith(".."):
            directive = _DIRECTIVE_RE.match(stripped)
            name = directive.group(1) if directive else ""
            is_comment = directive is None
            if is_comment or (skip_literal and name in LITERAL_DIRECTIVES):
                skip_above = _indent(line)
                continue
            kept.append((number, line))
            continue

        if skip_literal and stripped.startswith(">>>"):
            skip_above = _indent(line)
            continue

        kept.append((number, line))
        pending_literal = skip_literal and stripped.endswith("::")

    return kept


def non_verbatim_lines(source: str) -> list[tuple[int, str]]:
    """Lines outside literal directives, ``::`` literal blocks, doctests, and RST comments."""
    return _iter_filtered_lines(source, skip_literal=True)


def non_comment_lines(source: str) -> list[tuple[int, str]]:
    """Lines outside RST comments (preserving code blocks for command checks)."""
    return _iter_filtered_lines(source, skip_literal=False)


def prose_blocks(source: str) -> list[Block]:
    """Split a document into paragraphs, dropping verbatim blocks."""
    lines = source.splitlines()
    blocks: list[Block] = []
    buffer: list[tuple[int, str]] = []
    skip_above: int | None = None
    pending_literal = False

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        text_parts, starts, numbers, cursor = [], [], [], 0
        for number, line in buffer:
            starts.append(cursor)
            numbers.append(number)
            text_parts.append(line)
            cursor += len(line) + 1
        blocks.append(Block("\n".join(text_parts), starts, numbers))
        buffer = []

    for number, line in enumerate(lines, start=1):
        stripped = line.strip()

        if skip_above is not None:
            if not stripped or _indent(line) > skip_above:
                continue
            skip_above = None

        if not stripped:
            flush()
            if pending_literal:
                skip_above = _indent(lines[number - 2]) if number >= 2 else 0
                pending_literal = False
            continue

        if stripped.startswith(".."):
            flush()
            directive = _DIRECTIVE_RE.match(stripped)
            name = directive.group(1) if directive else ""
            is_comment = directive is None
            if is_comment or name in LITERAL_DIRECTIVES:
                skip_above = _indent(line)
            continue

        if stripped.startswith(">>>"):
            flush()
            skip_above = _indent(line)
            continue

        if re.match(r"^(?:\*\s+-\s+|[-*+]\s+|\d+[.)]\s+|:[\w-]+:)", stripped):
            flush()

        buffer.append((number, line))
        pending_literal = stripped.endswith("::")

    flush()
    return blocks


def _escaped(text: str, index: int) -> bool:
    backslashes = 0
    while index - backslashes - 1 >= 0 and text[index - backslashes - 1] == "\\":
        backslashes += 1
    return backslashes % 2 == 1


def _occurrences(text: str, marker: str) -> list[int]:
    found, index = [], text.find(marker)
    while index != -1:
        if not _escaped(text, index):
            found.append(index)
        index = text.find(marker, index + len(marker))
    return found


def _valid_start(text: str, index: int, marker: str) -> bool:
    after = index + len(marker)
    if after >= len(text) or text[after].isspace():
        return False
    if index == 0:
        return True
    return _has_valid_prefix(text[index - 1])


def _valid_end(text: str, index: int, marker: str) -> bool:
    if index == 0 or text[index - 1].isspace():
        return False
    after = index + len(marker)
    if after >= len(text):
        return True
    _, suffix = _character_classes()
    return suffix.match(text[after]) is not None


def _describe(char: str) -> str:
    name = unicodedata.name(char, "unnamed")
    return f"{char!r} (U+{ord(char):04X} {name})"


MARKERS = {"``": "Inline literal", "**": "Strong emphasis"}


def _markers_in(text: str) -> list[tuple[int, str]]:
    """All unescaped marker occurrences, in document order."""
    found: list[tuple[int, str]] = []
    for marker in MARKERS:
        for index in _occurrences(text, marker):
            if marker == "**" and (
                text[index : index + 3] == "***"
                or (index > 0 and text[index - 1] == "*")
            ):
                continue
            found.append((index, marker))
    return sorted(found)


def label(marker: str) -> str:
    return MARKERS[marker]


def check_block(path: Path, block: Block) -> list[Finding]:
    """Emulate the docutils inline scan over one paragraph."""
    text = block.text
    findings: list[Finding] = []
    occurrences = _markers_in(text)
    cursor = 0

    for order, (index, marker) in enumerate(occurrences):
        if index < cursor:
            continue
        later = [p for p, m in occurrences[order + 1 :] if m == marker]

        if not _valid_start(text, index, marker):
            after = index + len(marker)
            partner = next((p for p in later if not text[p - 1].isspace()), None)
            if (
                partner is not None
                and index > 0
                and after < len(text)
                and not text[after].isspace()
                and not _has_valid_prefix(text[index - 1])
                and ord(text[index - 1]) > 0x7F
            ):
                findings.append(
                    Finding(
                        path,
                        block.line_of(index),
                        "WARNING",
                        marker,
                        f"{label(marker)} start-string is preceded by "
                        f"{_describe(text[index - 1])}, so docutils does not see "
                        f"markup here and renders {marker!r} literally; "
                        f"insert an escaped space (backslash-space) before it",
                    )
                )
                cursor = partner + len(marker)
            continue

        candidates = [p for p in later if not text[p - 1].isspace()]
        if not candidates:
            continue
        valid = [p for p in candidates if _valid_end(text, p, marker)]

        if not valid:
            offender = candidates[0] + len(marker)
            suffix = (
                _describe(text[offender]) if offender < len(text) else "end of block"
            )
            findings.append(
                Finding(
                    path,
                    block.line_of(index),
                    "ERROR",
                    marker,
                    f"{label(marker)} start-string without end-string: the closing "
                    f"{marker!r} is followed by {suffix}, which docutils does not "
                    f"accept; insert an escaped space (backslash-space) after it",
                )
            )
            cursor = candidates[0] + len(marker)
            continue

        if valid[0] != candidates[0]:
            offender = candidates[0] + len(marker)
            swallowed = text[candidates[0] + len(marker) : valid[0]].replace("\n", " ")
            findings.append(
                Finding(
                    path,
                    block.line_of(index),
                    "WARNING",
                    marker,
                    f"{label(marker)} closes late and silently swallows "
                    f"{swallowed.strip()!r}: the intended closing {marker!r} is "
                    f"followed by {_describe(text[offender])}; insert an escaped "
                    f"space (backslash-space) after it",
                )
            )
        cursor = valid[0] + len(marker)

    return findings


def check_file(path: Path) -> list[Finding]:
    source = path.read_text(encoding="utf-8")
    findings: list[Finding] = []
    for block in prose_blocks(source):
        findings += check_block(path, block)
    return sorted(findings, key=lambda f: (f.line, f.level))


def collect(targets: list[str]) -> list[Path]:
    paths: list[Path] = []
    for target in targets:
        candidate = Path(target)
        if candidate.is_dir():
            paths += sorted(candidate.rglob("*.rst"))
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
        default=list(DEFAULT_ROOTS),
        help="RST files or directories (default: docs/source-en docs/source-zh)",
    )
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="report only build-breaking findings, not silent mis-renders",
    )
    args = parser.parse_args(argv)

    findings: list[Finding] = []
    try:
        for path in collect(args.targets or list(DEFAULT_ROOTS)):
            findings += check_file(path)
    except ModuleNotFoundError as exc:
        if exc.name != "docutils":
            raise
        print(
            "skipped: RST markup checks need docutils "
            "(install infra-dev or set DOCS_VENV)"
        )
        return 0
    if args.errors_only:
        findings = [f for f in findings if f.level == "ERROR"]

    for finding in findings:
        print(finding.format())

    errors = sum(1 for f in findings if f.level == "ERROR")
    warnings = len(findings) - errors
    if findings:
        print(
            f"\n{errors} error(s) that fail the Sphinx build, "
            f"{warnings} warning(s) that silently mis-render.",
            file=sys.stderr,
        )
    else:
        print("No inline-markup problems found.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
