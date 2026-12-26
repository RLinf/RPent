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
import sys

sys.dont_write_bytecode = True

NAMESPACE_TARGET_NAMES = frozenset({"args", "ns", "namespace", "parsed_args"})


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
