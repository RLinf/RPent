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

"""Unit tests for shared terminal input helpers."""

from __future__ import annotations

import queue

import pytest

from rpent.cli import tui
from rpent.utils.terminal_input import QUIT_TOKENS, next_user_line


def test_quit_tokens_and_tui_reexport() -> None:
    assert QUIT_TOKENS == frozenset({"/quit", "/exit", "/q"})
    assert tui.QUIT_TOKENS is QUIT_TOKENS
    assert tui.next_user_line is next_user_line


def test_next_user_line_skips_blank_and_trims() -> None:
    q: queue.Queue[str | None] = queue.Queue()
    q.put("")
    q.put("   \t  ")
    q.put("  pick up the cup  ")
    assert next_user_line(q) == "pick up the cup"


def test_next_user_line_returns_none_on_eof() -> None:
    q: queue.Queue[str | None] = queue.Queue()
    q.put(None)
    assert next_user_line(q) is None


@pytest.mark.parametrize("token", ["/quit", "/QUIT", " /Exit ", "/q"])
def test_next_user_line_returns_none_on_quit_tokens(token: str) -> None:
    q: queue.Queue[str | None] = queue.Queue()
    q.put(token)
    assert next_user_line(q) is None
