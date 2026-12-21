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

"""Replay synthetic text-only code-policy turns, without executing any actions."""

from __future__ import annotations

import json
from dataclasses import replace
from os.path import commonprefix
from statistics import median
from time import perf_counter_ns

import tiktoken

from rpent.planner.context import (
    AdaptiveHistoryStrategy,
    CellRecord,
    ExecutionLimits,
    HistoryStore,
    ObservationSnapshot,
    ReconstructedHistoryStrategy,
    TextPart,
    TokenBudget,
    TurnContext,
    validate_request,
)
from rpent.prompt.stateless_code import system_prompt
from rpent.prompt.utils import render_template


class _SlidingWindow(ReconstructedHistoryStrategy):
    name = "last_12"

    def _render_timeline_lines(self, ctx: TurnContext) -> list[str]:
        window = HistoryStore()
        for cell in ctx.events.cells[-12:]:
            window.append_cell(replace(cell))
        return super()._render_timeline_lines(replace(ctx, events=window))


def _run(strategy: ReconstructedHistoryStrategy, *, moving: bool) -> None:
    encoding = tiktoken.get_encoding("cl100k_base")
    history = HistoryStore()
    system = strategy.adapt_system_prompt(render_template(system_prompt()))
    tokens = reused = hits = checks = 0
    previous: list[int] = []
    times = []
    expected = {}
    state = {"holding": False}
    for turn in range(1, 121):
        ctx = TurnContext(
            turn=turn,
            task_prompt="Transfer the parts to the tray. Verify each grasp.",
            system_prompt=system,
            events=history,
            observation=ObservationSnapshot(state),
            namespace_epoch=0,
            limits=ExecutionLimits(120, 600, 32),
            budget=TokenBudget(300_000),
            extra_instruction=None,
        )
        start = perf_counter_ns()
        request = strategy.build_request(ctx)
        times.append((perf_counter_ns() - start) / 1e6)
        validate_request(request, max_input_tokens=ctx.budget.window)
        text = "\n".join(
            [
                request.system,
                *(p.text for p in request.items[0].parts if isinstance(p, TextPart)),
            ]
        )
        encoded = encoding.encode_ordinary(text)
        tokens += len(encoded)
        reused += len(commonprefix([previous, encoded]))
        previous = encoded

        # Score the event at its original cell, never a later repeated value.
        for line in text.splitlines():
            if not line.startswith("{"):
                continue
            cell = json.loads(line).get("cell")
            if isinstance(cell, dict):
                cell = cell["cell"]
            if cell in expected and expected[cell] in line:
                hits += 1
        checks += len(expected)

        holding = 8 <= turn % 20 < 16
        state = {
            "step": turn,
            "holding": holding,
            "terminated": False,
            "pose": [turn if moving else turn // 10, 20, 30],
            "objects": ["tray", "bracket", "gear", "cap"],
        }
        if turn % 20 == 5:
            state["error"] = "obstructed"
            expected[turn] = '"error": "obstructed"'
        elif turn % 20 in (8, 16):
            expected[turn] = f'"holding": {json.dumps(holding)}'
        distance = turn if moving else 1
        history.append_cell(
            CellRecord(
                cell_id=turn,
                turn=turn,
                code=f"result = robo.move(dx={distance})",
                calls=(
                    {"tool": "move", "arguments": {"dx": distance}, "result": state},
                ),
            )
        )
    print(
        f"{strategy.name:24} {tokens:>9} tokens  {median(times):.3f} ms median  "
        f"{reused / tokens:.1%} shared  {hits}/{checks} critical events"
    )


if __name__ == "__main__":
    for moving in (False, True):
        print("Changing motion" if moving else "Repeated motion")
        for strategy in (
            ReconstructedHistoryStrategy(),
            _SlidingWindow(),
            AdaptiveHistoryStrategy(),
        ):
            _run(strategy, moving=moving)
