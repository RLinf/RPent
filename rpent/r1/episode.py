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


"""Apply one model reply to one simulator. The caller owns sampling and timeouts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rpent.r1.client import EpisodeClient, terminal_reason
from rpent.r1.conversation import EpisodeConversation, Turn
from rpent.r1.messages import function_call


def _tool_calls(raw: Sequence[Any], turn: int) -> list[dict[str, Any]]:
    """Number calls per turn without hiding duplicate IDs in a batch."""
    calls = []
    ids: dict[str, str] = {}
    for index, call in enumerate(raw):
        if not isinstance(call, dict):
            call = {}
        fn = call.get("function")
        if not isinstance(fn, dict):
            fn = {}
        cid = f"call_{turn}_{index}"
        source = call.get("id")
        if isinstance(source, str) and source:
            cid = ids.setdefault(source, cid)
        calls.append(
            function_call(
                cid,
                str(fn.get("name") or ""),
                fn.get("arguments", ""),
            )
        )
    return calls


def terminal_details(receipt: dict[str, Any]) -> dict[str, Any]:
    """Keep private evaluation fields separate from prompts and session metadata."""
    keys = (
        "reward",
        "reward_components",
        "canvas_sha256",
        "termination_reason",
        "verdict",
        "env_steps",
    )
    return {key: receipt[key] for key in keys if key in receipt}


def record_results(
    history: EpisodeConversation,
    turn: Turn,
    results: Sequence[tuple[dict[str, Any], list[bytes]]],
    *,
    include_terminal: bool,
) -> tuple[str | None, dict[str, Any]]:
    """Check the whole batch before publishing feedback. Keep terminal rewards private."""
    if len(turn.batch) != len(results) or not results:
        raise ValueError("Expected one result per tool call")
    reasons = [terminal_reason(receipt) for receipt, _ in results]
    for cid, (receipt, images), reason in zip(
        turn.batch, results, reasons, strict=True
    ):
        # The trainer records the last observation. The SDK returns it separately.
        if reason is None or include_terminal:
            history.append_tool_result(
                tool_name=turn.batch[cid][0],
                tool_call_id=cid,
                text=receipt["text"],
                images=images,
            )
        if reason:
            return reason, receipt
    return None, results[-1][0]


class Episode:
    """Validate model replies and track simulator outcomes for one online episode."""

    def __init__(
        self,
        client: EpisodeClient,
        endpoint: str,
        opening: dict[str, Any],
        images: Sequence[bytes],
        **conversation_options: Any,
    ):
        self.client = client
        self.endpoint = endpoint
        self.session_id = opening["session_id"]
        self.conversation = EpisodeConversation.from_session(
            opening, images, **conversation_options
        )
        self._finalize = bool(opening.get("finalize_on_exit"))
        self.turns = 0
        self.errors: list[str] = []
        self.reason = terminal_reason(opening)
        self._observe(opening)

    def _observe(self, receipt: dict[str, Any]) -> None:
        self.success = receipt.get("success", False)
        self.truncated = receipt.get("truncated", False)
        self.progress = receipt.get("progress_score")
        self.terminal = terminal_details(receipt) if self.reason else {}

    async def step(
        self,
        message: dict[str, Any],
        *,
        finish_reason: str | None,
        raw_text: str | None = None,
        parse_diag: str | None = None,
    ) -> str | None:
        """Submit a complete reply with its separate generation stop reason.

        Return the protocol error, if any. Check `reason` to see if the
        episode ended. Pass None only for sources without a finish reason.
        """
        if self.reason is not None:
            raise RuntimeError("Episode has ended")
        conv = self.conversation
        self.turns += 1
        turn = conv.prepare_turn(
            content=message.get("content"),
            reasoning_content=message.get("reasoning_content"),
            tool_calls=_tool_calls(message.get("tool_calls") or (), self.turns),
            finish_reason=finish_reason,
            raw_text=raw_text,
            parse_diag=parse_diag,
        )
        self.reason = turn.stop_reason
        if turn.error:
            self.errors.append(turn.error)
        if not turn.batch:
            return turn.error
        results = await self.client.execute_batch(
            self.endpoint, self.session_id, list(turn.batch.values())
        )
        self.reason, receipt = record_results(
            conv, turn, results, include_terminal=True
        )
        self._observe(receipt)
        return None

    async def finish(self, reason: str = "request_limit") -> dict[str, Any]:
        """Finalize open verifiers once. Never substitute progress for native success."""
        if (
            self._finalize
            and self.turns
            and not self.success
            and "verdict" not in self.terminal
            and (self.reason or reason) in ("request_limit", "environment_step_limit")
        ):
            verdict, steps, self.truncated = await self.client.finalize_episode(
                self.endpoint, self.session_id
            )
            self.terminal.update(verdict=verdict, env_steps=steps)
            self.success = verdict == "success"
        self.reason = self.reason or ("success" if self.success else reason)
        return {
            "success": self.success,
            "truncated": self.truncated,
            "progress_score": self.progress,
            "turns": self.turns,
            "termination_reason": self.reason,
            "invalid_tool_turns": len(self.errors),
            "protocol_error_kinds": list(self.errors),
            **self.terminal,
        }
