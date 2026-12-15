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

from rpent.r1.client import EpisodeClient, EpisodeError, terminal_reason
from rpent.r1.conversation import EpisodeConversation
from rpent.r1.validation import classify_empty_tool_calls


def _tool_calls(raw: Sequence[Any], turn: int) -> list[dict[str, Any]]:
    """Assign deterministic IDs, including when a provider repeats its own IDs."""
    calls = []
    for index, call in enumerate(raw):
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            fn = {}
        calls.append(
            {
                "id": f"call_{turn}_{index}",
                "type": "function",
                "function": {
                    "name": str(fn.get("name") or ""),
                    "arguments": fn.get("arguments", ""),
                },
            }
        )
    return calls


class Episode:
    """The same validated model/tool exchange for online training and offline data."""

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
        self.reason: str | None = None
        self._observe(opening)

    def _observe(self, receipt: dict[str, Any]) -> None:
        reason = terminal_reason(receipt)
        if any(type(receipt.get(k)) is not bool for k in ("success", "truncated")):
            raise EpisodeError(
                "Incomplete simulator receipt",
                kind="tool_infrastructure",
                retryable=False,
            )
        self.success = receipt["success"]
        self.truncated = receipt["truncated"]
        self.progress = receipt.get("progress_score")
        self.terminal = {}
        if reason:
            self.reason = reason
            for key in (
                "reward",
                "reward_components",
                "canvas_sha256",
                "termination_reason",
                "verdict",
                "env_steps",
            ):
                if key in receipt:
                    self.terminal[key] = receipt[key]

    async def step(
        self,
        message: dict[str, Any],
        *,
        finish_reason: str | None = None,
        raw_text: str | None = None,
        parse_diag: str | None = None,
    ) -> str | None:
        """Return a protocol error kind, if any. A truncated reply never causes motion."""
        if self.reason is not None:
            raise RuntimeError("Episode has ended")
        conv = self.conversation
        self.turns += 1
        wire = _tool_calls(message.get("tool_calls") or (), self.turns)
        conv.append_assistant(
            content=message.get("content"),
            reasoning_content=message.get("reasoning_content"),
            tool_calls=wire,
        )
        if finish_reason == "length":
            self.reason = "response_truncated"
            return None
        calls = [call["function"] for call in wire]
        if not calls or parse_diag:
            kind, feedback = classify_empty_tool_calls(
                raw_text or message.get("content") or "",
                parse_diag=parse_diag,
            )
            kind, _, args, retry = conv.record_protocol_error_or_retry(kind, feedback)
        else:
            kind, _, args, retry = conv.validate_or_retry_batch(calls)
        if kind:
            self.errors.append(kind)
            if not retry:
                self.reason = kind
            return kind
        if not args:
            raise ValueError("Expected validated tool calls")
        batch = [(call["name"], value) for call, value in zip(calls, args, strict=True)]
        results = await self.client.execute_batch(self.endpoint, self.session_id, batch)
        for call, (receipt, images) in zip(wire, results, strict=True):
            self._observe(receipt)
            conv.append_tool_result(
                tool_name=call["function"]["name"],
                tool_call_id=call["id"],
                text=receipt["text"],
                images=images,
            )
        return None

    async def finish(self, reason: str = "request_limit") -> dict[str, Any]:
        """Finalize open verifiers once. Never substitute progress for native success."""
        if (
            self._finalize
            and "verdict" not in self.terminal
            and self.reason not in ("terminated", "environment_step_limit", "success")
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
