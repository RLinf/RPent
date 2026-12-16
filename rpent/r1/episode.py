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
from dataclasses import dataclass, field
from typing import Any

from rpent.r1.client import EpisodeClient, terminal_reason
from rpent.r1.conversation import EpisodeConversation
from rpent.r1.messages import function_call
from rpent.r1.validation import rejected_response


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


def _terminal_details(receipt: dict[str, Any]) -> dict[str, Any]:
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


@dataclass
class Turn:
    """One model reply, ready to dispatch, retry or finish."""

    batch: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    error: str | None = None
    feedback: str | None = None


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
        self.success = opening.get("success", False)
        self.truncated = opening.get("truncated", False)
        self.progress = opening.get("progress_score")
        self.outcome: dict[str, Any] | None = None
        if self.reason:
            # The opening also contains private session metadata and the full prompt.
            self.outcome = _terminal_details(opening)
            for key in ("done", "success", "truncated", "progress_score", "status"):
                if key in opening:
                    self.outcome[key] = opening[key]

    def prepare_turn(
        self,
        *,
        content: str | None,
        reasoning_content: str | None,
        tool_calls: list[dict[str, Any]],
        finish_reason: str | None,
        raw_text: str | None = None,
        parse_diag: str | None = None,
    ) -> Turn:
        """Validate the entire reply before either caller can execute tools."""
        if self.reason is not None:
            raise RuntimeError("Episode has ended")
        self.turns += 1
        self.reason = rejected_response(finish_reason)
        if self.reason in ("content_filter", "error"):
            return Turn()
        conv = self.conversation
        conv.append_assistant(
            content=content, reasoning_content=reasoning_content, tool_calls=tool_calls
        )
        if self.reason:
            return Turn()
        if not tool_calls:
            self.reason = "planner_completed"
            return Turn()
        if len({call["id"] for call in tool_calls}) != len(tool_calls):
            error, feedback, args, retry = conv.record_protocol_error_or_retry(
                "tool_parallel_violation", "Use a distinct ID for each tool call."
            )
        else:
            error, feedback, args, retry = conv.validate_or_retry_batch(
                [call["function"] for call in tool_calls],
                raw_text=raw_text or content or "",
                parse_diag=parse_diag,
            )
        if error:
            self.errors.append(error)
            if not retry:
                self.reason = error
            return Turn(error=error, feedback=feedback if retry else None)
        return Turn(
            batch={
                call["id"]: (call["function"]["name"], value)
                for call, value in zip(tool_calls, args, strict=True)
            }
        )

    async def execute_turn(
        self, turn: Turn, *, include_terminal: bool
    ) -> dict[str, str]:
        """Dispatch one validated batch and return each tool's text by call ID."""
        results = await self.client.execute_batch(
            self.endpoint, self.session_id, list(turn.batch.values())
        )
        if not results or len(results) != len(turn.batch):
            raise ValueError("Expected one result per tool call")
        # Check every receipt before publishing any of the batch.
        reasons = [terminal_reason(meta) for meta, _ in results]
        texts = {
            cid: meta["text"]
            for cid, (meta, _) in zip(turn.batch, results, strict=True)
        }
        for cid, (receipt, images), reason in zip(
            turn.batch, results, reasons, strict=True
        ):
            self.progress = receipt.get("progress_score", self.progress)
            # The trainer records the final observation. The agent returns it separately.
            if reason is None or include_terminal:
                self.conversation.append_tool_result(
                    tool_name=turn.batch[cid][0],
                    tool_call_id=cid,
                    text=texts[cid],
                    images=images,
                )
            if reason:
                self.reason = reason
                self.outcome = receipt
                self.success = receipt.get("success", False)
                self.truncated = receipt.get("truncated", False)
                break
        return texts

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
        turn = self.prepare_turn(
            content=message.get("content"),
            reasoning_content=message.get("reasoning_content"),
            tool_calls=_tool_calls(message.get("tool_calls") or (), self.turns + 1),
            finish_reason=finish_reason,
            raw_text=raw_text,
            parse_diag=parse_diag,
        )
        if turn.batch:
            await self.execute_turn(turn, include_terminal=True)
        return turn.error

    async def finish(self, reason: str = "request_limit") -> dict[str, Any]:
        """Finalize open verifiers once. Never substitute progress for native success."""
        if (
            self._finalize
            and self.turns
            and not self.success
            and "verdict" not in (self.outcome or {})
            and (self.reason or reason) in ("request_limit", "environment_step_limit")
        ):
            verdict, steps, self.truncated = await self.client.finalize_episode(
                self.endpoint, self.session_id
            )
            self.success = verdict == "success"
            self.outcome = {
                **(self.outcome or {}),
                "done": True,
                "success": self.success,
                "truncated": self.truncated,
                "verdict": verdict,
                "env_steps": steps,
            }
            if self.success:
                self.reason = "success"
        self.reason = self.reason or reason
        return {
            "success": self.success,
            "truncated": self.truncated,
            "progress_score": self.progress,
            "turns": self.turns,
            "termination_reason": self.reason,
            "invalid_tool_turns": len(self.errors),
            "protocol_error_kinds": list(self.errors),
            **_terminal_details(self.outcome or {}),
        }
