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

"""Unified conversation history and pure item builders for planner strategies."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.planner.context.prefix_compaction import (
    RETRY_FEEDBACK_PREFIX,
    file_id_for,
    next_prompt_tokens,
    request_token_size,
)
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    ExecutionLimits,
    Request,
    TokenBudget,
    TurnContext,
    validate_request,
)
from rpent.planner.context.types import (
    PYTHON_TOOL_NAME,
    ImagePart,
    InputTokenBudgetExceeded,
    Item,
    ObservationSnapshot,
    Part,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    dump_json_strict,
    infer_image_media_type,
    sanitize_json_value,
)

if TYPE_CHECKING:
    from rpent.tools.observation import CameraMetadata

DEFAULT_TOOL_IMAGE_ENVELOPE: tuple[str, str] = ("", "")
TAGGED_TOOL_IMAGE_ENVELOPE: tuple[str, str] = (
    "<tool_response>\n",
    "\n</tool_response>",
)


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
        return parsed if isinstance(parsed, dict) else {"_raw": raw}
    return {} if raw is None else {"_raw": raw}


def _frame_parts(
    tag: str,
    attributes: str,
    image: bytes,
    *,
    media_type: str | None = None,
) -> list[Part]:
    fid = file_id_for(image)
    return [
        TextPart(f'<{tag} {attributes} file_id="{fid}">'),
        ImagePart(data=image, media_type=media_type or infer_image_media_type(image)),
        TextPart(f"</{tag}>"),
    ]


def _opening_item(
    user_message: str,
    initial_observation_text: str = "",
    initial_images: Sequence[bytes] = (),
    initial_image_cameras: Sequence[str] = (),
    initial_image_metadata: Sequence[CameraMetadata] = (),
    *,
    turn: int | None = 1,
) -> Item | None:
    if user_message and initial_observation_text:
        text = f"{user_message}\n\n{initial_observation_text}"
    else:
        text = user_message or initial_observation_text
    image_pairs = tuple(
        (
            bytes(img),
            initial_image_metadata[i] if i < len(initial_image_metadata) else None,
        )
        for i, img in enumerate(initial_images)
        if img
    )
    if not text and not image_pairs:
        return None
    if not image_pairs:
        return Item(role="user", parts=(TextPart(text),), turn=turn)
    if len(initial_image_cameras) == len(image_pairs):
        cameras = [str(c) for c in initial_image_cameras]
    else:
        obs_images = (_json_object(initial_observation_text) or {}).get("images")
        obs_fallback = (
            obs_images
            if isinstance(obs_images, list)
            and len(obs_images) == len(image_pairs)
            and all(isinstance(entry, dict) for entry in obs_images)
            else None
        )
        cameras = []
        for i, (_, meta) in enumerate(image_pairs):
            if meta is not None and meta.camera:
                cameras.append(str(meta.camera))
            elif obs_fallback is not None:
                cameras.append(str(obs_fallback[i].get("camera", f"cam_{i}")))
            else:
                cameras.append(f"cam_{i}")
    parts: list[Part] = [TextPart(text + "\n")] if text else []
    for (image, meta), camera in zip(image_pairs, cameras, strict=True):
        parts.extend(
            _frame_parts(
                "observation",
                f'step="0" camera="{camera}"',
                image,
                media_type=meta.media_type if meta is not None else None,
            )
        )
    return Item(role="user", parts=tuple(parts), turn=turn)


def _assistant_item(
    *,
    content: str | None,
    reasoning_content: str | None,
    tool_calls: Sequence[dict[str, Any]] | None,
    turn: int | None = None,
) -> Item:
    parts: list[Part] = []
    if isinstance(reasoning_content, str) and reasoning_content.strip():
        parts.append(ThinkingPart(reasoning_content.strip()))
    if isinstance(content, str) and content.strip():
        parts.append(TextPart(content.strip()))
    for call in tool_calls or ():
        fn = call.get("function") or {}
        raw_args = fn.get("arguments")
        parts.append(
            ToolCallPart(
                call_id=str(call.get("id") or ""),
                name=str(fn.get("name") or ""),
                arguments=_parse_tool_arguments(raw_args),
                raw_arguments=raw_args if isinstance(raw_args, str) else None,
            )
        )
    return Item(role="assistant", parts=tuple(parts), turn=turn)


def _tool_return_item(
    *,
    tool_name: str,
    tool_call_id: str,
    text: str,
    images: Sequence[bytes],
    image_envelope: tuple[str, str],
    image_metadata: Sequence[CameraMetadata] = (),
    turn: int | None = None,
) -> Item:
    frame_pairs = tuple(
        (
            bytes(img),
            image_metadata[i] if i < len(image_metadata) else None,
        )
        for i, img in enumerate(images)
        if img
    )
    ids = [file_id_for(image) for image, _ in frame_pairs]
    payload = json.dumps(
        [text, *(f"See file {fid}." for fid in ids)],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    parts: list[Part] = [
        ToolResultPart(
            call_id=tool_call_id, name=tool_name, content=payload, is_error=False
        )
    ]
    if frame_pairs:
        open_tag, close_tag = image_envelope
        if open_tag:
            parts.append(TextPart(open_tag))
        attrs = f'tool_name="{tool_name}" tool_call_id="{tool_call_id}"'
        for image, meta in frame_pairs:
            parts.extend(
                _frame_parts(
                    "tool_result",
                    attrs,
                    image,
                    media_type=meta.media_type if meta is not None else None,
                )
            )
        if close_tag:
            parts.append(TextPart(close_tag))
    return Item(role="tool", parts=tuple(parts), turn=turn)


def _retry_item(
    feedback: str,
    pending_calls: Sequence[tuple[str, str]],
    *,
    turn: int | None = None,
) -> Item:
    text = f"{RETRY_FEEDBACK_PREFIX}{feedback}\n\nFix the errors and try again."
    if pending_calls:
        return Item(
            role="tool",
            parts=tuple(
                ToolResultPart(call_id=cid, name=name, content=text, is_error=True)
                for cid, name in pending_calls
            ),
            turn=turn,
        )
    return Item(role="user", parts=(TextPart(text),), turn=turn)


@dataclass
class ConversationHistory:
    """Unified multi-turn conversation store driving any ``BaseContextStrategy``."""

    system_prompt: str
    task_prompt: str = ""
    tools: tuple[Mapping[str, Any], ...] | None = None
    strategy: BaseContextStrategy | None = None
    context_window: int | None = None
    tool_image_envelope: tuple[str, str] = DEFAULT_TOOL_IMAGE_ENVELOPE
    count_text: Callable[[str], int] | None = None
    count_image_tokens: Callable[[bytes], int] | None = None
    items: list[Item] = field(default_factory=list)
    compaction_count: int = 0
    last_usage: int = 0

    _rendered_system: str = field(init=False)
    _last_usage_item_count: int | None = field(init=False, default=None)
    _last_usage_system: str = field(init=False, default="")
    _next_act_index: int = field(init=False, default=0)
    _cell_count: int = field(init=False, default=0)
    _count_text: Callable[[str], int] | None = field(init=False, default=None)
    _count_image_tokens: Callable[[bytes], int] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.context_window is not None and (
            isinstance(self.context_window, bool)
            or not isinstance(self.context_window, int)
            or self.context_window < 1
        ):
            raise ValueError("context_window must be a positive integer")
        if self.tools is not None and not isinstance(self.tools, tuple):
            self.tools = tuple(self.tools)
        self._rendered_system = self.system_prompt
        if self.strategy is not None:
            strat_text, strat_img = self.strategy.token_counters()
            self._count_text = (
                self.count_text if self.count_text is not None else strat_text
            )
            self._count_image_tokens = (
                self.count_image_tokens
                if self.count_image_tokens is not None
                else strat_img
            )
        else:
            self._count_text = self.count_text
            self._count_image_tokens = self.count_image_tokens

    @property
    def rendered_system(self) -> str:
        """Currently rendered system prompt (possibly adapted by the strategy)."""
        return self._rendered_system

    @property
    def cell_count(self) -> int:
        """Number of executed Python cells recorded in this history."""
        return self._cell_count

    @property
    def total_act_calls(self) -> int:
        """Total number of ``robo.*`` ACT calls recorded across all cells."""
        return self._next_act_index

    def cell_summary_messages(self) -> list[dict[str, Any]]:
        """Project compact summary dicts for assistant notes and Python cells from ``items``."""
        summaries: list[dict[str, Any]] = []
        for item in self.items:
            if item.role == "assistant":
                if any(isinstance(part, ToolCallPart) for part in item.parts):
                    continue
                text = "\n".join(
                    part.text.strip()
                    for part in item.parts
                    if isinstance(part, TextPart) and part.text.strip()
                )
                if text:
                    summaries.append(
                        {
                            "role": "assistant",
                            "turn": item.turn,
                            "text": text,
                        }
                    )
            elif item.role == "tool":
                for part in item.parts:
                    if (
                        isinstance(part, ToolResultPart)
                        and part.name == PYTHON_TOOL_NAME
                        and isinstance(part.content, Mapping)
                        and isinstance(part.content.get("cell"), Mapping)
                    ):
                        cell = part.content["cell"]
                        summaries.append(
                            {
                                "role": "cell",
                                "turn": cell.get("turn", item.turn),
                                "cell_id": cell.get("cell_id"),
                                "code": cell.get("code", ""),
                                "stop_reason": cell.get("stop_reason", "completed"),
                                "error": cell.get("error"),
                                "finished": bool(cell.get("finished", False)),
                            }
                        )
        return summaries

    def append_opening(
        self,
        user_message: str,
        initial_observation_text: str = "",
        initial_images: Sequence[bytes] = (),
        initial_image_cameras: Sequence[str] = (),
        initial_image_metadata: Sequence[CameraMetadata] = (),
        *,
        turn: int | None = 1,
    ) -> None:
        """Append the opening user message and optional initial observation/images."""
        item = _opening_item(
            user_message,
            initial_observation_text,
            initial_images,
            initial_image_cameras,
            initial_image_metadata,
            turn=turn,
        )
        if item is not None:
            self.items.append(item)

    def append_turn_observation(
        self,
        observation: ObservationSnapshot,
        *,
        turn: int,
        memo: Mapping[str, Any] | None = None,
        limits: ExecutionLimits | None = None,
        cells_executed: int | None = None,
        task_prompt: str | None = None,
        extra_instruction: str | None = None,
    ) -> None:
        """Append a user turn carrying structured context, observation images, and instruction."""
        parts: list[Part] = []
        obs_payload: Any = (
            sanitize_json_value(observation.state)
            if observation.state is not None
            else observation.text.strip()
        )
        has_structured_context = (
            memo is not None
            or limits is not None
            or cells_executed is not None
            or (task_prompt is not None and bool(task_prompt.strip()))
        )
        if has_structured_context:
            context_block: dict[str, Any] = {
                "turn": turn,
                "observation": obs_payload,
            }
            if task_prompt is not None and task_prompt.strip():
                context_block["task"] = task_prompt.strip()
            if memo is not None:
                context_block["memo"] = sanitize_json_value(memo)
            if limits is not None:
                limits_dict: dict[str, Any] = {
                    "max_cells": limits.max_turns,
                    "timeout_s": limits.code_timeout_s,
                    "max_act_calls": limits.code_max_calls,
                }
                if limits.wall_timeout_s is not None:
                    limits_dict["wall_timeout_s"] = limits.wall_timeout_s
                context_block["limits"] = limits_dict
                executed = (
                    self._cell_count if cells_executed is None else cells_executed
                )
                context_block["budget"] = {
                    "task_cells_limit": limits.max_turns,
                    "task_cells_executed": executed,
                    "task_cells_remaining": max(0, limits.max_turns - executed),
                }
            elif cells_executed is not None:
                context_block["budget"] = {
                    "task_cells_executed": cells_executed,
                }
            parts.append(TextPart(dump_json_strict(context_block)))
        else:
            obs_text = observation.text.strip()
            if obs_text:
                parts.append(TextPart(obs_text))

        valid_images = tuple(img for img in observation.images if img.data)
        if valid_images:
            step = (
                observation.step_index if observation.step_index is not None else turn
            )
            for idx, img in enumerate(valid_images):
                camera = (
                    (img.metadata.camera or f"cam_{idx}")
                    if img.metadata is not None
                    else (img.label or f"cam_{idx}")
                )
                parts.extend(
                    _frame_parts(
                        "observation",
                        f'step="{step}" camera="{camera}"',
                        img.data,
                        media_type=img.media_type,
                    )
                )
        if extra_instruction and extra_instruction.strip():
            parts.append(TextPart(f"INSTRUCTION:\n{extra_instruction.strip()}"))
        if parts:
            self.items.append(Item(role="user", parts=tuple(parts), turn=turn))

    def append_assistant(
        self,
        *,
        content: str | None = None,
        reasoning_content: str | None = None,
        tool_calls: Sequence[dict[str, Any]] | None = None,
        turn: int | None = None,
    ) -> None:
        """Append an assistant item when it contains at least one non-empty part."""
        item = _assistant_item(
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
            turn=turn,
        )
        if item.parts:
            self.items.append(item)

    def append_tool_result(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        text: str,
        images: Sequence[bytes] = (),
        image_metadata: Sequence[CameraMetadata] = (),
        turn: int | None = None,
    ) -> None:
        """Append a tool result item with optional framed images."""
        self.items.append(
            _tool_return_item(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                text=text,
                images=images,
                image_envelope=self.tool_image_envelope,
                image_metadata=image_metadata,
                turn=turn,
            )
        )

    def append_cell(
        self,
        *,
        cell_id: int,
        turn: int,
        code: str,
        calls: Sequence[Mapping[str, Any]] = (),
        elapsed_s: float = 0.0,
        stop_reason: str = "completed",
        error: str | None = None,
        finished: bool = False,
        assistant_note: str | None = None,
    ) -> tuple[int, int]:
        """Record a paired Python cell assistant call and structured tool result."""
        call_id = f"cell_{cell_id:06d}"
        safe_calls = tuple(sanitize_json_value(c) for c in calls)
        start = self._next_act_index
        end = start + len(safe_calls)
        act_range = (start, end)
        self._next_act_index = end
        self._cell_count += 1

        cleaned_note = (
            assistant_note.strip()
            if isinstance(assistant_note, str) and assistant_note.strip()
            else None
        )
        assistant_parts: list[Part] = []
        if cleaned_note:
            assistant_parts.append(TextPart(cleaned_note))
        assistant_parts.append(
            ToolCallPart(
                call_id=call_id,
                name=PYTHON_TOOL_NAME,
                arguments={"code": code},
            )
        )
        self.items.append(
            Item(role="assistant", parts=tuple(assistant_parts), turn=turn)
        )

        cell_payload: dict[str, Any] = {
            "cell_id": call_id,
            "cell": cell_id,
            "turn": turn,
            "code": code,
            "act_range": [start, end],
            "elapsed_s": elapsed_s,
            "stop_reason": stop_reason,
            "error": error,
            "finished": finished,
        }
        if cleaned_note:
            cell_payload["assistant_note"] = cleaned_note
        self.items.append(
            Item(
                role="tool",
                parts=(
                    ToolResultPart(
                        call_id=call_id,
                        name=PYTHON_TOOL_NAME,
                        content={"cell": cell_payload, "calls": list(safe_calls)},
                        is_error=bool(error),
                    ),
                ),
                turn=turn,
            )
        )
        return act_range

    def append_note(self, turn: int, note: str) -> None:
        """Record a no-code assistant note for ``turn``."""
        cleaned = note.strip()
        if cleaned:
            self.items.append(
                Item(role="assistant", parts=(TextPart(cleaned),), turn=turn)
            )

    def append_retry(self, feedback: str, *, turn: int | None = None) -> None:
        """Append validation retry feedback paired to any pending tool calls."""
        self.items.append(_retry_item(feedback, self.pending_tool_calls(), turn=turn))

    def pending_tool_calls(self) -> list[tuple[str, str]]:
        """Return unanswered ``(call_id, name)`` pairs from the trailing assistant turn."""
        answered: set[str] = set()
        for item in reversed(self.items):
            if item.role == "tool":
                for part in item.parts:
                    if isinstance(part, ToolResultPart):
                        answered.add(part.call_id)
            elif item.role == "assistant":
                return [
                    (part.call_id, part.name)
                    for part in item.parts
                    if isinstance(part, ToolCallPart) and part.call_id not in answered
                ]
            else:
                break
        return []

    def _reset_usage(self) -> None:
        self.last_usage = 0
        self._last_usage_item_count = None
        self._last_usage_system = ""

    def record_usage(self, input_tokens: int) -> None:
        """Record prompt input token usage anchored to the current history snapshot."""
        tokens = int(input_tokens)
        if tokens > 0:
            self.last_usage = tokens
            self._last_usage_item_count = len(self.items)
            self._last_usage_system = self._rendered_system
        else:
            self._reset_usage()

    def _commit_compacted(self, req: Request) -> None:
        self.items = list(req.items)
        self._rendered_system = req.system
        self._reset_usage()
        self.compaction_count += 1

    def build_turn_request(
        self,
        *,
        turn: int,
        tools: Sequence[Mapping[str, Any]] | None = None,
        observation: ObservationSnapshot | None = None,
        memo: Mapping[str, Any] | None = None,
        limits: ExecutionLimits | None = None,
        extra_instruction: str | None = None,
        output_dir: Path | None = None,
        force: bool = False,
        enforce_window: bool = False,
    ) -> tuple[Request, bool]:
        """Build the model ``Request`` for ``turn`` via the configured strategy.

        Returns ``(request, compacted)``.
        """
        ctx_tools = self.tools if tools is None else tuple(tools)
        effective_tools = (
            ctx_tools
            if ctx_tools is not None
            else (self.strategy.default_tools() if self.strategy is not None else None)
        )
        raw_items = tuple(self.items)
        prev_wire_req = Request(system=self._rendered_system, items=raw_items)

        if self.strategy is None:
            if enforce_window:
                validate_request(prev_wire_req, max_input_tokens=self.context_window)
            return prev_wire_req, False

        anchor_items: int | None = None
        use_last_usage = not force and self.last_usage > 0
        if use_last_usage and self._last_usage_item_count is not None:
            if (
                self._last_usage_item_count <= len(raw_items)
                and self._last_usage_system == self._rendered_system
            ):
                anchor_items = self._last_usage_item_count
            else:
                use_last_usage = False
        current_tokens = (
            None
            if not use_last_usage
            else next_prompt_tokens(
                prev_wire_req,
                effective_tools or (),
                self.last_usage,
                anchor_items=anchor_items,
                count_text=self._count_text,
                count_image_tokens_fn=self._count_image_tokens,
            )
        )
        budget = (
            TokenBudget(window=self.context_window)
            if self.context_window is not None
            else None
        )
        ctx = TurnContext(
            turn=turn,
            system_prompt=self._rendered_system,
            items=raw_items,
            task_prompt=self.task_prompt,
            tools=ctx_tools,
            observation=observation,
            memo={} if memo is None else memo,
            limits=limits,
            budget=budget,
            current_tokens=current_tokens,
            force_compact=force,
            extra_instruction=extra_instruction,
            output_dir=output_dir,
            count_text=self._count_text,
            count_image_tokens=self._count_image_tokens,
        )
        req = self.strategy.build_request(ctx)

        if not self.strategy.persist_history:
            validate_request(
                req,
                max_input_tokens=self.context_window if enforce_window else None,
            )
            return req, False

        items_changed = req.items != raw_items
        system_changed = req.system != self._rendered_system

        def _try_force_compact(
            exc: InputTokenBudgetExceeded,
        ) -> tuple[Request, bool]:
            assert self.strategy is not None
            forced_req = self.strategy.build_request(
                replace(ctx, force_compact=True, current_tokens=None)
            )
            forced_after = request_token_size(
                forced_req,
                effective_tools,
                count_text=self._count_text,
                count_image_tokens_fn=self._count_image_tokens,
            )
            before_key = request_token_size(
                prev_wire_req,
                effective_tools,
                count_text=self._count_text,
                count_image_tokens_fn=self._count_image_tokens,
            )
            if not (forced_after < before_key):
                raise exc
            validate_request(forced_req, max_input_tokens=self.context_window)
            if forced_req.items != raw_items:
                self._commit_compacted(forced_req)
                return forced_req, True
            self._rendered_system = forced_req.system
            self._reset_usage()
            return forced_req, False

        if force:
            if not items_changed and not system_changed:
                if enforce_window:
                    validate_request(
                        prev_wire_req, max_input_tokens=self.context_window
                    )
                return prev_wire_req, False
            after_key = request_token_size(
                req,
                effective_tools,
                count_text=self._count_text,
                count_image_tokens_fn=self._count_image_tokens,
            )
            before_key = request_token_size(
                prev_wire_req,
                effective_tools,
                count_text=self._count_text,
                count_image_tokens_fn=self._count_image_tokens,
            )
            if not (after_key < before_key):
                if enforce_window:
                    validate_request(
                        prev_wire_req, max_input_tokens=self.context_window
                    )
                return prev_wire_req, False
            validate_request(
                req,
                max_input_tokens=self.context_window if enforce_window else None,
            )
            if items_changed:
                self._commit_compacted(req)
                return req, True
            self._rendered_system = req.system
            self._reset_usage()
            return req, False

        if not items_changed and not system_changed:
            if enforce_window and self.context_window is not None:
                try:
                    validate_request(
                        prev_wire_req, max_input_tokens=self.context_window
                    )
                except InputTokenBudgetExceeded as exc:
                    return _try_force_compact(exc)
            elif enforce_window:
                validate_request(prev_wire_req)
            return prev_wire_req, False

        if enforce_window and self.context_window is not None:
            try:
                validate_request(req, max_input_tokens=self.context_window)
            except InputTokenBudgetExceeded as exc:
                return _try_force_compact(exc)
        elif items_changed or enforce_window:
            validate_request(req)

        if items_changed:
            self._commit_compacted(req)
            return req, True

        self._rendered_system = req.system
        self._reset_usage()
        return req, False
