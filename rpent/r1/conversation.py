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


"""Maintain an episode's visible history and exact supervision boundaries.

Trained turns must refer to the same tool observations the planner saw.
Compaction is deterministic and never calls another model. Set record_history
to False to release dropped frames during online training.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from rpent.planner.utils.sdk import json_object
from rpent.r1.compaction import (
    CompactionConfig,
    compact_history,
    estimate_logical_tokens,
)
from rpent.r1.messages import (
    LogicalMessage,
    assistant_message,
    file_id_for,
    materialize_openai_wire,
    opening_message,
    retry_message,
    template_message,
    tool_return_message,
)
from rpent.r1.validation import classify_empty_tool_calls, validate_tool_calls_batch


@dataclass
class EpisodeConversation:
    """Stateful conversation manager shared by RPent standalone rollout and RLinf."""

    system_prompt: str
    user_message: str
    initial_observation_text: str
    tools: list[dict[str, Any]]
    environment: str
    compaction: CompactionConfig | None = None
    max_output_retries: int = 1
    max_parallel_read_calls: int = 8
    enforce_seen_views: bool | None = None
    initial_images: Sequence[bytes] = ()
    initial_image_cameras: Sequence[str] = ()
    record_history: bool = True
    messages: list[LogicalMessage] = field(default_factory=list)
    full_messages: list[LogicalMessage] = field(default_factory=list)
    compaction_events: list[dict[str, Any]] = field(default_factory=list)
    output_retries: int = 0

    def __post_init__(self) -> None:
        if self.max_output_retries < 0:
            raise ValueError("max_output_retries must be >= 0")
        self.max_parallel_read_calls = max(1, int(self.max_parallel_read_calls))
        # Compile each published schema once, just as the native toolkit does.
        self._validators = {
            t["function"]["name"]: Draft202012Validator(t["function"]["parameters"])
            for t in self.tools
            if t.get("type") == "function"
        }
        self._openai_wire_cache: dict[int, list[dict[str, Any]]] = {}
        if not self.messages:
            self.messages = [
                opening_message(
                    self.system_prompt,
                    self.user_message,
                    self.initial_observation_text,
                    initial_images=self.initial_images,
                    initial_image_cameras=self.initial_image_cameras,
                )
            ]
        if self.record_history and not self.full_messages:
            self.full_messages = list(self.messages)

        parsed_opening = json_object(self.initial_observation_text) or {}
        state = parsed_opening.get("state")
        step = parsed_opening.get("step")
        if not isinstance(step, int) and isinstance(state, dict):
            step = state.get("step")
        s0 = int(step) if isinstance(step, int) else 0
        opening_cams: list[str] = []
        if self.initial_image_cameras:
            opening_cams = [str(c) for c in self.initial_image_cameras if c]
        elif isinstance(parsed_opening.get("images"), list):
            opening_cams = [
                str(item["camera"])
                for item in parsed_opening["images"]
                if isinstance(item, dict) and item.get("camera")
            ]
        opening_phys_cams = [c for c in opening_cams if c != "reference"]
        self.default_camera: str | None = self._infer_default_camera(opening_phys_cams)
        self.latest_step: int = s0
        self.seen_views: set[tuple[int, str]] = {(s0, cam) for cam in opening_phys_cams}
        self.known_mask_ids: dict[str, tuple[int, str]] = {}
        if self.enforce_seen_views is None:
            self._seen_views_active: bool = bool(opening_phys_cams)
        else:
            self._seen_views_active = bool(self.enforce_seen_views)

        # Only offline collection stores completed chains.
        self._completed_chains: list[dict[str, Any]] = []
        self._chain_prefix_logical_count: int = len(self.messages)
        self._chain_compaction_event_idx: int | None = None
        self._chain_turn_indices: list[int] = []
        self._total_assistant_turns: int = 0

    @classmethod
    def from_session(
        cls, session: Mapping[str, Any], images: Sequence[bytes], **kwargs: Any
    ) -> EpisodeConversation:
        """Start with the exact task, cameras and schemas returned by the server."""
        return cls(
            system_prompt=session["system_prompt"],
            user_message=session["user_message"],
            initial_observation_text=session["initial_observation"],
            tools=session["tools"],
            environment=session["environment"],
            initial_images=images,
            initial_image_cameras=session.get("image_cameras", ()),
            **kwargs,
        )

    def _infer_default_camera(self, opening_cameras: Sequence[str]) -> str | None:
        excluded = {None, "all", "none", "reference"}
        for tool_name, prop_name in (
            ("segment", "camera"),
            ("back_project", "camera"),
            ("view_env", "camera"),
            ("execute_actions", "observe"),
        ):
            validator = self._validators.get(tool_name)
            if validator is None:
                continue
            prop = validator.schema.get("properties", {}).get(prop_name, {})
            if not isinstance(prop, dict):
                continue
            enum_vals = prop.get("enum")
            if isinstance(enum_vals, list):
                for val in enum_vals:
                    if isinstance(val, str) and val not in excluded:
                        return val
        return opening_cameras[0] if opening_cameras else None

    def images(self) -> list[bytes]:
        """Return all raw binary PNG images across active messages in order."""
        return [img for msg in self.messages for img in msg.images]

    def total_image_tokens(self) -> int:
        return sum(msg.image_tokens for msg in self.messages)

    def estimate_tokens(self, count_text: Callable[[str], int] | None = None) -> int:
        return estimate_logical_tokens(self.messages, self.tools, count_text)

    def prompt_tokens(self, tokenizer: Any) -> int:
        """Count template tokens plus merged vision tokens for a Qwen3.5 request."""
        messages = [template_message(m) for m in self.wire_messages()]
        text = tokenizer.apply_chat_template(
            messages, tools=self.tools, tokenize=False, add_generation_prompt=True
        )
        placeholders = text.count("<|image_pad|>")
        if placeholders != len(self.images()):
            raise ValueError(
                "The template must emit exactly one image placeholder per frame"
            )
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        return len(ids) + self.total_image_tokens() - placeholders

    def all_images_by_id(self) -> dict[str, bytes]:
        """Return deduplicated ``{file_id: png_bytes}`` across lossless ``full_messages``."""
        source = self.full_messages if self.record_history else self.messages
        out: dict[str, bytes] = {}
        for msg in source:
            for img in msg.images:
                fid = file_id_for(img)
                if out.setdefault(fid, img) != img:
                    raise ValueError(f"Conflicting tool image ID {fid}")
        return out

    def _wire_from(
        self, logical_messages: Sequence[LogicalMessage], *, inline_base64: bool
    ) -> list[dict[str, Any]]:
        if not inline_base64:
            return [item for msg in logical_messages for item in msg.wire]
        out: list[dict[str, Any]] = []
        for msg in logical_messages:
            if not msg.images:
                out.extend(msg.wire)
                continue
            key = id(msg)
            cached = self._openai_wire_cache.get(key)
            if cached is None:
                cached = materialize_openai_wire(msg)
                self._openai_wire_cache[key] = cached
            out.extend(cached)
        return out

    def wire_messages(self, *, inline_base64: bool = False) -> list[dict[str, Any]]:
        """Flatten active logical messages into template dicts (or Base64-inlined OpenAI dicts)."""
        return self._wire_from(self.messages, inline_base64=inline_base64)

    def full_wire_messages(
        self, *, inline_base64: bool = False
    ) -> list[dict[str, Any]]:
        """Flatten lossless uncompacted logical messages into template dicts."""
        source = self.full_messages if self.record_history else self.messages
        return self._wire_from(source, inline_base64=inline_base64)

    def _snapshot_chain(
        self,
        logical_messages: Sequence[LogicalMessage],
        *,
        chain_id: int,
        compaction_event_index: int | None,
        prefix_logical_count: int,
        turn_indices: Sequence[int],
        compaction_triggered_after: bool,
    ) -> dict[str, Any]:
        clamped_prefix = min(prefix_logical_count, len(logical_messages))
        prefix_wire_count = sum(
            len(msg.wire) for msg in logical_messages[:clamped_prefix]
        )
        return {
            "chain_id": chain_id,
            "compaction_event_index": compaction_event_index,
            "prefix_logical_count": clamped_prefix,
            "prefix_wire_count": prefix_wire_count,
            "turn_indices": list(turn_indices),
            "compaction_triggered_after": compaction_triggered_after,
            "messages": self._wire_from(logical_messages, inline_base64=False),
        }

    def export_chains(self) -> list[dict[str, Any]]:
        """Return ordered compaction-split chain snapshots for SFT export."""
        chains = list(self._completed_chains)
        if self._chain_turn_indices or not chains:
            chains.append(
                self._snapshot_chain(
                    self.messages,
                    chain_id=len(chains),
                    compaction_event_index=self._chain_compaction_event_idx,
                    prefix_logical_count=self._chain_prefix_logical_count,
                    turn_indices=self._chain_turn_indices,
                    compaction_triggered_after=False,
                )
            )
        return chains

    def maybe_compact(
        self,
        current_tokens: int | None = None,
        *,
        count_text: Callable[[str], int] | None = None,
        force: bool = False,
    ) -> bool:
        """Apply base sliding-window or dynamic batch compaction when budget is exceeded.

        Pass ``force=True`` on Stage-2 context-length overflow so compaction runs
        even when ``CompactionConfig.context_window`` differs from the live server's
        context limit.
        """
        cfg = self.compaction
        if cfg is None:
            return False
        kept = compact_history(
            self.messages,
            cfg,
            current_tokens=current_tokens,
            tools=self.tools,
            count_text=count_text,
            force=force,
        )
        if kept is None:
            return False
        before = self.messages
        self.messages = list(kept.values())
        active_ids = {id(m) for m in self.messages}
        self._openai_wire_cache = {
            k: v for k, v in self._openai_wire_cache.items() if k in active_ids
        }
        event_idx = len(self.compaction_events)
        if self.record_history:
            if self._chain_turn_indices:
                self._completed_chains.append(
                    self._snapshot_chain(
                        before,
                        chain_id=len(self._completed_chains),
                        compaction_event_index=self._chain_compaction_event_idx,
                        prefix_logical_count=self._chain_prefix_logical_count,
                        turn_indices=self._chain_turn_indices,
                        compaction_triggered_after=True,
                    )
                )
            self._chain_prefix_logical_count = len(self.messages)
            self._chain_compaction_event_idx = event_idx
            self._chain_turn_indices = []
        self.compaction_events.append(
            {
                "event_index": event_idx,
                "strategy": cfg.strategy,
                "trigger_tokens": current_tokens,
                "logical_messages_before": len(before),
                "logical_messages_after": len(self.messages),
                "images_before": sum(len(m.images) for m in before),
                "images_after": sum(len(m.images) for m in self.messages),
                "full_messages_count": len(self.full_messages),
            }
        )
        return True

    def _append(self, message: LogicalMessage) -> None:
        self.messages.append(message)
        if self.record_history:
            self.full_messages.append(message)

    def append_assistant(
        self,
        *,
        content: str | None = None,
        reasoning_content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        """Keep a validated model turn together with its call IDs."""
        self._append(
            assistant_message(
                content=content,
                reasoning_content=reasoning_content,
                tool_calls=tool_calls,
            )
        )
        if self.record_history:
            self._chain_turn_indices.append(self._total_assistant_turns)
        self._total_assistant_turns += 1

    def append_tool_result(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        text: str,
        images: Sequence[bytes] = (),
    ) -> None:
        self._commit_tool_result_state(tool_name, text)
        msg = tool_return_message(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            text=text,
            images=images,
        )
        self._append(msg)

    def _record_views(self, observation: Mapping[str, Any]) -> None:
        step = observation.get("step")
        if isinstance(step, int):
            self.latest_step = int(step)
        for item in observation.get("images") or ():
            camera = item.get("camera") if isinstance(item, dict) else None
            if camera and camera != "reference":
                self.seen_views.add((self.latest_step, str(camera)))
                if self.enforce_seen_views is None:
                    self._seen_views_active = True

    def _commit_tool_result_state(self, tool_name: str, text: str) -> None:
        data = json_object(text)
        if not data or data.get("error"):
            return
        if tool_name == "view_env":
            if isinstance(data.get("step"), int):
                self._record_views(data)
        elif tool_name == "execute_actions":
            final_state = data.get("final_state")
            if isinstance(final_state, dict) and isinstance(
                final_state.get("step"), int
            ):
                self.latest_step = int(final_state["step"])
            elif isinstance(data.get("step"), int):
                self.latest_step = int(data["step"])
            if isinstance(data.get("observation"), dict):
                self._record_views(data["observation"])
        elif tool_name == "segment":
            mid = data.get("mask_id")
            if isinstance(mid, str) and mid:
                step, camera = data.get("step"), data.get("camera")
                self.known_mask_ids[mid] = (
                    int(step) if isinstance(step, int) else self.latest_step,
                    camera
                    if isinstance(camera, str) and camera
                    else self.default_camera or "",
                )

    def append_retry_feedback(self, feedback: str) -> None:
        """Append the retry prompt to the live and recorded episode histories."""
        self._append(retry_message(feedback))

    def record_protocol_error_or_retry(
        self, err_kind: str, err_msg: str
    ) -> tuple[str, str, None, bool]:
        """Increment monotonic episode-wide retry counter and append feedback if within budget."""
        self.output_retries += 1
        if self.output_retries <= self.max_output_retries:
            self.append_retry_feedback(err_msg)
            return err_kind, err_msg, None, True
        return err_kind, err_msg, None, False

    def validate_batch(
        self, calls: Sequence[dict[str, Any]], *, raw_text: str = ""
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Validate an online turn without adding offline repair messages."""
        kind, _, args = self._validate(calls, raw_text)
        return kind, args or []

    def _validate(
        self,
        calls: Sequence[dict[str, Any]],
        raw_text: str,
        parse_diag: str | None = None,
    ) -> tuple[str | None, str | None, list[dict[str, Any]] | None]:
        if not calls or parse_diag:
            kind, feedback = classify_empty_tool_calls(raw_text, parse_diag)
            return kind, feedback, None
        enforce_masks = (
            self._seen_views_active or bool(self.known_mask_ids) or len(calls) > 1
        )
        return validate_tool_calls_batch(
            calls,
            self._validators,
            max_parallel_read_calls=self.max_parallel_read_calls,
            seen_views=self.seen_views if self._seen_views_active else None,
            known_mask_ids=self.known_mask_ids if enforce_masks else None,
            latest_step=self.latest_step,
            default_camera=self.default_camera,
        )

    def validate_or_retry_batch(
        self,
        calls: Sequence[dict[str, Any]],
        *,
        raw_text: str = "",
        parse_diag: str | None = None,
    ) -> tuple[str | None, str | None, list[dict[str, Any]] | None, bool]:
        """Validate the batch and record any permitted retry in the collection transcript."""
        err_kind, err_msg, args_list = self._validate(calls, raw_text, parse_diag)
        if err_kind is None:
            return None, None, args_list, False
        return self.record_protocol_error_or_retry(err_kind, err_msg or "")
