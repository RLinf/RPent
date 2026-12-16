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


"""Keep the visible R1 conversation and validate tool calls against session state."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from typing import Any, Literal

from jsonschema import Draft202012Validator

from rpent.planner.utils.sdk import json_object
from rpent.r1.compaction import (
    R1_CONTEXT,
    CompactionConfig,
    compact_history,
    estimate_logical_tokens,
)
from rpent.r1.messages import (
    LogicalMessage,
    assistant_message,
    opening_message,
    retry_message,
    tool_return_message,
)
from rpent.r1.validation import (
    DEFAULT_MAX_PARALLEL_READ_CALLS,
    classify_empty_tool_calls,
    rejected_response,
    validate_tool_calls_batch,
)


@dataclass
class Turn:
    """One model reply, ready to dispatch, retry or finish."""

    batch: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    stop_reason: str | None = None
    error: str | None = None
    feedback: str | None = None


@dataclass
class EpisodeConversation:
    """Manage the model's active context for one simulator session."""

    system_prompt: str
    user_message: str
    initial_observation_text: str
    tools: list[dict[str, Any]]
    environment: str
    compaction: CompactionConfig | None = R1_CONTEXT
    max_output_retries: int = 1
    max_parallel_read_calls: int = DEFAULT_MAX_PARALLEL_READ_CALLS
    enforce_seen_views: bool | None = False
    initial_images: Sequence[bytes] = ()
    initial_image_cameras: Sequence[str] = ()
    # RLinf explicitly disables archiving when it opens a session.
    record_history: InitVar[Literal[False]] = False
    messages: list[LogicalMessage] = field(default_factory=list)
    output_retries: int = 0
    opening_result: dict[str, Any] | None = field(init=False, default=None, repr=False)

    def __post_init__(self, record_history: Literal[False]) -> None:
        if record_history:
            raise ValueError("R1 sessions only support record_history=False")
        if self.max_output_retries < 0:
            raise ValueError("max_output_retries must be >= 0")
        self.max_parallel_read_calls = max(1, int(self.max_parallel_read_calls))
        # Compile each published schema once, just as the native toolkit does.
        self._validators = {
            t["function"]["name"]: Draft202012Validator(t["function"]["parameters"])
            for t in self.tools
            if t.get("type") == "function"
        }
        self._openai_wire_cache: dict[int, tuple[dict[str, Any], ...]] = {}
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

        opening = json_object(self.initial_observation_text) or {}
        step = opening.get("step")
        if not isinstance(step, int) and isinstance(opening.get("state"), dict):
            step = opening["state"].get("step")
        self.latest_step = int(step) if isinstance(step, int) else 0
        cameras = self.initial_image_cameras
        if not cameras and isinstance(opening.get("images"), list):
            cameras = [
                i.get("camera") for i in opening["images"] if isinstance(i, dict)
            ]
        physical = [str(c) for c in cameras if c and c != "reference"]
        self.default_camera = self._infer_default_camera(physical)
        self.seen_views = {(self.latest_step, cam) for cam in physical}
        self.known_mask_ids: dict[str, tuple[int, str]] = {}

    @classmethod
    def from_session(
        cls, session: Mapping[str, Any], images: Sequence[bytes], **kwargs: Any
    ) -> EpisodeConversation:
        """Start with the exact task, cameras and schemas returned by the server."""
        if "max_parallel_read_calls" in session:
            limit = session["max_parallel_read_calls"]
            kwargs["max_parallel_read_calls"] = min(
                limit, kwargs.get("max_parallel_read_calls", limit)
            )
        history = cls(
            system_prompt=session["system_prompt"],
            user_message=session["user_message"],
            initial_observation_text=session["initial_observation"],
            tools=session["tools"],
            environment=session["environment"],
            initial_images=images,
            initial_image_cameras=session.get("image_cameras", ()),
            **kwargs,
        )
        if session.get("done"):
            history.opening_result = dict(session)
        return history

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

    def estimate_tokens(self, count_text: Callable[[str], int] | None = None) -> int:
        return estimate_logical_tokens(self.messages, self.tools, count_text)

    def wire_messages(self, *, inline_base64: bool = False) -> list[dict[str, Any]]:
        """Render the active prompt and cache encoded PNGs only while visible."""
        out = []
        for msg in self.messages:
            if inline_base64 and msg.images:
                key = id(msg)
                if key not in self._openai_wire_cache:
                    self._openai_wire_cache[key] = msg.image_wire(inline=True)
                out.extend(self._openai_wire_cache[key])
            else:
                out.extend(msg.wire)
        return out

    def chat_payload(self, *, current_tokens: int | None = None) -> dict[str, Any]:
        """Compact before generation, using the measured prompt length when available."""
        if len(self.messages) > 1:
            self.maybe_compact(current_tokens)
        return {"messages": self.wire_messages(inline_base64=True), "tools": self.tools}

    def maybe_compact(
        self,
        current_tokens: int | None = None,
        *,
        count_text: Callable[[str], int] | None = None,
        force: bool = False,
    ) -> bool:
        """Compact at the policy threshold or after a server rejects the prompt."""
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
        self.messages = kept
        active_ids = {id(m) for m in self.messages}
        self._openai_wire_cache = {
            k: v for k, v in self._openai_wire_cache.items() if k in active_ids
        }
        return True

    def append_assistant(
        self,
        *,
        content: str | None = None,
        reasoning_content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        """Keep a model turn together with its call IDs."""
        self.messages.append(
            assistant_message(
                content=content,
                reasoning_content=reasoning_content,
                tool_calls=tool_calls,
            )
        )

    def append_tool_result(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        text: str,
        images: Sequence[bytes] = (),
    ) -> None:
        self.output_retries = 0
        self._commit_tool_result_state(tool_name, text)
        msg = tool_return_message(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            text=text,
            images=images,
        )
        self.messages.append(msg)

    def _record_views(self, observation: Mapping[str, Any]) -> None:
        step = observation.get("step")
        if isinstance(step, int):
            self.latest_step = int(step)
        for item in observation.get("images") or ():
            camera = item.get("camera") if isinstance(item, dict) else None
            if camera and camera != "reference":
                self.seen_views.add((self.latest_step, str(camera)))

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
        """Show the validation error to the model on its next turn."""
        self.messages.append(retry_message(feedback))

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
        """Apply the same stop and retry rules before either planner runs tools."""
        reason = rejected_response(finish_reason)
        if reason in ("content_filter", "error"):
            return Turn(stop_reason=reason)
        self.append_assistant(
            content=content, reasoning_content=reasoning_content, tool_calls=tool_calls
        )
        if reason:
            return Turn(stop_reason=reason)
        calls = [call["function"] for call in tool_calls]
        # With the R1 training policy an empty call list ends the turn, even
        # when the tokenizer supplied a diagnostic. Success stays environment-owned.
        if not calls:
            return Turn(stop_reason="planner_completed")
        if len({call["id"] for call in tool_calls}) != len(calls):
            error, feedback, args, retry = self.record_protocol_error_or_retry(
                "tool_parallel_violation", "Use a distinct ID for each tool call."
            )
        else:
            error, feedback, args, retry = self.validate_or_retry_batch(
                calls, raw_text=raw_text or content or "", parse_diag=parse_diag
            )
        if error:
            return Turn(
                error=error,
                feedback=feedback if retry else None,
                stop_reason=None if retry else error,
            )
        return Turn(
            batch={
                call["id"]: (call["function"]["name"], value)
                for call, value in zip(tool_calls, args, strict=True)
            }
        )

    def validate_batch(
        self, calls: Sequence[dict[str, Any]], *, raw_text: str = ""
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Validate a turn without changing the conversation."""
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
        check_views = self.enforce_seen_views
        if check_views is None:
            check_views = bool(self.seen_views)
        enforce_masks = (
            check_views or self.max_parallel_read_calls > 1 or len(calls) > 1
        )
        return validate_tool_calls_batch(
            calls,
            self._validators,
            max_parallel_read_calls=self.max_parallel_read_calls,
            seen_views=self.seen_views if check_views else None,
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
        """Validate a batch and append feedback if the retry budget allows it."""
        err_kind, err_msg, args_list = self._validate(calls, raw_text, parse_diag)
        if err_kind is None:
            self.output_retries = 0
            return None, None, args_list, False
        return self.record_protocol_error_or_retry(err_kind, err_msg or "")

    def record_protocol_error_or_retry(
        self, err_kind: str, err_msg: str
    ) -> tuple[str, str, None, bool]:
        """Count consecutive invalid replies until a valid tool call."""
        self.output_retries += 1
        retry = self.output_retries <= self.max_output_retries
        if retry:
            self.append_retry_feedback(err_msg)
        return err_kind, err_msg, None, retry
