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


"""Keep the active R1 conversation and the observations available to tools."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from rpent.r1.compaction import (
    R1_CONTEXT,
    R1Context,
    compact_history,
    estimate_logical_tokens,
)
from rpent.r1.messages import (
    LogicalMessage,
    assistant_message,
    materialize_openai_wire,
    opening_message,
    tool_return_message,
)
from rpent.r1.validation import validate_tool_calls_batch


@dataclass
class EpisodeConversation:
    """Visible messages and validated tool state for one open session."""

    system_prompt: str
    user_message: str
    initial_observation_text: str
    tools: list[dict[str, Any]]
    environment: str
    compaction: R1Context = R1_CONTEXT
    max_parallel_read_calls: int = 8
    enforce_seen_views: bool | None = None
    initial_images: Sequence[bytes] = ()
    initial_image_cameras: Sequence[str] = ()
    messages: list[LogicalMessage] = field(init=False)

    def __post_init__(self) -> None:
        if not self.tools or any(t.get("type") != "function" for t in self.tools):
            raise ValueError("R1 requires OpenAI function tools")
        if self.max_parallel_read_calls < 1:
            raise ValueError("max_parallel_read_calls must be positive")
        self._tool_schemas = {
            t["function"]["name"]: t["function"]["parameters"] for t in self.tools
        }
        self._openai_wire_cache: dict[int, list[dict[str, Any]]] = {}
        self._validators = {
            name: Draft202012Validator(schema)
            for name, schema in self._tool_schemas.items()
        }
        self.messages = [
            opening_message(
                self.system_prompt,
                self.user_message,
                self.initial_observation_text,
                initial_images=self.initial_images,
                initial_image_cameras=self.initial_image_cameras,
            )
        ]

        s0 = 0
        parsed_opening: dict[str, Any] = {}
        try:
            loaded = json.loads(self.initial_observation_text)
            if isinstance(loaded, dict):
                parsed_opening = loaded
        except (TypeError, ValueError):
            parsed_opening = {}
        if isinstance(parsed_opening.get("step"), int):
            s0 = int(parsed_opening["step"])
        elif isinstance(parsed_opening.get("state"), dict) and isinstance(
            parsed_opening["state"].get("step"), int
        ):
            s0 = int(parsed_opening["state"]["step"])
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
            schema = self._tool_schemas.get(tool_name)
            if not isinstance(schema, dict):
                continue
            props = schema.get("properties")
            if not isinstance(props, dict):
                continue
            prop = props.get(prop_name)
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

    def estimate_tokens(self) -> int:
        """Estimate the active request, including tool schemas and image patches."""
        return estimate_logical_tokens(self.messages, self.tools)

    def wire_messages(self, *, inline_base64: bool = False) -> list[dict[str, Any]]:
        """Prepare the retained turns, encoding images only when needed."""
        if not inline_base64:
            return [item for msg in self.messages for item in msg.wire]
        out: list[dict[str, Any]] = []
        for msg in self.messages:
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

    def maybe_compact(
        self, current_tokens: int | None = None, *, force: bool = False
    ) -> bool:
        """Shrink the visible history and release dropped image encodings."""
        kept = compact_history(
            self.messages,
            self.compaction,
            current_tokens=self.estimate_tokens()
            if current_tokens is None
            else current_tokens,
            tools=self.tools,
            force=force,
        )
        if kept is None:
            return False
        self.messages = kept
        active_ids = {id(m) for m in kept}
        self._openai_wire_cache = {
            k: v for k, v in self._openai_wire_cache.items() if k in active_ids
        }
        return True

    def append_assistant(
        self,
        *,
        content: str | None = None,
        reasoning_content: str | None = None,
        tool_calls: list[dict[str, Any]],
    ) -> None:
        """Keep a validated model turn together with its call IDs."""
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
        """Record the receipt and update the views or masks that can be used next."""
        self.messages.append(
            tool_return_message(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                text=text,
                images=images,
            )
        )
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            return
        if not isinstance(data, dict) or data.get("error"):
            return
        if tool_name == "view_env":
            if isinstance(data.get("step"), int):
                self._record_views(data)
        elif tool_name == "execute_actions":
            final_state = data.get("final_state")
            if isinstance(final_state, dict) and isinstance(
                final_state.get("step"), int
            ):
                self.latest_step = final_state["step"]
            elif isinstance(data.get("step"), int):
                self.latest_step = data["step"]
            if isinstance(data.get("observation"), dict):
                self._record_views(data["observation"])
        elif tool_name == "segment":
            mid = data.get("mask_id")
            if isinstance(mid, str) and mid:
                raw_step = data.get("step")
                raw_cam = data.get("camera")
                m_step = (
                    int(raw_step) if isinstance(raw_step, int) else self.latest_step
                )
                m_cam = (
                    str(raw_cam)
                    if isinstance(raw_cam, str) and raw_cam
                    else (self.default_camera or "")
                )
                self.known_mask_ids[mid] = (m_step, m_cam)

    def _record_views(self, observation: Mapping[str, Any]) -> None:
        step = observation.get("step")
        if isinstance(step, int):
            self.latest_step = step
        for item in observation.get("images") or ():
            if isinstance(item, dict) and item.get("camera") not in (
                None,
                "",
                "reference",
            ):
                self.seen_views.add((self.latest_step, str(item["camera"])))
                if self.enforce_seen_views is None:
                    self._seen_views_active = True

    def validate_batch(
        self, calls: Sequence[dict[str, Any]]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Validate one whole model response before dispatching any tool."""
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
