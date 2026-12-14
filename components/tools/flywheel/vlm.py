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

"""Planner-independent samples for training one VLM response at a time."""

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal, TypedDict


class TurnConversionError(ValueError):
    """Identify a rejected turn by a stable report reason."""

    def __init__(self, reason: str, detail: str) -> None:
        """Attach the report reason to the conversion error."""
        super().__init__(detail)
        self.reason = reason


class VLMText(TypedDict):
    """Text visible to the model, including serialized tool results and state."""

    type: Literal["text"]
    text: str


class VLMImage(TypedDict):
    """An image byte artifact; inline image data is not part of this format."""

    type: Literal["image"]
    # Path is relative to the trajectory root, or the dataset root after export.
    path: str
    media_type: str


class VLMToolCall(TypedDict):
    """A normalized call ID, tool name, and decoded JSON arguments."""

    id: str
    name: str
    arguments: dict[str, Any]


class VLMToolDefinition(TypedDict):
    """Tool declaration using Toolkit's name, description, and schema fields."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class VLMMessage:
    """One message with ordered text/images and optional assistant tool calls."""

    role: Literal["system", "user", "assistant", "tool"]
    content: list[VLMText | VLMImage] = field(default_factory=list)
    tool_calls: list[VLMToolCall] = field(default_factory=list)
    tool_call_id: str | None = None


@dataclass
class VLMSample:
    """One planner turn, with history as input and only target supervised."""

    episode_id: str
    turn_id: str
    # Results of target's calls belong to later samples.
    messages: list[VLMMessage]
    tools: list[VLMToolDefinition]
    target: VLMMessage
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConvertedSample:
    """A sample and its report flags, kept separate from the training data."""

    sample: VLMSample
    compacted: bool = False
    dropped_turns: bool = False
    over_window: bool = False


@dataclass(frozen=True)
class EpisodeSamples:
    """Converted samples, excluded turns, and compaction markers for one episode."""

    samples: list[VLMSample]
    excluded: list[dict[str, Any]]
    compacted_turn_ids: frozenset[str] = frozenset()
    dropped_turn_ids: frozenset[str] = frozenset()
    over_window_turn_ids: frozenset[str] = frozenset()


def artifact_image(data: Any, media_type: Any) -> VLMImage:
    """Validate an image artifact reference and return a portable VLM image."""
    if not (
        isinstance(data, dict)
        and data.get("$type") == "artifact_ref"
        and data.get("kind") == "bytes"
        and isinstance(data.get("path"), str)
        and isinstance(media_type, str)
        and media_type.startswith("image/")
    ):
        raise ValueError("Expected an image byte artifact reference")
    path = PurePosixPath(data["path"])
    if len(path.parts) < 2 or path.parts[0] != "artifacts" or ".." in path.parts:
        raise ValueError(f"Invalid image artifact path: {path}")
    return VLMImage(
        type="image",
        path=data["path"],
        media_type=media_type,
    )
