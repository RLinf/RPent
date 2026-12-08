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

"""Convert recorded API planner turns to VLM training samples."""

import json
from pathlib import PurePosixPath
from typing import Any

from components.tools.flywheel.vlm import (
    VLMImage,
    VLMMessage,
    VLMSample,
    VLMText,
    VLMToolDefinition,
)
from rpent.planner.utils.sdk import json_object


class TurnConversionError(ValueError):
    """Identify a rejected turn by a stable report reason."""

    def __init__(self, reason: str, detail: str) -> None:
        """Attach the report reason to the conversion error."""
        super().__init__(detail)
        self.reason = reason


def _assistant_message(parts: list[dict[str, Any]]) -> VLMMessage:
    """Build an assistant training message from recorded text and tool calls."""
    message = VLMMessage("assistant")
    for part in parts:
        kind = part["part_kind"]
        if kind == "text":
            if part["content"]:
                message.content.append({"type": "text", "text": part["content"]})
        elif kind == "thinking":
            continue
        elif kind == "tool-call":
            args = part["args"]
            arguments = {} if args is None or args == "" else json_object(args)
            if arguments is None:
                raise TurnConversionError(
                    "invalid_tool_arguments",
                    f"Invalid tool arguments for {part['tool_call_id']}",
                )
            try:
                json.dumps(arguments, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise TurnConversionError(
                    "invalid_tool_arguments",
                    f"Invalid tool arguments for {part['tool_call_id']}",
                ) from exc
            message.tool_calls.append(
                {
                    "id": part["tool_call_id"],
                    "name": part["tool_name"],
                    "arguments": arguments,
                }
            )
        else:
            raise ValueError(f"Unsupported API response part: {kind}")
    return message


def _image(item: dict[str, Any]) -> VLMImage:
    """Convert a recorded image artifact reference into a VLM image."""
    data = item.get("data")
    media_type = item.get("media_type")
    if not (
        item.get("kind") == "binary"
        and isinstance(data, dict)
        and data.get("$type") == "artifact_ref"
        and data.get("kind") == "bytes"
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


def _compact_json(value: Any) -> str:
    """Serialize a JSON-compatible value using Pydantic AI's compact format."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _tool_response_str(content: Any, *, outcome: str) -> str:
    """Format non-multimodal tool-return data to match Pydantic AI."""
    if content is None or content == []:
        response = ""
    elif isinstance(content, str):
        response = content
    else:
        response = _compact_json(content)
    if outcome == "failed":
        return _compact_json({"error": response})
    return response


def _tool_content(part: dict[str, Any]) -> list[VLMText | VLMImage]:
    """Convert a tool result into text and image blocks."""
    content = part["content"]
    outcome = part.get("outcome", "success")
    if not isinstance(outcome, str):
        raise ValueError("Tool return outcome must be a string")
    items = content if isinstance(content, list) else [content]
    images = {
        index: _image(item)
        for index, item in enumerate(items)
        if isinstance(item, dict)
        and item.get("kind")
        in (
            "binary",
            "image-url",
            "audio-url",
            "video-url",
            "document-url",
            "uploaded-file",
        )
    }
    if not images or outcome == "failed":
        if images:
            values = [item for index, item in enumerate(items) if index not in images]
            data: Any = values[0] if len(values) == 1 else values
        else:
            data = content
        return [
            {"type": "text", "text": _tool_response_str(data, outcome=outcome)},
            *images.values(),
        ]
    return [
        images[index]
        if index in images
        else VLMText(
            type="text",
            text=item if isinstance(item, str) else _compact_json(item),
        )
        for index, item in enumerate(items)
    ]


def _retry_prompt_text(content: Any, *, tool_name: str | None) -> str:
    """Format a recorded retry-prompt part to match Pydantic AI."""
    if isinstance(content, str):
        description = (
            f"Validation feedback:\n{content}" if tool_name is None else content
        )
    elif isinstance(content, list) and all(isinstance(err, dict) for err in content):
        errors = []
        for err in content:
            loc = err.get("loc")
            drop_input = tool_name is None and (
                not isinstance(loc, (list, tuple)) or len(loc) <= 1
            )
            excluded = {"ctx", "input"} if drop_input else {"ctx"}
            errors.append({k: v for k, v in err.items() if k not in excluded})
        json_errors = json.dumps(errors, ensure_ascii=False, indent=2, allow_nan=False)
        plural = "s" if len(errors) != 1 else ""
        description = (
            f"{len(errors)} validation error{plural}:\n```json\n{json_errors}\n```"
        )
    else:
        raise ValueError("Unsupported retry-prompt content")
    return f"{description}\n\nFix the errors and try again."


def _request_message(part: dict[str, Any]) -> VLMMessage:
    """Convert one SDK request part into a VLM message."""
    kind = part["part_kind"]
    content = part["content"]
    if kind == "system-prompt":
        message = VLMMessage("system")
    elif kind == "user-prompt":
        message = VLMMessage("user")
    elif kind == "tool-return":
        return VLMMessage(
            "tool", content=_tool_content(part), tool_call_id=part["tool_call_id"]
        )
    elif kind == "retry-prompt":
        tool_name = part.get("tool_name")
        if tool_name is not None and not isinstance(tool_name, str):
            raise ValueError("Retry prompt tool_name must be a string or null")
        message = (
            VLMMessage("tool", tool_call_id=part["tool_call_id"])
            if tool_name is not None
            else VLMMessage("user")
        )
        content = _retry_prompt_text(content, tool_name=tool_name)
    else:
        raise ValueError(f"Unsupported API request part: {kind}")

    items = content if isinstance(content, list) else [content]
    for item in items:
        item_kind = item.get("kind") if isinstance(item, dict) else None
        if item_kind == "binary":
            message.content.append(_image(item))
        elif isinstance(item, str):
            message.content.append({"type": "text", "text": item})
        elif item_kind == "text-content" and kind == "user-prompt":
            message.content.append({"type": "text", "text": item["content"]})
        else:
            raise ValueError(f"Unsupported non-text content in {kind}")
    return message


def api_turn_to_sample(task: dict[str, Any], planner: dict[str, Any]) -> VLMSample:
    """Convert one completed API planner record and its history to a turn sample."""
    if planner["backend"] != "api":
        raise ValueError("Expected a completed API planner turn")
    request, response = planner.get("request"), planner.get("response")
    if planner["status"] != "completed" or not request or not response:
        raise TurnConversionError(
            "incomplete_response", "Expected a completed API planner turn"
        )
    if request["format"] != "pydantic_ai.model_request":
        raise ValueError("Expected a pydantic_ai.model_request")
    if response["format"] != "pydantic_ai.model_response":
        raise ValueError("Expected a pydantic_ai.model_response")
    if (
        request.get("completeness") != "complete"
        or response.get("completeness") != "complete"
    ):
        raise TurnConversionError(
            "incomplete_response", "Expected complete API request and response payloads"
        )
    reply = response.get("data") or {}
    if reply.get("state", "complete") != "complete" or reply.get("finish_reason") in {
        "length",
        "content_filter",
        "error",
    }:
        raise TurnConversionError(
            "incomplete_response", "API response did not finish normally"
        )

    data = request["data"]
    parameters = data["model_request_parameters"]
    if parameters.get("instruction_parts") or parameters.get("native_tools"):
        raise ValueError("Separate API instructions and native tools are unsupported")
    messages = []
    for entry in data["messages"]:
        if entry["kind"] == "response":
            message = _assistant_message(entry["parts"])
            if message.content or message.tool_calls:
                messages.append(message)
        elif entry["kind"] == "request" and not entry.get("instructions"):
            messages.extend(_request_message(part) for part in entry["parts"])
        else:
            raise ValueError("Unsupported API request history")

    target = _assistant_message(reply.get("parts") or [])
    if not (target.content or target.tool_calls):
        raise TurnConversionError(
            "incomplete_response", "API response has no text or tool calls to train on"
        )
    definitions = parameters["function_tools"] + parameters.get("output_tools", [])
    return VLMSample(
        episode_id=task["task_id"],
        turn_id=planner["planner_id"],
        messages=messages,
        tools=[
            VLMToolDefinition(
                name=tool["name"],
                description=tool["description"] or "",
                input_schema=tool["parameters_json_schema"],
            )
            for tool in definitions
        ],
        target=target,
        metadata={"backend": "api", "model": data.get("model")},
    )
