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

"""Convert recorded Codex code-policy episodes to VLM training samples."""

import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime
from typing import Any

from components.tools.flywheel.vlm import (
    ConvertedSample,
    EpisodeSamples,
    TurnConversionError,
    VLMImage,
    VLMMessage,
    VLMSample,
    VLMText,
    VLMToolCall,
    VLMToolDefinition,
    artifact_image,
)
from rpent.tools.base import finish_payload

_COMPACTION_TARGET_FRACTION = 0.8
_KEEP_TOOL_RESULT_PAIRS = 6
_ESTIMATED_IMAGE_TOKENS = 1_200
_CLEARED_TOOL_RESULT = "[tool result cleared]"


def _estimate_tokens(
    messages: Sequence[VLMMessage],
    tools: Sequence[VLMToolDefinition],
) -> int:
    """Estimate request tokens at ~4 chars/token plus a fixed per-image weight."""
    chars = len(json.dumps(tools, ensure_ascii=False))
    images = 0
    for message in messages:
        for block in message.content:
            if block["type"] == "text":
                chars += len(block["text"])
            elif block["type"] == "image":
                images += 1
        if message.tool_calls:
            chars += len(json.dumps(message.tool_calls, ensure_ascii=False))
    return chars // 4 + images * _ESTIMATED_IMAGE_TOKENS


def _clear_group_tool_results(group: list[VLMMessage]) -> list[VLMMessage]:
    """Return a turn group whose tool results are replaced with a placeholder."""
    return [
        VLMMessage(
            "tool",
            content=[VLMText(type="text", text=_CLEARED_TOOL_RESULT)],
            tool_call_id=message.tool_call_id,
        )
        if message.role == "tool"
        else message
        for message in group
    ]


def _compact_history(
    history: list[VLMMessage],
    tools: Sequence[VLMToolDefinition],
    *,
    context_window: int,
) -> tuple[list[VLMMessage], bool, bool, int]:
    """Compact history toward the token target while preserving the latest turn.

    Clears tool results older than the latest ``_KEEP_TOOL_RESULT_PAIRS`` turns
    first, then clears older remaining tool results down to the latest turn if
    still over budget, and finally drops the oldest complete turn groups while
    keeping ``[system, user]`` and the latest turn intact.

    Returns:
        History, whether it changed, whether it lost turns, and estimated input tokens.
    """
    target_tokens = max(1, int(context_window * _COMPACTION_TARGET_FRACTION))
    tokens = _estimate_tokens(history, tools)
    if len(history) <= 2 or tokens <= target_tokens:
        return history, False, False, tokens

    prefix = history[:2]
    groups: list[list[VLMMessage]] = []
    for message in history[2:]:
        if message.role == "assistant":
            groups.append([message])
        else:
            groups[-1].append(message)

    def _flatten() -> list[VLMMessage]:
        return [*prefix, *(msg for group in groups for msg in group)]

    compacted_any = False
    dropped_turns = False
    clear_until = max(0, len(groups) - _KEEP_TOOL_RESULT_PAIRS)
    for idx in range(clear_until):
        cleared = _clear_group_tool_results(groups[idx])
        if cleared != groups[idx]:
            groups[idx] = cleared
            compacted_any = True
    compacted = _flatten()
    tokens = _estimate_tokens(compacted, tools)
    if tokens <= target_tokens:
        return compacted, compacted_any, dropped_turns, tokens

    for idx in range(clear_until, max(0, len(groups) - 1)):
        cleared = _clear_group_tool_results(groups[idx])
        if cleared != groups[idx]:
            groups[idx] = cleared
            compacted_any = True
        compacted = _flatten()
        tokens = _estimate_tokens(compacted, tools)
        if tokens <= target_tokens:
            return compacted, compacted_any, dropped_turns, tokens

    while len(groups) > 1 and tokens > target_tokens:
        groups.pop(0)
        compacted_any = True
        dropped_turns = True
        compacted = _flatten()
        tokens = _estimate_tokens(compacted, tools)
    return compacted, compacted_any, dropped_turns, tokens


def is_codex_code_episode(
    task: dict[str, Any], planners: Iterable[dict[str, Any]]
) -> bool:
    """Check for a nonempty, exclusively Codex trajectory in code-policy mode."""
    try:
        policy_mode = task["config"]["data"]["arguments"]["policy_mode"]
    except (KeyError, TypeError):
        return False
    if policy_mode != "code":
        return False
    found = False
    for planner in planners:
        if planner.get("backend") != "codex":
            return False
        found = True
    return found


def _require_object(value: Any, field: str) -> dict[str, Any]:
    """Reject malformed JSON containers at the record boundary."""
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for {field}, got {type(value).__name__}")
    return value


def _payload_data(record: dict[str, Any], field: str) -> dict[str, Any]:
    """Read an optional payload without treating a malformed object as absent."""
    payload = record.get(field)
    if payload is None:
        return {}
    data = _require_object(payload, field).get("data")
    return {} if data is None else _require_object(data, f"{field}.data")


def _task_setup(
    task: dict[str, Any],
) -> tuple[str, str, list[VLMToolDefinition], str | None]:
    """Extract the prompts, tool declarations, and fallback model from task.json."""
    config = _payload_data(task, "config")
    if not config:
        raise ValueError("Missing task config payload in task.json")
    instruction = task.get("instruction")
    system_prompt = config.get("system_prompt")
    if not isinstance(instruction, str) or not instruction:
        raise ValueError("Missing task instruction in task.json")
    if not isinstance(system_prompt, str) or not system_prompt:
        raise ValueError("Missing system_prompt in task.json")
    raw_tools = config.get("tools")
    if not isinstance(raw_tools, list) or not raw_tools:
        raise ValueError("Missing tools declaration in task.json")
    tools: list[VLMToolDefinition] = []
    for tool in raw_tools:
        if (
            not isinstance(tool, dict)
            or not isinstance(tool.get("name"), str)
            or not isinstance(tool.get("input_schema"), dict)
        ):
            raise ValueError("Invalid tool declaration in task.json")
        tools.append(
            VLMToolDefinition(
                name=tool["name"],
                description=tool.get("description") or "",
                input_schema=tool["input_schema"],
            )
        )
    if not any(tool["name"] == "python" for tool in tools):
        raise ValueError("Codex code-policy episode must declare the python tool")
    arguments = config.get("arguments") or {}
    fallback_model = arguments.get("model") if isinstance(arguments, dict) else None
    return system_prompt, instruction, tools, fallback_model


def _unlinked_call_error(calls: Iterable[dict[str, Any]]) -> str | None:
    """Only internal waits and child calls may lack a planner link."""
    unlinked_count = 0
    for call in calls:
        ids = call.get("source_ids", {}) if isinstance(call, dict) else None
        if not isinstance(ids, dict) or (
            call.get("name") != "wait" and not ids.get("rpent.parent_tool_call_id")
        ):
            unlinked_count += 1
    if unlinked_count:
        return (
            f"Episode has {unlinked_count} unlinked tool call(s) "
            "that break conversation history"
        )
    return None


def _conversation_id(planner: dict[str, Any]) -> tuple[str, str, str]:
    """Identify the single conversation that the task prompt can reconstruct."""
    ids = _require_object(planner.get("source_ids"), "source_ids")
    key = (
        ids.get("codex.rollout_id"),
        ids.get("codex.thread_id"),
        ids.get("codex.codex_turn_id"),
    )
    if not all(isinstance(value, str) and value.strip() for value in key):
        raise ValueError("Expected nonempty Codex rollout, thread and turn IDs")
    return key


def _rpent_calls(
    planner: dict[str, Any], declared_tools: set[str]
) -> list[dict[str, Any]]:
    """Keep standalone waits internal and reject calls that cannot be replayed."""
    calls = planner.get("tool_calls")
    if not isinstance(calls, list):
        raise ValueError(f"Expected a list for tool_calls, got {type(calls).__name__}")
    names = set()
    cells = set()
    for call in calls:
        name = _require_object(call, "tool_calls entry").get("name")
        if not isinstance(name, str):
            raise ValueError("Expected a tool name in each tool_calls entry")
        names.add(name)
        ids = _require_object(call.get("source_ids", {}), "tool call source_ids")
        cell = ids.get("codex.runtime_cell_id")
        if call.get("origin") == "program" and isinstance(cell, str):
            if cell in cells:
                raise ValueError(
                    "Multiple tool calls in one Codex cell cannot be replayed"
                )
            cells.add(cell)

    if names == {"wait"} and "wait" not in declared_tools:
        return []
    other = names - declared_tools
    if other:
        raise ValueError(f"Cannot replay non-RPent tool(s): {', '.join(sorted(other))}")
    return calls


def _recorded_time(value: Any, field: str) -> datetime:
    """Compare tool and inference timestamps at Codex's millisecond precision."""
    if not isinstance(value, str):
        raise ValueError(f"Expected a timestamp for {field}, got {value!r}")
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError(f"Expected a time zone for {field}, got {value!r}")
    return timestamp.replace(microsecond=timestamp.microsecond // 1000 * 1000)


def _validate_feedback_timing(
    previous_tool_ends: Sequence[str | None], started_at: str | None
) -> None:
    """All previous tools must finish before their results enter a model request."""
    if not previous_tool_ends:
        return
    start = _recorded_time(started_at, "planner.started_at")
    last_end = max(_recorded_time(end, "tool.ended_at") for end in previous_tool_ends)
    if last_end > start:
        raise ValueError(
            f"Model request at {start.isoformat()} started before "
            f"the previous tools finished at {last_end.isoformat()}"
        )


def _assistant_text(response: dict[str, Any]) -> list[VLMText]:
    """Extract visible assistant commentary text while dropping reasoning items."""
    output_items = response.get("output_items") or []
    texts: list[VLMText] = []
    for item in output_items:
        if (
            isinstance(item, dict)
            and item.get("type") == "message"
            and item.get("role") == "assistant"
        ):
            for part in item.get("content") or []:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "output_text"
                    and isinstance(part.get("text"), str)
                    and part["text"]
                ):
                    texts.append(VLMText(type="text", text=part["text"]))
    return texts


def _is_accepted_finish_call(call: dict[str, Any]) -> bool:
    """Return whether a completed tool call produced an accepted finish verdict."""
    if call.get("status") != "completed":
        return False
    raw = _payload_data(call, "raw_result").get("data")
    return isinstance(raw, dict) and finish_payload(call["name"], raw) is not None


def _response_error(planner: dict[str, Any], calls: list[dict[str, Any]]) -> str | None:
    """Allow cancellation when RPent interrupted Codex after an accepted finish."""
    status = planner.get("status")
    if status == "cancelled" and any(_is_accepted_finish_call(call) for call in calls):
        return None
    if status != "completed":
        return f"Codex planner turn ended with status {status!r}"
    response = planner.get("response")
    if response is None or response.get("completeness") != "complete":
        return "Codex planner turn has a missing or partial response payload"
    return None


def _tool_call(call: dict[str, Any]) -> VLMToolCall:
    """Convert one linked MCP tool call into a VLM assistant tool call."""
    call_id = call.get("tool_call_id")
    arguments = call.get("arguments")
    if (
        not isinstance(call_id, str)
        or not isinstance(arguments, dict)
        or arguments.get("format") != "mcp.tool_args"
        or arguments.get("completeness") != "complete"
        or not isinstance(arguments.get("data"), dict)
    ):
        raise TurnConversionError(
            "invalid_tool_arguments",
            f"Invalid MCP tool arguments for {call_id}",
        )
    data = dict(arguments["data"])
    try:
        json.dumps(data, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TurnConversionError(
            "invalid_tool_arguments",
            f"Invalid MCP tool arguments for {call_id}",
        ) from exc
    return VLMToolCall(
        id=call_id,
        name=call["name"],
        arguments=data,
    )


def _tool_feedback(call: dict[str, Any]) -> VLMMessage:
    """Convert a recorded MCP CallToolResult into a VLM tool message."""
    call_id = call.get("tool_call_id")
    feedback = call.get("feedback")
    data = feedback.get("data") if isinstance(feedback, dict) else None
    items = data.get("content") if isinstance(data, dict) else None
    if (
        not isinstance(feedback, dict)
        or feedback.get("format") != "mcp.call_tool_result"
        or feedback.get("completeness") != "complete"
        or not isinstance(items, list)
    ):
        raise ValueError(f"Incomplete MCP tool feedback for {call_id}")
    content: list[VLMText | VLMImage] = []
    for item in items:
        kind = item.get("type") if isinstance(item, dict) else None
        if kind == "text" and isinstance(item.get("text"), str):
            content.append(VLMText(type="text", text=item["text"]))
        elif kind == "image":
            content.append(artifact_image(item.get("data"), item.get("mimeType")))
        else:
            raise ValueError(f"Unsupported MCP tool content item: {kind}")
    return VLMMessage("tool", content=content, tool_call_id=call_id)


def _turn_model(
    request: dict[str, Any], fallback_model: str | None
) -> dict[str, str] | None:
    """Read the model name recorded on the Codex request, falling back to task config."""
    model = request.get("model")
    name = model if isinstance(model, str) and model else fallback_model
    return (
        {"provider": "codex", "name": name} if isinstance(name, str) and name else None
    )


def iter_codex_code_turns(
    task: dict[str, Any],
    planners: Iterable[dict[str, Any]],
    *,
    unlinked_tool_calls: Iterable[dict[str, Any]] = (),
    context_window: int | None = None,
) -> Iterator[ConvertedSample | dict[str, Any]]:
    """Yield a sample or exclusion for each turn in a Codex code-policy episode.

    Only ``policy_mode == "code"`` is supported because Codex's JS ``exec``
    harness can compose or branch across multiple robot tools in ``tools`` mode
    in ways that cannot be replayed as independent turns. History is replayed
    from ``task.json`` and linked ``mcp.call_tool_result`` payloads (assuming
    the JS cell forwarded MCP text and images), intentionally keeping the clean
    planner-independent ``task.json`` prompt and ``[python]`` schema without
    API-only additions such as ``API_PLANNER_INSTRUCTIONS`` or ``read_image``.
    When ``context_window`` is set, reconstructed history is compacted before
    emitting a turn once its estimated token count exceeds 80% of the window.
    """
    if context_window is not None and (
        isinstance(context_window, bool)
        or not isinstance(context_window, int)
        or context_window < 1
    ):
        raise ValueError("context_window must be a positive integer")
    episode_id = task["task_id"]
    history_broken = _unlinked_call_error(unlinked_tool_calls)
    try:
        system_prompt, instruction, tools, fallback_model = _task_setup(task)
    except (ValueError, KeyError, TypeError) as exc:
        for planner in planners:
            yield {
                "episode_id": episode_id,
                "turn_id": planner["planner_id"],
                "reason": "invalid_turn",
                "detail": str(exc),
            }
        return

    declared_tools = {tool["name"] for tool in tools}
    history: list[VLMMessage] = [
        VLMMessage("system", content=[{"type": "text", "text": system_prompt}]),
        VLMMessage("user", content=[{"type": "text", "text": instruction}]),
    ]
    history_compacted = False
    history_dropped_turns = False
    conversation: tuple[str, str, str] | None = None
    previous_tool_ends: list[str | None] = []

    for planner in planners:
        source = {"episode_id": episode_id, "turn_id": planner["planner_id"]}
        if history_broken is not None:
            yield {**source, "reason": "invalid_turn", "detail": history_broken}
            continue

        try:
            current = _conversation_id(planner)
            if conversation is None:
                conversation = current
            elif current != conversation:
                raise ValueError(
                    f"Expected Codex conversation {conversation!r}, got {current!r}"
                )

            rpent_calls = _rpent_calls(planner, declared_tools)
            request = _payload_data(planner, "request")
            response = _payload_data(planner, "response")
            error = _response_error(planner, rpent_calls)
            if error:
                # A failed request without tool calls can be retried without a gap.
                if planner.get("status") == "completed" or rpent_calls:
                    history_broken = f"Incomplete turn {planner['planner_id']} broke conversation history"
                yield {**source, "reason": "incomplete_response", "detail": error}
                continue
            if not rpent_calls:
                yield {
                    **source,
                    "reason": "internal_turn",
                    "detail": "Turn issued no declared RPent tool call",
                }
                continue

            # Wait requests can start while the previous tool is still running.
            _validate_feedback_timing(previous_tool_ends, planner.get("started_at"))
            target = VLMMessage(
                "assistant",
                content=_assistant_text(response),
                tool_calls=[_tool_call(call) for call in rpent_calls],
            )
            model = _turn_model(request, fallback_model)
        except (ValueError, KeyError, TypeError) as exc:
            history_broken = f"Invalid turn {planner['planner_id']}: {exc}"
            yield {
                **source,
                "reason": exc.reason
                if isinstance(exc, TurnConversionError)
                else "invalid_turn",
                "detail": str(exc),
            }
            continue

        over_window = False
        if context_window is not None:
            history, compacted_now, dropped_now, tokens = _compact_history(
                history, tools, context_window=context_window
            )
            history_compacted |= compacted_now
            history_dropped_turns |= dropped_now
            over_window = tokens > context_window

        yield ConvertedSample(
            sample=VLMSample(
                episode_id=episode_id,
                turn_id=planner["planner_id"],
                messages=list(history),
                tools=list(tools),
                target=target,
                metadata={
                    "backend": "codex",
                    "model": model,
                    "dropped_turns": history_dropped_turns,
                },
            ),
            compacted=history_compacted,
            dropped_turns=history_dropped_turns,
            over_window=over_window,
        )

        try:
            feedback_messages = [_tool_feedback(call) for call in rpent_calls]
        except (ValueError, KeyError, TypeError) as exc:
            history_broken = f"Invalid feedback after {planner['planner_id']}: {exc}"
        else:
            history.append(target)
            history.extend(feedback_messages)
            previous_tool_ends = [call.get("ended_at") for call in rpent_calls]


def codex_code_episode_to_samples(
    task: dict[str, Any],
    planners: Iterable[dict[str, Any]],
    *,
    unlinked_tool_calls: Iterable[dict[str, Any]] = (),
    context_window: int | None = None,
) -> EpisodeSamples:
    """Collect one episode in memory for callers that need all samples together."""
    samples = []
    excluded = []
    compacted_turn_ids = set()
    dropped_turn_ids = set()
    over_window_turn_ids = set()
    for turn in iter_codex_code_turns(
        task,
        planners,
        unlinked_tool_calls=unlinked_tool_calls,
        context_window=context_window,
    ):
        if isinstance(turn, dict):
            excluded.append(turn)
            continue
        samples.append(turn.sample)
        if turn.compacted:
            compacted_turn_ids.add(turn.sample.turn_id)
        if turn.dropped_turns:
            dropped_turn_ids.add(turn.sample.turn_id)
        if turn.over_window:
            over_window_turn_ids.add(turn.sample.turn_id)
    return EpisodeSamples(
        samples=samples,
        excluded=excluded,
        compacted_turn_ids=frozenset(compacted_turn_ids),
        dropped_turn_ids=frozenset(dropped_turn_ids),
        over_window_turn_ids=frozenset(over_window_turn_ids),
    )
