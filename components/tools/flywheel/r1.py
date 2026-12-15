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


"""Export recorded R1 chains without supervising replayed context or tool feedback."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from components.tools.flywheel.export import store_image
from components.tools.flywheel.vlm import VLMMessage, VLMSample
from rpent.planner.utils.sdk import json_object
from rpent.r1.messages import IMAGE_PLACEHOLDER_PREFIX

ExportFormat = Literal["ms_swift", "qwen_hf", "openai_messages"]
# Tokens that must NEVER appear verbatim inside free-form assistant text/system
# prompts because they corrupt Qwen3.5 turn framing or ms-swift tag splitting.
_SWIFT_MEDIA_TAGS = (
    "<image>",
    "<video>",
    "<audio>",
    "<bbox>",
    "<ref-object>",
    "<cot-process>",
    "<start-image>",
)
_QWEN_CONTROL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
_FORBIDDEN_IN_ASSISTANT_CONTENT = (
    *_QWEN_CONTROL_TOKENS,
    *_SWIFT_MEDIA_TAGS,
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
)
_FORBIDDEN_IN_REASONING = (
    *_QWEN_CONTROL_TOKENS,
    *_SWIFT_MEDIA_TAGS,
    "</think>",
)
_INFRA_TERMINATION_REASONS = frozenset(
    {
        "infrastructure_error",
        "context_limit",
        "context_length_exceeded",
        "content_filter",
    }
)
_TOOL_RESULT_CALL_ID_RE = re.compile(r'tool_call_id="([^"]+)"')


@dataclass(frozen=True)
class _CleanToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class _CleanMessage:
    role: Literal["system", "user", "assistant", "tool"]
    text: str | None = None
    # For multimodal user messages: list of ("text", text) or ("image", img_ref)
    parts: tuple[tuple[str, str], ...] | None = None
    reasoning_content: str | None = None
    tool_calls: tuple[_CleanToolCall, ...] = ()
    tool_call_id: str | None = None
    masked: bool = False


@dataclass(frozen=True)
class CleanChain:
    """Uniformly validated, normalized, and masked chain ready for any target format."""

    messages: tuple[_CleanMessage, ...]
    tools: list[dict[str, Any]]
    images_out: list[str]
    metadata: dict[str, Any]


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any] | None:
    parsed = json_object(raw_args)
    if parsed is None:
        return None
    try:
        json.dumps(parsed, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return parsed


def _strip_top_level_nulls(args: dict[str, Any]) -> dict[str, Any]:
    """Drop explicit top-level ``None`` params to eliminate Jinja ``None`` vs JSON ``null`` drift."""
    return {k: v for k, v in args.items() if v is not None}


def _check_text_contamination(text: str | None, forbidden: Sequence[str]) -> str | None:
    if not text:
        return None
    for marker in forbidden:
        if marker in text:
            return marker
    return None


def _is_validation_retry_message(msg: dict[str, Any]) -> bool:
    return (
        msg.get("role") == "user"
        and isinstance(msg.get("content"), str)
        and msg["content"].startswith("Validation feedback:\n")
    )


def _normalize_legacy_call_ids(
    raw_messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map teacher-specific tool_call IDs to deterministic ``call_{turn}_{idx}``."""
    id_map: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    turn_idx = 0
    for msg in raw_messages:
        role = msg.get("role")
        if role == "assistant":
            new_msg = dict(msg)
            tcs = msg.get("tool_calls") or []
            if tcs:
                new_tcs = []
                for idx, tc in enumerate(tcs):
                    old_id = str(tc.get("id") or "")
                    new_id = f"call_{turn_idx}_{idx}"
                    if old_id:
                        id_map[old_id] = new_id
                    new_tcs.append({**tc, "id": new_id})
                new_msg["tool_calls"] = new_tcs
            turn_idx += 1
            out.append(new_msg)
        elif role == "tool":
            new_msg = dict(msg)
            old_id = str(msg.get("tool_call_id") or "")
            if old_id in id_map:
                new_msg["tool_call_id"] = id_map[old_id]
            out.append(new_msg)
        elif role == "user":
            content = msg.get("content")
            if isinstance(content, list) and id_map:
                new_parts = []
                for part in content:
                    if part.get("type") == "text":
                        txt = str(part.get("text", ""))
                        if "tool_call_id=" in txt:
                            txt = _TOOL_RESULT_CALL_ID_RE.sub(
                                lambda m: (
                                    f'tool_call_id="{id_map.get(m.group(1), m.group(1))}"'
                                ),
                                txt,
                            )
                        new_parts.append({**part, "text": txt})
                    else:
                        new_parts.append(part)
                out.append({**msg, "content": new_parts})
            else:
                out.append(dict(msg))
        else:
            out.append(dict(msg))
    return out


def _extract_placeholder_fid(url: str) -> str | None:
    if isinstance(url, str) and url.startswith(IMAGE_PLACEHOLDER_PREFIX):
        return url[len(IMAGE_PLACEHOLDER_PREFIX) :]
    return None


def _format_ms_swift_assistant_content(
    content: str | None, reasoning_content: str | None
) -> str:
    """Wrap assistant reasoning in ``<think>...</think>`` matching Qwen3.5 Jinja."""
    reasoning = (reasoning_content or "").strip()
    text = (content or "").strip()
    think_block = (
        f"<think>\n{reasoning}\n</think>" if reasoning else "<think>\n\n</think>"
    )
    if text:
        return f"{think_block}\n\n{text}"
    return f"{think_block}\n\n"


def _clean_single_chain(
    *,
    chain: dict[str, Any],
    chain_idx: int,
    num_chains: int,
    is_last_chain: bool,
    trajectory: dict[str, Any],
    traj_dir: Path,
    output: Path,
    images_by_digest: dict[str, str],
    sources: dict[Path, str],
    mask_empty_thinking: bool,
) -> tuple[CleanChain | None, str | None]:
    """Stage 1: uniformly validate, clean, mask, and resolve images for one chain."""
    raw_messages = list(chain.get("messages") or [])
    if not raw_messages:
        return None, "empty_chain"

    raw_messages = _normalize_legacy_call_ids(raw_messages)

    prefix_wire_count = int(chain.get("prefix_wire_count") or 0)
    outcome = trajectory.get("outcome") or {}
    if is_last_chain and outcome.get("termination_reason") == "response_truncated":
        end = len(raw_messages)
        while end > 0 and raw_messages[end - 1].get("role") != "assistant":
            end -= 1
        if end > 0 and raw_messages[end - 1].get("role") == "assistant":
            raw_messages = raw_messages[: end - 1]

    retry_assistant_indices: set[int] = set()
    for idx, msg in enumerate(raw_messages):
        if (
            msg.get("role") == "assistant"
            and idx + 1 < len(raw_messages)
            and _is_validation_retry_message(raw_messages[idx + 1])
        ):
            retry_assistant_indices.add(idx)

    assistant_masked: dict[int, bool] = {}
    prefix_masked_turns = 0
    retry_masked_turns = 0
    empty_think_masked_turns = 0
    for idx, msg in enumerate(raw_messages):
        if msg.get("role") != "assistant":
            continue
        is_prefix = idx < prefix_wire_count
        is_retry = idx in retry_assistant_indices
        has_thinking = bool((msg.get("reasoning_content") or "").strip())
        is_empty_think = (not is_prefix) and mask_empty_thinking and (not has_thinking)
        masked = is_prefix or is_retry or is_empty_think
        assistant_masked[idx] = masked
        if is_prefix:
            prefix_masked_turns += 1
        elif is_retry:
            retry_masked_turns += 1
        elif is_empty_think:
            empty_think_masked_turns += 1

    end = len(raw_messages)
    while end > 0:
        role = raw_messages[end - 1].get("role")
        if role != "assistant":
            end -= 1
        elif assistant_masked.get(end - 1, False):
            end -= 1
        else:
            break
    raw_messages = raw_messages[:end]

    supervised_turns = sum(
        1
        for idx, msg in enumerate(raw_messages)
        if msg.get("role") == "assistant" and not assistant_masked.get(idx, False)
    )
    if supervised_turns == 0:
        return None, "zero_supervised_turns"

    tools = list(trajectory.get("tools") or [])
    image_map: dict[str, str] = trajectory.get("images") or {}
    images_out: list[str] = []
    clean_msgs: list[_CleanMessage] = []
    turn_counter = 0

    for idx, msg in enumerate(raw_messages):
        role = msg.get("role")
        if role == "system":
            sys_text = str(msg.get("content") or "")
            bad = _check_text_contamination(sys_text, _SWIFT_MEDIA_TAGS)
            if bad is not None:
                return None, f"system_media_tag_contamination:{bad}"
            clean_msgs.append(_CleanMessage(role="system", text=sys_text))
        elif role == "user":
            content = msg.get("content")
            if isinstance(content, str):
                bad = _check_text_contamination(content, _SWIFT_MEDIA_TAGS)
                if bad is not None:
                    return None, f"user_media_tag_contamination:{bad}"
                clean_msgs.append(_CleanMessage(role="user", text=content))
            elif isinstance(content, list):
                parts: list[tuple[str, str]] = []
                for part in content:
                    ptype = part.get("type")
                    if ptype == "text":
                        txt = str(part.get("text", ""))
                        bad = _check_text_contamination(txt, _SWIFT_MEDIA_TAGS)
                        if bad is not None:
                            return None, f"user_media_tag_contamination:{bad}"
                        parts.append(("text", txt))
                    elif ptype == "image_url":
                        fid = _extract_placeholder_fid(
                            (part.get("image_url") or {}).get("url", "")
                        )
                        if fid is None:
                            return None, "invalid_image_placeholder"
                        rel = image_map.get(fid, f"images/{fid}.png")
                        path = (traj_dir / rel).resolve()
                        if (
                            not path.is_relative_to(traj_dir / "images")
                            or path.suffix.lower() != ".png"
                        ):
                            return None, "invalid_image_path"
                        if not path.is_file():
                            return None, "missing_image"
                        if path not in sources:
                            sources[path] = store_image(
                                path, "image/png", output, images_by_digest
                            )
                        img_ref = sources[path]
                        images_out.append(img_ref)
                        parts.append(("image", img_ref))
                    else:
                        return None, f"unsupported_content_part:{ptype}"
                clean_msgs.append(_CleanMessage(role="user", parts=tuple(parts)))
            else:
                return None, "invalid_user_content"
        elif role == "assistant":
            raw_content = msg.get("content")
            raw_reasoning = msg.get("reasoning_content")
            bad_c = _check_text_contamination(
                raw_content, _FORBIDDEN_IN_ASSISTANT_CONTENT
            )
            if bad_c is not None:
                return None, f"content_special_token_contamination:{bad_c}"
            bad_r = _check_text_contamination(raw_reasoning, _FORBIDDEN_IN_REASONING)
            if bad_r is not None:
                return None, f"reasoning_special_token_contamination:{bad_r}"

            clean_tcs: list[_CleanToolCall] = []
            for tc_idx, tc in enumerate(msg.get("tool_calls") or ()):
                fn = tc.get("function") or {}
                name = fn.get("name")
                parsed_args = _parse_tool_arguments(fn.get("arguments"))
                if not name or parsed_args is None:
                    return None, "malformed_tool_call_arguments"
                parsed_args = _strip_top_level_nulls(parsed_args)
                tc_payload = json.dumps(
                    {"name": name, "arguments": parsed_args}, ensure_ascii=False
                )
                bad_tc = _check_text_contamination(tc_payload, _SWIFT_MEDIA_TAGS)
                if bad_tc is not None:
                    return None, f"tool_call_media_tag_contamination:{bad_tc}"
                clean_tcs.append(
                    _CleanToolCall(
                        call_id=str(tc.get("id") or f"call_{turn_counter}_{tc_idx}"),
                        name=str(name),
                        arguments=parsed_args,
                    )
                )

            clean_msgs.append(
                _CleanMessage(
                    role="assistant",
                    text=(raw_content or "").strip(),
                    reasoning_content=(raw_reasoning or "").strip() or None,
                    tool_calls=tuple(clean_tcs),
                    masked=assistant_masked.get(idx, False),
                )
            )
            turn_counter += 1
        elif role == "tool":
            tool_txt = str(msg.get("content") or "")
            bad_t = _check_text_contamination(tool_txt, _SWIFT_MEDIA_TAGS)
            if bad_t is not None:
                return None, f"tool_media_tag_contamination:{bad_t}"
            call_id = str(msg["tool_call_id"]) if msg.get("tool_call_id") else None
            clean_msgs.append(
                _CleanMessage(role="tool", text=tool_txt, tool_call_id=call_id)
            )
        else:
            return None, f"unsupported_role:{role}"

    metadata = {
        "episode_key": trajectory.get("episode_key"),
        "query_id": trajectory.get("query_id"),
        "environment": trajectory.get("environment"),
        "teacher_model": (trajectory.get("model") or {}).get("name"),
        "chain_id": int(chain.get("chain_id", chain_idx)),
        "num_chains": num_chains,
        "supervised_turns": supervised_turns,
        "prefix_masked_turns": prefix_masked_turns,
        "retry_masked_turns": retry_masked_turns,
        "empty_think_masked_turns": empty_think_masked_turns,
        "success": bool(outcome.get("success", False)),
        "turns": int(outcome.get("turns", 0)),
        "termination_reason": outcome.get("termination_reason"),
        "error_kind": outcome.get("error_kind"),
    }
    return (
        CleanChain(
            messages=tuple(clean_msgs),
            tools=tools,
            images_out=images_out,
            metadata=metadata,
        ),
        None,
    )


def _format_ms_swift(
    clean: CleanChain, *, include_metadata: bool
) -> tuple[dict[str, Any] | None, str | None]:
    ms_messages: list[dict[str, Any]] = []
    for msg in clean.messages:
        if msg.role == "system":
            ms_messages.append({"role": "system", "content": msg.text or ""})
        elif msg.role == "user":
            if msg.parts is not None:
                content = "".join(
                    "<image>" if kind == "image" else val for kind, val in msg.parts
                )
            else:
                content = msg.text or ""
            ms_messages.append({"role": "user", "content": content})
        elif msg.role == "assistant":
            asst_entry: dict[str, Any] = {
                "role": "assistant",
                "content": _format_ms_swift_assistant_content(
                    msg.text, msg.reasoning_content
                ),
            }
            if msg.masked:
                asst_entry["loss"] = False
            ms_messages.append(asst_entry)
            for tc in msg.tool_calls:
                tc_entry: dict[str, Any] = {
                    "role": "tool_call",
                    "content": json.dumps(
                        {"name": tc.name, "arguments": tc.arguments},
                        ensure_ascii=False,
                    ),
                }
                if msg.masked:
                    tc_entry["loss"] = False
                ms_messages.append(tc_entry)
        else:
            ms_messages.append({"role": "tool_response", "content": msg.text or ""})

    tag_count = sum(
        m["content"].count("<image>")
        for m in ms_messages
        if isinstance(m.get("content"), str)
    )
    if tag_count != len(clean.images_out):
        return None, f"image_tag_mismatch:{tag_count}!={len(clean.images_out)}"

    sample: dict[str, Any] = {
        "tools": json.dumps(clean.tools, ensure_ascii=False),
        "messages": ms_messages,
        "images": list(clean.images_out),
    }
    if include_metadata:
        sample["metadata"] = dict(clean.metadata)
    return sample, None


def _format_structured_messages(
    clean: CleanChain,
    *,
    export_format: Literal["qwen_hf", "openai_messages"],
    include_metadata: bool,
) -> dict[str, Any]:
    converted: list[dict[str, Any]] = []
    for msg in clean.messages:
        if msg.role == "system":
            converted.append({"role": "system", "content": msg.text or ""})
        elif msg.role == "user":
            if msg.parts is not None:
                parts_out = [
                    (
                        {"type": "text", "text": val}
                        if kind == "text"
                        else (
                            {"type": "image", "image": val}
                            if export_format == "qwen_hf"
                            else {"type": "image_url", "image_url": {"url": val}}
                        )
                    )
                    for kind, val in msg.parts
                ]
                converted.append({"role": "user", "content": parts_out})
            else:
                converted.append({"role": "user", "content": msg.text or ""})
        elif msg.role == "assistant":
            out_msg: dict[str, Any] = {"role": "assistant", "content": msg.text or ""}
            if msg.reasoning_content:
                out_msg["reasoning_content"] = msg.reasoning_content
            if msg.tool_calls:
                out_msg["tool_calls"] = [
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": (
                                tc.arguments
                                if export_format == "qwen_hf"
                                else json.dumps(tc.arguments, ensure_ascii=False)
                            ),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.masked:
                out_msg["loss"] = False
            converted.append(out_msg)
        else:
            out_tool: dict[str, Any] = {"role": "tool", "content": msg.text or ""}
            if msg.tool_call_id:
                out_tool["tool_call_id"] = msg.tool_call_id
            converted.append(out_tool)

    sample: dict[str, Any] = {
        "tools": list(clean.tools),
        "messages": converted,
        "images": list(clean.images_out),
    }
    if include_metadata:
        sample["metadata"] = dict(clean.metadata)
    return sample


def format_clean_chain(
    clean: CleanChain,
    *,
    export_format: ExportFormat,
    include_metadata: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    """Stage 2: serialize a validated ``CleanChain`` into the target SFT format."""
    if export_format == "ms_swift":
        return _format_ms_swift(clean, include_metadata=include_metadata)
    return (
        _format_structured_messages(
            clean, export_format=export_format, include_metadata=include_metadata
        ),
        None,
    )


def _flywheel_samples(clean: CleanChain, episode_id: str) -> Iterator[dict[str, Any]]:
    """Follow Flywheel's one-target contract and omit model reasoning."""
    history = []
    tools = [
        {
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn["parameters"],
        }
        for tool in clean.tools
        if (fn := tool.get("function"))
    ]
    for index, record in enumerate(clean.messages):
        parts = record.parts or ([("text", record.text)] if record.text else [])
        message = VLMMessage(
            role=record.role,
            content=[
                {"type": "image", "path": value, "media_type": "image/png"}
                if kind == "image"
                else {"type": "text", "text": value}
                for kind, value in parts
            ],
            tool_call_id=record.tool_call_id,
            tool_calls=[
                {"id": tc.call_id, "name": tc.name, "arguments": tc.arguments}
                for tc in record.tool_calls
            ],
        )
        if record.role == "assistant" and not record.masked:
            yield asdict(
                VLMSample(
                    episode_id=episode_id,
                    turn_id=f"{clean.metadata['chain_id']}-{index}",
                    messages=history,
                    tools=tools,
                    target=message,
                    metadata=clean.metadata,
                )
            )
        history.append(message)


def export_episodes(
    input_root: Path,
    output: Path,
    *,
    format: str = "flywheel",
    include_unsuccessful: bool = False,
    require_thinking: bool = False,
) -> dict[str, Any]:
    """Read versioned R1 trajectories and write a self-contained dataset and report."""
    if format not in ("flywheel", "ms_swift", "qwen_hf", "openai_messages"):
        raise ValueError(f"Unknown R1 dataset format: {format}")
    if output.exists():
        raise FileExistsError(output)
    root = input_root.resolve()
    files = sorted(root.rglob("trajectory.json"))
    if not files:
        raise FileNotFoundError(f"No trajectory.json files under {root}")
    output.parent.mkdir(exist_ok=True, parents=True)
    drops = Counter()
    images: dict[str, str] = {}
    exported = samples = 0
    with TemporaryDirectory(dir=output.parent, prefix=".r1-") as tmp:
        target = Path(tmp)
        (target / "images").mkdir()
        with (target / "samples.jsonl").open("w", encoding="utf-8") as stream:
            for path in files:
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    raise ValueError("Invalid trajectory path")
                trajectory = json.loads(path.read_text(encoding="utf-8"))
                outcome = trajectory.get("outcome", {})
                if outcome.get("termination_reason") in _INFRA_TERMINATION_REASONS:
                    drops["incomplete"] += 1
                    continue
                if not include_unsuccessful and outcome.get("success") is not True:
                    drops["unsuccessful"] += 1
                    continue
                chains = trajectory.get("chains")
                if not chains:
                    if trajectory.get("compaction_events") or not trajectory.get(
                        "full_messages"
                    ):
                        drops["missing_chain_snapshots"] += 1
                        continue
                    chains = [{"messages": trajectory["full_messages"]}]
                sources = {}
                before = samples
                for index, chain in enumerate(chains):
                    clean, reason = _clean_single_chain(
                        chain=chain,
                        chain_idx=index,
                        num_chains=len(chains),
                        is_last_chain=index == len(chains) - 1,
                        trajectory=trajectory,
                        traj_dir=path.parent,
                        output=target,
                        images_by_digest=images,
                        sources=sources,
                        mask_empty_thinking=require_thinking,
                    )
                    if clean is None:
                        drops[reason] += 1
                        continue
                    if format == "flywheel":
                        rows = _flywheel_samples(
                            clean,
                            str(path.parent.relative_to(root))
                            if path.parent != root
                            else root.name,
                        )
                    else:
                        row, error = format_clean_chain(
                            clean, export_format=format, include_metadata=True
                        )
                        if row is None:
                            drops[error] += 1
                            continue
                        rows = [row]
                    for sample in rows:
                        stream.write(
                            json.dumps(sample, ensure_ascii=False, allow_nan=False)
                            + "\n"
                        )
                        samples += 1
                exported += int(samples > before)
        report = {
            "format": format,
            "episode_count": len(files),
            "exported_episode_count": exported,
            "sample_count": samples,
            "image_count": len(images),
            "exclusions": dict(drops),
        }
        (target / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        target.rename(output)
    return report
