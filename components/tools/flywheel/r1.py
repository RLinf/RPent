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
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from components.tools.flywheel.export import store_image, vlm_dataset, write_vlm_sample
from components.tools.flywheel.vlm import VLMMessage, VLMSample
from components.tools.flywheel.vlm_api import TurnConversionError
from rpent.planner.utils.sdk import json_object
from rpent.r1.messages import IMAGE_PLACEHOLDER_PREFIX

# Prevent text from injecting image placeholders or Qwen turn boundaries.
_MEDIA = (
    "<image>",
    "<video>",
    "<audio>",
    "<bbox>",
    "<ref-object>",
    "<cot-process>",
    "<start-image>",
)
_CONTROL = (
    *_MEDIA,
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "</think>",
)
_ASSISTANT = (*_CONTROL, "<think>", "<tool_call>", "</tool_call>")
_INFRA_TERMINATION_REASONS = frozenset(
    {
        "infrastructure_error",
        "context_limit",
        "context_length_exceeded",
        "content_filter",
        "error",
    }
)
_TOOL_RESULT_CALL_ID_RE = re.compile(r'tool_call_id="([^"]+)"')


def _checked(text: str, kind: str, markers: tuple[str, ...] = _MEDIA) -> str:
    for marker in markers:
        if marker in text:
            raise TurnConversionError(
                f"{kind}_contamination:{marker}", "Unexpected control token"
            )
    return text


def _targets(
    messages: list[dict], prefix: int, require_thinking: bool
) -> tuple[set[int], Counter]:
    """Supervise each retained response once, excluding attempts followed by feedback."""
    targets = set()
    masked = Counter()
    for index, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        following = messages[index + 1] if index + 1 < len(messages) else {}
        content = following.get("content")
        if index < prefix:
            masked["prefix"] += 1
        elif (
            following.get("role") == "user"
            and isinstance(content, str)
            and content.startswith("Validation feedback:\n")
        ):
            masked["retry"] += 1
        elif require_thinking and not (msg.get("reasoning_content") or "").strip():
            masked["empty_think"] += 1
        else:
            targets.add(index)
    if not targets:
        raise TurnConversionError("zero_supervised_turns", "No trainable responses")
    return targets, masked


def _assistant(msg: dict, turn: int, ids: dict[str, str]) -> VLMMessage:
    """Assign stable call IDs even when the provider recycles IDs across turns."""
    message = VLMMessage("assistant")
    text = _checked(
        msg.get("content") or "", "content_special_token", _ASSISTANT
    ).strip()
    if text:
        message.content.append({"type": "text", "text": text})
    for index, call in enumerate(msg.get("tool_calls") or []):
        fn = call.get("function") or {}
        name = fn.get("name")
        args = json_object(fn.get("arguments"))
        if not name or args is None:
            raise TurnConversionError(
                "malformed_tool_call_arguments",
                "Expected a named call with a JSON object",
            )
        args = {k: v for k, v in args.items() if v is not None}
        try:
            payload = json.dumps([name, args], allow_nan=False, ensure_ascii=False)
        except ValueError as exc:
            raise TurnConversionError(
                "malformed_tool_call_arguments", str(exc)
            ) from exc
        _checked(payload, "tool_call_media_tag")
        cid = f"call_{turn}_{index}"
        if call.get("id"):
            ids[str(call["id"])] = cid
        message.tool_calls.append({"id": cid, "name": name, "arguments": args})
    return message


@dataclass
class _Chain:
    """Keep loss masks and reasoning separate from Flywheel's model-visible history."""

    targets: set[int]
    metadata: dict[str, Any]
    tools: list[dict]
    messages: list[VLMMessage] = field(default_factory=list)
    thinking: dict[int, str] = field(default_factory=dict)
    multimodal: set[int] = field(default_factory=set)
    images: list[str] = field(default_factory=list)

    def samples(self, episode_id: str) -> Iterator[dict]:
        tools = [
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn["parameters"],
            }
            for tool in self.tools
            if (fn := tool.get("function"))
        ]
        for index in sorted(self.targets):
            yield asdict(
                VLMSample(
                    episode_id=episode_id,
                    turn_id=f"{self.metadata['chain_id']}-{index}",
                    messages=self.messages[:index],
                    tools=tools,
                    target=self.messages[index],
                    metadata=self.metadata,
                )
            )

    def conversation(self, fmt: str) -> dict:
        """Render one supervised chain, preserving prefix and retry masks."""
        swift = fmt == "ms_swift"
        rows = []
        for index, msg in enumerate(self.messages):
            role = msg.role
            mask = (
                {"loss": False}
                if role == "assistant" and index not in self.targets
                else {}
            )
            if index in self.multimodal:
                blocks = [
                    b
                    if b["type"] == "text"
                    else {"type": "image", "image": b["path"]}
                    if fmt == "qwen_hf"
                    else {"type": "image_url", "image_url": {"url": b["path"]}}
                    for b in msg.content
                ]
                content = (
                    "".join(b.get("text", "<image>") for b in blocks)
                    if swift
                    else blocks
                )
            else:
                content = msg.content[0]["text"] if msg.content else ""
            row = {"role": role, "content": content, **mask}
            rows.append(row)
            if role == "tool":
                if swift:
                    row["role"] = "tool_response"
                elif msg.tool_call_id:
                    row["tool_call_id"] = msg.tool_call_id
            if role != "assistant":
                continue
            thought = self.thinking[index]
            if swift:
                row["content"] = f"<think>\n{thought}\n</think>\n\n{content}"
            elif thought:
                row["reasoning_content"] = thought
            for call in msg.tool_calls:
                fn = {"name": call["name"], "arguments": call["arguments"]}
                if swift:
                    rows.append(
                        {
                            "role": "tool_call",
                            "content": json.dumps(fn, ensure_ascii=False),
                            **mask,
                        }
                    )
                else:
                    if fmt == "openai_messages":
                        fn["arguments"] = json.dumps(
                            fn["arguments"], ensure_ascii=False
                        )
                    row.setdefault("tool_calls", []).append(
                        {"id": call["id"], "type": "function", "function": fn}
                    )
        return {
            "tools": json.dumps(self.tools, ensure_ascii=False)
            if swift
            else self.tools,
            "messages": rows,
            "images": self.images,
            "metadata": self.metadata,
        }


def _read_chain(
    trajectory: dict,
    index: int,
    chains: list[dict],
    folder: Path,
    output: Path,
    images: dict[str, str],
    sources: dict[Path, str],
    require_thinking: bool,
) -> _Chain:
    chain = chains[index]
    raw = chain["messages"]
    if not isinstance(raw, list) or any(not isinstance(m, dict) for m in raw):
        raise TurnConversionError("invalid_chain", "Expected a list of messages")
    if not raw:
        raise TurnConversionError("empty_chain", "Missing episode messages")
    outcome = trajectory.get("outcome", {})
    if (
        index == len(chains) - 1
        and outcome.get("termination_reason") == "response_truncated"
    ):
        last = max(
            (i for i, m in enumerate(raw) if m["role"] == "assistant"), default=0
        )
        raw = raw[:last]
    targets, masked = _targets(
        raw, int(chain.get("prefix_wire_count") or 0), require_thinking
    )
    metadata = {
        "episode_key": trajectory.get("episode_key"),
        "query_id": trajectory.get("query_id"),
        "environment": trajectory.get("environment"),
        "teacher_model": (trajectory.get("model") or {}).get("name"),
        "chain_id": int(chain.get("chain_id", index)),
        "num_chains": len(chains),
        "supervised_turns": len(targets),
        "prefix_masked_turns": masked["prefix"],
        "retry_masked_turns": masked["retry"],
        "empty_think_masked_turns": masked["empty_think"],
        "success": outcome.get("success") is True,
        "turns": int(outcome.get("turns", 0)),
        "termination_reason": outcome.get("termination_reason"),
        "error_kind": outcome.get("error_kind"),
    }
    clean = _Chain(targets, metadata, trajectory.get("tools") or [])
    ids = {}
    for i, msg in enumerate(raw[: max(targets) + 1]):
        role = msg["role"]
        if role == "assistant":
            clean.messages.append(_assistant(msg, len(clean.thinking), ids))
            clean.thinking[i] = _checked(
                msg.get("reasoning_content") or "", "reasoning_special_token", _CONTROL
            ).strip()
            continue
        if role not in ("system", "tool", "user"):
            raise TurnConversionError(
                f"unsupported_role:{role}", "Unknown message role"
            )
        message = VLMMessage(role)
        clean.messages.append(message)
        if role == "tool" and (cid := msg.get("tool_call_id")):
            message.tool_call_id = ids.get(cid, cid)
        content = msg.get("content")
        if role == "user" and isinstance(content, list):
            clean.multimodal.add(i)
            parts = content
        elif role == "user" and not isinstance(content, str):
            raise TurnConversionError(
                "invalid_user_content", "Expected user text or parts"
            )
        else:
            parts = [{"type": "text", "text": content}] if content else []
        for part in parts:
            kind = part["type"]
            if kind == "text":
                text = _checked(part["text"], f"{role}_media_tag")
                if i in clean.multimodal:
                    text = _TOOL_RESULT_CALL_ID_RE.sub(
                        lambda m: f'tool_call_id="{ids.get(m[1], m[1])}"', text
                    )
                message.content.append({"type": "text", "text": text})
                continue
            if kind != "image_url":
                raise TurnConversionError(
                    f"unsupported_content_part:{kind}", "Expected text or an image"
                )
            url = part["image_url"]["url"]
            if not url.startswith(IMAGE_PLACEHOLDER_PREFIX):
                raise TurnConversionError(
                    "invalid_image_placeholder", "Expected a recorded image"
                )
            fid = url.removeprefix(IMAGE_PLACEHOLDER_PREFIX)
            rel = trajectory.get("images", {}).get(fid, f"images/{fid}.png")
            path = (folder / rel).resolve()
            if (
                not path.is_relative_to(folder / "images")
                or path.suffix.lower() != ".png"
            ):
                raise TurnConversionError(
                    "invalid_image_path", "Image outside recorded episode"
                )
            if not path.is_file():
                raise TurnConversionError("missing_image", "Image file missing")
            if path not in sources:
                sources[path] = store_image(path, "image/png", output, images)
            clean.images.append(sources[path])
            message.content.append(
                {"type": "image", "path": sources[path], "media_type": "image/png"}
            )
    return clean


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
    root = input_root.resolve()
    files = sorted(root.rglob("trajectory.json"))
    if not files:
        raise FileNotFoundError(f"No trajectory.json files under {root}")
    drops = Counter()
    report = {
        "format": format,
        "episode_count": len(files),
        "exported_episode_count": 0,
        "sample_count": 0,
        "exclusions": drops,
    }
    with vlm_dataset(output, report) as (target, images):
        with (target / "samples.jsonl").open("w", encoding="utf-8") as stream:
            for path in files:
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    raise ValueError("Invalid trajectory path")
                try:
                    trajectory = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(trajectory, dict) or not isinstance(
                        trajectory.get("outcome"), dict
                    ):
                        raise ValueError("Missing episode outcome")
                except ValueError:
                    drops["invalid_trajectory"] += 1
                    continue
                outcome = trajectory["outcome"]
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
                if not isinstance(chains, list):
                    drops["invalid_chain"] += 1
                    continue
                sources = {}
                episode_id = (
                    str(path.parent.relative_to(root))
                    if path.parent != root
                    else root.name
                )
                before = report["sample_count"]
                for index in range(len(chains)):
                    try:
                        clean = _read_chain(
                            trajectory,
                            index,
                            chains,
                            path.parent,
                            target,
                            images,
                            sources,
                            require_thinking,
                        )
                        rows = (
                            clean.samples(episode_id)
                            if format == "flywheel"
                            else [clean.conversation(format)]
                        )
                        for row in rows:
                            write_vlm_sample(stream, row)
                            report["sample_count"] += 1
                    except TurnConversionError as exc:
                        drops[exc.reason] += 1
                    except (KeyError, TypeError, ValueError):
                        drops["invalid_chain"] += 1
                if before != report["sample_count"]:
                    report["exported_episode_count"] += 1
    return report
