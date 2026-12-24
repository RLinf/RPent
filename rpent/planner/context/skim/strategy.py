# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Select native Responses history without rebuilding Codex-owned messages."""

from __future__ import annotations

import base64
import json
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Protocol

from rpent.planner.base import strip_mcp_prefix
from rpent.planner.context.strategy import BaseCompactionStrategy, TokenBudget

from .config import SkimConfig
from .features import Features
from .memory import memory_prefix, select_memory
from .selection import select_by_score_mass
from .text import (
    FILE_TOOLS,
    is_plain_text,
    normalize_output,
    select_text,
    truncated_observation,
)


@dataclass(frozen=True)
class Observation:
    """Robot interpretation of one observation payload and its image order."""

    step: int
    task: str
    state: dict[str, Any]
    command: dict[str, Any]
    result: dict[str, Any]
    cameras: tuple[str, ...]
    protected: bool
    payload: dict[str, Any]
    fault: bool = False


class SkimAdapter(Protocol):
    """Robot-owned snapshot recognition, physical scales, and history rendering."""

    def action_score(
        self, observation: Observation, previous: Observation | None, features: Features
    ) -> float:
        """Score a transition using the robot's action and verdict semantics."""
        ...

    def observation(self, payload: dict[str, Any]) -> Observation | None:
        """Recognize a snapshot; unknown payloads must remain opaque."""
        ...

    def compact_projection(
        self, call: dict[str, Any], block: dict[str, Any]
    ) -> dict[str, Any]:
        """Remove duplicate projection metadata while preserving localization evidence."""
        ...

    def compact(
        self, observation: Observation, call: dict[str, Any], latest: Observation
    ) -> dict[str, Any]:
        """Render the state and verdict of a selected transition."""
        ...


@dataclass
class _Snapshot:
    item: int
    block: int
    observation: Observation
    blocks: list[dict[str, Any]]
    images: dict[int, str]

    @property
    def key(self) -> str:
        return f"{self.item}:{self.block}"


_OUTPUTS = {
    "function_call_output": "function_call",
    "custom_tool_call_output": "custom_tool_call",
}


class SkimSelectionStrategy(BaseCompactionStrategy[dict[str, Any]]):
    """Own one episode's features; reconsider full history on every request."""

    name = "skim"

    def __init__(self, config: SkimConfig, adapter: SkimAdapter) -> None:
        self.config = config
        self.adapter = adapter
        self.features = Features(config.encoder)
        self.last_stats: dict[str, Any] = {}
        self._image_hashes: OrderedDict[str, int] = OrderedDict()

    @staticmethod
    def _pairs(items: list[dict[str, Any]]) -> dict[int, int]:
        """Only transform unambiguous, ordered, complete call/result pairs."""
        calls, outputs, duplicates = {}, {}, set()
        for i, item in enumerate(items):
            key = item.get("call_id")
            if not isinstance(key, str) or not key:
                continue
            kind = item.get("type")
            if kind in _OUTPUTS.values():
                positions = calls
            elif kind in _OUTPUTS:
                positions = outputs
            else:
                continue
            if key in positions:
                duplicates.add(key)
            positions[key] = i
        return {
            i: calls[key]
            for key, i in outputs.items()
            if key not in duplicates
            and key in calls
            and calls[key] < i
            and "output" in items[i]
            and isinstance(items[calls[key]].get("name"), str)
            and items[calls[key]]["type"] == _OUTPUTS[items[i]["type"]]
        }

    def _snapshots(self, items, pairs) -> list[_Snapshot]:
        snapshots = []
        for index in pairs:
            items[index] = normalize_output(items[index])
            blocks = items[index]["output"]
            if not isinstance(blocks, list) or not all(
                isinstance(b, dict) for b in blocks
            ):
                continue
            call = items[pairs[index]]
            if strip_mcp_prefix(call["name"]) in FILE_TOOLS:
                continue
            if call.get("name") == "exec" and "mcp__rpent__" in str(
                call.get("input", "")
            ):
                payload = truncated_observation(blocks)
                if (
                    payload is not None
                    and (obs := self.adapter.observation(payload)) is not None
                ):
                    if obs.result.get("success") is False:
                        obs = replace(obs, protected=True)
                    blocks = [
                        {
                            "type": "input_text",
                            "text": json.dumps(payload, ensure_ascii=False),
                        }
                    ]
                    items[index] = {**items[index], "output": blocks}
                    snapshots.append(_Snapshot(index, 0, obs, blocks, {}))
                    continue
            recognized = []
            for position, block in enumerate(blocks):
                if not is_plain_text(block):
                    continue
                try:
                    payload = json.loads(block["text"])
                except ValueError:
                    continue
                if isinstance(payload, dict):
                    observation = self.adapter.observation(payload)
                    if observation is not None:
                        recognized.append((position, observation))
            if len(recognized) != 1:
                continue
            position, observation = recognized[0]
            images = [j for j, b in enumerate(blocks) if b.get("type") == "input_image"]
            if images and (
                len(images) != len(observation.cameras) or images[0] < position
            ):
                continue
            snapshots.append(
                _Snapshot(
                    index,
                    position,
                    observation,
                    blocks,
                    dict(zip(images, observation.cameras)),
                )
            )
        return snapshots

    def compact_request(
        self,
        request: dict[str, Any],
        *,
        budget: TokenBudget | None = None,
        current_tokens: int | None = None,
        force: bool = False,
    ) -> dict[str, Any] | None:
        """Select from every complete Codex history using fixed score thresholds.

        Token counts and forced retries do not override channel thresholds.
        Return None when the original request can be forwarded unchanged.
        """
        self.last_stats = {}
        if request.get("previous_response_id"):
            raise ValueError(
                "Skim requires full input history; previous_response_id is unsupported"
            )
        items = request.get("input")
        if (
            not self.config.selects_history
            or not isinstance(items, list)
            or not all(isinstance(i, dict) for i in items)
        ):
            return None
        pairs = self._pairs(items)
        items = list(items)
        snapshots = self._snapshots(items, pairs)
        prefix_end = 0
        for item in items:
            if (
                item.get("role") not in {"developer", "system", "user"}
                and item.get("type") != "additional_tools"
            ):
                break
            prefix_end += 1
        references, receipts = [], {}
        if self.config.rho_memory == 1 and prefix_end:
            references, receipts = memory_prefix(items, pairs)
        if (
            not references
            and not snapshots
            and (not pairs or self.config.rho_text == 1)
        ):
            return None
        steps = sorted({r.observation.step for r in snapshots})
        recent = set(steps[-2:])
        current = {
            r.item
            for r in snapshots
            if r.observation.step in recent or r.observation.protected
        }
        current.update(r.item for r in snapshots[-2:])
        task = snapshots[-1].observation.task if snapshots else ""
        latest_image = {r.observation.step: r.item for r in snapshots if r.images}
        image_protection = {latest_image[s] for s in sorted(latest_image)[-2:]}
        if latest_image:
            image_protection.add(max(latest_image.values()))
        # Repeated terminal views share one set of images. Never discard fault evidence.
        image_protection.update(
            r.item
            for r in snapshots
            if r.observation.fault
            or (r.observation.protected and r.observation.step not in recent)
        )
        omitted = self._images(snapshots, image_protection, self.last_stats)
        messages = set()
        if self.config.rho_text < 1:
            messages, dropped, self.last_stats["text"] = select_text(
                items,
                pairs,
                {r.item: (r.block, r.observation.result) for r in snapshots},
                min(
                    (pairs[r.item] for r in snapshots if r.observation.step in recent),
                    default=len(items),
                ),
                task,
                self.features,
                self.config.rho_text,
            )
            omitted.update(dropped)
        edits = self._actions(
            items, pairs, snapshots, current, omitted, self.last_stats
        )
        if self.config.rho_memory < 1 and task and not snapshots[-1].observation.fault:
            memory_edits, self.last_stats["memory"] = select_memory(
                items, pairs, task, self.features, self.config.rho_memory
            )
            edits.update(memory_edits)
        if references:
            edits.update(receipts)
            omitted.difference_update(receipts)
            self.last_stats["memory"] = {"prefix_reads": len(references)}
        result = list(items)
        snapshot_items = {r.item for r in snapshots}
        removed = 0
        for i in pairs:
            item = items[i]
            blocks = item["output"]
            scalar = isinstance(request["input"][i]["output"], str)
            if not isinstance(blocks, list):
                continue
            kept = []
            for j, block in enumerate(blocks):
                if (i, j) in omitted:
                    continue
                if (i, j) in edits:
                    block = {**block, "text": edits[i, j]}
                elif (
                    self.config.rho_action < 1
                    and isinstance(block, dict)
                    and block.get("type") == "input_text"
                ):
                    block = self.adapter.compact_projection(items[pairs[i]], block)
                kept.append(block)
            if kept == blocks and not scalar:
                continue
            if not kept:
                if (
                    i in snapshot_items
                    and self.config.rho_action < 1
                    and items[pairs[i]].get("name") != "wait"
                ):
                    messages.update((i, pairs[i]))
                    removed += 1
                    continue
                # A completed wait must still close the previously yielded cell.
                text = (
                    "[Wait completed. Earlier result omitted.]"
                    if items[pairs[i]].get("name") == "wait"
                    else ""
                )
                kept = [{"type": "input_text", "text": text}]
            result[i] = {**item, "output": kept[0]["text"] if scalar else kept}
        self.last_stats["removed_action_pairs"] = removed
        if messages:
            result = [item for i, item in enumerate(result) if i not in messages]
        if references:
            result.insert(
                prefix_end, {"type": "message", "role": "user", "content": references}
            )
        return {**request, "input": result} if result != request["input"] else None

    def _hash(self, url: str) -> int:
        # Cache hashes rather than decoded images; limit retained URL bytes.
        import hashlib

        digest = hashlib.sha256(url.encode()).hexdigest()
        if digest not in self._image_hashes:
            data = base64.b64decode(url.split(",", 1)[1], validate=True)
            self._image_hashes[digest] = self.features.dhash(data)
            if len(self._image_hashes) > 4096:
                self._image_hashes.popitem(last=False)
        self._image_hashes.move_to_end(digest)
        return self._image_hashes[digest]

    def _images(self, snapshots, protected, counts):
        scores, candidates, history = {}, {}, {}
        last_candidate = max(
            (r.item for r in snapshots if r.images and r.item not in protected),
            default=-1,
        )
        for record in snapshots:
            if record.item > last_candidate or self.config.rho_image == 1:
                break
            relevance = None
            for position, camera in record.images.items():
                block = record.blocks[position]
                url = block.get("image_url", "")
                if (
                    not isinstance(url, str)
                    or not url.startswith("data:image/")
                    or ";base64," not in url
                    or block.keys() - {"type", "image_url", "detail"}
                ):
                    continue
                try:
                    value = self._hash(url)
                except (ValueError, OSError):
                    # Unreadable bytes provide no comparison signal. Keep the block.
                    continue
                previous = history.setdefault(camera, [])
                novelty = min(
                    ((value ^ old).bit_count() / 64 for old in previous[-8:]),
                    default=0.0,
                )
                previous.append(value)
                if record.item in protected:
                    continue
                if relevance is None:
                    obs = record.observation
                    metadata = (
                        json.dumps(obs.command, ensure_ascii=False)
                        if obs.command
                        else ""
                    )
                    relevance = self.features.similarity(metadata, obs.task)
                key = f"{record.key}:{position}"
                scores[key] = (relevance + novelty) / 2
                candidates[key] = (record.item, position)
        keep = select_by_score_mass(scores, self.config.rho_image)
        counts["images"] = {"candidates": len(scores), "kept": len(keep)}
        return {candidates[key] for key in scores.keys() - keep}

    def _actions(self, items, pairs, snapshots, protected, omitted, counts):
        if not snapshots:
            return {}
        scores = {}
        previous = None
        for record in snapshots:
            current = record.observation
            if self.config.rho_action < 1 and record.item not in protected:
                scores[record.key] = self.adapter.action_score(
                    current, previous, self.features
                )
            previous = current
        keep = select_by_score_mass(scores, self.config.rho_action)
        counts["actions"] = {"candidates": len(scores), "kept": len(keep)}
        edits = {}
        latest = max((r.observation for r in snapshots), key=lambda o: o.step)
        for record in snapshots:
            i = record.item
            obs = record.observation
            cameras = [
                name for pos, name in record.images.items() if (i, pos) not in omitted
            ]
            if self.config.rho_action == 1:
                if len(cameras) == len(record.images):
                    continue
                # Even without action selection a partial image set needs labels.
                value = {**obs.payload, "image_cameras": cameras}
            else:
                if obs.fault or (obs.protected and obs.step < latest.step):
                    continue
                value = {}
                if i in protected or record.key in keep:
                    value = self.adapter.compact(obs, items[pairs[i]], latest)
                if cameras:
                    value.update(step=obs.step, image_cameras=cameras)
            if value:
                edits[i, record.block] = json.dumps(
                    value, ensure_ascii=False, separators=(",", ":")
                )
            else:
                omitted.add((i, record.block))
        return edits
