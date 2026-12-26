# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Match Codex-visible subsets to the original MCP results within one episode."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.evaluation.result import write_json_atomic
from rpent.tools import ToolResult

from .text import is_projection

if TYPE_CHECKING:
    from .strategy import Observation, SkimAdapter


def publish_result(path: Path, result: ToolResult) -> bool:
    """Publish only observation metadata and localization data to the owned proxy."""
    data = result.data
    if not (is_projection(data) or {"step", "state", "log"} <= data.keys()):
        return False
    write_json_atomic(
        path,
        {
            "data": data,
            "images": [
                hashlib.sha256(base64.b64encode(image)).hexdigest()
                for image in result.images
            ],
        },
    )
    return True


def _vectors(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from _vectors(child)
    elif isinstance(value, list):
        if len(value) >= 3 and all(type(n) in (int, float) for n in value):
            yield tuple(value)
        else:
            for child in value:
                yield from _vectors(child)


class Evidence:
    """Index exact image bytes, state vectors and world coordinates, never call order."""

    def __init__(self, adapter: SkimAdapter, root: Path | None) -> None:
        self.adapter = adapter
        self.root = root
        self.count = 0
        self.images: dict[str, tuple[Observation, str] | None] = {}
        self.states: dict[tuple, Observation | None] = {}
        self.prefixes: dict[str, Observation] = {}
        self.coordinates: set[tuple] = set()

    def refresh(self) -> None:
        """Read newly published results without requiring trajectory recording."""
        if self.root is None:
            return
        while (path := self.root / f"result-{self.count}.json").exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            self.count += 1
            data = row["data"]
            if is_projection(data):
                self.coordinates.update(_vectors(data))
                continue
            # Reading a recorded step omits the elapsed time of the original action.
            original = ToolResult(data=data).to_text()
            data.pop("agent_elapsed_s", None)
            obs = self.adapter.observation(data)
            if obs is None:
                continue
            self.prefixes[original] = obs
            for vector in _vectors(obs.state):
                key = (obs.step, vector)
                if self.states.setdefault(key, obs) != obs:
                    self.states[key] = None
            if len(obs.cameras) == len(row["images"]):
                for digest, camera in zip(row["images"], obs.cameras):
                    pair = (obs, camera)
                    if self.images.setdefault(digest, pair) != pair:
                        self.images[digest] = None

    def projection(self, value: Any) -> bool:
        """Recognize transformed coordinates only with an exact MCP match."""
        return bool(self.coordinates) and any(
            v in self.coordinates for v in _vectors(value)
        )

    def truncated(self, text: str) -> Observation | None:
        """Accept a cut MCP text block only if its state prefix identifies one observation."""
        if '"state":' not in text or not text.startswith("{"):
            return None
        match = None
        for original, obs in self.prefixes.items():
            if original.startswith(text):
                if match is not None and match != obs:
                    return None
                match = obs
        return match

    def action(self, value: Any) -> Observation | None:
        """Match a reduced numeric state by step and a full native state vector."""
        if not isinstance(value, list) or self.projection(value):
            return None
        steps = [v for v in value if type(v) is int]
        if len(steps) != 1 or any(
            v is not None and type(v) not in (bool, int, list) for v in value
        ):
            return None
        vector = next(_vectors(value), None)
        obs = self.states.get((steps[0], vector))
        if obs and all(v in obs.state.values() for v in value if isinstance(v, list)):
            return obs
        return None

    def image(self, block: dict) -> tuple[Observation, str] | None:
        """Match original PNG bytes even when Codex emits only one camera."""
        url = block.get("image_url")
        if (
            not self.images
            or not isinstance(url, str)
            or not url.startswith("data:image/png;base64,")
        ):
            return None
        digest = hashlib.sha256(url.split(",", 1)[1].encode()).hexdigest()
        return self.images.get(digest)
