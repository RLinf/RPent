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

"""Per-benchmark thresholds and visual-diff hints for working-memory compaction."""

from __future__ import annotations

BENCH_DEFAULT_THRESHOLDS: dict[str, tuple[int, int]] = {
    "vlabench": (18, 24),
    "robolab": (18, 24),
    "robodojo": (16, 22),
    "robocasa": (16, 22),
    "robotwin": (14, 20),
    "robocoliseum": (14, 20),
    "libero": (12, 16),
    "robopaint": (16, 22),
}

BENCH_COMPACTION_HINTS: dict[str, str] = {
    "vlabench": (
        "Scene focus: distinguish similar candidate items by color, shape, label, "
        "or symbol, and check beside/around any unmoved target for a nearby "
        "interactive button, switch, or lever."
    ),
    "robolab": (
        "Scene focus: distinguish tabletop candidates and target zones clearly, "
        "and check around any immovable part for an interactive switch, button, "
        "handle, or lever."
    ),
    "robodojo": (
        "Scene focus: report left-arm and right-arm object positions and tabletop "
        "target zones separately, noting which target objects/parts remain untouched."
    ),
    "robocasa": (
        "Scene focus: note mobile base position relative to counters/appliances "
        "and whether doors, drawers, knobs, or faucets visually changed state."
    ),
    "robotwin": (
        "Scene focus: report left-arm and right-arm object positions and handoff "
        "progress separately, noting which target objects/parts remain untouched."
    ),
    "libero": (
        "Scene focus: distinguish similar objects and containers visually, and "
        "note the open/closed state of drawers, microwaves, or stoves and goal alignment."
    ),
    "robocoliseum": (
        "Scene focus: distinguish candidate objects robustly across lighting or "
        "texture variation, and note whether the target visibly entered the goal zone."
    ),
    "robopaint": (
        "Scene focus: compare the painted strokes on the canvas against the target "
        "image; note which strokes or regions are already painted vs still missing or misaligned."
    ),
}
