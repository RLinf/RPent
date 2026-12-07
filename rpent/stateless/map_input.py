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

"""Compact model-input presentation for semantic maps (``compact_regions.v1``).

Robot-agnostic projection for semantic map state:
Python ``data.state()`` and primitive receipts keep the detailed
``semantic_map`` contract, while model-turn contexts present the
compact table ``rpent.lento.map_table.v1``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

MAP_INPUT_POLICY = "compact_regions.v1"
MAP_TABLE_SCHEMA = "rpent.lento.map_table.v1"
OBJECT_COLUMNS: list[str] = [
    "id",
    "category",
    "status",
    "source",
    "center",
    "bounds",
    "views",
    "verified",
]
VIEW_COLUMNS: list[str] = ["camera", "source", "horizontal", "vertical", "fresh"]
RELATION_COLUMNS: list[str] = ["source_id", "relation", "target_id", "estimated"]
MAP_INPUT_GUIDANCE = (
    "The model-visible semantic_map is a compact JSON table: zip columns with each objects row; "
    "zip view_columns with each views row and relation_columns with each relations row. "
    "source is an index into sources (null means unknown), preserving observation IDs. "
    "center/bounds are world-meter visible-surface estimates rounded to 0.001 m, not grasp poses "
    "or full object extents. verified flags are [identity,label], not implied by category. "
    "historical rows and non-fresh views remain historical; near/above estimates do not prove "
    "containment or success. Python data.state() and ACT execution keep the original detailed "
    "state contract; this table is only the model-input presentation."
)


def _vector(value: Any) -> list[float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("map vector must have three values")
    result: list[float] = []
    for number in value:
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(number)
        ):
            raise ValueError("map vector must contain finite numbers")
        rounded = round(float(number), 3)
        result.append(0.0 if rounded == 0 else rounded)
    return result


def compact_map(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Keep every region/relation and its provenance, factoring repeated metadata."""
    if value is None:
        return None
    if value.get("schema") == MAP_TABLE_SCHEMA:
        return deepcopy(dict(value))
    sources: list[str] = []

    def source(identity: Any) -> int | None:
        if identity is None:
            return None
        if not isinstance(identity, str):
            raise ValueError("map observation identity must be a string or null")
        if identity not in sources:
            sources.append(identity)
        return sources.index(identity)

    source(value.get("observation_id"))
    objects: list[list[Any]] = []
    for item in value.get("objects", []):
        views: list[list[Any]] = []
        for camera, view in item.get("views", {}).items():
            sector = view.get("image_sector") or {}
            views.append(
                [
                    camera,
                    source(view.get("observation_id")),
                    sector.get("horizontal"),
                    sector.get("vertical"),
                    view.get("fresh"),
                ]
            )
        bounds = item.get("bounds_world_m")
        if bounds is not None and (
            not isinstance(bounds, (list, tuple)) or len(bounds) != 2
        ):
            raise ValueError("map bounds must have lower and upper vectors")
        objects.append(
            [
                item["id"],
                item.get("category"),
                item.get("status"),
                source(item.get("observation_id")),
                _vector(item.get("center_world_m")),
                None if bounds is None else [_vector(v) for v in bounds],
                views,
                [
                    item.get("identity_verified", False),
                    item.get("label_verified", False),
                ],
            ]
        )
    relations: list[list[Any]] = [
        [row["source"], row["relation"], row["target"], row.get("estimated")]
        for row in value.get("relations", [])
    ]
    result: dict[str, Any] = {
        "schema": MAP_TABLE_SCHEMA,
        "observation_id": value.get("observation_id"),
        "status": value.get("status"),
        "frame": "world",
        "units": "m",
        "precision_m": 0.001,
        "sources": sources,
        "columns": OBJECT_COLUMNS.copy(),
        "objects": objects,
        "view_columns": VIEW_COLUMNS.copy(),
        "relation_columns": RELATION_COLUMNS.copy(),
        "relations": relations,
    }
    if value.get("error") is not None:
        result["error"] = deepcopy(value["error"])
    return result


def project_state_map(state: Mapping[str, Any]) -> dict[str, Any]:
    """Return an independent model-input state with compacted ``semantic_map``."""
    result = deepcopy(dict(state))
    if "semantic_map" in result:
        result["semantic_map"] = compact_map(result["semantic_map"])
    return result
