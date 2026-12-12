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

"""Coarse object semantic map for Lento mode.

Small bounded current-object table built from calibrated RGB-D frames and a
frozen region perception frontend (FastSAM-x + SigLIP2). Pure NumPy per episode
(zero GPU memory); never performs motion qualification or task grading.
"""

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

SEMANTIC_MAP_SCHEMA = "rpent.lento.semantic_map.v1"
SEMANTIC_MAP_SCOPE = "measured coarse object map; no action qualification"

# LIBERO Lento deployment semantic map constants.
LIBERO_ALLOWED_CATEGORIES: tuple[str, ...] = (
    "table",
    "counter",
    "cabinet",
    "drawer",
    "handle",
    "stove",
    "sink",
    "cup",
    "bowl",
    "plate",
    "bottle",
    "box",
    "unknown",
)
LIBERO_MIN_MASK_PIXELS = 24
LIBERO_MAX_INSTANCES = 64


class SemanticMap:
    """Bounded per-episode coarse semantic object & relation table."""

    def __init__(
        self,
        frontend: Any,
        *,
        archive_dir: Path | str | None = None,
        max_instances: int = LIBERO_MAX_INSTANCES,
        min_mask_pixels: int = LIBERO_MIN_MASK_PIXELS,
    ) -> None:
        self.frontend = frontend
        self.archive_dir = Path(archive_dir) if archive_dir is not None else None
        self.max_instances = int(max_instances)
        self.min_mask_pixels = int(min_mask_pixels)
        self.objects: dict[str, dict[str, Any]] = {}
        self.next_id = 1
        self.observation_id: str | None = None
        self.episode_id: str | None = None
        self.refresh_count = 0
        self.last_timing: dict[str, Any] = {}
        self.relations: list[dict[str, Any]] = []

    def refresh(self, observation: Any) -> dict[str, Any]:
        """Refresh the object table once for ``observation``; idempotent per ``observation_id``."""
        if self.observation_id == observation.observation_id:
            return self.view()
        if self.episode_id != observation.episode_id:
            self.objects, self.next_id = {}, 1
            self.episode_id = observation.episode_id
        from rpent.inference.contracts import (
            PerceiveFrame,
            PerceiveResult,
            Segmenter,
        )

        start = time.perf_counter()
        if isinstance(self.frontend, Segmenter):
            perceive_frames = [
                PerceiveFrame(
                    camera=frame.camera,
                    rgb=frame.rgb,
                    valid_depth=np.isfinite(frame.world_xyz).all(axis=2),
                )
                for frame in observation.frames
            ]
            result = self.frontend.perceive(observation.observation_id, perceive_frames)
            if not isinstance(result, PerceiveResult):
                raise TypeError(
                    f"expected PerceiveResult from Segmenter, got {type(result).__name__}"
                )
            rows = [
                (
                    frame,
                    [
                        {
                            "score": float(region.score),
                            "valid_mask": region.valid_mask,
                            "label": dict(region.label),
                            "matching": dict(region.matching),
                            "image_sector": dict(region.image_sector),
                        }
                        for region in region_tuple
                    ],
                )
                for frame, region_tuple in zip(
                    observation.frames, result.frames, strict=True
                )
            ]
            frontend_timing = dict(result.stats)
        else:
            rows, frontend_timing = self.frontend.perceive(observation.frames)
        frontend_end = time.perf_counter()

        previous = self.objects
        updated: dict[str, dict[str, Any]] = {
            key: {**obj, "status": "historical"} for key, obj in previous.items()
        }
        assigned_views: set[tuple[str, str]] = set()
        for frame, regions in rows:
            frame_hw = (int(frame.rgb.shape[0]), int(frame.rgb.shape[1]))
            world_xyz = np.asarray(frame.world_xyz, dtype=np.float64)
            if world_xyz.shape != (frame_hw[0], frame_hw[1], 3):
                raise ValueError(
                    f"frame world_xyz shape {world_xyz.shape} differs from RGB shape {frame_hw}"
                )
            finite_mask = np.isfinite(world_xyz).all(axis=2)
            for region in regions:
                region_mask = np.asarray(region["valid_mask"], dtype=bool)
                if region_mask.shape != frame_hw:
                    raise ValueError(
                        f"region valid_mask shape {region_mask.shape} differs from frame shape {frame_hw}"
                    )
                pixels = np.flatnonzero(region_mask & finite_mask)
                if len(pixels) < self.min_mask_pixels:
                    continue
                # Bounded measured samples, rather than repeated full-cloud fusion.
                pixels = pixels[:: max(1, int(np.ceil(len(pixels) / 256)))][:256]
                points = world_xyz.reshape(-1, 3)[pixels]
                colors = frame.rgb.reshape(-1, 3)[pixels].mean(axis=0) / 255.0
                if not np.isfinite(points).all() or not np.isfinite(colors).all():
                    continue
                lo, center, hi = np.quantile(points, [0.02, 0.5, 0.98], axis=0)
                category = region["label"]["category"]
                matches: list[tuple[float, str]] = []
                for key, obj in updated.items():
                    if (key, frame.camera) in assigned_views:
                        continue
                    if category != obj["category"] and "unknown" not in {
                        category,
                        obj["category"],
                    }:
                        continue
                    distance = float(
                        np.linalg.norm(center - np.asarray(obj["center_world_m"]))
                    )
                    appearance = float(
                        np.linalg.norm(colors - np.asarray(obj["mean_rgb"]))
                    )
                    if distance < 0.06 and appearance < 0.35:
                        matches.append((distance + 0.05 * appearance, key))
                key = min(matches)[1] if matches else f"obj_{self.next_id:04d}"
                if not matches:
                    self.next_id += 1
                assigned_views.add((key, frame.camera))
                views = dict(updated.get(key, {}).get("views", {})) if matches else {}
                views[frame.camera] = {
                    "observation_id": observation.observation_id,
                    "image_sector": region.get("image_sector"),
                }
                updated[key] = {
                    "id": key,
                    "category": category,
                    "status": "observed",
                    "identity_verified": False,
                    "label_verified": False,
                    "center_world_m": center.tolist(),
                    "bounds_world_m": [lo.tolist(), hi.tolist()],
                    "mean_rgb": colors.tolist(),
                    "observation_id": observation.observation_id,
                    "views": views,
                }

        # Current objects precede historical entries; memory is explicitly bounded.
        ordered = sorted(
            updated.items(), key=lambda item: item[1]["status"] != "observed"
        )
        self.objects = dict(ordered[: self.max_instances])
        for obj in self.objects.values():
            obj["views"] = {
                name: {
                    **value,
                    "fresh": value["observation_id"] == observation.observation_id,
                }
                for name, value in obj["views"].items()
            }
        self.relations = self._relations()
        self.observation_id = observation.observation_id
        self.refresh_count += 1
        compute_end = time.perf_counter()

        if self.archive_dir is not None:
            self.archive_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                self.archive_dir / f"map_{self.refresh_count:05d}.npz",
                observation_id=np.asarray(observation.observation_id),
                episode_id=np.asarray(observation.episode_id),
                **{f"{f.camera}_rgb": f.rgb for f in observation.frames},
                **{f"{f.camera}_depth": f.depth_meters for f in observation.frames},
                **{f"{f.camera}_intrinsics": f.intrinsics for f in observation.frames},
                **{
                    f"{f.camera}_world_from_camera": f.world_from_camera
                    for f in observation.frames
                },
            )
        capture_s = float(getattr(observation, "capture_s", 0.0))
        refresh_s = time.perf_counter() - start
        self.last_timing = {
            "frontend_s": frontend_end - start,
            "association_s": compute_end - frontend_end,
            "archive_s": time.perf_counter() - compute_end,
            "refresh_s": refresh_s,
            "capture_s": capture_s,
            "capture_plus_refresh_s": capture_s + refresh_s,
            "frontend": frontend_timing,
        }
        return self.view()

    def view(self) -> dict[str, Any]:
        return {
            "schema": SEMANTIC_MAP_SCHEMA,
            "observation_id": self.observation_id,
            "objects": deepcopy(list(self.objects.values())),
            "relations": deepcopy(self.relations),
            "refresh_count": self.refresh_count,
            "timing": self.last_timing,
            "scope": SEMANTIC_MAP_SCOPE,
        }

    def _relations(self) -> list[dict[str, Any]]:
        objects = [obj for obj in self.objects.values() if obj["status"] == "observed"]
        if len(objects) < 2:
            return []
        centers = np.asarray([obj["center_world_m"] for obj in objects], dtype=float)
        distances = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
        np.fill_diagonal(distances, np.inf)
        pairs: set[tuple[int, int]] = set()
        for i in range(len(objects)):
            for j in np.argsort(distances[i])[:2]:
                if distances[i, j] < 0.25:
                    pairs.add((min(i, int(j)), max(i, int(j))))
        relations: list[dict[str, Any]] = []
        for i, j in sorted(pairs):
            delta = centers[j] - centers[i]
            relations.append(
                {
                    "source": objects[i]["id"],
                    "target": objects[j]["id"],
                    "relation": "near",
                    "delta_world_m": delta.tolist(),
                    "estimated": True,
                    "basis": "visible surface centroids, not object containment or task success",
                }
            )
            if np.linalg.norm(delta[:2]) < 0.08 and abs(delta[2]) > 0.03:
                upper, lower = (j, i) if delta[2] > 0 else (i, j)
                relations.append(
                    {
                        "source": objects[upper]["id"],
                        "target": objects[lower]["id"],
                        "relation": "above",
                        "estimated": True,
                    }
                )
        return relations


def format_semantic_map_view(
    semantic_map: SemanticMap | None, observation_id: str, map_error: str | None = None
) -> dict[str, Any] | None:
    """Format the model-visible ``semantic_map`` state entry without timing metadata."""
    if semantic_map is None:
        return None
    view = {k: v for k, v in semantic_map.view().items() if k != "timing"}
    view["status"] = (
        "unavailable"
        if view["observation_id"] is None
        else "current"
        if view["observation_id"] == observation_id
        else "historical"
    )
    if map_error:
        view["error"] = map_error
    return view
