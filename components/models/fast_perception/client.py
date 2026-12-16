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

"""Thin wrapper delegating FastSAM + SigLIP2 perception to ``components.infra.inference.SegmenterClient``."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from components.infra.inference.clients import SegmenterClient
from components.infra.inference.config import RoleEndpointConfig
from components.infra.inference.contracts import PerceiveFrame
from components.infra.inference.transport import RoleRpcTransport


class FastPerceptionClient:
    """Thin wrapper over :class:`components.infra.inference.SegmenterClient` using ``segmenter.*``."""

    def __init__(
        self,
        client: SegmenterClient | RoleRpcTransport | RoleEndpointConfig | str,
        *,
        timeout_s: float = 120.0,
    ) -> None:
        if isinstance(client, SegmenterClient):
            self._client = client
            self._owns_client = False
        else:
            self._client = SegmenterClient(client, timeout_s=timeout_s)
            self._owns_client = True

    @property
    def segmenter(self) -> SegmenterClient:
        """Return the underlying :class:`SegmenterClient`."""
        return self._client

    def describe(self) -> dict[str, Any]:
        """Return ``segmenter.describe`` metadata."""
        return self._client.describe()

    def perceive(
        self, frames: Iterable[Any]
    ) -> tuple[list[tuple[Any, list[dict[str, Any]]]], dict[str, Any]]:
        """Run ``segmenter.perceive`` across same-observation camera frames."""
        frame_list = list(frames)
        if not frame_list or len({f.observation_id for f in frame_list}) != 1:
            raise ValueError("fast frontend needs same-observation camera frames")

        perceive_frames = [
            PerceiveFrame(
                camera=f.camera,
                rgb=f.rgb,
                valid_depth=np.isfinite(f.world_xyz).all(axis=2),
            )
            for f in frame_list
        ]
        result = self._client.perceive(frame_list[0].observation_id, perceive_frames)
        rows: list[tuple[Any, list[dict[str, Any]]]] = []
        for frame, region_tuple in zip(frame_list, result.frames, strict=True):
            decoded: list[dict[str, Any]] = []
            for region in region_tuple:
                entry: dict[str, Any] = {
                    "score": float(region.score),
                    "valid_mask": region.valid_mask,
                    "label": dict(region.label),
                    "matching": dict(region.matching),
                    "image_sector": dict(region.image_sector),
                }
                if region.box_xyxy is not None:
                    entry["box_xyxy"] = list(region.box_xyxy)
                decoded.append(entry)
            rows.append((frame, decoded))
        return rows, dict(result.stats)

    def close(self) -> None:
        """Close the underlying client if owned by this wrapper."""
        if self._owns_client:
            self._client.close()


__all__ = ["FastPerceptionClient"]
