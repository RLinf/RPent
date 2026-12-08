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

"""Transport-independent RPC client for RPent's FastSAM-x + SigLIP2 perception service."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from components.models.fast_perception.server import (
    decode_bool_mask,
    encode_bool_mask,
    encode_rgb_png,
)
from rpent.utils.rpc import RpcClient


class FastPerceptionClient:
    """RPC client matching the ``FastRegionFrontend.perceive(frames)`` contract."""

    def __init__(self, client: RpcClient, *, timeout_s: float = 120.0) -> None:
        self._client = client
        self._timeout_s = float(timeout_s)

    def describe(self) -> dict[str, Any]:
        """Return static backend metadata reported by the perception service."""
        return dict(
            self._client.call(
                "fast_perception.describe",
                timeout_s=self._timeout_s,
            )
        )

    def perceive(
        self, frames: Iterable[Any]
    ) -> tuple[list[tuple[Any, list[dict[str, Any]]]], dict[str, Any]]:
        """Run batched perception over same-observation camera frames."""
        frame_list = list(frames)
        if not frame_list or len({f.observation_id for f in frame_list}) != 1:
            raise ValueError("fast frontend needs same-observation camera frames")

        encoded_frames = [
            {
                "camera": f.camera,
                "rgb_png_b64": encode_rgb_png(f.rgb),
                "valid_depth": encode_bool_mask(np.isfinite(f.world_xyz).all(axis=2)),
            }
            for f in frame_list
        ]
        response = self._client.call(
            "fast_perception.perceive",
            kwargs={
                "observation_id": frame_list[0].observation_id,
                "frames": encoded_frames,
            },
            timeout_s=self._timeout_s,
        )
        rows: list[tuple[Any, list[dict[str, Any]]]] = []
        for frame, raw_regions in zip(frame_list, response["frames"], strict=True):
            expected_hw = (int(frame.rgb.shape[0]), int(frame.rgb.shape[1]))
            decoded: list[dict[str, Any]] = []
            for region in raw_regions:
                decoded.append(
                    {
                        "score": float(region["score"]),
                        "valid_mask": decode_bool_mask(
                            region["valid_mask"], expected_shape=expected_hw
                        ),
                        "label": dict(region["label"]),
                        "matching": dict(region["matching"]),
                        "image_sector": dict(region["image_sector"]),
                    }
                )
            rows.append((frame, decoded))
        return rows, dict(response["stats"])
