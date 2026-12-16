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

"""Thin wrapper delegating SAM3 segmentation to ``components.infra.inference.SegmenterClient``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from components.infra.inference.clients import SegmenterClient
from components.infra.inference.config import RoleEndpointConfig
from components.infra.inference.contracts import SegmentResult
from components.infra.inference.transport import RoleRpcTransport

Sam3Result = SegmentResult


class Sam3Client:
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

    def segment(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        *,
        text_prompt: str | None = None,
        point_xy: Sequence[float | int] | None = None,
        box_xyxy: Sequence[float | int] | None = None,
        min_score: float = 0.2,
    ) -> SegmentResult:
        """Segment ``image`` via ``segmenter.segment`` using ``point_xy = [x, y]``."""
        return self._client.segment(
            image,
            text_prompt=text_prompt,
            point_xy=point_xy,
            box_xyxy=box_xyxy,
            min_score=min_score,
        )

    def close(self) -> None:
        """Close the underlying client if owned by this wrapper."""
        if self._owns_client:
            self._client.close()


__all__ = ["Sam3Client", "Sam3Result"]
