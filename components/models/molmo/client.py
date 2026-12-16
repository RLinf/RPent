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

"""Thin wrapper delegating Molmo visual grounding to ``components.infra.inference.GrounderClient``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from components.infra.inference.clients import GrounderClient
from components.infra.inference.config import RoleEndpointConfig
from components.infra.inference.contracts import GroundResult
from components.infra.inference.transport import RoleRpcTransport

MolmoResult = GroundResult


class MolmoClient:
    """Thin wrapper over :class:`components.infra.inference.GrounderClient` using ``grounder.*``."""

    def __init__(
        self,
        client: GrounderClient | RoleRpcTransport | RoleEndpointConfig | str,
        *,
        timeout_s: float = 180.0,
        point_mode: Literal["manipulation", "native", "surface"] = "manipulation",
    ) -> None:
        if point_mode not in ("manipulation", "native", "surface"):
            raise ValueError("point_mode must be manipulation, native, or surface")
        self._point_mode: Literal["manipulation", "native", "surface"] = point_mode
        if isinstance(client, GrounderClient):
            self._client = client
            self._owns_client = False
        else:
            self._client = GrounderClient(
                client,
                timeout_s=timeout_s,
                default_point_mode=point_mode,
            )
            self._owns_client = True

    @property
    def grounder(self) -> GrounderClient:
        """Return the underlying :class:`GrounderClient`."""
        return self._client

    def describe(self) -> dict[str, Any]:
        """Return ``grounder.describe`` metadata."""
        return self._client.describe()

    def ground(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        query: str,
        *,
        point_mode: Literal["manipulation", "native", "surface"] | None = None,
    ) -> GroundResult:
        """Locate ``query`` in ``image`` returning unified ``point_xy = (x, y)``."""
        mode = self._point_mode if point_mode is None else point_mode
        return self._client.ground(image, query, point_mode=mode)

    def ground_surface(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        query: str,
    ) -> GroundResult:
        """Locate one visible surface anchor via ``grounder.ground(..., mode="surface")``."""
        return self._client.ground(image, query, point_mode="surface")

    def verify(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        query: str | None,
        *,
        point_xy: Sequence[float | int] | None = None,
        isolated: bool = False,
    ) -> str:
        """Return the grounder's verification answer string via ``grounder.verify``."""
        return self._client.verify(
            image, query, point_xy=point_xy, isolated=isolated
        ).answer

    def close(self) -> None:
        """Close the underlying client if owned by this wrapper."""
        if self._owns_client:
            self._client.close()


__all__ = ["MolmoClient", "MolmoResult"]
