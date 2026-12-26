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

"""Validate structured grounding output from a local Molmo point service."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, FiniteFloat, PositiveInt

from components.models.molmo.client import MolmoResult


class VisualGrounder(Protocol):
    """Select an original-image column/row point from RGB and a description."""

    def ground(self, image: bytes, query: str) -> MolmoResult:
        """Return a visible point or an absent target."""
        ...


class PointOutput(BaseModel):
    """At most one point measured in the supplied RGB raster."""

    xy: tuple[FiniteFloat, FiniteFloat] | None
    image_size: tuple[PositiveInt, PositiveInt]
    answer: str | None = None


class LocalPointAgent:
    """Validate structured point output from one local native point backend."""

    def __init__(self, backend: VisualGrounder):
        self._backend = backend

    def verify(
        self, image: bytes, query: str | None, *, isolated: bool = False
    ) -> str | None:
        """Reuse the injected local model; old point-only backends have no identity verdict."""
        verify = getattr(self._backend, "verify", None)
        if verify is None:
            return None
        return verify(image, query, isolated=True) if isolated else verify(image, query)

    def ground(self, image: bytes, query: str) -> MolmoResult:
        """Call the local point backend and validate its coordinates and image size."""
        raw = self._backend.ground(image, query)
        output = PointOutput(
            xy=raw.point_xy if raw.found else None,
            image_size=raw.image_size,
            answer=raw.answer,
        )
        return MolmoResult(
            found=output.xy is not None,
            point_xy=output.xy,
            image_size=output.image_size,
            answer=output.answer,
        )
