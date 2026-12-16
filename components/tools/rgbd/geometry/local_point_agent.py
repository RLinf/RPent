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

"""Use a local grounder service as the sole model of a typed Pydantic AI agent."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, FiniteFloat, PositiveInt
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from components.infra.inference.contracts import Grounder, GroundResult


class VisualGrounder(Protocol):
    """Select an original-image ``[x, y]`` (``[col, row]``) point from RGB and a query."""

    def ground(self, image: bytes, query: str) -> GroundResult:
        """Return a visible point or an absent target."""
        ...


class PointOutput(BaseModel):
    """At most one point measured in the supplied RGB raster."""

    xy: tuple[FiniteFloat, FiniteFloat] | None
    image_size: tuple[PositiveInt, PositiveInt]
    answer: str | None = None


class LocalPointAgent:
    """Translate structured agent I/O to one local grounder call without a text planner."""

    def __init__(self, backend: Grounder | VisualGrounder):
        self._backend = backend

        def respond(messages, info):
            request = next(
                p for p in messages[-1].parts if isinstance(p, UserPromptPart)
            )
            query, image = request.content
            result = backend.ground(image.data, query)
            output = PointOutput(
                xy=result.point_xy if result.found else None,
                image_size=result.image_size,
                answer=result.answer,
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name, output.model_dump(mode="json")
                    )
                ]
            )

        self._agent = Agent(
            FunctionModel(respond, model_name="local-grounder-point"),
            output_type=PointOutput,
            retries=0,
        )

    def verify(
        self, image: bytes, query: str | None, *, isolated: bool = False
    ) -> str | None:
        """Reuse the injected local grounder; point-only backends return None."""
        verify_fn = getattr(self._backend, "verify", None)
        if verify_fn is None:
            return None
        result = (
            verify_fn(image, query, isolated=True)
            if isolated
            else verify_fn(image, query)
        )
        return result.answer if hasattr(result, "answer") else result

    def ground(self, image: bytes, query: str) -> GroundResult:
        """Select one visible point in unified ``[x, y]`` pixel coordinates."""
        result = self._agent.run_sync(
            [query, BinaryContent(data=image, media_type="image/png")]
        ).output
        return GroundResult(
            found=result.xy is not None,
            point_xy=result.xy,
            image_size=result.image_size,
            answer=result.answer,
        )
