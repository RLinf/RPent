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

"""Role definitions, result dataclasses, and client protocols for RPent inference."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np


class ModelRole(str, Enum):
    """Canonical inference roles consumed by RPent."""

    PLANNER = "planner"
    OBSERVER = "observer"
    GROUNDER = "grounder"
    SEGMENTER = "segmenter"
    AM_ACTOR = "am_actor"
    CUSTOM = "custom"


ALL_MODEL_ROLES: tuple[ModelRole, ...] = (
    ModelRole.PLANNER,
    ModelRole.OBSERVER,
    ModelRole.GROUNDER,
    ModelRole.SEGMENTER,
    ModelRole.AM_ACTOR,
    ModelRole.CUSTOM,
)
OPENAI_HTTP_ROLES: frozenset[ModelRole] = frozenset(
    {ModelRole.PLANNER, ModelRole.OBSERVER}
)
RPC_ROLES: frozenset[ModelRole] = frozenset(
    {
        ModelRole.GROUNDER,
        ModelRole.SEGMENTER,
        ModelRole.AM_ACTOR,
        ModelRole.CUSTOM,
    }
)


def parse_model_role(role: str | ModelRole) -> ModelRole:
    """Normalize a string or :class:`ModelRole` into a :class:`ModelRole`."""
    if isinstance(role, ModelRole):
        return role
    if not isinstance(role, str):
        raise ValueError(f"model role must be a string or ModelRole, got {role!r}")
    normalized = role.strip().lower().replace("-", "_")
    try:
        return ModelRole(normalized)
    except ValueError as exc:
        valid = ", ".join(r.value for r in ALL_MODEL_ROLES)
        raise ValueError(
            f"unknown model role {role!r}; expected one of: {valid}"
        ) from exc


_VARIANT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def split_model_role(role: str | ModelRole) -> tuple[ModelRole, str | None]:
    """Split ``role``, ``role.<variant>``, or ``role:<variant>`` into ``(ModelRole, variant)``."""
    if isinstance(role, ModelRole):
        return role, None
    if not isinstance(role, str):
        raise ValueError(f"model role must be a string or ModelRole, got {role!r}")
    raw = role.strip().lower()
    if "." in raw and ":" in raw:
        raise ValueError(f"ambiguous role variant separator in {role!r}")
    for sep in (".", ":"):
        if sep in raw:
            base_raw, _, variant = raw.partition(sep)
            if not _VARIANT_RE.match(variant):
                raise ValueError(f"invalid role variant {variant!r} in {role!r}")
            return parse_model_role(base_raw), variant
    return parse_model_role(raw), None


@dataclass(frozen=True)
class GroundResult:
    """Result from ``grounder.ground`` in unified ``[x, y]`` (``[col, row]``) coordinates."""

    found: bool
    point_xy: tuple[float, float] | None = None
    image_size: tuple[int, int] | None = None
    answer: str | None = None
    score: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifyResult:
    """Result from ``grounder.verify``."""

    answer: str
    verified: bool | None = None
    confidence: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PerceiveFrame:
    """One camera frame input for ``segmenter.perceive``."""

    camera: str
    rgb: np.ndarray | None = None
    valid_depth: np.ndarray | None = None
    frame_ref: str | None = None


@dataclass(frozen=True)
class PerceivedRegion:
    """One detected/classified region returned by ``segmenter.perceive``."""

    score: float
    valid_mask: np.ndarray
    label: dict[str, Any] = field(default_factory=dict)
    matching: dict[str, Any] = field(default_factory=dict)
    image_sector: dict[str, Any] = field(default_factory=dict)
    box_xyxy: tuple[float, float, float, float] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PerceiveResult:
    """Batched perception output returned by ``segmenter.perceive``."""

    observation_id: str
    frames: tuple[tuple[PerceivedRegion, ...], ...]
    stats: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SegmentResult:
    """Result from ``segmenter.segment`` with ``box_xyxy = [x1, y1, x2, y2]``."""

    found: bool
    score: float | None = None
    box_xyxy: tuple[float, float, float, float] | None = None
    mask: np.ndarray | None = None
    mask_shape: tuple[int, int] | None = None
    reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Grounder(Protocol):
    """Role protocol for visual grounding and identity verification (``grounder.*``)."""

    def describe(self) -> dict[str, Any]:
        """Return model capabilities and metadata."""
        ...

    def ground(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        query: str,
        *,
        point_mode: Literal["manipulation", "native", "surface"] = "manipulation",
    ) -> GroundResult:
        """Locate ``query`` in ``image`` and return ``point_xy = (x, y)`` (``(col, row)``)."""
        ...

    def verify(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        query: str | None,
        *,
        isolated: bool = False,
    ) -> VerifyResult:
        """Verify candidate identity in ``image`` against ``query``."""
        ...


@runtime_checkable
class Segmenter(Protocol):
    """Role protocol for region perception and prompted segmentation (``segmenter.*``)."""

    def describe(self) -> dict[str, Any]:
        """Return model capabilities and metadata."""
        ...

    def perceive(
        self,
        observation_id: str,
        frames: Sequence[PerceiveFrame | Mapping[str, Any]],
    ) -> PerceiveResult:
        """Segment and classify regions across a batch of camera frames."""
        ...

    def segment(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        *,
        text_prompt: str | None = None,
        point_xy: Sequence[float | int] | None = None,
        box_xyxy: Sequence[float | int] | None = None,
        min_score: float = 0.2,
    ) -> SegmentResult:
        """Segment ``image`` using text, ``point_xy = [x, y]``, or ``box_xyxy = [x1, y1, x2, y2]``."""
        ...


@runtime_checkable
class AMActor(Protocol):
    """Reserved role protocol for action-model actor services (``am_actor.*``)."""

    def describe(self) -> dict[str, Any]:
        """Return model capabilities and metadata."""
        ...

    def act(self, observation: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Predict an action chunk from an observation."""
        ...

    def reset(self, **kwargs: Any) -> dict[str, Any]:
        """Reset episode state on the action model."""
        ...


@runtime_checkable
class CustomRole(Protocol):
    """Reserved role protocol for custom extension RPC services (``custom.*``)."""

    def describe(self) -> dict[str, Any]:
        """Return service capabilities and metadata."""
        ...

    def invoke(
        self,
        action: str,
        payload: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Invoke a custom action on the service."""
        ...
