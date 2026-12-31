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

"""Lifetime of a single simulator instance between sequential episodes."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Protocol, TypeVar

__all__ = [
    "Scene",
    "SceneCache",
    "bind_episode",
    "check_step_limit",
    "resolve_render_quality",
]


def check_step_limit(max_episode_steps: int) -> None:
    """Validate an explicit native simulator step budget before opening a scene."""
    if type(max_episode_steps) is not int or max_episode_steps < 1:
        raise ValueError("max_episode_steps must be positive")


def resolve_render_quality(value: str | None) -> str:
    """Resolve the simulator renderer quality before selecting a cached scene."""
    quality = (value or os.getenv("RPENT_RENDER_QUALITY") or "fast").strip().lower()
    if quality not in ("fast", "high"):
        raise ValueError("render_quality must be fast or high")
    return quality


class Scene(Protocol):
    """One native simulator scene. Its owner decides how to reset it."""

    def close(self) -> None: ...


class _EpisodeToolkit(Protocol):
    """Minimal toolkit lifecycle contract for :func:`bind_episode`."""

    @property
    def infrastructure_error(self) -> dict[str, Any] | None: ...

    def close(self) -> None: ...


_Scene = TypeVar("_Scene", bound=Scene)
_ToolkitT = TypeVar("_ToolkitT", bound=_EpisodeToolkit)


class SceneCache:
    """Keep one initialized scene across sequential episodes, never tool history."""

    def __init__(self) -> None:
        self._key: object | None = None
        self.healthy = True
        self._scene: Any = None
        self._discard: Callable[[Any], None] | None = None
        self._discarded = False
        self._busy = False

    @contextmanager
    def use(
        self,
        key: object,
        create: Callable[[], _Scene],
        *,
        reset: Callable[[_Scene], None] | None = None,
        discard: Callable[[_Scene], None] | None = None,
    ) -> Iterator[_Scene]:
        """Replace a stale scene before opening another; discard on failure unless exc.discard_scene is False."""
        if not self.healthy:
            raise RuntimeError("Simulator needs a restart")
        if self._discard is not None and self._key != key:
            raise ValueError("Changing process settings requires a new simulator")
        if self._busy:
            raise RuntimeError("Scene is already in use")
        self._busy = True
        try:
            if self._key != key or self._scene is None:
                self.close()
                self._scene = create()
                self._key = key
                reset = None
            self._discard = discard
            self._discarded = False
            if reset is not None:
                reset(self._scene)
            yield self._scene
        except BaseException as exc:
            if getattr(exc, "discard_scene", True):
                self.discard()
            raise
        finally:
            self._busy = False

    def discard(self) -> None:
        """Drop a failed scene. Process-wide runtimes can keep their application."""
        if self._discard is None:
            self.close()
        elif not self._discarded:
            self._discarded = True
            try:
                self._discard(self._scene)
            except BaseException:
                self.healthy = False
                raise

    def close(self) -> None:
        """Release the cached resource once."""
        self._discard = None
        scene, self._scene, self._key = self._scene, None, None
        if scene is not None:
            try:
                scene.close()
            except BaseException:
                self.healthy = False
                raise


@contextmanager
def bind_episode(
    toolkit: _ToolkitT,
    *,
    cache: SceneCache | None = None,
) -> Iterator[_ToolkitT]:
    """Close ``toolkit`` on exit and discard ``cache`` when an infrastructure fault latched."""
    try:
        yield toolkit
    finally:
        toolkit.close()
        if cache is not None and toolkit.infrastructure_error:
            cache.discard()
