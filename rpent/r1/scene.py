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

from rpent.utils.rpc import RpcClient, RpcFacade


def check_step_limit(max_episode_steps: int) -> None:
    """Check direct Python calls before starting a native simulator."""
    if type(max_episode_steps) is not int or max_episode_steps < 1:
        raise ValueError("max_episode_steps must be positive")


def resolve_render_quality(value: str | None) -> str:
    """Resolve the renderer setting before selecting a cached scene."""
    quality = (value or os.getenv("RPENT_RENDER_QUALITY") or "fast").strip().lower()
    if quality not in ("fast", "high"):
        raise ValueError("render_quality must be fast or high")
    return quality


class LocalClient(RpcClient):
    """Bind the existing environment client without opening a second socket."""

    def __init__(self, facade: RpcFacade) -> None:
        super().__init__()
        self.facade = facade

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        return self.facade._dispatch(method, args, kwargs or {})


class Scene(Protocol):
    """One native scene. Its owner decides how to reset it."""

    def close(self) -> None: ...


_Scene = TypeVar("_Scene", bound=Scene)


class SceneCache:
    """Keep one initialized scene, never a tool history or episode client."""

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
        """Replace a stale scene before opening another. Discard on failure."""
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
        except BaseException:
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
