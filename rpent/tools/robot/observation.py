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

"""Standard observation tool provider and :class:`EpisodeHooks` backed by ``SnapshotStore``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Annotated, Any

from pydantic import Field

from rpent.tools.base import Tool, ToolResult, tool
from rpent.tools.media import CameraMetadata
from rpent.tools.protocol import BaseToolProvider
from rpent.tools.robot.capabilities import (
    ObservationSource,
    RobotSnapshot,
    SnapshotStore,
)

__all__ = [
    "ObservationToolProvider",
    "snapshot_to_tool_result",
]

_RESERVED_SNAPSHOT_KEYS = frozenset({"step", "terminated", "truncated", "success"})


def snapshot_to_tool_result(
    snapshot: RobotSnapshot,
    *,
    step: int,
    extra_data: dict[str, Any] | None = None,
) -> ToolResult:
    """Convert a recorded :class:`RobotSnapshot` into a model-facing :class:`ToolResult`.

    Note: ``snapshot.success`` is intentionally kept out of model-facing
    observations (used by ``episode_status()`` and run finalization) so oracle
    benchmark success accumulators are not leaked to planners.
    """
    payload: dict[str, Any] = {
        **{k: v for k, v in snapshot.proprio.items() if k != "success"},
        "step": step,
        "terminated": snapshot.terminated,
        "truncated": snapshot.truncated,
    }
    if snapshot.extras:
        for key, value in snapshot.extras.items():
            if key not in _RESERVED_SNAPSHOT_KEYS:
                payload[key] = value
    if extra_data:
        payload.update(extra_data)

    images: list[tuple[bytes, CameraMetadata]] = []
    camera_names: list[str] = []
    for camera_name, frame in snapshot.frames.items():
        raw = frame.png_bytes()
        camera_names.append(camera_name)
        meta = CameraMetadata(
            camera=camera_name,
            step=step,
            image_shape=frame.image_shape,
            media_type="image/png",
            artifact=frame.source_refs.get("rgb"),
            world_artifact=frame.source_refs.get("world_xyz"),
            role=frame.role,
            pixel_order="row_col" if frame.has_3d else None,
            is_primary=frame.is_primary,
            kind="observation_image",
        )
        images.append((raw, meta))
    if camera_names and "cameras" not in payload:
        payload["cameras"] = camera_names
    return ToolResult.from_images(payload, images, recorded_step=step)


class ObservationToolProvider(BaseToolProvider):
    """Provide canonical ``view_env_state``, optional ``observe``, and :class:`EpisodeHooks`.

    ``view_env_state`` is a parallel read-only query over recorded snapshots
    (``observation_mode="none"``). When ``include_observe=True``, ``observe``
    runs exclusively on ``lock_group="robot"`` with ``observation_mode="full"``
    so it captures a fresh frame and delivers every configured camera view
    unless images are disabled on the toolkit.

    Injected ``source`` and ``store`` objects are borrowed (never closed by
    this provider); runtime/caller code owns client teardown.
    """

    def __init__(
        self,
        store: SnapshotStore,
        *,
        source: ObservationSource | None = None,
        include_observe: bool = False,
        solved_fn: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__("robot.observation")
        if include_observe and source is None:
            raise ValueError(
                "ObservationToolProvider(include_observe=True) requires an ObservationSource"
            )
        self._store = store
        self._source = source
        self._include_observe = include_observe
        self._solved_fn = solved_fn

    def capture(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        """Capture one fresh snapshot from ``source``, record it in ``store``, and format it."""
        if self._source is None:
            raise RuntimeError(
                "ObservationToolProvider.capture() requires an ObservationSource"
            )
        snapshot = self._source.capture()
        step = self._store.record(
            snapshot,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        )
        recorded = self._store.get_snapshot(step)
        return snapshot_to_tool_result(recorded, step=step)

    def initial_observation(self) -> ToolResult | None:
        """Return the recorded step-0 observation for programmatic rollouts, if available."""
        try:
            recorded = self._store.get_snapshot(0)
        except LookupError:
            return None
        return snapshot_to_tool_result(recorded, step=recorded.step)

    def episode_status(self) -> dict[str, Any] | None:
        """Return native episode status from the latest recorded snapshot."""
        try:
            snap = self._store.get_snapshot(-1)
        except LookupError:
            return None
        solved = (
            bool(self._solved_fn())
            if self._solved_fn is not None
            else bool(snap.success)
        )
        return {
            "done": bool(snap.terminated or snap.truncated),
            "terminated": bool(snap.terminated),
            "truncated": bool(snap.truncated),
            "success": solved,
        }

    def solved(self) -> bool:
        """Return whether the environment has reported the task complete."""
        if self._solved_fn is not None:
            return bool(self._solved_fn())
        try:
            snap = self._store.get_snapshot(-1)
        except LookupError:
            return False
        return bool(snap.success)

    def tools(self) -> Sequence[Tool]:
        """Return ``view_env_state`` and optionally ``observe``."""
        items: list[Tool] = [self.view_env_state]
        if self._include_observe:
            items.append(self.observe)
        return tuple(items)

    @tool(
        readonly=True,
        lock_group="robot",
        observation_mode="none",
    )
    def view_env_state(
        self,
        step: Annotated[int, Field(ge=-1)] = -1,
    ) -> ToolResult:
        """Inspect a recorded environment observation and its camera images without moving the robot.

        Args:
            step: Recorded step index, or -1 for the latest step.
        """
        try:
            snapshot = self._store.get_snapshot(step)
        except LookupError as exc:
            if self._store.latest_step_index() is None:
                return ToolResult(data={"error": str(exc), "code": "no_observation"})
            return ToolResult(data={"error": str(exc)})
        except ValueError as exc:
            return ToolResult(data={"error": str(exc)})
        return snapshot_to_tool_result(snapshot, step=snapshot.step)

    @tool(
        readonly=True,
        exclusive=True,
        lock_group="robot",
        observation_mode="full",
        preserve_result=True,
    )
    def observe(self) -> ToolResult:
        """Capture a fresh multi-camera observation without moving the robot."""
        return ToolResult(data={"observed": True})
