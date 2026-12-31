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

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from rpent.tools.base import Tool, ToolResult, tool
from rpent.tools.media import CameraMetadata, encode_frame_pair
from rpent.tools.protocol import BaseToolProvider
from rpent.tools.robot.capabilities import (
    CalibratedFrame,
    ObservationSource,
    RobotSnapshot,
    SnapshotStore,
)
from rpent.tools.robot.store import DiskSnapshotStore

if TYPE_CHECKING:
    from rpent.spatial.calibration import Coordinates

__all__ = [
    "ObservationToolProvider",
    "coordinate_description",
    "snapshot_to_tool_result",
]

_RESERVED_SNAPSHOT_KEYS = frozenset({"step", "terminated", "truncated", "success"})


def coordinate_description(coords: Coordinates) -> dict[str, Any]:
    """Serialize mounting-frame coordinates in SI metres for planner feedback headers."""
    metadata = coords.metadata()
    return {
        "tcp": metadata["tcp"],
        "units": metadata["units"],
        "axes": metadata["axes"],
        "contract_version": "episode_coordinates_v2",
        "frame_version": coords.version,
        "orientation": (
            "fixed-axis XYZ RPY radians; tool +x closes the jaws, +z approaches"
        ),
        "table_height_above_base_m": None
        if coords.table_height_m is None
        else round(coords.table_height_m, 6),
        **(
            {
                "support_surface": "floor",
                "floor_height_above_base_m": round(coords.floor_height_m, 6),
            }
            if coords.floor_height_m is not None
            else {}
        ),
    }


def snapshot_to_tool_result(
    snapshot: RobotSnapshot,
    *,
    step: int,
    extra_data: dict[str, Any] | None = None,
    display_size: int | None = None,
    frames_override: Mapping[str, CalibratedFrame] | None = None,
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

    selected_frames = snapshot.frames if frames_override is None else frames_override
    images: list[tuple[bytes, CameraMetadata]] = []
    camera_names: list[str] = []
    for camera_name, frame in selected_frames.items():
        camera_names.append(camera_name)
        images.append(
            encode_frame_pair(camera_name, frame, step=step, display_size=display_size)
        )
    if camera_names and "cameras" not in payload:
        payload["cameras"] = camera_names
    return ToolResult.from_images(payload, images, recorded_step=step)


class ObservationToolProvider(BaseToolProvider):
    """Provide canonical ``view_env_state``, optional ``observe``, and :class:`EpisodeHooks`.

    ``view_env_state(step=-1)`` is a parallel read-only query over recorded
    snapshots (``observation_mode="none"``) returning all configured cameras,
    while :meth:`collect_views` provides single-camera lazy rendering. When
    ``include_observe=True``, ``observe`` runs exclusively on
    ``lock_group="robot"`` with ``observation_mode="full"`` so it captures a
    fresh frame and delivers every configured camera view unless images are
    disabled on the toolkit.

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
        progress_fn: Callable[[], float | None] | None = None,
        service_errors_fn: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
        display_size: int | None = None,
        cameras: Sequence[str] | None = None,
        lazy_capture: Callable[[str, int], CalibratedFrame] | None = None,
        coordinates: Callable[[], Coordinates | None] | None = None,
        compact_opening: bool = False,
    ) -> None:
        super().__init__("robot.observation")
        if include_observe and source is None:
            raise ValueError(
                "ObservationToolProvider(include_observe=True) requires an ObservationSource"
            )
        if display_size is not None and (
            isinstance(display_size, bool) or display_size < 1
        ):
            raise ValueError(f"display_size must be positive, got {display_size!r}")
        self._store = store
        self._source = source
        self._include_observe = include_observe
        self._solved_fn = solved_fn
        self._progress_fn = progress_fn
        self._service_errors_fn = service_errors_fn
        self._display_size = display_size
        self._cameras: tuple[str, ...] = () if cameras is None else tuple(cameras)
        self._discovered_cameras: tuple[str, ...] = ()
        self._lazy_capture = lazy_capture
        self._coordinates = coordinates
        self._compact_opening = bool(compact_opening)
        self._coord_lock = threading.Lock()
        self._last_sent_frame_version: int | None = None

    def _remember_cameras(self, frames: Mapping[str, CalibratedFrame]) -> None:
        if self._cameras or not frames:
            return
        with self._coord_lock:
            known = list(self._discovered_cameras)
            seen = set(known)
            for name in frames:
                if name not in seen:
                    known.append(name)
                    seen.add(name)
            self._discovered_cameras = tuple(known)

    @property
    def display_size(self) -> int | None:
        """Optional long-edge pixel bound applied to model-facing RGB views."""
        return self._display_size

    @property
    def cameras(self) -> tuple[str, ...]:
        """Configured camera names in display order."""
        return self._cameras

    def known_cameras(self) -> tuple[str, ...]:
        """Return configured cameras, falling back to discovered or stored snapshot cameras."""
        if self._cameras:
            return self._cameras
        with self._coord_lock:
            discovered = self._discovered_cameras
        if discovered:
            return discovered
        try:
            snap = self._store.get_snapshot(-1)
        except LookupError:
            return ()
        if snap.frames:
            self._remember_cameras(snap.frames)
            return tuple(snap.frames)
        if snap.step > 0:
            try:
                snap0 = self._store.get_snapshot(0)
            except LookupError:
                return ()
            if snap0.frames:
                self._remember_cameras(snap0.frames)
                return tuple(snap0.frames)
        return ()

    def buffered_service_errors(self) -> list[dict[str, Any]]:
        """Return locally buffered service errors without probing live simulator hooks."""
        if self._service_errors_fn is None:
            return []
        return [dict(item) for item in self._service_errors_fn()]

    def attach_coordinates(self, data: dict[str, Any]) -> None:
        """Attach SI-metre ``coordinates`` metadata on first call and whenever ``frame_version`` advances."""
        if self._coordinates is None:
            return
        coords = self._coordinates()
        if coords is None:
            return
        with self._coord_lock:
            if self._last_sent_frame_version == coords.version:
                return
            data["coordinates"] = coordinate_description(coords)
            data["position_unit"] = "m"
            self._last_sent_frame_version = coords.version

    def has_solved_hook(self) -> bool:
        """Whether an explicit live ``solved_fn`` hook is attached."""
        return self._solved_fn is not None

    def capture_terminal_snapshot(self) -> RobotSnapshot | None:
        """Capture one native terminal snapshot from ``source`` when available."""
        if self._source is None:
            return None
        return self._source.capture()

    def latest_state(self) -> tuple[dict[str, Any], int] | None:
        """Return ``(state_dict, step)`` from the latest recorded snapshot, or ``None``."""
        try:
            snap = self._store.get_snapshot(-1)
        except LookupError:
            return None
        proprio = {
            k: v for k, v in snap.proprio.items() if k not in ("success", "task")
        }
        return {"step": snap.step, **proprio}, snap.step

    def _effective_lazy_capture(
        self,
    ) -> Callable[[str, int], CalibratedFrame] | None:
        if self._lazy_capture is not None:
            return self._lazy_capture
        if self._source is None:
            return None
        source = self._source
        lock = threading.Lock()
        cached: dict[int, dict[str, CalibratedFrame]] = {}

        def _capture_from_source(camera: str, step: int) -> CalibratedFrame:
            with lock:
                frames = cached.get(step)
                if frames is None:
                    snap = source.capture()
                    self._remember_cameras(snap.frames)
                    frames = {
                        cam: frame if frame.step == step else frame.with_step(step)
                        for cam, frame in snap.frames.items()
                    }
                    cached.clear()
                    cached[step] = frames
                if camera not in frames:
                    raise LookupError(
                        f"camera {camera!r} not returned by ObservationSource.capture()"
                    )
                return frames[camera]

        return _capture_from_source

    def _eager_frames_for_disk(
        self, existing: Mapping[str, CalibratedFrame] | None = None
    ) -> dict[str, CalibratedFrame]:
        frames = (
            dict(existing)
            if existing is not None
            else (
                dict(self._source.capture().frames) if self._source is not None else {}
            )
        )
        cameras = self._cameras or self.known_cameras()
        if self._lazy_capture is not None and cameras:
            latest = self._store.latest_step_index()
            next_step = 0 if latest is None else latest + 1
            for cam in cameras:
                if cam not in frames:
                    frames[cam] = self._lazy_capture(cam, next_step)
        return frames

    def record_lazy_state(
        self,
        snapshot: RobotSnapshot,
        *,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float = 0.0,
    ) -> int:
        """Record a state snapshot lazily in memory, or eagerly when backed by disk."""
        if isinstance(self._store, DiskSnapshotStore):
            disk_snap = (
                snapshot
                if snapshot.frames
                else replace(snapshot, frames=self._eager_frames_for_disk())
            )
            self._remember_cameras(disk_snap.frames)
            return self._store.record(
                disk_snap,
                command=command,
                result=result,
                elapsed_s=elapsed_s,
                lazy_capture=None,
            )
        self._remember_cameras(snapshot.frames)
        return self._store.record(
            snapshot,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            lazy_capture=self._effective_lazy_capture(),
        )

    def _resolve_frames(
        self, snapshot: RobotSnapshot, *, camera: str = "all"
    ) -> dict[str, CalibratedFrame]:
        if camera == "all":
            expected_cameras = self._cameras or self.known_cameras()
            is_latest = snapshot.step == self._store.latest_step_index()
            if expected_cameras and (
                self._lazy_capture is not None
                or len(snapshot.frames) < len(expected_cameras)
            ):
                resolved: dict[str, CalibratedFrame] = {}
                for name in expected_cameras:
                    if name in snapshot.frames:
                        resolved[name] = snapshot.frames[name]
                    elif is_latest:
                        resolved[name] = self._store.get_observation(
                            camera=name, step=snapshot.step
                        )
                return resolved
            if (
                not expected_cameras
                and not snapshot.frames
                and is_latest
                and self._source is not None
            ):
                fresh = self._source.capture()
                self._remember_cameras(fresh.frames)
                return {
                    name: (
                        frame
                        if frame.step == snapshot.step
                        else frame.with_step(snapshot.step)
                    )
                    for name, frame in fresh.frames.items()
                }
            return dict(snapshot.frames)
        if self._cameras and camera not in self._cameras:
            raise ValueError(
                f"Unknown camera {camera!r}; choose from {', '.join(self._cameras)}"
            )
        if camera in snapshot.frames:
            return {camera: snapshot.frames[camera]}
        return {camera: self._store.get_observation(camera=camera, step=snapshot.step)}

    def collect_views(
        self, camera: str = "all", *, step: int = -1
    ) -> tuple[list[tuple[bytes, CameraMetadata]], list[dict[str, Any]], int]:
        """Render requested camera view(s) at ``step`` and return ``(pairs, summaries, resolved_step)``."""
        snapshot = self._store.get_snapshot(step)
        frames = self._resolve_frames(snapshot, camera=camera)
        pairs: list[tuple[bytes, CameraMetadata]] = []
        summaries: list[dict[str, Any]] = []
        for name, frame in frames.items():
            raw, meta = encode_frame_pair(
                name, frame, step=snapshot.step, display_size=self._display_size
            )
            pairs.append((raw, meta))
            summaries.append(
                {
                    "camera": name,
                    "size": list(meta.image_shape or frame.image_shape),
                }
            )
        return pairs, summaries, snapshot.step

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
        self._remember_cameras(snapshot.frames)
        if isinstance(self._store, DiskSnapshotStore):
            eager_frames = self._eager_frames_for_disk(snapshot.frames)
            if eager_frames != snapshot.frames:
                snapshot = replace(snapshot, frames=eager_frames)
            lazy = None
        else:
            lazy = self._lazy_capture
        step = self._store.record(
            snapshot,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            lazy_capture=lazy,
        )
        recorded = self._store.get_snapshot(step)
        frames = self._resolve_frames(recorded, camera="all")
        tool_result = snapshot_to_tool_result(
            recorded,
            step=step,
            display_size=self._display_size,
            frames_override=frames,
        )
        if step > 0:
            self.attach_coordinates(tool_result.data)
        return tool_result

    def initial_observation(self) -> ToolResult | None:
        """Return the recorded step-0 observation for programmatic rollouts, if available."""
        try:
            recorded = self._store.get_snapshot(0)
        except LookupError:
            return None
        if self._compact_opening:
            pairs, summaries, step = self.collect_views("all", step=recorded.step)
            proprio = {
                k: v
                for k, v in recorded.proprio.items()
                if k not in ("success", "task")
            }
            state: dict[str, Any] = {
                "step": step,
                **proprio,
                "terminated": recorded.terminated,
                "truncated": recorded.truncated,
            }
            data: dict[str, Any] = {"state": state, "images": summaries}
            if "task" in recorded.proprio:
                data["task"] = recorded.proprio["task"]
            self.attach_coordinates(data)
            return ToolResult.from_images(data=data, images=pairs, recorded_step=step)
        frames = self._resolve_frames(recorded, camera="all")
        result = snapshot_to_tool_result(
            recorded,
            step=recorded.step,
            display_size=self._display_size,
            frames_override=frames,
        )
        self.attach_coordinates(result.data)
        return result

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
        status: dict[str, Any] = {
            "done": bool(snap.terminated or snap.truncated),
            "terminated": bool(snap.terminated),
            "truncated": bool(snap.truncated),
            "success": solved,
        }
        if self._progress_fn is not None:
            val = self._progress_fn()
            status["progress"] = None if val is None else float(val)
        if self._service_errors_fn is not None:
            status["service_errors"] = list(self._service_errors_fn())
        return status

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
            frames = self._resolve_frames(snapshot, camera="all")
        except LookupError as exc:
            if self._store.latest_step_index() is None:
                return ToolResult(data={"error": str(exc), "code": "no_observation"})
            return ToolResult(data={"error": str(exc)})
        except ValueError as exc:
            return ToolResult(data={"error": str(exc)})
        return snapshot_to_tool_result(
            snapshot,
            step=snapshot.step,
            display_size=self._display_size,
            frames_override=frames,
        )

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
