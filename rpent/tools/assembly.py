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

"""Shared robot toolkit assembly across orthogonal ``in_memory`` x ``ToolPreset`` axes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools.compact_perception import CompactPerceptionToolProvider
from rpent.tools.media import ImageDeliveryPolicy
from rpent.tools.motion import ServoConvergence
from rpent.tools.perception import (
    PerceptionToolProvider,
    Segmenter,
)
from rpent.tools.protocol import ToolProvider
from rpent.tools.robot.batch_motion import BatchMotionToolProvider
from rpent.tools.robot.capabilities import (
    ArmDriver,
    CalibratedFrame,
    GripperDriver,
    ObservationSource,
    SnapshotStore,
)
from rpent.tools.robot.motion import MotionToolProvider
from rpent.tools.robot.observation import ObservationToolProvider
from rpent.tools.robot.store import DiskSnapshotStore, InMemoryObservationStore
from rpent.tools.toolkit import Toolkit

if TYPE_CHECKING:
    from rpent.memory import MemoryManager
    from rpent.spatial.calibration import Coordinates

__all__ = [
    "VALID_TOOL_PRESETS",
    "ToolPreset",
    "build_robot_toolkit",
    "validate_tool_preset",
]

ToolPreset = Literal["primitive", "batch_primitive", "hybrid", "compact_batch"]
VALID_TOOL_PRESETS: tuple[ToolPreset, ...] = (
    "primitive",
    "batch_primitive",
    "hybrid",
    "compact_batch",
)


def validate_tool_preset(preset: str) -> ToolPreset:
    """Validate and return a canonical :data:`ToolPreset` literal."""
    if not isinstance(preset, str) or preset not in VALID_TOOL_PRESETS:
        allowed = ", ".join(VALID_TOOL_PRESETS)
        raise ValueError(f"preset must be one of ({allowed}), got {preset!r}")
    return preset  # type: ignore[return-value]


def build_robot_toolkit(
    *,
    source: ObservationSource,
    arm: ArmDriver | None = None,
    gripper: GripperDriver | None = None,
    cameras: Sequence[str] | None = None,
    depth_cameras: Sequence[str] | None = None,
    preset: ToolPreset = "primitive",
    in_memory: bool = False,
    state_output_dir: Path | str | None = None,
    dashboard_events: DashboardEventSink | None = None,
    memory: MemoryManager | None = None,
    sam3_client: Segmenter | None = None,
    segment_min_score: float = 0.2,
    extra_providers: Sequence[ToolProvider] = (),
    solved_fn: Callable[[], bool] | None = None,
    progress_fn: Callable[[], float | None] | None = None,
    state_fn: Callable[[], Mapping[str, Any]] | None = None,
    coordinates: Callable[[], Coordinates | None] | None = None,
    lazy_capture: Callable[[str, int], CalibratedFrame] | None = None,
    display_size: int | None = None,
    image_delivery: ImageDeliveryPolicy = "all",
    include_common_tools: bool | None = None,
    latch_uncertain_failures: bool | None = None,
    max_actions_per_call: int = 4,
    convergence: ServoConvergence | None = None,
    capture_initial: bool = True,
    freeze: bool = False,
    bind_cancel: Callable[[Callable[[], None]], None] | None = None,
) -> Toolkit:
    """Assemble a composable SI-metre :class:`Toolkit` from orthogonal storage and preset choices.

    Axes:
        - ``in_memory``: ``True`` uses :class:`InMemoryObservationStore` (lazy capture,
          no disk I/O, episode fault latching enabled by default); ``False`` uses
          :class:`DiskSnapshotStore` when ``state_output_dir`` is provided.
        - ``preset``:
            - ``"primitive"``: ``ObservationToolProvider`` + ``MotionToolProvider`` +
              ``PerceptionToolProvider``.
            - ``"batch_primitive"``: ``ObservationToolProvider`` +
              ``BatchMotionToolProvider`` + ``PerceptionToolProvider``.
            - ``"hybrid"``: ``"primitive"`` plus ``extra_providers`` (e.g. WAM / VLA).
            - ``"compact_batch"``: ``CompactPerceptionToolProvider`` (``view_env``,
              ``segment``, ``back_project``) + ``BatchMotionToolProvider``
              (``execute_actions``).
    """
    resolved_preset = validate_tool_preset(preset)
    env_state: EnvState | None = (
        None if in_memory or state_output_dir is None else EnvState(state_output_dir)
    )
    resolved_cameras = None if cameras is None else tuple(cameras)
    store: SnapshotStore = (
        InMemoryObservationStore(
            cameras=resolved_cameras,
            keep_png=resolved_preset != "compact_batch" or sam3_client is not None,
        )
        if env_state is None
        else DiskSnapshotStore(env_state, cameras=resolved_cameras)
    )

    service_errors_ref: list[Callable[[], Sequence[dict[str, object]]]] = []
    observation = ObservationToolProvider(
        store,
        source=source,
        solved_fn=solved_fn,
        progress_fn=progress_fn,
        service_errors_fn=lambda: service_errors_ref[0]() if service_errors_ref else (),
        display_size=display_size,
        cameras=resolved_cameras,
        lazy_capture=lazy_capture,
        coordinates=coordinates,
        compact_opening=resolved_preset == "compact_batch",
    )

    resolved_common = (
        resolved_preset != "compact_batch"
        if include_common_tools is None
        else include_common_tools
    )
    resolved_latch = (
        in_memory or resolved_preset == "compact_batch"
        if latch_uncertain_failures is None
        else latch_uncertain_failures
    )
    toolkit = Toolkit(
        dashboard_events=dashboard_events,
        state=env_state,
        memory=memory,
        include_common_tools=resolved_common,
        image_delivery=image_delivery,
        hooks=observation,
        latch_uncertain_failures=resolved_latch,
    )
    try:
        if bind_cancel is not None:
            bind_cancel(toolkit.raise_if_cancelled)

        if resolved_preset == "compact_batch":
            if not resolved_cameras:
                raise ValueError("preset='compact_batch' requires explicit cameras")
            perception: PerceptionToolProvider | CompactPerceptionToolProvider = (
                CompactPerceptionToolProvider(
                    store,
                    cameras=resolved_cameras,
                    depth_cameras=depth_cameras,
                    segmenter=sam3_client,
                    segment_min_score=segment_min_score,
                    display_size=display_size,
                    coordinates=coordinates,
                    include_view_env=True,
                )
            )
            service_errors_ref.append(lambda: perception.service_errors)
            toolkit.mount(perception)
            if arm is not None:
                toolkit.mount(
                    BatchMotionToolProvider(
                        arm=arm,
                        gripper=gripper,
                        observation=observation,
                        coordinates=coordinates,
                        convergence=convergence,
                        max_actions=max_actions_per_call,
                        cameras=resolved_cameras,
                        check_cancelled=toolkit.raise_if_cancelled,
                        state_fn=state_fn,
                    )
                )
        else:
            toolkit.mount(observation)
            if resolved_preset == "batch_primitive":
                if arm is not None:
                    toolkit.mount(
                        BatchMotionToolProvider(
                            arm=arm,
                            gripper=gripper,
                            observation=observation,
                            coordinates=coordinates,
                            convergence=convergence,
                            max_actions=max_actions_per_call,
                            cameras=resolved_cameras or (),
                            check_cancelled=toolkit.raise_if_cancelled,
                            state_fn=state_fn,
                        )
                    )
            elif arm is not None or gripper is not None:
                toolkit.mount(
                    MotionToolProvider(
                        arm=arm,
                        gripper=gripper,
                        coordinates=coordinates,
                        check_cancelled=toolkit.raise_if_cancelled,
                    )
                )
            std_perception = PerceptionToolProvider(
                store,
                segmenter=sam3_client,
                state=env_state,
                coordinates=coordinates,
                display_size=display_size,
            )
            service_errors_ref.append(lambda: std_perception.service_errors)
            toolkit.mount(std_perception)

        for provider in extra_providers:
            toolkit.mount(provider)

        if capture_initial:
            toolkit.capture_initial_state()
        if freeze:
            toolkit.freeze()
        return toolkit
    except BaseException:
        toolkit.close()
        raise
