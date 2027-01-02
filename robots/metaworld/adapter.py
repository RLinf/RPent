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

"""MetaWorld capability adapter and explicit toolkit assembly."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any
from uuid import uuid4

import numpy as np
from pydantic import Field

from robots.metaworld.geometry import geometry_observation
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import ImageDeliveryPolicy, Toolkit, ToolResult, tool
from rpent.tools.perception import PerceptionToolProvider, Segmenter
from rpent.tools.robot import (
    ArmSpec,
    CalibratedFrame,
    DiskSnapshotStore,
    InMemoryObservationStore,
    MotionToolProvider,
    ObservationToolProvider,
    RobotSnapshot,
    SnapshotStore,
)
from rpent.tools.robot.action_model import (
    ActionModelProvider,
    ChunkOutcome,
    EpisodeState,
    step_actions_with_cancel,
)

if TYPE_CHECKING:
    from rpent.memory import MemoryManager


def _normalized_to_metaworld_gripper(value: float) -> float:
    """Map normalized ``[0.0=closed, 1.0=open]`` to MetaWorld ``[-1=open, +1=close]``."""
    return float(np.clip(1.0 - 2.0 * float(value), -1.0, 1.0))


def _calibrated_frame(
    obs: dict[str, Any],
    *,
    step: int,
    world_frame_id: str,
) -> CalibratedFrame:
    """Build a calibrated OpenGL-axis ``CalibratedFrame`` from one MetaWorld obs."""
    return geometry_observation(
        np.asarray(obs["rgb"], dtype=np.uint8),
        np.asarray(obs["depth"], dtype=np.float32),
        obs["camera"],
        step,
        world_frame_id,
    )


class MetaWorldAdapter:
    """MetaWorld driver for observation, arm, gripper, and action-model protocols."""

    spec = ArmSpec(
        arms=("default",),
        control_frame="sawyer_ee",
        grasp_site_description="Sawyer parallel gripper midpoint in MetaWorld world frame (SI metres).",
        dof_mode="3dof",
        max_steps_per_move=100,
        default_max_steps=50,
        position_tol_m=0.005,
    )

    def __init__(
        self,
        *,
        env: Any,
        check_cancelled: Callable[[], None] = lambda: None,
    ) -> None:
        self.env = env
        self.obs = env.last_obs
        self.check_cancelled = check_cancelled
        self.action_model: ActionModelProvider | None = None
        self._world_frame_id = f"metaworld_world/{uuid4().hex[:12]}"
        # MetaWorld Sawyer action[3] is an effort command in [-1=open, +1=close];
        # retain the last effort so gripper=None preserves clamping force instead
        # of dropping to 0.0.
        opening = float(self.obs.get("gripper_opening", 1.0)) if self.obs else 1.0
        self._last_gripper_cmd: float = _normalized_to_metaworld_gripper(opening)

    def bind_cancel(self, check_cancelled: Callable[[], None]) -> None:
        """Bind the toolkit's cancellation check after toolkit construction."""
        self.check_cancelled = check_cancelled

    def _apply_action(self, action: Sequence[float]) -> None:
        if self.obs["terminated"] or self.obs["truncated"]:
            raise RuntimeError("episode ended; call finish")
        raw = [float(v) for v in action]
        self.obs = self.env.step(raw)[0]
        if len(raw) >= 4:
            self._last_gripper_cmd = float(np.clip(raw[3], -1.0, 1.0))

    def step_action(self, action: Sequence[float]) -> None:
        """Apply one native 4-DoF MetaWorld action and keep ``_last_gripper_cmd`` synced."""
        self.check_cancelled()
        self._apply_action(action)

    def episode_state(self) -> EpisodeState:
        """Return termination and truncation flags from the cached observation."""
        return (bool(self.obs["terminated"]), bool(self.obs["truncated"]))

    def get_policy_observation(self) -> dict[str, Any]:
        """Read a fresh MetaWorld observation dict for external WAM workers."""
        self.obs = self.env.get_obs()
        return self.obs

    def execute_action_chunk(
        self, actions: Sequence[Sequence[float]] | np.ndarray
    ) -> ChunkOutcome:
        """Execute one action chunk, stopping on cancellation or episode end."""
        return step_actions_with_cancel(
            actions,
            self._apply_action,
            check_cancelled=self.check_cancelled,
            episode_state=self.episode_state,
        )

    def capture(self) -> RobotSnapshot:
        """Read the latest RGB-D frame and proprioception from the MetaWorld env."""
        self.obs = self.env.get_obs()
        frame = _calibrated_frame(self.obs, step=0, world_frame_id=self._world_frame_id)
        return RobotSnapshot(
            step=0,
            proprio={
                "eef_position": [float(v) for v in self.obs["eef_position"]],
                "gripper_opening": float(self.obs["gripper_opening"]),
                "instruction": self.obs["instruction"],
                "episode_steps": int(self.obs["steps"]),
            },
            frames={"primary": frame},
            terminated=bool(self.obs["terminated"]),
            truncated=bool(self.obs["truncated"]),
            success=bool(self.obs.get("success", False)),
        )

    def get_eef_pose(
        self, arm: str = "default"
    ) -> tuple[np.ndarray, np.ndarray | None]:
        del arm
        return np.asarray(self.obs["eef_position"], dtype=np.float64), None

    def step_cartesian(
        self,
        delta_xyz: np.ndarray,
        *,
        arm: str = "default",
        gripper: float | None = None,
    ) -> None:
        del arm
        grip_cmd = (
            self._last_gripper_cmd
            if gripper is None
            else _normalized_to_metaworld_gripper(gripper)
        )
        # Native MetaWorld scales Cartesian XYZ actions by 0.01 metres per step.
        self.step_action([*np.clip(delta_xyz / 0.01, -1.0, 1.0).tolist(), grip_cmd])

    def set_gripper(
        self, value: float, *, arm: str = "default", steps: int = 10
    ) -> dict[str, Any]:
        del arm
        grip_cmd = _normalized_to_metaworld_gripper(value)
        count = 0
        while count < steps and not self.is_done():
            self.step_action([0.0, 0.0, 0.0, grip_cmd])
            count += 1
        return {
            "steps": count,
            "gripper_opening": float(self.obs["gripper_opening"]),
        }

    def is_done(self) -> bool:
        return any(self.episode_state())

    def solved(self) -> bool:
        """Read the native MetaWorld success accumulator for finalization."""
        return bool(self.env.is_success())

    def bind_wam(
        self,
        wam_client: Any,
        *,
        check_cancelled: Callable[[], None] | None = None,
    ) -> ActionModelProvider:
        """Bind a WAM client and return its :class:`ActionModelProvider`."""
        self.action_model = ActionModelProvider(
            "metaworld.wam",
            self.wam_act,
            model=wam_client,
            check_cancelled=self.check_cancelled
            if check_cancelled is None
            else check_cancelled,
            episode_state=self.episode_state,
        )
        return self.action_model

    @tool(requires_action_model=True, preserve_result=True)
    def wam_act(
        self,
        max_chunks: Annotated[
            int,
            Field(
                strict=True,
                ge=1,
                le=20,
                description="Maximum action chunks to execute (1..20).",
                json_schema_extra={"default": 1},
            ),
        ] = 1,
    ) -> ToolResult:
        """Execute bounded WAM action chunks for the task, then inspect the observed state.

        Returns ``tool_result`` with ``chunks_executed``, ``steps_executed``,
        ``terminated``, ``truncated``, and ``stop_reason``.
        """
        if self.action_model is None:
            raise RuntimeError("wam_act requires a WAM client")
        res = self.action_model.run(
            prepare_input=self.get_policy_observation,
            execute_actions=self.execute_action_chunk,
            max_chunks=max_chunks,
        )
        return ToolResult(
            data={
                "chunks_executed": res.chunks_executed,
                "steps_executed": res.steps_executed,
                "terminated": res.terminated,
                "truncated": res.truncated,
                "stop_reason": res.stop_reason,
            }
        )


def build_metaworld_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink | None = None,
    memory: MemoryManager | None = None,
    state_output_dir: Path | str | None = None,
    in_memory: bool = False,
    image_delivery: ImageDeliveryPolicy = "all",
) -> Toolkit:
    """Explicitly assemble MetaWorld's composable :class:`Toolkit` from its providers."""
    env = runtime_kwargs["env_client"]
    sam3: Segmenter | None = runtime_kwargs.get("sam3_client")
    wam_client = runtime_kwargs.get("wam_client")

    env_state: EnvState | None = (
        None if in_memory or state_output_dir is None else EnvState(state_output_dir)
    )
    store: SnapshotStore = (
        InMemoryObservationStore(cameras=("primary",))
        if env_state is None
        else DiskSnapshotStore(env_state, cameras=("primary",))
    )
    adapter = MetaWorldAdapter(env=env)
    observation = ObservationToolProvider(
        store, source=adapter, solved_fn=adapter.solved
    )

    toolkit = Toolkit(
        dashboard_events=dashboard_events,
        state=env_state,
        memory=memory,
        action_model_available=wam_client is not None,
        image_delivery=image_delivery,
        hooks=observation,
    )
    try:
        adapter.bind_cancel(toolkit.raise_if_cancelled)
        toolkit.mount(observation)
        toolkit.mount(
            MotionToolProvider(
                arm=adapter,
                gripper=adapter,
                check_cancelled=toolkit.raise_if_cancelled,
            )
        )
        toolkit.mount(PerceptionToolProvider(store, segmenter=sam3, state=env_state))
        if wam_client is not None:
            toolkit.mount(
                adapter.bind_wam(wam_client, check_cancelled=toolkit.raise_if_cancelled)
            )
        toolkit.capture_initial_state()
        return toolkit
    except BaseException:
        toolkit.close()
        raise
