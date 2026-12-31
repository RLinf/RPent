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

"""RoboLab observation and policy tools."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, Field

from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool
from rpent.tools.direct_action import direct_action_tool
from rpent.tools.media import recorded_image
from rpent.tools.robot import (
    ActionModelDriver,
    ActionModelProvider,
    ChunkOutcome,
    EpisodeState,
    step_actions_with_cancel,
)
from rpent.tools.toolkit import Toolkit


class _Pi05ActArgs(BaseModel):
    """Arguments controlling one bounded RoboLab Pi0.5 prediction rollout."""

    steps: Annotated[
        int,
        Field(
            strict=True,
            ge=1,
            le=15,
            description=(
                "Number of actions to execute from one prediction, from 1 through 15."
            ),
            json_schema_extra={"default": 5},
        ),
    ] = 5


class RoboLabActionModelDriver:
    """Adapt a RoboLab environment to :class:`ActionModelDriver`."""

    def __init__(
        self,
        *,
        env: Any,
        check_cancelled: Callable[[], None],
    ) -> None:
        self.env = env
        self._check_cancelled = check_cancelled
        self.active_steps: int = 5

    def set_active_steps(self, steps: int) -> None:
        """Record the validated action count to slice from the next prediction."""
        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or not 1 <= steps <= 15
        ):
            raise ValueError(f"steps must be an integer in [1, 15], got {steps!r}")
        self.active_steps = steps

    def get_policy_observation(self) -> Any:
        """Return the latest RoboLab policy observation."""
        return self.env.last_obs

    def episode_state(self) -> EpisodeState:
        """Return the current termination and truncation flags."""
        return EpisodeState(
            terminated=bool(self.env.terminated),
            truncated=bool(self.env.truncated),
        )

    def execute_action_chunk(self, actions: Sequence[Any] | np.ndarray) -> ChunkOutcome:
        """Execute actions sequentially until done, cancelled, or exhausted."""
        return step_actions_with_cancel(
            actions,
            self.env.step,
            check_cancelled=self._check_cancelled,
            episode_state=self.episode_state,
        )


def _state_fields(record: StepRecord) -> dict[str, Any]:
    return {
        "step": record.step_idx,
        "task_language": record.extras["task_language"],
        "terminated": record.terminated,
        "truncated": record.truncated,
        "state": record.state,
    }


ROBOLAB_ACTION_SEGMENT_NOTES: dict[str, str] = {
    "arm": "DROID arm joint positions",
    "gripper": "DROID gripper command",
}


class RoboLabToolkit(Toolkit):
    """Expose native RoboLab observation and bounded DROID control."""

    def __init__(
        self,
        *,
        env: Any,
        model: Any | None,
        dashboard_events: DashboardEventSink,
        memory: MemoryManager | None,
        output_dir: Path,
    ) -> None:
        self.env = env
        self.model = model
        state = EnvState(output_dir)
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=memory,
            action_model_available=model is not None,
        )
        self.add_tool(self.view_env_state)
        self.add_tool(
            direct_action_tool(
                env.action_specs,
                self._execute_action,
                segment_notes=ROBOLAB_ACTION_SEGMENT_NOTES,
            )
        )
        if model is not None:
            driver = RoboLabActionModelDriver(
                env=env,
                check_cancelled=self.raise_if_cancelled,
            )

            def _prepare_pi05_input(
                active_driver: ActionModelDriver, params: Mapping[str, Any]
            ) -> Any:
                driver.set_active_steps(params.get("steps", 5))
                return active_driver.get_policy_observation()

            def _decode_pi05_actions(prediction: Any) -> np.ndarray:
                steps = driver.active_steps
                actions = np.array(prediction, dtype=np.float32, copy=True)
                if (
                    actions.ndim != 2
                    or actions.shape[1] != 8
                    or len(actions) < steps
                    or not np.isfinite(actions).all()
                ):
                    raise ValueError(
                        f"Pi0.5 must return at least {steps} DROID actions [N,8]"
                    )
                actions[:, -1] = (actions[:, -1] > 0.5).astype(np.float32)
                return actions[:steps]

            self.mount(
                ActionModelProvider(
                    driver=driver,
                    model=model,
                    check_cancelled=self.raise_if_cancelled,
                    namespace="robolab.pi05",
                    tool_name="pi05_act",
                    max_chunks_default=1,
                    max_chunks_cap=1,
                    extra_args=_Pi05ActArgs,
                    prepare_input=_prepare_pi05_input,
                    decode_actions=_decode_pi05_actions,
                    format_result=lambda result: {
                        "executed_steps": result.steps_executed,
                        **self.env.last_info,
                    },
                    description=(
                        "Predict a Pi0.5 DROID action chunk from the latest observation "
                        "and execute at most the requested steps. Inspect the new state "
                        "before continuing."
                    ),
                )
            )
        self._capture(command=None, result=None, elapsed_s=None)
        self._publish_step(self.state.latest_record())

    def _capture(
        self,
        *,
        command: dict[str, Any] | None,
        result: dict[str, Any] | None,
        elapsed_s: float | None,
    ) -> None:
        obs = self.env.last_obs
        status = self.env.get_status()
        with self.state.record_step(
            state={"robot_state": np.asarray(obs["states"]).tolist(), **status},
            terminated=bool(status["terminated"]),
            truncated=bool(status["truncated"]),
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            extras={"task_language": obs["task_descriptions"]},
        ) as step:
            self.state.save(
                "main.png",
                self.env.render_camera("over_shoulder_left_camera"),
                step=step,
            )
            self.state.save("wrist.png", self.env.render_camera("wrist_cam"), step=step)

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        self._capture(command=command, result=result, elapsed_s=elapsed_s)
        return self.view_env_state(-1)

    @tool(readonly=True)
    def view_env_state(
        self,
        step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    ) -> ToolResult:
        """Read a saved RoboLab state and its external and wrist RGB images.

        Args:
            step: Zero selects the initial state; -1 selects the latest state.
        """
        try:
            record = self.state.get(step)
        except (KeyError, LookupError, ValueError) as exc:
            return ToolResult(data={"error": str(exc)})
        return ToolResult.from_images(
            data={**_state_fields(record), "artifacts": sorted(record.artifacts)},
            images=(
                recorded_image(
                    self.state.load_bytes(name, step=record.step_idx),
                    record,
                    camera,
                    name,
                )
                for camera, name in (("main", "main.png"), ("wrist", "wrist.png"))
                if name in record.artifacts
            ),
        )

    def _execute_action(self, values: list[float]) -> ToolResult:
        """Execute one action validated against the connected environment."""
        self.raise_if_cancelled()
        action = self.env.validate_action(values)
        _, _, terminated, truncated, info = self.env.step(action)
        return ToolResult(
            data={
                "executed_steps": 1,
                "terminated": terminated,
                "truncated": truncated,
                **info,
            }
        )

    def solved(self) -> bool:
        """Use the benchmark's native success result."""
        return self.env.get_status()["success"] is True

    def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
        """Preserve the native outcome, including an unfinished episode."""
        return {"success": self.env.get_status()["success"]}
