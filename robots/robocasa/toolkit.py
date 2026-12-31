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

"""RoboCasa toolkit: common tools + RoboCasa primitives.

Inherits the common file/IO tools from :class:`Toolkit` and registers the
RoboCasa primitives (``move_to``, ``rldx_skill``, ``release``, ...) on top.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from components.sim.robocasa.env_server import DEFAULT_CAMS
from robots.robocasa import tools as robocasa_tools
from robots.robocasa.rldx_skill import (
    RoboCasaActionModelDriver,
    build_rldx_providers,
)
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.session.env_capture import CapturingEnvClient
from rpent.session.video import EpisodeVideoRecorder
from rpent.tools import ToolResult, iter_tools
from rpent.tools.direct_action import direct_action_tool
from rpent.tools.exploration import (
    AttemptBudget,
    exploration_finish_refusal,
    exploration_reset_refusal,
)
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from robots.robocasa.env_client import RoboCasaEnvClient
    from rpent.memory.manager import MemoryManager

logger = get_logger("robocasa_toolkit")


ROBOCASA_ACTION_SEGMENT_NOTES: dict[str, str] = {
    "base_mode": (
        ">0 updates arm deltas from the previous desired pose (track the moving "
        "base), <=0 from the current achieved pose. This selects the arm goal "
        "update rule, not whether base velocity commands execute."
    ),
}


class RoboCasaToolkit(Toolkit):
    """Toolkit for the RoboCasa robot."""

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager | None,
        enable_direct_action: bool = False,
        mode: str = "evaluation",
        attempts_per_session: int = 0,
        state_output_dir: Path | str | None = None,
    ) -> None:
        """Create a RoboCasa toolkit, wiring the primitives and tools."""
        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"unsupported RoboCasa toolkit mode: {mode!r}")
        state = EnvState(Path(state_output_dir or get_output_dir()))
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=memory,
            action_model_available=runtime_kwargs.get("vla_client") is not None,
        )
        self._mode = mode
        self._attempt_budget = AttemptBudget(attempts_per_session)
        self._vla_client = runtime_kwargs.get("vla_client")
        self._env_client = runtime_kwargs.get("env_client")
        self.init_primitives(
            runtime_kwargs={
                **runtime_kwargs,
                "allow_reset": mode == "exploration",
            }
        )
        self._register_robocasa_tools()
        if enable_direct_action:
            self.add_tool(
                direct_action_tool(
                    self._primitives.env.action_specs,
                    self._primitives.execute_action,
                    segment_notes=ROBOCASA_ACTION_SEGMENT_NOTES,
                )
            )

    def _register_robocasa_tools(self) -> None:
        self.add_tools(iter_tools(self._primitives))
        if self._vla_client is not None:
            driver = getattr(self._primitives, "_rldx", None)
            if not isinstance(driver, RoboCasaActionModelDriver):
                env_client = getattr(self._primitives, "env", None)
                if env_client is None:
                    env_client = self._env_client
                driver = RoboCasaActionModelDriver(
                    env_client,
                    vla_client=self._vla_client,
                    check_cancelled=self.raise_if_cancelled,
                )
            for provider in build_rldx_providers(
                driver=driver,
                model=self._vla_client,
                check_cancelled=self.raise_if_cancelled,
                get_primitives=lambda: self._primitives,
            ):
                self.mount(provider)
        for definition in iter_tools(robocasa_tools):
            handler = (
                definition
                if definition.name == "finish"
                else partial(definition, state=self._state)
            )
            self.add_tool(
                definition.with_handler(handler), replace=definition.name == "finish"
            )

        if self._mode == "exploration":
            self.add_tool(
                self._primitives.reset.with_handler(self._reset_episode), replace=True
            )
            self.add_tool(
                robocasa_tools.finish.with_handler(
                    partial(self._guarded_finish, robocasa_tools.finish)
                ),
                replace=True,
            )

    def _guarded_finish(self, inner: Any, **kwargs: Any) -> ToolResult:
        refusal = exploration_finish_refusal(self._attempt_budget, solved=self.solved)
        if refusal is not None:
            return refusal
        return inner(**kwargs)

    def _reset_episode(self) -> ToolResult:
        refusal = exploration_reset_refusal(self._attempt_budget, solved=self.solved)
        if refusal is not None:
            return refusal
        result = self._primitives.reset().to_dict()
        if result.get("error"):
            return ToolResult(data=result)
        attempt = self._attempt_budget.advance()
        return ToolResult(
            data={
                **result,
                "attempt": attempt,
                "notice": "Fresh episode started. Re-run perception before acting.",
            }
        )

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        frame_start = self._video.take_clip_start()
        record = robocasa_tools.dump_state(
            self._primitives,
            self._state,
            log={"command": command, "result": result, "elapsed_s": elapsed_s},
        )
        self._video.save_action_clip(
            frame_start=frame_start,
            action=command["action"],
            step_idx=record.step_idx,
            enabled=self._dashboard_events.enabled,
        )
        out = robocasa_tools.view_env_state(record.step_idx, state=self._state)
        out.data["agent_elapsed_s"] = elapsed_s
        if result.get("interrupted"):
            out.data.update(result)
        return out

    def init_primitives(
        self,
        *,
        runtime_kwargs: dict[str, Any],
    ) -> None:
        """Wipe stale run artifacts, build the primitives, dump step 0."""
        self._state.reset()

        from robots.robocasa.primitives import RoboCasaPrimitives

        runtime_kwargs = dict(runtime_kwargs)
        if self._mode == "evaluation":
            env = runtime_kwargs["env_client"]
            runtime_kwargs["env_client"] = CapturingEnvClient(
                env,
                self._state,
                capture_call=partial(_capture_robocasa_call, env),
            )
        self._env_client = runtime_kwargs.get("env_client")
        self._vla_client = runtime_kwargs.get("vla_client")
        primitives = RoboCasaPrimitives(
            check_cancelled=self.raise_if_cancelled,
            **runtime_kwargs,
        )
        # RoboCasaPrimitives initializes the environment in its constructor.
        # Keep the legacy evaluation call (where reset is disabled), but avoid
        # sampling and immediately discarding a second episode in exploration.
        if self._mode == "evaluation":
            primitives.reset()
        self._video = EpisodeVideoRecorder(primitives, self._state)
        self._video.start()
        record = robocasa_tools.dump_state(primitives, self._state, log=None)
        try:
            self._state.save(
                "success_criteria.md",
                primitives.dump_success_criteria(),
                step=None,
            )
        except Exception as e:
            logger.warning("failed to save success_criteria.md: %s", e)
        self._primitives = primitives
        self._publish_step(record)

    def close(self) -> None:
        """Flush the agent-side video buffer through ``EnvState``."""
        super().close()
        self._video.save_episode_video()

    def solved(self) -> bool:
        """Return the success value from the final recorded environment state."""
        record = self._state.latest_record()
        return bool(record is not None and record.extras.get("success", False))

    def write_recipe(self, recipe_tag: str) -> str:
        """Write the RoboCasa recipe JSONL from the dumped state trace."""
        return robocasa_tools.write_recipe_from_states(
            self._state,
            recipe_tag,
            output_dir=get_output_dir() if self._mode == "exploration" else None,
        )


def _capture_robocasa_call(
    env: RoboCasaEnvClient,
    method: Literal["step"],
    flat_action: Any,
) -> dict[str, Any]:
    """Execute a RoboCasa step and collect its action and observations."""

    def observation_payload(obs):
        return {
            "format": "robocasa.observation",
            "data": {
                **obs,
                "images": {
                    camera: env.render_camera(camera) for camera in DEFAULT_CAMS
                },
            },
            "completeness": "complete",
            "inline_array_paths": tuple(
                f"/{key}"
                for key, value in obs.items()
                if isinstance(value, np.ndarray) and value.ndim <= 1
            ),
        }

    before = observation_payload(env.last_obs)
    result = getattr(env, method)(flat_action)
    obs, reward, done, info = result
    return {
        "result": result,
        "before_observation": before,
        "before_observation_cached": True,
        "steps": [
            {
                "action": {
                    "format": "robocasa.action",
                    "data": np.asarray(flat_action, dtype=np.float64).reshape(-1),
                    "completeness": "complete",
                    "inline_array_paths": ("",),
                },
                "after_observation": observation_payload(obs),
                "result": {
                    "format": "robocasa.step_result",
                    "data": {"reward": reward, "done": done, "info": info},
                    "completeness": "complete",
                },
            }
        ],
    }
