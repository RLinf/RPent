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

"""Planner tools and observation capture for BEHAVIOR."""

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from components.models.openpi.client import Pi05VLAClient
from robots.behavior.env_client import BehaviorEnvClient
from robots.behavior.primitives import BehaviorPrimitives
from robots.behavior.prompts.evaluate import FINISH
from robots.behavior.tools import dump_state, view_env_state
from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState
from rpent.tools import Tool, Toolkit, ToolResult
from rpent.tools.common import CommonTools


class BehaviorToolkit(Toolkit):
    """Bind BEHAVIOR tools to one runtime and capture their observations."""

    def __init__(
        self,
        *,
        env: BehaviorEnvClient,
        model: Pi05VLAClient,
        output_dir: Path,
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        enable_move_to: bool = True,
        enable_navigate_to: bool = False,
    ) -> None:
        super().__init__(
            state=EnvState(output_dir), dashboard_events=dashboard_events, memory=memory
        )
        self._env = env
        self._primitives = BehaviorPrimitives(env, model, self.raise_if_cancelled)
        initial = dump_state(
            env, self.state, command={"action": "reset"}, elapsed_s=0.0
        )
        self._publish_step(initial)
        self.add_tool(self._primitives.vla_act)
        if enable_move_to:
            self.add_tool(self._primitives.move_to)
        if enable_navigate_to:
            self.add_tool(self._primitives.navigate_to)
        self.add_tool(
            view_env_state.with_handler(
                partial(view_env_state, state=self.state, env=env)
            )
        )

    def _register_common_tools(self) -> None:
        finish = replace(CommonTools(memory=self.memory).finish, description=FINISH)
        self.add_tool(finish.with_handler(partial(self._guarded_finish, finish)))

    def _guarded_finish(self, finish: Tool, *, status: str, summary: str) -> ToolResult:
        if self._env.execution_unknown:
            return finish(
                status="error", summary="The last action could not be confirmed."
            )
        if self._env.terminated or self._env.truncated:
            return finish(status=status, summary=summary)
        return ToolResult(
            data={
                "error": "finish refused",
                "reason": "The episode is active. Continue the approach with vla_act(), "
                "or inspect the current observation and correct a stalled motion.",
            }
        )

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        """Record the tool receipt and attach only a confirmed observation."""
        error = result.get("error")
        if isinstance(error, dict) and error.get("code") in (
            "episode_ended",
            "unsupported_state",
        ):
            result = {**result, "requested_actions": 0, "executed_actions": 0}
        executed = result.get("executed_actions")
        unknown = self._env.execution_unknown
        if executed == 0 or (error is not None and (executed is None or unknown)):
            previous = self.state.get(-1)
            known_stop = executed == 0 and not unknown
            observation_step = (
                (previous.result or {}).get("observation_step", previous.step_idx)
                if known_stop
                else None
            )
            data = {
                "requested_actions": None,
                "executed_actions": None,
                **result,
                "execution_unknown": unknown,
                "observation_step": observation_step,
            }
            with self.state.record_step(
                state=previous.state if known_stop else {},
                terminated=self._env.terminated,
                truncated=self._env.truncated,
                command=command,
                result=data,
                elapsed_s=elapsed_s,
            ) as step:
                return ToolResult(data={**data, "step": step})
        # Even a failed second phase can leave a confirmed new arm observation.
        if error is not None:
            result = {**result, "execution_unknown": False}
        if command["action"] == "refresh_observation":
            self._env.last_obs, _ = self._env.get_scene_state()
        record = dump_state(
            self._env, self.state, command=command, result=result, elapsed_s=elapsed_s
        )
        return view_env_state(step=record.step_idx, state=self.state, env=self._env)

    def solved(self) -> bool:
        """Use the latest confirmed native environment success flag."""
        return bool(self._env.last_info["episode"]["success_once"][0])

    def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
        """Summarize the last confirmed native episode state."""
        return {
            "episode_length": int(self._env.last_info["episode"]["episode_length"][0]),
            "terminated": self._env.terminated,
            "truncated": self._env.truncated,
            "execution_unknown": self._env.execution_unknown,
        }
