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

"""LIBERO toolkit: common tools + LIBERO primitives.

Inherits the common file/IO tools from :class:`Toolkit` and registers the
LIBERO primitives (``move_to``, ``pi0_pick``, ``release``, ...) on top.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from robots.libero import tools as libero_tools
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.session.env_capture import CapturingEnvClient
from rpent.session.video import EpisodeVideoRecorder
from rpent.tools import Tool, ToolResult, iter_tools
from rpent.tools.base import tool
from rpent.tools.direct_action import direct_action_tool
from rpent.tools.exploration import (
    AttemptBudget,
    exploration_finish_refusal,
    exploration_reset_refusal,
)
from rpent.tools.robot.action_model import ActionModelProvider
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_output_dir


class _GuardedActionModelProvider(ActionModelProvider):
    """Wrap an ActionModelProvider's handlers without detaching provider ownership."""

    def __init__(
        self,
        provider: ActionModelProvider,
        guard: Callable[[Callable[..., ToolResult]], Callable[..., ToolResult]],
    ) -> None:
        self._provider = provider
        self._guard = guard

    @property
    def name(self) -> str:
        return self._provider.name

    def tools(self) -> tuple[Tool, ...]:
        return tuple(
            tool_def.with_handler(self._guard(tool_def.handler))
            for tool_def in self._provider.tools()
        )

    def close(self) -> None:
        self._provider.close()


if TYPE_CHECKING:
    from components.tools.geometry.local_point_agent import VisualGrounder
    from robots.libero.env_client import LiberoEnvClient
    from rpent.memory.manager import MemoryManager


class LiberoToolkit(Toolkit):
    """Toolkit for the LIBERO robot."""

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
        policy_kind: str | None = "vla",
        generic_tools: bool = False,
        geometry_grounder: VisualGrounder | None = None,
    ) -> None:
        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"unsupported LIBERO toolkit mode: {mode!r}")
        sam3 = runtime_kwargs.get("sam3_client")
        generic_tools = generic_tools or geometry_grounder is not None
        if generic_tools and sam3 is None:
            raise ValueError("Generic localization requires a SAM3 client.")
        self._state_output_dir = Path(state_output_dir or get_output_dir())
        state = EnvState(self._state_output_dir)
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=memory,
            action_model_available=policy_kind is not None,
        )
        self._mode = mode
        self._policy_kind = policy_kind
        self._require_native_success = policy_kind in ("wam", None)
        self._solved: bool = False
        # Bound the resettable attempts owned by this planner session.
        self._attempt_budget = AttemptBudget(attempts_per_session)
        self.init_primitives(runtime_kwargs=runtime_kwargs)
        self._register_libero_tools(generic_tools=generic_tools)
        self._geometry = None
        if generic_tools:
            from robots.libero.observations import LiberoGeometryObservations
            from rpent.tools.perception import PerceptionToolProvider

            observations = LiberoGeometryObservations(state)
            self.mount(
                PerceptionToolProvider(
                    observations,
                    segmenter=sam3,
                    state=state,
                )
            )
            if geometry_grounder is not None:
                from components.tools.geometry.geometry_tool import GeometryTool

                self._geometry = GeometryTool(
                    state=state,
                    grounder=geometry_grounder,
                    segmenter=sam3,
                    observations=observations,
                    check_cancelled=self.raise_if_cancelled,
                )
                self.add_tool(self._geometry.geometry)
        if self._require_native_success:
            finish = self._tools["finish"]
            self.add_tool(
                finish.with_handler(partial(self._native_finish, finish)).wrap(
                    description=(
                        "End the episode with its observed outcome. "
                        "Success requires native environment success."
                    )
                ),
                replace=True,
            )
        if enable_direct_action:
            self.add_tool(
                direct_action_tool(
                    self._primitives.env.action_specs,
                    partial(self._execute_primitive, self._primitives.execute_action),
                )
            )

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def _register_libero_tools(self, *, generic_tools: bool) -> None:
        for definition in iter_tools(libero_tools):
            if generic_tools and definition.name == "back_project":
                continue
            self.add_tool(
                definition.with_handler(partial(definition, state=self._state))
            )
        action_model_names = {"pi0_pick", "pi0_doubled", "wam_act"}
        use_providers = (
            getattr(self._primitives, "model", None) is not None
            and self._policy_kind is not None
        )
        excluded = (
            action_model_names
            if use_providers
            else (
                {"pi0_pick", "pi0_doubled"}
                if self._policy_kind == "wam"
                else {"wam_act"}
            )
        )
        for definition in iter_tools(self._primitives):
            if generic_tools and definition.name == "segment":
                continue
            if definition.name in excluded:
                continue
            if definition.name == "segment":
                definition = definition.with_handler(
                    partial(definition, state=self._state)
                )
            else:
                definition = definition.with_handler(
                    partial(self._execute_primitive, definition)
                )
            self.add_tool(definition)
        if use_providers:
            for provider in self._primitives.action_model_providers():
                if self._require_native_success:
                    provider = _GuardedActionModelProvider(
                        provider,
                        lambda handler: partial(self._execute_primitive, handler),
                    )
                self.mount(provider)
        if self._mode == "exploration":
            self.add_tool(self._reset_episode)
            finish = self._tools["finish"]
            self.add_tool(
                finish.with_handler(partial(self._guarded_finish, finish)), replace=True
            )

    def _execute_primitive(
        self, handler: Callable[..., ToolResult], **kwargs: Any
    ) -> ToolResult:
        env = self._primitives.env
        if self._require_native_success and (env.terminated or env.truncated):
            status = "success" if env.terminated else "failure"
            raise ValueError(
                "Episode already ended; no further motion is allowed. "
                f"Call finish with status={status!r}."
            )
        return handler(**kwargs)

    def _native_finish(self, inner: Any, **kwargs: Any) -> ToolResult:
        """Require native task success before accepting a success claim."""
        if kwargs.get("status") == "success" and not self.solved():
            return ToolResult(
                data={
                    "error": "finish refused: success requires native terminated=true",
                    "terminated": self._primitives.env.terminated,
                    "truncated": self._primitives.env.truncated,
                    "reason": "Inspect the current state. Continue if the episode is "
                    "active; report failure if it was truncated.",
                }
            )
        return inner(**kwargs)

    def _guarded_finish(self, inner: Any, **kwargs: Any) -> ToolResult:
        """Refuse to end an unsolved session while attempts remain."""
        refusal = exploration_finish_refusal(self._attempt_budget, solved=self.solved)
        if refusal is not None:
            return refusal
        return inner(**kwargs)

    @tool(name="reset")
    def _reset_episode(self, reason: str) -> ToolResult:
        """EXPLORE MODE ONLY. Abandon the current episode and restore the same initial scene. Archive the failed attempt first and state which strategy lever will change in the next attempt.

        Args:
            reason: Why this episode is unrecoverable and what will change.
        """
        refusal = exploration_reset_refusal(self._attempt_budget)
        if refusal is not None:
            return refusal
        result = self._primitives.reset_episode(reason=reason)
        attempt = self._attempt_budget.advance()
        if self._geometry is not None:
            self._geometry.reset_cache()
        result["attempt"] = attempt
        result["notice"] = (
            f"Episode restarted; this is attempt {attempt}. The original "
            "layout was restored. Re-run perception before acting."
        )
        return ToolResult(data=result)

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        frame_start = self._video.take_clip_start()
        record = libero_tools.dump_state(
            self._primitives,
            self._state,
            log={"command": command, "result": result, "elapsed_s": elapsed_s},
        )
        self._solved |= record.terminated
        self._video.save_action_clip(
            frame_start=frame_start,
            action=command["action"],
            step_idx=record.step_idx,
            enabled=self._dashboard_events.enabled,
        )
        out = libero_tools.view_env_state(
            record.step_idx,
            state=self._state,
            include_images=self._policy_kind is not None,
        )
        out.data["agent_elapsed_s"] = elapsed_s
        if self._require_native_success and (record.terminated or record.truncated):
            status = "success" if record.terminated else "failure"
            out.data["next_action"] = (
                f"Episode ended. Call finish with status={status!r}; "
                "further motion is invalid."
            )
        if result.get("interrupted"):
            out.data.update(result)
        return out

    @property
    def primitives(self) -> "libero_tools.LiberoPrimitives":
        """Return the action primitives this toolkit drives."""
        return self._primitives

    def init_primitives(
        self,
        *,
        runtime_kwargs: dict[str, Any],
    ) -> None:
        """Wipe stale run artifacts, build the LiberoPrimitives, dump step 0."""
        self._state.reset()

        runtime_kwargs = dict(runtime_kwargs)
        if self._policy_kind is None:
            runtime_kwargs["model"] = None
        if self._mode == "evaluation":
            env = runtime_kwargs["env"]
            runtime_kwargs["env"] = CapturingEnvClient(
                env,
                self._state,
                capture_call=partial(_capture_libero_call, env),
            )
        primitives = libero_tools.LiberoPrimitives(
            check_cancelled=self.raise_if_cancelled,
            policy_kind=self._policy_kind,
            **runtime_kwargs,
        )
        primitives.reset()
        self._video = EpisodeVideoRecorder(primitives, self._state)
        self._video.start()
        record = libero_tools.dump_state(primitives, self._state, log=None)
        self._primitives = primitives
        self._publish_step(record)

    def close(self) -> None:
        """Save the episode video on close."""
        super().close()
        self._video.save_episode_video()

    def solved(self) -> bool:
        """Return whether this run has completed the task."""
        return self._solved

    def write_recipe(self, recipe_tag: str) -> str:
        """Write the LIBERO recipe JSONL from the dumped state trace."""
        return libero_tools.write_recipe_from_states(
            self._state, recipe_tag, output_dir=get_output_dir()
        )


def _capture_libero_call(
    env: LiberoEnvClient,
    method: Literal["step", "chunk_step"],
    actions: Any,
    *,
    return_all_frames: bool | None = None,
) -> dict[str, Any]:
    """Execute a LIBERO call and collect its actions and observations."""
    before = env.last_obs
    if method == "step":
        result = env.step(actions)
        actions = [np.asarray(actions)]
        steps = [result]
    else:
        if return_all_frames is None:
            return_all_frames = env.return_all_frames
        obs, rewards, term, trunc, infos = env.chunk_step(
            actions, return_all_frames=True
        )
        result = (obs if return_all_frames else obs[-1], rewards, term, trunc, infos)
        actions = np.asarray(actions)
        steps = zip(obs, rewards, term, trunc, infos)

    def observation_payload(obs):
        return {
            "format": "libero.observation",
            "data": obs,
            "completeness": "complete",
            "inline_array_paths": ("/states",),
        }

    return {
        "result": result,
        "before_observation": observation_payload(before),
        "before_observation_cached": True,
        "steps": [
            {
                "action": {
                    "format": "libero.action",
                    "data": action,
                    "completeness": "complete",
                    "inline_array_paths": ("",),
                },
                "after_observation": observation_payload(obs),
                "result": {
                    "format": "libero.step_result",
                    "data": {
                        "reward": reward,
                        "terminated": term,
                        "truncated": trunc,
                        "info": info,
                    },
                    "completeness": "complete",
                    "inline_array_paths": (
                        "/info/episode/success_once",
                        "/info/episode/return",
                        "/info/episode/episode_len",
                        "/info/episode/reward",
                    ),
                },
            }
            for action, (obs, reward, term, trunc, info) in zip(actions, steps)
        ],
    }
