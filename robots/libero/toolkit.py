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

from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from robots.libero import tools as libero_tools
from robots.libero.skills.registry import (
    SkillContext,
    SkillFactory,
    configured_skill_factories,
)
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.session.env_capture import CapturingEnvClient
from rpent.tools import ToolResult, iter_tools
from rpent.tools.base import tool
from rpent.tools.direct_action import direct_action_tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from components.tools.rgbd.geometry.local_point_agent import VisualGrounder
    from robots.libero.env_client import LiberoEnvClient
    from rpent.memory.manager import MemoryManager

logger = get_logger("libero_toolkit")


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
        skill_grounder: VisualGrounder | None = None,
        skill_factories: Mapping[str, SkillFactory] | None = None,
    ) -> None:
        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"unsupported LIBERO toolkit mode: {mode!r}")
        sam3 = runtime_kwargs.get("sam3_client")
        generic_tools = generic_tools or geometry_grounder is not None
        if generic_tools and sam3 is None:
            raise ValueError("Generic localization requires a SAM3 client.")
        factories = configured_skill_factories(skill_factories)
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
        self._attempt: int = 1
        # Bound the resettable attempts owned by this planner session.
        self._attempts_per_session: int = max(0, int(attempts_per_session))
        self._session_attempt: int = 1
        self.init_primitives(runtime_kwargs=runtime_kwargs)
        self._register_libero_tools(generic_tools=generic_tools)
        context = SkillContext(
            state=state,
            primitives=self._primitives,
            sam3_client=sam3,
            grounder=skill_grounder,
            check_cancelled=self.raise_if_cancelled,
            robot_spec=getattr(self._primitives, "spec", None),
        )
        self._skill_summaries: dict[str, str] = {}
        for factory in factories:
            if binding := factory(context):
                self.add_tool(binding.tool)
                if binding.tool.name in self._tools:
                    self._skill_summaries[binding.tool.name] = binding.summary
        self._geometry = None
        if generic_tools:
            from components.tools.rgbd.back_project import back_project
            from components.tools.rgbd.segment import SegmentTool
            from robots.libero.observations import LiberoGeometryObservations

            observations = LiberoGeometryObservations(state)
            self.add_tool(
                back_project.with_handler(
                    partial(back_project, observations=observations)
                )
            )
            self.add_tool(
                SegmentTool(
                    observations=observations,
                    state=state,
                    segmenter=sam3,
                ).segment
            )
            if geometry_grounder is not None:
                from components.tools.rgbd.geometry.geometry_tool import GeometryTool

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
                replace(
                    finish.with_handler(partial(self._native_finish, finish)),
                    description="End the episode with its observed outcome. "
                    "Success requires native environment success.",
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
        excluded = (
            {"pi0_pick", "pi0_doubled"} if self._policy_kind == "wam" else {"wam_act"}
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
        budget = self._attempts_per_session
        if budget and not self.solved() and self._session_attempt < budget:
            remaining = budget - self._session_attempt
            return ToolResult(
                data={
                    "error": "finish refused",
                    "reason": f"This session has {remaining} of its {budget} attempts left and the task is not solved. Archive this attempt, call `reset`, and try another approach.",
                }
            )
        return inner(**kwargs)

    @tool(name="reset")
    def _reset_episode(self, reason: str) -> ToolResult:
        """EXPLORE MODE ONLY. Abandon the current episode and restore the same initial scene. Archive the failed attempt first and state which strategy lever will change in the next attempt.

        Args:
            reason: Why this episode is unrecoverable and what will change.
        """
        budget = self._attempts_per_session
        if budget and self._session_attempt >= budget:
            return ToolResult(
                data={
                    "error": "reset refused",
                    "reason": f"This session's attempt budget is spent ({budget} attempts). Archive the attempt, update the handoff notes, and call `finish` so the next session can continue.",
                }
            )
        self._attempt += 1
        self._session_attempt += 1
        result = self._primitives.reset_episode(reason=reason)
        if self._geometry is not None:
            self._geometry.reset_cache()
        result["attempt"] = self._attempt
        result["notice"] = (
            f"Episode restarted; this is attempt {self._attempt}. The original "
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
        frame_start = self._action_frame_cursor
        self._action_frame_cursor = self._primitives.recorded_frame_count()
        record = libero_tools.dump_state(
            self._primitives,
            self._state,
            log={"command": command, "result": result, "elapsed_s": elapsed_s},
        )
        self._solved |= record.terminated
        if self._dashboard_events.enabled:
            try:
                frames = self._primitives.frame_slice(frame_start)
                if frames:
                    candidate = f"action_{command['action']}.mp4"
                    self._state.save(
                        candidate,
                        frames,
                        step=record.step_idx,
                        fps=20,
                    )
            except Exception as e:
                logger.warning(
                    "failed to save action clip for step %s: %s",
                    record.step_idx,
                    e,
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
        elif not (record.terminated or record.truncated):
            if result.get("status") == "needs_continuation":
                stage = result.get("stage", result["phase"])
                if error := result.get("error"):
                    details = [f"Stopped at {stage}.", error + "."]
                    if moves := result.get("moves"):
                        if (residual := moves[-1].get("final_dist_m")) is not None:
                            details.append(f"Last move residual {residual:.3f} m.")
                    if (aperture := result.get("aperture_m")) is not None:
                        details.append(f"Gripper aperture {aperture:.3f} m.")
                    details.append(
                        "Use the returned state and log.result to choose a primitive. "
                        "Inspect the returned step if the grip or target is uncertain."
                    )
                    out.data["next_action"] = " ".join(details)
                elif hint := result.get("next_hint"):
                    out.data["next_action"] = (
                        f"Action completed ({stage}) without termination. {hint}"
                    )
                else:
                    metrics = []
                    if (val := result.get("observed_travel_m")) is not None:
                        metrics.append(f"observed_travel_m={val:.3f}")
                    if (val := result.get("observed_inward_m")) is not None:
                        metrics.append(f"observed_inward_m={val:.3f}")
                    if (val := result.get("achieved_deg")) is not None:
                        metrics.append(f"achieved_deg={val:.1f}")
                    metric_note = f" ({', '.join(metrics)})" if metrics else ""
                    out.data["next_action"] = (
                        f"Subgoal completed at {stage}{metric_note} with no error; "
                        "episode is still active. Use the returned latest agentview observation "
                        "to call the next matching skill directly — do not run exploratory "
                        "back_project or wrist camera sweeps."
                    )
            elif result.get("interrupted"):
                out.data["next_action"] = (
                    "Motion may have advanced. Use view_env_state to inspect "
                    "the current pose and grip before continuing."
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
        primitives.start_recording()
        self._action_frame_cursor = primitives.recorded_frame_count()
        record = libero_tools.dump_state(primitives, self._state, log=None)
        self._primitives = primitives
        self._publish_step(record)

    def close(self) -> None:
        """Save the episode video on close."""
        super().close()
        try:
            frames = self._primitives.stop_recording()
            if frames:
                self._state.save("episode.mp4", frames, step=None, fps=20)
        except Exception as e:
            # The runner is in the cleanup path; never let a video save
            # abort it.
            logger.warning(f"failed to save episode video: {e}")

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
