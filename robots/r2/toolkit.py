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

"""RPent toolkit for Robbyant R2 real-world Rubik's Cube solving."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.r2 import tools as r2_tools
from robots.r2.tools import R2Primitives
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import Tool, Toolkit, ToolResult, iter_tools, tool
from rpent.utils.logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager

logger = get_logger("r2.toolkit")

_RECIPE_ACTIONS = frozenset(
    {
        "move_to_start",
        "handoff_cube",
        "pickup_cube",
        "recenter_cube",
        "normalize_posture",
        "apply_moves",
        "twist_top",
        "twist_side",
        "switch_holder",
        "reorient_y",
    }
)


class R2Toolkit(Toolkit):
    """Toolkit binding R2 Rubik's Cube primitives, observations, and memory."""

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager | None,
        mode: str = "evaluation",
        attempts_per_session: int = 0,
        state_output_dir: Path | str | None = None,
        run_output_dir: Path | str | None = None,
        no_prompt: bool = False,
    ) -> None:
        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"Unsupported R2 toolkit mode: {mode!r}")
        self._state_output_dir = Path(state_output_dir or get_output_dir())
        state = EnvState(self._state_output_dir)
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=memory,
            action_model_available=False,
        )
        self._mode = mode
        self._attempt = 1
        self._attempts_per_session = max(0, int(attempts_per_session))
        self._session_attempt = 1
        self._run_output_dir = Path(
            run_output_dir or state_output_dir or get_output_dir()
        )
        self._solved = False
        env = runtime_kwargs["env"]
        self._requires_solved_cube = bool(
            env.server_meta.get("requires_solved_cube", True)
        )
        self._primitives = R2Primitives(
            env=env,
            check_cancelled=self.raise_if_cancelled,
            no_prompt=no_prompt,
        )
        self._state.reset()
        self._register_r2_tools()
        initial_obs = self._primitives.env.observe(refresh_pose=False)
        record = r2_tools.dump_observation(
            initial_obs,
            env_state=self._state,
            log=None,
        )
        self._solved = bool(record.terminated)
        self._publish_step(record)

    @classmethod
    def declared_tools(cls) -> list[Tool]:
        """Return the R2 tool declarations without requiring a live connection."""
        return list(iter_tools(r2_tools, R2Primitives))

    def _register_r2_tools(self) -> None:
        self.add_tool(
            r2_tools.view_env_state.with_handler(
                partial(r2_tools.view_env_state, state=self._state)
            )
        )
        for definition in iter_tools(self._primitives):
            self.add_tool(definition)
        if self._mode == "exploration":
            self.add_tool(self._reset_episode)
        finish = self._tools["finish"]
        self.add_tool(
            replace(
                finish.with_handler(partial(self._guarded_finish, finish)),
                description=(
                    "End the R2 task with its verified outcome. "
                    "Claiming status='success' on cube-solving tasks requires "
                    "native terminated=true (cube acquired and all 6 faces solved)."
                ),
            ),
            replace=True,
        )

    @tool(name="reset")
    def _reset_episode(self, reason: str) -> ToolResult:
        """EXPLORE MODE ONLY. Reset symbolic cube scramble tracking for a fresh attempt without moving physical arms.

        Args:
            reason: Why the previous attempt failed and what strategy changes next.
        """
        if (
            self._attempts_per_session
            and self._session_attempt >= self._attempts_per_session
        ):
            return ToolResult(
                data={
                    "error": "reset refused",
                    "reason": (
                        f"Session attempt budget spent ({self._attempts_per_session} attempts). "
                        "Call finish with the verified outcome."
                    ),
                }
            )
        self._attempt += 1
        self._session_attempt += 1
        obs, _ = self._primitives.env.reset()
        self._solved = bool(obs.get("terminated", False))
        return ToolResult(
            data={
                "ok": True,
                "attempt": self._attempt,
                "reason": reason,
                "notice": "Cube tracking reset to initial scramble; call view_env_state before acting.",
            }
        )

    def _guarded_finish(self, inner: Any, **kwargs: Any) -> ToolResult:
        requested = str(kwargs.get("status", "")).strip().lower()
        if self._requires_solved_cube and requested == "success" and not self.solved():
            latest = self._state.latest_record()
            cube_state = (
                latest.state.get("cube_state", {}) if latest is not None else {}
            )
            return ToolResult(
                data={
                    "error": "finish refused: success requires native terminated=true",
                    "terminated": self.solved(),
                    "cube_acquired": cube_state.get("acquired"),
                    "is_solved": cube_state.get("is_solved"),
                    "solid_1x3_bars": cube_state.get("solid_1x3_bars"),
                    "reason": (
                        "The Rubik's Cube is not yet in the solved state. "
                        "Continue solving or report status='failure' if blocked."
                    ),
                }
            )
        if (
            self._mode == "exploration"
            and self._attempts_per_session
            and not self.solved()
            and self._session_attempt < self._attempts_per_session
        ):
            remaining = self._attempts_per_session - self._session_attempt
            return ToolResult(
                data={
                    "error": "finish refused",
                    "reason": (
                        f"This exploration session has {remaining} of "
                        f"{self._attempts_per_session} attempts remaining and "
                        "the cube is not solved. Call reset to start the next attempt."
                    ),
                }
            )
        return inner(**kwargs)

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        """Capture and persist post-action R2 robot, HUD, and cube state."""
        observation = self._primitives.env.observe(refresh_pose=False)
        record = r2_tools.dump_observation(
            observation,
            env_state=self._state,
            log={"command": command, "result": result, "elapsed_s": elapsed_s},
        )
        self._solved = bool(record.terminated)
        out = r2_tools.view_env_state(record.step_idx, state=self._state)
        out.data["agent_elapsed_s"] = elapsed_s
        if self._requires_solved_cube and record.terminated:
            out.data["next_action"] = (
                "All 6 Rubik's Cube faces are solved (terminated=true). "
                "Call finish(status='success') now."
            )
        return out

    def cancel_active_and_wait(self) -> None:
        """Cancel active tool operations and signal immediate joint hold on R2."""
        with self._scheduler.condition:
            calls = self._scheduler.cancel()
            active = bool(self._scheduler.active)
        try:
            if active:
                self._primitives.env.request_stop()
        finally:
            self._scheduler.wait(calls)

    def close(self) -> None:
        """Stop active motions and save accumulated 2x2 HUD video frames."""
        super().close()
        try:
            frames = self._primitives.env.get_hud_frames()
            if frames:
                self._state.save("episode.mp4", frames, step=None, fps=4)
        except Exception as exc:
            logger.warning("Failed to save R2 HUD video during close: %s", exc)

    def solved(self) -> bool:
        """Return whether the native environment solve condition holds."""
        return self._solved

    def write_recipe(self, recipe_tag: str) -> str | None:
        """Export winning action commands and audit record when solved."""
        if not self.solved():
            return None
        commands = [
            record.command
            for record in self._state.records()
            if isinstance(record.command, dict)
            and record.command.get("action") in _RECIPE_ACTIONS
            and not (record.result or {}).get("error")
        ]
        root = Path(self._run_output_dir)
        root.mkdir(parents=True, exist_ok=True)
        recipe_path = root / f"{recipe_tag}_recipe.jsonl"
        recipe_path.write_text(
            "".join(json.dumps(cmd) + "\n" for cmd in commands),
            encoding="utf-8",
        )
        latest = self._state.latest_record()
        audit = {
            "robot": "r2",
            "recipe_tag": recipe_tag,
            "solved": True,
            "terminal_step": None if latest is None else latest.step_idx,
            "recipe_actions": len(commands),
            "command_sequence": commands,
        }
        (root / f"{recipe_tag}.json").write_text(
            json.dumps(audit, indent=2) + "\n",
            encoding="utf-8",
        )
        return str(recipe_path)
