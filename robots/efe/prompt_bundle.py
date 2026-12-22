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

"""Prompts for an RPent session that drives an EFE standard-mode task."""

from __future__ import annotations

import math
from collections.abc import Mapping

from rpent.prompt.utils import BulletList, PromptNode

ROLE_INTRO = """You are an RPent agent controlling a robot in an EFE standard-mode task.
The simulator runs as a service you cannot open. You see only what its client returns:
camera frames, the robot's proprioception, and the task's capability spec."""

ROLE_ONE_EPISODE = "You get one episode and no reset."
ROLE_RESET_BUDGET = "You get one graded episode and a limited number of resets."

EPISODE_END = "The episode ends at success, at the time limit, or on a simulator error."
EPISODE_END_BY_AGENT = (
    "The service never reports success, so `efe_end_episode` ends the episode; "
    "it also ends at the time limit or on a simulator error."
)
CODE_EPISODE_END_BY_AGENT = (
    "The service never reports success, so `robo.efe_end_episode()` ends the episode; "
    "it also ends at the time limit or on a simulator error."
)

TOOLS = """- `efe_spec`: action layouts, limits, cameras, proprioception, kinematics. Read it once before acting.
- `efe_observe`: current frames, camera calibration, and proprioception. It never moves the robot.
- `efe_status`: calls, control steps, elapsed time, and whether the episode has ended.
- `efe_recover`: wait for a crashed service to resume the same episode.
- `view_env_state`: read one recorded step: proprioception, counters, the command that produced it, and any saved artifact names. `step` defaults to -1 (latest)."""

SUBMIT_TOOL = "\n- `efe_submit`: send one action chunk in a layout from `efe_spec`."

SKILL_TOOL = (
    "\n- `move_to_pose`: move the tool frame to a world position; optionally set its wxyz orientation (default: keep the current orientation)."
    "\n- `set_gripper`: set the gripper opening in metres while holding the arm pose."
)

RESET_TOOL = (
    "\n- `efe_reset`: abandon the current episode and restart from the frozen "
    "start state while the task grants resets."
)

END_EPISODE_TOOL = (
    "\n- `efe_end_episode`: end the episode now; the verifier grades the state "
    "it ended in."
)

GOAL_REACHED_BY_SERVICE = (
    "If the goal is reached, stop acting: the episode may already be over."
)
GOAL_REACHED_BY_AGENT = (
    "If the goal is reached, call `efe_end_episode`; the verifier grades the "
    "state it ended in."
)
CODE_GOAL_REACHED_BY_AGENT = (
    "If the goal is reached, call `robo.efe_end_episode()`; the verifier grades the "
    "state it ended in."
)

SHELL_RULE = "Shell commands have no network access. Act on the robot only through the tools above."
CODE_SHELL_RULE = "Shell commands have no network access. Act on the robot only through the `robo` API."


def _recover_timeout_s(variables: Mapping[str, object]) -> float:
    """Bound the recover wait to fit inside the configured Python cell."""
    limits = variables.get("execution_limits")
    if not isinstance(limits, Mapping):
        return 30
    timeout_s = limits.get("timeout_s")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        return 30
    # Leave at least half the cell budget for setup and tool overhead; cap the
    # wait at 30 seconds when the cell budget is larger. Very small cell budgets
    # keep a fractional wait instead of rounding above half the budget.
    half = min(30.0, timeout_s / 2)
    return int(half) if half >= 1 else half


MEMORY = """RPent memory is a corpus. Read it before acting:
`{{memory_dir}}/global/` and `{{memory_dir}}/task-family/` when they exist.
Apply a lesson only when this task matches its stated conditions."""

OUTPUT = BulletList(
    [
        "Brief reasoning before each tool call (1-2 sentences): observation -> decision.",
        "Do not repeat an observation you already have in this context.",
    ]
)


def role(
    *, reset: bool = False, end_episode: bool = False, code_mode: bool = False
) -> str:
    """Render the episode rules that match the task's declared capabilities.

    The service spec decides both facts, so a static line would contradict the
    tools registered for the same task. In code mode, the ending rule names the
    ``robo`` method instead of the tool.
    """
    episode = ROLE_RESET_BUDGET if reset else ROLE_ONE_EPISODE
    if end_episode:
        ending = CODE_EPISODE_END_BY_AGENT if code_mode else EPISODE_END_BY_AGENT
    else:
        ending = EPISODE_END
    return f"{ROLE_INTRO}\n{episode} {ending}"


def _episode_rules(
    *,
    end_episode: bool,
    restricted_shell: bool = False,
    code_mode: bool = False,
    recover_timeout_s: float = 30,
) -> BulletList:
    if code_mode:
        observe = "`robo.efe_observe(...)`"
        layout = (
            "Call `robo.efe_spec()` once to read the action layouts and limits. "
            "Never assume a fixed width."
        )
        recover = (
            f"`robo.efe_recover(timeout_s={recover_timeout_s})` and read the "
            "status. This waits and reports status without sending an action, "
            "so call it again in a new cell if it still times out."
        )
        finish = "`robo.finish(...)`"
        shell_rule = CODE_SHELL_RULE
    else:
        observe = "`efe_observe`"
        layout = (
            "Use the action layout the service reports. Never assume a fixed width."
        )
        recover = "`efe_recover` and read the status."
        finish = "`finish`"
        shell_rule = SHELL_RULE
    goal = GOAL_REACHED_BY_SERVICE
    if end_episode:
        goal = CODE_GOAL_REACHED_BY_AGENT if code_mode else GOAL_REACHED_BY_AGENT
    rule_items = [
        f"Look before you move: call {observe} and read the frames.",
        layout,
        "A rejected call does not advance the simulator; read the error and correct it.",
        f"After a connection error, call {recover} Never resend a command that may have executed.",
        f"The EFE verifier decides success. {finish} ends your session and is not a score.",
        goal,
    ]
    if restricted_shell:
        rule_items.append(shell_rule)
    return BulletList(rule_items)


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return the ordered prompt sections for one session of the RPent arm.

    ``PromptBundle.render`` fills the variables. ``skills``, ``reset``, and
    ``end_episode`` come from the run variables so the prompt describes the
    tools the session registers. ``restricted_shell`` matches a Codex sandbox
    that cannot reach the robot from shell commands.
    """
    values = variables or {}
    skills = bool(values.get("skills", True))
    reset = bool(values.get("reset", False))
    end_episode = bool(values.get("end_episode", False))
    tools = TOOLS + (SKILL_TOOL if skills else SUBMIT_TOOL)
    tools += RESET_TOOL if reset else ""
    tools += END_EPISODE_TOOL if end_episode else ""
    parts: dict[str, PromptNode] = {
        "ROLE": role(reset=reset, end_episode=end_episode),
        "TOOLS": tools,
        "RULES": _episode_rules(
            end_episode=end_episode,
            restricted_shell=bool(values.get("restricted_shell", False)),
        ),
        "MEMORY": MEMORY,
        "OUTPUT": OUTPUT,
    }
    return parts


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return episode and recovery rules for Python execution."""
    values = variables or {}
    end_episode = bool(values.get("end_episode", False))
    return {
        "ROLE": role(
            reset=bool(values.get("reset", False)),
            end_episode=end_episode,
            code_mode=True,
        ),
        "RULES": _episode_rules(
            end_episode=end_episode,
            restricted_shell=bool(values.get("restricted_shell", False)),
            code_mode=True,
            recover_timeout_s=_recover_timeout_s(values),
        ),
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return the user message sections that carry the EFE instruction."""
    return {
        "TASK": (
            "Complete this EFE task:\n\n"
            "{{instruction}}\n"
            "Workspace: {{workdir}}\n"
            "Run output: {{output_dir}}\n"
        )
    }
