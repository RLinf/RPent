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


"""Connect episode-only simulators to the standard RPent planner CLI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.tools import ToolResult, tool
from rpent.utils.config import get_repo_root

if TYPE_CHECKING:
    from components.tools.r1.toolkit import R1Toolkit


def _task_json(value: str) -> dict:
    try:
        result = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected a JSON object describing the episode"
        ) from exc
    if not isinstance(result, dict) or not result:
        raise argparse.ArgumentTypeError("Expected a nonempty JSON object")
    return result


def _add_cli_args(parser, use_dashboard=False):
    parser.add_argument(
        "--r1-task",
        type=_task_json,
        required=not use_dashboard,
        help="Episode task as a JSON object",
    )
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--sam3-endpoint", help="Existing segmentation endpoint")


def _parse_config(name, args):
    if args.max_episode_steps <= 0:
        raise ValueError("--max-episode-steps must be positive")
    tag = f"{name}-r1-{datetime.now():%Y%m%d-%H%M%S}"
    return RunConfig(
        recipe_tag=tag,
        output_dir=Path(args.output_dir or get_repo_root() / "runs" / tag),
        task_desc=dict(args.r1_task),
        prompt_vars={"task": json.dumps(args.r1_task, ensure_ascii=False)},
        use_memory=False,
    )


class _EpisodeOwner:
    """Keep the native scene alive until RPent closes its planner tools."""

    def __init__(self, episode):
        self._stack = ExitStack()
        self.toolkit = self._stack.enter_context(episode)
        try:
            # Local planners receive a text-only first message. Preserve every
            # opening image, including task references that have no live camera.
            self.opening = self.toolkit.initial_observation()
            self.toolkit.add_tool(self.view_initial)
        except BaseException:
            self._stack.close()
            raise

    @tool(readonly=True)
    def view_initial(self) -> ToolResult:
        """Show the original task images in the order listed in the first message."""
        return ToolResult(
            images=list(self.opening.images),
            data={"images": self.opening.data["images"]},
        )

    def stop(self):
        self._stack.close()


def _init_runtime(open_episode, args, output_dir, dashboard_events, components=None):
    episode = open_episode(
        args.r1_task,
        max_episode_steps=args.max_episode_steps,
        sam3_endpoint=args.sam3_endpoint,
        output_dir=output_dir,
        record_artifacts=True,
        dashboard_events=dashboard_events,
    )
    owner = _EpisodeOwner(episode)
    return [owner], {"episode": owner.toolkit, "opening": owner.opening.to_text()}


def _prepare_prompt_vars(args, config, runtime_kwargs):
    kit = runtime_kwargs["episode"]
    system, _ = kit.render_prompts(max_parallel_read_calls=1)
    return {"instructions": system, "task": runtime_kwargs["opening"]}


def _system(variables=None):
    return (variables or {}).get(
        "instructions", "Use the measured state and available robot tools."
    )


def _user(variables=None):
    task = (variables or {}).get("task", "Complete the current simulator task.")
    return "Call view_initial to see the initial images.\n" + str(task)


def _code_system(variables=None):
    return "Read the initial images with robo.view_initial in a separate cell. Use centimetres for Cartesian targets."


def episode_spec(name: str, open_episode: Callable) -> RobotSpec:
    """Describe a simulator with episode tools and no action-model backend."""
    return RobotSpec(
        name=name,
        prompts=PromptBundle(system=_system, user=_user, code_system=_code_system),
        add_cli_args=_add_cli_args,
        parse_config=partial(_parse_config, name),
        init_runtime=partial(_init_runtime, open_episode),
        prepare_prompt_vars=_prepare_prompt_vars,
        supports_no_am=True,
        open_episode=open_episode,
    )


def get_toolkit(*, runtime_kwargs: dict[str, Any], **kwargs: Any) -> R1Toolkit:
    """Return the toolkit bound to the run's single, already reset scene."""
    return runtime_kwargs["episode"]
