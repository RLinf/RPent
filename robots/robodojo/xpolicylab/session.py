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

"""Assemble RPent evaluation sessions for official XPolicyLab episodes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.robot_spec import DEFAULT_ENV_CFG, get_robot_spec
from robots.robodojo.xpolicylab.toolkit import PolicyToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.planner.base import PlannerCancellation, PlannerResult, build_planner
from rpent.utils.config import get_repo_root
from rpent.utils.rpc import make_rpc_client


def build_xpolicylab_session(
    *,
    config: dict[str, Any],
    episode: dict[str, Any],
    output: Path,
    instruction: str,
    env: RoboDojoEnvClient,
    cancellation: PlannerCancellation,
) -> tuple[PolicyToolkit, Callable[[], PlannerResult]]:
    """Assemble an evaluation session around an evaluator-owned environment."""
    from components.models.vpp2.client import VPP2Client

    task = episode["task"]
    identity = {field: episode[field] for field in ("task", "seed", "layout")}
    tag = f"{task}_s{episode['seed']}_l{episode['layout']}"
    memory = Path(config["memory_dir"])
    prompt_vars = {
        **identity,
        "env_cfg_type": DEFAULT_ENV_CFG,
        "recipe_tag": tag,
        "reference_tag": f"{task}_s0_l0",
        "task_summary": {"task": task},
        "memory_dir": str(memory),
        "output_dir": str(output),
        "mode": "dev",
        "vla_backend": "vpp2",
    }
    bundle = get_robot_spec().prompts
    system = bundle.render("system", variables=prompt_vars)
    guide_path = "robots/robodojo/guides/GUIDE_RPENT.md"
    system = system.replace(guide_path, str(get_repo_root() / guide_path))
    user = bundle.render("user", variables=prompt_vars)
    user += "\n\nExecution interface: XPolicyLab."
    (output / "system_prompt.txt").write_text(system)
    (output / "user_prompt.txt").write_text(user)

    runtime = {
        "env": env,
        "vla_client": VPP2Client(make_rpc_client(config["am_endpoint"])),
    }
    if endpoint := config.get("sam3_endpoint"):
        from components.models.sam3.client import Sam3Client

        runtime["sam3_client"] = Sam3Client(make_rpc_client(endpoint))
    events = NullDashboardEventSink()
    toolkit = PolicyToolkit(
        primitives_kwargs=runtime,
        dashboard_events=events,
        memory=MemoryManager(memory, memory_access="read_only"),
        state_output_dir=output,
    )

    def solve() -> PlannerResult:
        planner = build_planner(
            config["planner"],
            output_dir=output,
            recipe_tag=tag,
            robot_name="robodojo",
            memory_dir=memory,
            model=config["model"],
            reasoning_effort=config["reasoning_effort"],
            planner_timeout_s=config["timeout"],
            dashboard_events=events,
        )
        capture = None
        if config["capture_trajectory"]:
            from rpent.session.planner_capture import start_planner_task

            capture = start_planner_task(
                toolkit.state, instruction=instruction, config=prompt_vars
            )
        result, error = None, None
        try:
            result = planner.solve(
                system_prompt=system,
                user_message=user,
                toolkit=toolkit,
                max_turns=config["max_turns"],
                cancellation=cancellation,
            )
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            if capture is not None:
                from rpent.session.planner_capture import end_planner_task

                end_planner_task(
                    capture,
                    result,
                    finish_result=result.finish_result if result else None,
                    environment_success=None,
                    exception=error,
                )

    return toolkit, solve
