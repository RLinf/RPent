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
from robots.robodojo.toolkit import build_robodojo_primitives
from robots.robodojo.xpolicylab.toolkit import PolicyToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.planner.base import PlannerCancellation, PlannerResult, build_planner
from rpent.robots.session import RobotSession
from rpent.session import EnvState
from rpent.utils.config import get_repo_root
from rpent.utils.logging import get_logger
from rpent.utils.rpc import make_rpc_client

logger = get_logger(__name__)


def build_xpolicylab_session(
    *,
    config: dict[str, Any],
    episode: dict[str, Any],
    output: Path,
    env: RoboDojoEnvClient,
    cancellation: PlannerCancellation,
) -> tuple[RobotSession, Callable[[], PlannerResult]]:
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

    events = NullDashboardEventSink()
    cleanup_callbacks: list[tuple[str, Callable[[], None]]] = []
    try:
        vla_rpc = make_rpc_client(config["am_endpoint"])
        cleanup_callbacks.append(("robodojo.vla_rpc", vla_rpc.close))
        runtime: dict[str, Any] = {
            "env": env,
            "vla_client": VPP2Client(vla_rpc),
        }
        if endpoint := config.get("sam3_endpoint"):
            from components.models.sam3.client import Sam3Client

            sam3_rpc = make_rpc_client(endpoint)
            cleanup_callbacks.append(("robodojo.sam3_rpc", sam3_rpc.close))
            runtime["sam3_client"] = Sam3Client(sam3_rpc)
        env_state = EnvState(output)
        env_state.reset()
        primitives = build_robodojo_primitives(
            primitives_kwargs=runtime,
            state=env_state,
            mode="evaluation",
        )
        cleanup_callbacks.append(("robodojo.primitives", primitives.close))
        toolkit = PolicyToolkit(
            primitives_kwargs=runtime,
            dashboard_events=events,
            memory=MemoryManager(memory, memory_access="read_only"),
            primitives=primitives,
            state=env_state,
            state_output_dir=output,
        )
        toolkit.freeze()
    except BaseException:
        for name, close_fn in reversed(cleanup_callbacks):
            try:
                close_fn()
            except Exception:
                logger.warning(
                    "Failed to close %s after session startup error",
                    name,
                    exc_info=True,
                )
        raise

    session = RobotSession(toolkit, name="robodojo.xpolicylab")
    for name, close_fn in cleanup_callbacks:
        session.on_close(name, close_fn)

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
        return planner.solve(
            system_prompt=system,
            user_message=user,
            toolkit=toolkit,
            max_turns=config["max_turns"],
            cancellation=cancellation,
        )

    return session, solve
