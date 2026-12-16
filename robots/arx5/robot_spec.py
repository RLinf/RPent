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

"""Register ARX5 with RPent's standard planner and runtime lifecycle."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from robots.arx5.prompt_bundle import code_system_prompt
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import try_wait_server
from rpent.utils.config import get_repo_root

if TYPE_CHECKING:
    import argparse

    from rpent.dashboard.events import DashboardEventSink
    from rpent.tools import Toolkit
    from rpent.utils.daemon import ProcessDaemon


def get_robot_spec() -> RobotSpec:
    """Return the ARX5 integration descriptor."""
    return RobotSpec(
        name="arx5",
        prompts=PromptBundle(
            system=_system_prompt, user=_user_prompt, code_system=code_system_prompt
        ),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        is_real_robot=True,
        supports_no_am=True,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
) -> Toolkit:
    """Connect ARX-specific capabilities to RPent's toolkit interface."""
    from components.models.molmo.client import MolmoClient
    from robots.arx5.env_client import Arx5EnvClient
    from robots.arx5.observation import SnapshotClient
    from robots.arx5.toolkit import Arx5Toolkit

    station = runtime_kwargs["station"]
    clients = {side: Arx5EnvClient(side, arm) for side, arm in station.arms.items()}
    return Arx5Toolkit(
        clients=clients,
        snapshots=SnapshotClient(station, clients["right"]),
        molmo=MolmoClient(station.molmo_endpoint),
        config=station,
        task_language=runtime_kwargs.get("task_language", ""),
        only_arm=runtime_kwargs.get("only_arm"),
        dashboard_events=dashboard_events,
        output_dir=config.output_dir,
    )


def _system_prompt(_variables: object = None) -> str:
    return "Use the ARX5 tools to manipulate objects in the calibrated table frame."


def _user_prompt(_variables: object = None) -> str:
    return "{{task_language}}"


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.set_defaults(memory_profile="local")
    parser.add_argument(
        "--arx-only-arm",
        choices=("left", "right"),
        help="Restrict task commands to one arm.",
    )
    parser.add_argument(
        "--arx-config",
        type=Path,
        required=not use_dashboard,
        help="Station YAML with arm, camera, and perception endpoints.",
    )
    parser.add_argument(
        "--task-language",
        required=not use_dashboard,
        help="Natural-language task for the ARX5 service.",
    )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    tag = f"arx5_{uuid4().hex[:12]}"
    return RunConfig(
        recipe_tag=tag,
        output_dir=Path(args.output_dir)
        if args.output_dir
        else get_repo_root() / "logs" / tag,
        prompt_vars={
            "task_language": args.task_language or "",
            "arx_only_arm": getattr(args, "arx_only_arm", None),
        },
        task_desc={"env": "arx5"},
        use_memory=False,
    )


def _init_runtime(
    args: argparse.Namespace,
    _output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    from robots.arx5.env_client import Arx5EnvClient
    from robots.arx5.observation import ArxConfig

    if components is not None and "env" not in components:
        return [], {}
    station = ArxConfig.load(args.arx_config)
    if station.camera_endpoint:
        from rpent.utils.rpc import make_rpc_client

        with closing(make_rpc_client(station.camera_endpoint)) as camera:
            try_wait_server({}, dashboard_events, "cameras", camera, None, 5)
    for side, arm in station.arms.items():
        with closing(Arx5EnvClient(side, arm)) as client:
            try_wait_server(
                {},
                dashboard_events,
                f"{side}_arm",
                client.rpc,
                None,
                5,
                post_fn=client.observe,
            )
    return [], {
        "station": station,
        "task_language": args.task_language or "",
        "only_arm": getattr(args, "arx_only_arm", None),
    }
