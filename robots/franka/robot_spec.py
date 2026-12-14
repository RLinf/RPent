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

"""Single-Franka robot extension — RobotSpec factory, toolkit factory, and runtime hooks."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.franka.prompt_bundle import code_system_prompt, system_prompt, user_prompt
from robots.franka.runtime_config import (
    set_robot_config_path,
    validate_calibration_sources,
)
from robots.franka.tasks import FRANKA_TASKS, FrankaTask, get_franka_task
from rpent.components.models.backends import add_am_args, select_am, select_optional_am
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import DashboardSpec
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import (
    select_runtime_components,
    try_spawn_server,
    try_wait_server,
)
from rpent.utils.config import get_memory_dir, get_repo_root
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import make_rpc_client
from rpent.utils.rpc.http_rpc import HttpRpcClient

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient


FRANKA_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task_id>",
        "fields": (
            {
                "name": "task_id",
                "kind": "integer",
                "minimum": 0,
                "suggestions": (0, 1),
            },
        ),
        "display": "Franka task {task_id}",
        "output_slug": "franka_t{task_id}",
    },
    "runtime_components": (
        {"name": "env", "label": "FRANKA", "scope": "unique"},
        {"name": "vla", "label": "VLA", "scope": "shared", "role": "action_model"},
    ),
    "primitives": (
        "move_delta",
        "rotate_delta",
        "open_gripper",
        "close_gripper",
        "vla_grasp",
    ),
}


def get_robot_spec() -> RobotSpec:
    """Return the Franka identity, prompts, runtime hooks, and dashboard spec."""
    from robots.franka.flash import replay_card

    return RobotSpec(
        name="franka",
        run_flash=replay_card,
        prompts=PromptBundle(
            system=system_prompt, user=user_prompt, code_system=code_system_prompt
        ),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        resolve_dashboard=lambda args: FRANKA_DASHBOARD_SPEC,
        is_real_robot=True,
        supports_exploration=False,
        supports_no_am=True,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
):
    """Return the Franka toolkit."""
    from robots.franka.toolkit import FrankaToolkit

    memory = None
    if config.use_memory:
        memory = MemoryManager(
            root=config.prompt_vars.get("memory_dir") or get_memory_dir("franka"),
        )
    if "stateless_grounder" in runtime_kwargs:
        from robots.franka.stateless import StatelessFrankaToolkit

        return StatelessFrankaToolkit(
            runtime_kwargs=runtime_kwargs,
            dashboard_events=dashboard_events,
            memory=memory,
            task_requirements={
                key: config.prompt_vars[key]
                for key in ("success_criteria", "constraints")
                if key in config.prompt_vars
            },
        )
    return FrankaToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    from robots.franka.flash.replay import add_cli_args

    add_cli_args(parser)
    parser.add_argument(
        "--franka-native",
        action="store_true",
        help="Run the native FR3, Robotiq and Femto environment",
    )
    parser.add_argument(
        "--franka-reference-image",
        type=Path,
        help="Reference image for every stateless planning turn",
    )
    parser.add_argument(
        "--franka-record-femto",
        action="store_true",
        help="Record the native global camera stream",
    )
    parser.add_argument("--franka-pen-calibration", type=Path)
    parser.add_argument("--franka-board-z-m", type=float)
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--franka-task", help="Free-form task for the stateless planner")
    tasks.add_argument(
        "--task-id",
        type=int,
        default=None if use_dashboard else 0,
        choices=sorted(FRANKA_TASKS),
    )
    parser.add_argument("--env-endpoint", default=None)
    add_am_args(parser, platform="franka")
    parser.add_argument("--robot-config", default=None)


def _resolve_task(args: argparse.Namespace) -> FrankaTask:
    instruction = getattr(args, "franka_task", None)
    if instruction is not None:
        if getattr(args, "planner", None) != "stateless" or not instruction.strip():
            raise ValueError(
                "--franka-task requires --planner stateless and a nonempty instruction"
            )
        return FrankaTask(
            name="custom",
            instruction=instruction.strip(),
            success_criteria="Verify the requested outcome against the current observation.",
            constraints=(
                "Use the configured workspace and calibrated robot base frame.",
            ),
        )
    if args.task_id is None:
        raise ValueError("--task-id is required")
    return get_franka_task(args.task_id)


def _parse_config(args: argparse.Namespace) -> RunConfig:
    if getattr(args, "franka_record_femto", False) and not getattr(
        args, "franka_native", False
    ):
        raise ValueError("--franka-record-femto requires --franka-native")
    am = select_optional_am(args, "franka")
    task = _resolve_task(args)
    if getattr(args, "franka_reference_image", None) is not None:
        if args.planner != "stateless":
            raise ValueError("--franka-reference-image requires --planner stateless")
        from PIL import Image

        with Image.open(args.franka_reference_image.expanduser()) as img:
            img.verify()
    if getattr(args, "franka_native", False):
        if (
            args.env_endpoint
            or not args.robot_config
            or am is not None
            or getattr(args, "planner", None) != "stateless"
        ):
            raise ValueError(
                "--franka-native requires --robot-config, --no-am and --planner stateless; it owns its local environment"
            )
        from robots.franka.native.server import load_config

        load_config(
            Path(args.robot_config).expanduser(),
            args.franka_pen_calibration,
            args.franka_board_z_m,
        )
    elif (
        getattr(args, "franka_pen_calibration", None) is not None
        or getattr(args, "franka_board_z_m", None) is not None
    ):
        raise ValueError("Configure pen mode on the native environment owner")
    tag = (
        "franka_custom"
        if getattr(args, "franka_task", None)
        else f"franka_t{args.task_id}"
    )
    if am is None and task.requires_action_model:
        raise ValueError(
            f"--no-am cannot be used with task {args.task_id} ({task.name})"
        )
    set_robot_config_path(args.robot_config)
    # Fail fast before servers/planner start when easy_handeye YAMLs are
    # missing (e.g. the calibration has not been run on this machine).
    validate_calibration_sources()
    from robots.franka.flash.replay import prepare

    args._flash_options = prepare(args, "franka")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = Path(
        args.output_dir or get_repo_root() / "logs" / f"{timestamp}_{tag}"
    )
    constraints = "\n".join(
        f"{index}. {constraint}" for index, constraint in enumerate(task.constraints, 1)
    )
    return RunConfig(
        recipe_tag=tag,
        output_dir=output_dir,
        prompt_vars={
            "task_name": task.name,
            "instruction": task.instruction,
            "success_criteria": task.success_criteria,
            "constraints": constraints,
        },
        task_desc={
            "task_id": None if getattr(args, "franka_task", None) else args.task_id,
            "task_name": task.name,
        },
    )


def _env_server_command(
    args: argparse.Namespace,
    *,
    host: str,
    port: int,
) -> list[str]:
    task = _resolve_task(args)
    command = [
        sys.executable,
        "-m",
        "robots.franka.native.server"
        if getattr(args, "franka_native", False)
        else "robots.franka.env_server",
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(port),
        *(
            []
            if getattr(args, "franka_native", False)
            else ["--task-description", task.instruction]
        ),
        "--parent-watch",
    ]
    if getattr(args, "franka_record_femto", False):
        command.append("--franka-record-femto")
    if getattr(args, "franka_pen_calibration", None) is not None:
        command.extend(
            [
                "--franka-pen-calibration",
                str(args.franka_pen_calibration),
                "--franka-board-z-m",
                str(args.franka_board_z_m),
            ]
        )
    if args.robot_config:
        command.extend(["--robot-config", args.robot_config])
    return command


def _spawn_env_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Spawn (or attach to) the RLinf-backed Franka environment server.

    Returns ``(daemon, rpc)`` — the daemon is ``None`` when an external
    endpoint was attached (the caller must not own it).
    """
    if args.env_endpoint is not None:
        if args.env_endpoint.startswith("unix:"):
            from robots.franka.native.stream import WorkerClient

            return None, WorkerClient(args.env_endpoint.removeprefix("unix:"))
        return None, make_rpc_client(args.env_endpoint)
    host, port = "127.0.0.1", pick_free_port()
    command = _env_server_command(args, host=host, port=port)
    if getattr(args, "franka_native", False):
        command.extend(["--output-dir", str(output_dir.resolve())])
    daemon = ProcessDaemon(
        name="franka_env_server",
        cmd=command,
        log_path=str(output_dir / "franka_env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _spawn_vla_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Attach to an externally managed real-Franka VLA service."""
    del output_dir
    return None, make_rpc_client(select_am(args, "franka").endpoint)


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Initialize every Franka component, or only ``components`` when given.

    The Franka VLA is attach-only; it is skipped unless ``--am-endpoint`` is
    provided.
    """
    select_optional_am(args, "franka")
    from components.models.openpi.client import Pi05VLAClient
    from robots.franka.env_client import FrankaEnvClient

    selected = {
        component["name"]
        for component in select_runtime_components(
            args, FRANKA_DASHBOARD_SPEC["runtime_components"], components
        )
    }

    needs_vla = args.am_endpoint is not None

    from robots.franka.flash.replay import authorize_runtime

    if "env" in selected:
        authorize_runtime(args)
    starters = {
        "env": lambda: _spawn_env_server(args, output_dir),
        "vla": lambda: _spawn_vla_server(args, output_dir),
    }
    connectors = {
        "env": lambda rpc: {
            "env": FrankaEnvClient(rpc),
            "task_description": _resolve_task(args).instruction,
        },
        "vla": lambda rpc: {"model": Pi05VLAClient(rpc, embodiment="franka")},
    }

    owned_daemons: dict[str, ProcessDaemon] = {}
    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    for component, starter in starters.items():
        if component not in selected:
            continue
        if component == "vla" and not needs_vla:
            continue
        pending[component] = try_spawn_server(
            owned_daemons, dashboard_events, component, starter
        )

    runtime_kwargs: dict[str, Any] = {}
    for component, (daemon, rpc) in pending.items():
        component_kwargs = try_wait_server(
            owned_daemons,
            dashboard_events,
            component,
            rpc,
            daemon,
            300.0,
            post_fn=partial(connectors[component], rpc),
        )
        runtime_kwargs.update(component_kwargs)

    if "vla" in selected and not needs_vla:
        dashboard_events.emit(RuntimeStatusEvent("vla", "ready"))
        runtime_kwargs["model"] = None

    if getattr(args, "planner", None) == "stateless" and "env" in selected:
        molmo_endpoint = getattr(args, "molmo_endpoint", None)
        stateless_grounder = None
        if molmo_endpoint:
            from components.models.molmo.client import MolmoClient

            stateless_grounder = MolmoClient(
                make_rpc_client(molmo_endpoint), point_mode="surface"
            )
        runtime_kwargs["reference_image"] = getattr(
            args, "franka_reference_image", None
        )
        runtime_kwargs["stateless_grounder"] = stateless_grounder
    if getattr(args, "_flash_options", None) is not None:
        runtime_kwargs["flash_options"] = args._flash_options
    return list(owned_daemons.values()), runtime_kwargs
