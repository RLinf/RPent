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

"""Dual-Franka robot extension — RobotSpec factory, toolkit factory, and runtime hooks."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.dual_franka.prompt_bundle import (
    code_system_prompt,
    system_prompt,
    user_prompt,
)
from robots.dual_franka.runtime_config import DEFAULT_CONFIG
from robots.dual_franka.tasks import DUAL_FRANKA_TASKS, get_dual_franka_task
from robots.franka.runtime_config import (
    set_robot_config_path,
    validate_calibration_sources,
)
from rpent.components.models.backends import (
    AMConfig,
    add_am_args,
    select_am,
    select_optional_am,
)
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import DashboardSpec
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import (
    select_runtime_components,
    stop_owned_daemons,
    try_spawn_server,
    try_wait_server,
)
from rpent.robots.session import RobotSession
from rpent.utils.config import (
    add_cuda_device_arg,
    get_memory_dir,
    get_repo_root,
    resolve_cuda_device,
)
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import make_rpc_client
from rpent.utils.rpc.http_rpc import HttpRpcClient

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient


DUAL_FRANKA_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task_id>",
        "fields": (
            {
                "name": "task_id",
                "kind": "integer",
                "minimum": 0,
                "suggestions": tuple(str(key) for key in sorted(DUAL_FRANKA_TASKS)),
            },
        ),
        "display": "Dual Franka task {task_id}",
        "output_slug": "dual_franka_t{task_id}",
    },
    "runtime_components": (
        {"name": "env", "label": "DUAL FRANKA", "scope": "unique"},
        {"name": "vla", "label": "VLA", "scope": "shared", "role": "action_model"},
        {"name": "sam3", "label": "SAM3", "scope": "shared"},
    ),
    "primitives": (
        "move_delta",
        "rotate_delta",
        "open_gripper",
        "close_gripper",
        "recover_joint_posture",
        "vla_right_grasp",
        "vla_handoff",
        "vla_left_place",
    ),
}


def get_robot_spec() -> RobotSpec:
    """Return the dual-Franka identity, prompts, runtime hooks, and dashboard spec."""
    return RobotSpec(
        name="dual_franka",
        run_flash=_run_flash,
        prompts=PromptBundle(
            system=system_prompt, user=user_prompt, code_system=code_system_prompt
        ),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        resolve_dashboard=lambda args: DUAL_FRANKA_DASHBOARD_SPEC,
        is_real_robot=True,
        supports_exploration=True,
        supports_no_am=True,
        supports_human_interactive_exploration=True,
    )


def _task_recipe_tag(task_id: int) -> str:
    """Keep smoke-test identity and name the sorting tasks independently of IDs."""
    task = get_dual_franka_task(task_id)
    return "dual_franka_t0" if task_id == 0 else f"dual_franka_{task.name}"


def _run_flash(
    toolkit: Any, cell_tag: str, note: Callable[[str], None]
) -> dict[str, Any]:
    """Match named task memory to the task ID stored in a Franka Flash card."""
    from robots.franka.flash.replay import replay_card

    card_tag = toolkit.flash_options["card"]["task"]
    task_id = int(card_tag.removeprefix("dual_franka_t"))
    if cell_tag != _task_recipe_tag(task_id):
        raise ValueError("Flash plan does not match the selected task")
    return replay_card(toolkit, card_tag, note)


def open_session(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
    operator_input: Callable[[str, Callable[[], None]], str | None] | None = None,
) -> RobotSession:
    """Open the dual-Franka robot session."""
    from robots.dual_franka.toolkit import DualFrankaToolkit

    explore = mode == "exploration"
    memory = None
    if config.use_memory:
        memory = MemoryManager(
            root=config.prompt_vars.get("memory_dir") or get_memory_dir("dual_franka"),
            memory_access="inbox_write" if explore else "read_only",
            inbox_cell_tag=config.recipe_tag if explore else None,
        )
    toolkit = DualFrankaToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
        operator_input=operator_input,
    )
    return RobotSession(toolkit, name="dual_franka")


def _add_runtime_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register component connection and deployment options."""
    add_cuda_device_arg(parser)
    parser.set_defaults(_flash_options=None)
    parser.add_argument("--env-endpoint", default=None)
    add_am_args(parser, platform="dual_franka")
    parser.add_argument(
        "--sam3-endpoint",
        default=None,
        help=(
            "[protocol://]host:port of an existing SAM3 server "
            "(protocol=http|socket, defaults to http). If unset, local SAM3 "
            "auto-start is used only when SAM3_CHECKPOINT_PATH is set."
        ),
    )
    parser.add_argument("--robot-config", default=None)
    parser.add_argument(
        "--sam3-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local SAM3 service; may share GPUs with other "
        "services. Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    from robots.franka.flash.replay import add_cli_args

    add_cli_args(parser)
    _add_runtime_cli_args(parser)
    parser.add_argument(
        "--task-id",
        type=int,
        default=None if use_dashboard else 0,
        choices=sorted(DUAL_FRANKA_TASKS),
    )
    parser.add_argument(
        "--auto-merge-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge exploration output into layered memory (default: enabled).",
    )
    parser.add_argument(
        "--explore-attempts-per-session",
        type=int,
        default=3,
        help="Real-robot exploration attempts per planner session (default: 3).",
    )
    parser.add_argument(
        "--explore-sessions",
        type=int,
        default=1,
        help="Independent planner sessions per real-robot exploration run (default: 1).",
    )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    am = select_optional_am(args, "dual_franka")
    if args.task_id is None:
        raise ValueError("--task-id is required")
    task = get_dual_franka_task(args.task_id)
    if am is None and task.requires_action_model:
        raise ValueError(
            f"--no-am cannot be used with task {args.task_id} ({task.name})"
        )
    set_robot_config_path(args.robot_config or DEFAULT_CONFIG)
    validate_calibration_sources()
    from robots.franka.flash.replay import prepare

    args._flash_options = prepare(args, "dual_franka")
    recipe_tag = _task_recipe_tag(args.task_id)
    explore = args.explore
    timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
    output_dir = Path(
        args.output_dir
        or get_repo_root() / "logs" / f"{timestamp}_dual_franka_t{args.task_id}"
    )
    memory_dir = (
        Path(args.memory_dir).expanduser().resolve()
        if args.memory_dir
        else get_memory_dir("dual_franka")
    )
    constraints = "\n".join(
        f"{index}. {constraint}" for index, constraint in enumerate(task.constraints, 1)
    )
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=output_dir,
        prompt_vars={
            "task_id": args.task_id,
            "task_name": task.name,
            "vla_enabled": am is not None and task.vla_instruction is not None,
            "requires_action_model": task.requires_action_model,
            "instruction": task.instruction,
            "setup": task.setup,
            "success_criteria": task.success_criteria,
            "constraints": constraints,
            "recipe_tag": recipe_tag,
            "mode": "explore" if explore else "eval",
            "memory_profile": args.memory_profile,
            "memory_dir": str(memory_dir),
            "memory_inbox": str(memory_dir / "_internal" / "inbox" / recipe_tag),
            "session_number": 1,
            "session_max": max(1, args.explore_sessions) if explore else 1,
        },
        task_desc={"task_id": args.task_id, "task_name": task.name},
    )


def _sam3_cuda_args(args: argparse.Namespace) -> list[str]:
    return (
        ["--cuda-device", str(resolve_cuda_device(args, "sam3"))]
        if resolve_cuda_device(args, "sam3") is not None
        else []
    )


def _env_server_command(
    args: argparse.Namespace,
    *,
    host: str,
    port: int,
    task_description: str | None = None,
) -> list[str]:
    if task_description is None:
        task_description = get_dual_franka_task(args.task_id).instruction
    command = [
        sys.executable,
        "-m",
        "robots.dual_franka.env_server",
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(port),
        "--task-description",
        task_description,
        "--parent-watch",
    ]
    if args.robot_config:
        command.extend(["--robot-config", args.robot_config])
    return command


def _vla_server_command(
    am: AMConfig,
    *,
    host: str,
    port: int,
) -> list[str]:
    command = [
        "-m",
        "components.models.openpi.server",
        "--embodiment",
        "dual_franka",
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(port),
        "--model-path",
        am.checkpoint,
        *am.model_arguments,
        "--parent-watch",
    ]
    return command


def _spawn_env_server(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    task_description: str | None = None,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Spawn (or attach to) the RLinf-backed dual-Franka environment server.

    Returns ``(daemon, rpc)`` — the daemon is ``None`` when an external
    endpoint was attached (the caller must not own it).
    """
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)
    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="dual_franka_env_server",
        cmd=_env_server_command(
            args, host=host, port=port, task_description=task_description
        ),
        # Both Ray nodes already use this project's pre-provisioned environment.
        # Disable Ray's automatic uv hook: it otherwise runs uv from a temporary
        # uploaded directory and can repeatedly miss the worker startup timeout.
        env_overrides={"RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0"},
        log_path=str(output_dir / "dual_franka_env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _spawn_vla_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Spawn (or attach to) the dual-Franka VLA service."""
    am = select_am(args, "dual_franka")
    if am.endpoint is not None:
        return None, make_rpc_client(am.endpoint)
    if not am.checkpoint or not am.model_arguments:
        raise ValueError(
            "dual-Franka VLA auto-start requires --am-checkpoint and "
            "--pi05-repo-id or --pi05-norm-stats-path (or PI05_CHECKPOINT_PATH and "
            "DUAL_FRANKA_REPO_ID)"
        )
    host, port = "127.0.0.1", pick_free_port()
    daemon = am.spawn_worker(
        _vla_server_command(am, host=host, port=port),
        output_dir,
        name="dual_franka_vla_server",
    )
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _spawn_sam3_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Spawn (or attach to) the shared SAM3 segmentation service."""
    if args.sam3_endpoint is not None:
        return None, make_rpc_client(args.sam3_endpoint)
    if not os.environ.get("SAM3_CHECKPOINT_PATH"):
        raise ValueError(
            "dual-Franka SAM3 auto-start requires SAM3_CHECKPOINT_PATH, "
            "or pass --sam3-endpoint to attach to an existing SAM3 server"
        )
    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="sam3_server",
        cmd=[
            sys.executable,
            str(get_repo_root() / "components" / "models" / "sam3" / "server.py"),
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            *_sam3_cuda_args(args),
        ],
        log_path=str(output_dir / "sam3_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
    *,
    task_description: str | None = None,
    vla_instruction: str | None = None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Initialize every dual-Franka component, or only ``components`` when given.

    Each server can be spawned or attached-to independently: pass an endpoint
    to attach, or leave it unset to spawn a local subprocess. Manual calls can
    supply descriptions directly instead of selecting a registered task.
    """
    select_optional_am(args, "dual_franka")
    from components.models.openpi.client import Pi05VLAClient
    from components.models.sam3.client import Sam3Client
    from robots.dual_franka.env_client import DualFrankaEnvClient

    selected = {
        component["name"]
        for component in select_runtime_components(
            args, DUAL_FRANKA_DASHBOARD_SPEC["runtime_components"], components
        )
    }

    needs_vla = args.am_endpoint is not None
    if task_description is not None:
        needs_vla = needs_vla or vla_instruction is not None
    elif args.task_id is not None:
        task = get_dual_franka_task(args.task_id)
        needs_vla = needs_vla or task.vla_instruction is not None
    else:
        needs_vla = needs_vla or any(
            task.vla_instruction is not None for task in DUAL_FRANKA_TASKS.values()
        )
    if options := args._flash_options:
        from robots.franka.flash.common import VLA_ACTIONS

        needs_vla = args.am_endpoint is not None or any(
            entry["action"] in VLA_ACTIONS for entry in options["card"]["plan"]
        )
    needs_sam3 = args.sam3_endpoint is not None or bool(
        os.environ.get("SAM3_CHECKPOINT_PATH")
    )

    from robots.franka.flash.replay import authorize_runtime

    if "env" in selected:
        authorize_runtime(args)
    starters = {
        "env": lambda: _spawn_env_server(
            args, output_dir, task_description=task_description
        ),
        "vla": lambda: _spawn_vla_server(args, output_dir),
        "sam3": lambda: _spawn_sam3_server(args, output_dir),
    }
    connectors = {
        "env": lambda rpc: {
            "env": DualFrankaEnvClient(rpc, reset_on_connect=bool(args._flash_options)),
            "task_description": task_description
            if task_description is not None
            else get_dual_franka_task(args.task_id).instruction,
            "vla_instruction": vla_instruction
            if task_description is not None
            else get_dual_franka_task(args.task_id).vla_instruction,
        },
        "vla": lambda rpc: {"model": Pi05VLAClient(rpc, embodiment="dual_franka")},
        "sam3": lambda rpc: {"sam3_client": Sam3Client(rpc)},
    }

    owned_daemons: dict[str, ProcessDaemon] = {}
    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    connected: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    runtime_kwargs: dict[str, Any] = {}
    wait_order = ("env", "sam3", "vla")
    try:
        for component, starter in starters.items():
            if component not in selected:
                continue
            if component == "vla" and not needs_vla:
                continue
            if component == "sam3" and not needs_sam3:
                continue
            pending[component] = try_spawn_server(
                owned_daemons, dashboard_events, component, starter
            )

        for component in (name for name in wait_order if name in pending):
            daemon, rpc = pending.pop(component)
            component_kwargs = try_wait_server(
                owned_daemons,
                dashboard_events,
                component,
                rpc,
                daemon,
                300.0,
                post_fn=partial(connectors[component], rpc),
            )
            connected[component] = (daemon, rpc)
            runtime_kwargs.update(component_kwargs)

        if "vla" in selected and not needs_vla:
            dashboard_events.emit(RuntimeStatusEvent("vla", "ready"))
            runtime_kwargs["model"] = None
        if "sam3" in selected and not needs_sam3:
            dashboard_events.emit(RuntimeStatusEvent("sam3", "ready"))
            runtime_kwargs["sam3_client"] = None
    except BaseException:
        for _, rpc in (*connected.values(), *pending.values()):
            with suppress(Exception):
                rpc.close()
        stop_owned_daemons(owned_daemons, dashboard_events)
        raise

    if args._flash_options is not None:
        runtime_kwargs["flash_options"] = args._flash_options
    return list(owned_daemons.values()), runtime_kwargs
