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

"""SO-101 robot extension — RobotSpec factory, toolkit factory, and runtime hooks."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.so101.prompt_bundle import (
    code_system_prompt,
    system_prompt,
    user_prompt,
)
from robots.so101.runtime_config import (
    get_gripper_openings,
    get_policy_mask_config,
    get_policy_start_pans,
    get_reset_joint_qpos,
    get_vla_instruction,
    get_wrist_calibration_path,
    set_robot_config_path,
)
from robots.so101.tasks import SO101_TASKS, get_so101_task
from rpent.components.models.backends import (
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
    try_spawn_server,
    try_wait_server,
)
from rpent.utils.config import get_memory_dir, get_repo_root
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.logging import get_logger
from rpent.utils.rpc import make_rpc_client
from rpent.utils.rpc.http_rpc import HttpRpcClient

logger = get_logger(__name__)

if TYPE_CHECKING:
    from robots.so101.toolkit import SO101Toolkit
    from rpent.utils.rpc import RpcClient


SO101_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task_id>",
        "fields": (
            {
                "name": "task_id",
                "kind": "integer",
                "minimum": 0,
                "suggestions": tuple(sorted(SO101_TASKS)),
            },
        ),
        "display": "SO-101 task {task_id}",
        "output_slug": "so101_t{task_id}",
    },
    "runtime_components": (
        {"name": "env", "label": "SO-101", "scope": "unique"},
        {"name": "vla", "label": "VLA", "scope": "shared", "role": "action_model"},
    ),
    "primitives": (
        "move_joint_delta",
        "move_delta",
        "rotate_delta",
        "goto_joints",
        "set_gripper",
        "go_to_rest",
        "aim_pan",
        "scan_table",
        "approach",
        "vla_grasp",
    ),
}


def get_robot_spec() -> RobotSpec:
    """Return the SO-101 identity, prompts, runtime hooks, and dashboard spec."""
    return RobotSpec(
        name="so101",
        prompts=PromptBundle(
            system=system_prompt,
            user=user_prompt,
            code_system=code_system_prompt,
        ),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        resolve_dashboard=lambda args: SO101_DASHBOARD_SPEC,
        is_real_robot=True,
        supports_exploration=False,
        supports_no_am=True,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
) -> SO101Toolkit:
    """Return the SO-101 toolkit."""
    from robots.so101.calibration import load_calibration
    from robots.so101.toolkit import SO101Toolkit

    memory = None
    if config.use_memory:
        memory = MemoryManager(
            root=config.prompt_vars.get("memory_dir") or get_memory_dir("so101"),
        )
    calibration_path = get_wrist_calibration_path()
    task = get_so101_task(config.task_desc["task_id"])
    if task.measure_containers and calibration_path is None:
        raise ValueError(
            f"task {config.task_desc['task_id']} ({task.name}) measures the "
            "containers with remember_container, which needs the wrist-camera "
            "calibration: set perception.wrist_calibration in the robot config"
        )
    runtime_kwargs = _with_policy_mask(runtime_kwargs, task)
    empty_opening, certain_opening = get_gripper_openings()
    return SO101Toolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        carry_height_floor_m=task.carry_height_floor_m,
        carry_cross_min_m=task.carry_cross_min_m,
        mask_policy_image=task.mask_policy_image,
        gripper_empty_opening=empty_opening,
        gripper_certain_opening=certain_opening,
        wrist_calibration=(
            None if calibration_path is None else load_calibration(calibration_path)
        ),
    )


def _with_policy_mask(runtime_kwargs: dict[str, Any], task: Any) -> dict[str, Any]:
    """Add the SAM3 masker when the task masks the image or measures containers."""
    if not (task.mask_policy_image or task.measure_containers):
        return runtime_kwargs
    mask = get_policy_mask_config()
    if mask is None:
        raise ValueError(
            "this task masks the policy image or measures containers: configure "
            "perception.policy_mask in the robot config"
        )
    if "env" not in runtime_kwargs:
        return runtime_kwargs
    from components.models.sam3.client import Sam3Client
    from robots.so101.calibration import load_calibration
    from robots.so101.policy_mask import PolicyMasker
    from robots.so101.runtime_config import get_wrist_calibration_path
    from rpent.utils.logging import get_output_dir
    from rpent.utils.rpc.http_rpc import HttpRpcClient

    calibration_path = get_wrist_calibration_path()
    masker = PolicyMasker(
        Sam3Client(HttpRpcClient(mask.sam3_endpoint)),
        runtime_kwargs["env"],
        mask.gripper_points,
        calibration=(
            None if calibration_path is None else load_calibration(calibration_path)
        ),
        container_depth_m=task.container_depth_m or mask.container_depth_m,
    )
    masker.dump_dir = Path(get_output_dir()) / "policy_mask"
    masker.dump_dir.mkdir(parents=True, exist_ok=True)
    masker.dump_label = "vla"
    return {**runtime_kwargs, "policy_masker": masker}


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.add_argument(
        "--task-id",
        type=int,
        default=None if use_dashboard else 0,
        choices=sorted(SO101_TASKS),
    )
    parser.add_argument("--env-endpoint", default=None)
    add_am_args(parser, platform="so101")
    parser.add_argument("--robot-config", default=None)
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="do not open the live camera window for this run",
    )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    am = select_optional_am(args, "so101")
    set_robot_config_path(args.robot_config)
    if args.task_id is None:
        raise ValueError("--task-id is required")
    task = get_so101_task(args.task_id)
    if am is None and task.requires_action_model:
        raise ValueError(
            f"--no-am cannot be used with task {args.task_id} ({task.name})"
        )
    if task.requires_action_model and not am.endpoint:
        raise ValueError(f"task {args.task_id} ({task.name}) requires --am-endpoint")
    timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
    output_dir = Path(
        args.output_dir
        or get_repo_root() / "logs" / f"{timestamp}_so101_t{args.task_id}"
    )
    constraints = "\n".join(
        f"{index}. {constraint}" for index, constraint in enumerate(task.constraints, 1)
    )
    memory_arg = getattr(args, "memory_dir", None)
    memory_dir = (
        Path(memory_arg).expanduser().resolve()
        if memory_arg
        else get_memory_dir("so101")
    )
    return RunConfig(
        recipe_tag=f"so101_t{args.task_id}",
        output_dir=output_dir,
        prompt_vars={
            "task_name": task.name,
            "instruction": task.instruction,
            "success_criteria": task.success_criteria,
            "constraints": constraints,
            "memory_dir": str(memory_dir),
        },
        task_desc={"task_id": args.task_id, "task_name": task.name},
    )


def _env_server_command(
    args: argparse.Namespace,
    *,
    host: str,
    port: int,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "robots.so101.env_server",
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(port),
        "--task-description",
        get_vla_instruction() or get_so101_task(args.task_id).instruction,
        "--parent-watch",
    ]
    if args.robot_config:
        command.extend(["--robot-config", args.robot_config])
    return command


def _spawn_env_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Spawn (or attach to) the RLinf-backed SO-101 environment server.

    Returns ``(daemon, rpc)``; the daemon is ``None`` when an external endpoint
    was attached, which the caller must not own.
    """
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)
    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="so101_env_server",
        cmd=_env_server_command(args, host=host, port=port),
        log_path=str(output_dir / "so101_env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _spawn_vla_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Attach to an externally managed SO-101 Pi0.5 service."""
    del output_dir
    return None, make_rpc_client(select_am(args, "so101").endpoint)


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Initialize every SO-101 component, or only ``components`` when given.

    The SO-101 VLA is attach-only; it is skipped unless ``--am-endpoint`` is
    provided.
    """
    select_optional_am(args, "so101")
    from components.models.openpi.client import Pi05VLAClient
    from robots.so101.env_client import SO101EnvClient

    selected = {
        component["name"]
        for component in select_runtime_components(
            args, SO101_DASHBOARD_SPEC["runtime_components"], components
        )
    }

    needs_vla = args.am_endpoint is not None
    starters = {
        "env": lambda: _spawn_env_server(args, output_dir),
        "vla": lambda: _spawn_vla_server(args, output_dir),
    }
    connectors = {
        "env": lambda rpc: {
            "env": SO101EnvClient(rpc),
            "vla_instruction": get_vla_instruction(),
            "policy_start_pans": get_policy_start_pans(),
            "rest_joints": get_reset_joint_qpos(),
            "require_policy_release": get_so101_task(
                args.task_id
            ).require_policy_release,
        },
        "vla": lambda rpc: {"model": Pi05VLAClient(rpc, embodiment="so101")},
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
    env_pending = pending.get("env")
    if (
        env_pending is not None
        and _preview_enabled(args, selected)
        and isinstance(env_pending[1], HttpRpcClient)
    ):
        _start_preview(env_pending[1].base_url, output_dir, owned_daemons)
    return list(owned_daemons.values()), runtime_kwargs


def _preview_enabled(args: argparse.Namespace, selected: set[str]) -> bool:
    """Whether this run should open the live camera window."""
    if args.no_preview or "env" not in selected:
        return False
    return bool(os.environ.get("DISPLAY"))


def _start_preview(
    env_url: str,
    output_dir: Path,
    owned_daemons: dict[str, ProcessDaemon],
) -> ProcessDaemon | None:
    """Start the preview as an owned side process; a failure never aborts the run."""
    command = [
        sys.executable,
        "-m",
        "robots.so101.preview",
        "--env",
        env_url,
        "--mask-dir",
        str(Path(output_dir) / "policy_mask"),
    ]
    daemon = ProcessDaemon(
        name="so101_preview",
        cmd=command,
        log_path=str(Path(output_dir) / "so101_preview.log"),
    )
    try:
        daemon.start()
    except Exception as exc:  # noqa: BLE001 - the run is still usable without a window
        logger.warning("SO-101 preview failed to start: %s", exc)
        return None
    owned_daemons["preview"] = daemon
    return daemon
