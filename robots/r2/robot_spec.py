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

"""Robbyant R2 Rubik's Cube extension — RobotSpec, toolkit factory, and runtime hooks."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.r2.contracts import (
    R2_POSE_SOURCES,
    R2_TASKS,
    env_runtime_contract,
    resolve_r2_task,
)
from robots.r2.evaluation import finalize_run
from robots.r2.prompt_bundle import code_system_prompt, system_prompt, user_prompt
from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.spec import DashboardSpec
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import (
    select_runtime_components,
    try_spawn_server,
    try_wait_server,
)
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


R2_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task> <scramble_steps> <seed>",
        "fields": (
            {
                "name": "task",
                "kind": "string",
                "choices": tuple(R2_TASKS),
            },
            {
                "name": "scramble_steps",
                "kind": "integer",
                "minimum": 0,
            },
            {
                "name": "seed",
                "kind": "integer",
                "minimum": 0,
            },
        ),
        "display": "R2 {task} / scramble {scramble_steps} / seed {seed}",
        "output_slug": "r2_{task}_k{scramble_steps}_s{seed}",
    },
    "runtime_components": ({"name": "env", "label": "R2 ENV", "scope": "unique"},),
    "primitives": (
        "observe",
        "diagnose_robot",
        "recover_robot",
        "move_to_start",
        "handoff_cube",
        "pickup_cube",
        "recenter_cube",
        "normalize_posture",
        "compile_moves",
        "apply_moves",
        "twist_top",
        "twist_side",
        "switch_holder",
        "reorient_y",
    ),
}


def get_robot_spec() -> RobotSpec:
    """Return the R2 Rubik's Cube identity, prompts, runtime hooks, and Dashboard spec."""
    return RobotSpec(
        name="r2",
        prompts=PromptBundle(
            system=system_prompt,
            user=user_prompt,
            code_system=code_system_prompt,
        ),
        add_cli_args=_add_cli_args,
        validate_args=_validate_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        resolve_dashboard=lambda _args: R2_DASHBOARD_SPEC,
        finalize_run=finalize_run,
        is_real_robot=True,
        supports_exploration=True,
        supports_no_am=True,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
) -> Any:
    """Construct :class:`~robots.r2.toolkit.R2Toolkit` for one R2 run."""
    from robots.r2.toolkit import R2Toolkit

    explore = mode == "exploration"
    memory = None
    if config.use_memory:
        memory = MemoryManager(
            root=config.prompt_vars.get("memory_dir") or get_memory_dir("r2"),
            memory_access="inbox_write" if explore else "read_only",
            inbox_cell_tag=config.recipe_tag if explore else None,
        )
    return R2Toolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
        run_output_dir=config.output_dir,
        no_prompt=bool(config.task_desc.get("no_prompt", False)),
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.set_defaults(memory_profile="local")
    add_cuda_device_arg(parser)
    parser.add_argument(
        "--env-cuda-device",
        default=None,
        help="GPU ordinal(s) for the local R2 FoundationPose env server; may share GPUs with other services. Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--task",
        choices=tuple(R2_TASKS),
        default=None if use_dashboard else "solve_held",
        help="R2 Rubik's Cube workflow task (default: solve_held).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scramble-steps",
        type=int,
        default=4,
        help="Number of random Singmaster scramble turns when --scramble-moves is unset (default: 4).",
    )
    parser.add_argument(
        "--scramble-moves",
        default=None,
        help="Explicit space-separated Singmaster scramble sequence (e.g. \"R U R' U'\").",
    )
    parser.add_argument(
        "--no-scramble",
        action="store_true",
        help="Track the scramble symbolically without physically executing scramble moves on R2.",
    )
    parser.add_argument(
        "--pose-source",
        choices=R2_POSE_SOURCES,
        default="foundationpose",
        help="6D cube localization source: foundationpose (3-camera RGB-D) or encoder (arm FK).",
    )
    parser.add_argument(
        "--holder",
        choices=("left", "right"),
        default="left",
        help="Initial holding gripper (default: left).",
    )
    parser.add_argument(
        "--already-holding",
        action="store_true",
        help="Assume the cube is already held in the gripper on startup.",
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Skip interactive Enter confirmation before closing the holding gripper during operator handoff.",
    )
    parser.add_argument(
        "--unlock",
        action="store_true",
        help="Run pre-connect R2 drive power-on, fault clear, and 21-axis EtherCAT unlock.",
    )
    parser.add_argument("--urdf", default=None, help="Optional local R2 URDF override.")
    parser.add_argument(
        "--foundationpose-dir",
        default=None,
        help="Path to NVlabs/FoundationPose checkout (defaults to FOUNDATIONPOSE_DIR).",
    )
    parser.add_argument("--table-height", type=float, default=0.90)
    parser.add_argument("--lingbot-depth", action="store_true")
    parser.add_argument("--lingbot-depth-cameras", default="head_camera")
    parser.add_argument("--no-fast-vision-skip", action="store_true")
    parser.add_argument("--skip-neck-align", action="store_true")
    parser.add_argument("--speed-scale", type=float, default=1.0)
    parser.add_argument("--hold-opening", type=float, default=0.0)
    parser.add_argument("--pad-depth", type=float, default=0.073)
    parser.add_argument("--verify-grip", action="store_true")
    parser.add_argument("--no-stream-arcs", action="store_true")
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Run an offline kinematic R2 cube server without physical hardware or ROS 2.",
    )
    parser.add_argument(
        "--env-endpoint",
        default=None,
        help="Attach to an existing robots.r2.env_server ([http|socket]://host:port).",
    )
    parser.add_argument(
        "--env-python",
        default=None,
        help="Python interpreter for spawning a local R2 env_server (defaults to ROS 2 Humble Python on R2 hosts or sys.executable).",
    )
    parser.add_argument(
        "--explore-attempts-per-session",
        type=int,
        default=3,
        help="Exploration attempts per planner session (default: 3).",
    )
    parser.add_argument(
        "--explore-sessions",
        type=int,
        default=1,
        help="Independent planner sessions per exploration run (default: 1).",
    )
    parser.add_argument(
        "--auto-merge-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
    )


def _validate_args(args: argparse.Namespace) -> None:
    if args.scramble_steps is not None and int(args.scramble_steps) < 0:
        raise ValueError(
            f"--scramble-steps must be non-negative, got {args.scramble_steps!r}."
        )
    if float(args.speed_scale) <= 0.0:
        raise ValueError(f"--speed-scale must be positive, got {args.speed_scale!r}.")
    if not 0.0 <= float(args.hold_opening) <= 1.0:
        raise ValueError(
            f"--hold-opening must be in [0, 1], got {args.hold_opening!r}."
        )
    if args.scramble_moves:
        from robots.r2.cube_state import parse_moves

        parse_moves(args.scramble_moves)


def _parse_config(args: argparse.Namespace) -> RunConfig:
    if not args.task:
        raise ValueError("--task is required for R2.")
    _validate_args(args)
    task_spec = resolve_r2_task(args.task)
    explore = bool(args.explore)
    memory_profile = args.memory_profile or "local"
    args.memory_profile = memory_profile
    memory_dir = (
        Path(args.memory_dir).expanduser().resolve()
        if args.memory_dir
        else get_memory_dir("r2")
    )
    scramble_steps = int(args.scramble_steps)
    seed = int(args.seed)
    recipe_tag = f"r2_{task_spec.name}_k{scramble_steps}_s{seed}"
    timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
    output_dir = Path(
        args.output_dir or get_repo_root() / "logs" / f"{timestamp}_{recipe_tag}"
    )
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=output_dir,
        prompt_vars={
            "task": task_spec.name,
            "instruction": task_spec.instruction,
            "recipe_tag": recipe_tag,
            "seed": seed,
            "scramble_steps": scramble_steps,
            "pose_source": "dummy" if args.dummy else args.pose_source,
            "mode": "explore" if explore else "eval",
            "memory_profile": memory_profile,
            "memory_dir": str(memory_dir),
            "memory_inbox": str(memory_dir / "_internal" / "inbox" / recipe_tag),
            "session_number": 1,
            "session_max": max(1, int(args.explore_sessions)) if explore else 1,
        },
        task_desc={
            "env": "r2",
            "task": task_spec.name,
            "seed": seed,
            "scramble_steps": scramble_steps,
            "scramble_moves": args.scramble_moves,
            "no_scramble": bool(args.no_scramble),
            "no_prompt": bool(getattr(args, "no_prompt", False)),
            "pose_source": args.pose_source,
            "dummy": bool(args.dummy),
        },
    )


def _env_server_command(
    args: argparse.Namespace, *, host: str, port: int
) -> tuple[list[str], dict[str, str]]:
    server_args = [
        "--transport",
        "http",
        "--host",
        host,
        "--port",
        str(port),
        "--task",
        str(args.task),
        "--seed",
        str(args.seed),
        "--scramble-steps",
        str(args.scramble_steps),
        "--pose-source",
        str(args.pose_source),
        "--holder",
        str(args.holder),
        "--table-height",
        str(args.table_height),
        "--speed-scale",
        str(args.speed_scale),
        "--hold-opening",
        str(args.hold_opening),
        "--pad-depth",
        str(args.pad_depth),
        "--lingbot-depth-cameras",
        str(args.lingbot_depth_cameras),
        "--parent-watch",
    ]
    if args.scramble_moves:
        server_args.extend(["--scramble-moves", str(args.scramble_moves)])
    for flag, attr in (
        ("--no-scramble", "no_scramble"),
        ("--already-holding", "already_holding"),
        ("--unlock", "unlock"),
        ("--lingbot-depth", "lingbot_depth"),
        ("--no-fast-vision-skip", "no_fast_vision_skip"),
        ("--skip-neck-align", "skip_neck_align"),
        ("--verify-grip", "verify_grip"),
        ("--no-stream-arcs", "no_stream_arcs"),
        ("--dummy", "dummy"),
    ):
        if getattr(args, attr, False):
            server_args.append(flag)
    if args.urdf:
        server_args.extend(["--urdf", str(args.urdf)])
    if args.foundationpose_dir:
        server_args.extend(["--foundationpose-dir", str(args.foundationpose_dir)])

    env_overrides: dict[str, str] = {}
    cuda_dev = resolve_cuda_device(args, "env")
    if cuda_dev is not None:
        env_overrides["CUDA_VISIBLE_DEVICES"] = str(cuda_dev)
    if args.env_python:
        env_overrides["PYTHON_BIN"] = str(args.env_python)
    elif sys.version_info[:2] == (3, 10):
        env_overrides["PYTHON_BIN"] = sys.executable

    launcher = get_repo_root() / "robots" / "r2" / "run_r2_env_server.sh"
    use_ros_launcher = (
        not args.dummy
        and launcher.is_file()
        and (
            os.path.isfile("/opt/ros/humble/setup.bash")
            or os.path.isfile("/opt/robby/r-types/setup.bash")
        )
    )
    if use_ros_launcher:
        return ["bash", str(launcher), *server_args], env_overrides

    python_exe = str(args.env_python or sys.executable)
    return [python_exe, "-m", "robots.r2.env_server", *server_args], env_overrides


def _spawn_env_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)
    host, port = "127.0.0.1", pick_free_port()
    cmd, env_overrides = _env_server_command(args, host=host, port=port)
    daemon = ProcessDaemon(
        name="r2_env_server",
        cmd=cmd,
        cwd=str(get_repo_root()),
        env_overrides=env_overrides or None,
        log_path=str(output_dir / "r2_env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _connect_env_client(args: argparse.Namespace, rpc: RpcClient) -> dict[str, Any]:
    from robots.r2.env_client import R2EnvClient

    expected = env_runtime_contract(
        task=str(args.task),
        seed=int(args.seed),
        scramble_steps=int(args.scramble_steps),
        pose_source=str(args.pose_source),
        dummy=bool(args.dummy),
    )
    return {"env": R2EnvClient(rpc, expected_meta=expected, reset_on_connect=False)}


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    selected = {
        component["name"]
        for component in select_runtime_components(
            args, R2_DASHBOARD_SPEC["runtime_components"], components
        )
    }
    owned_daemons: dict[str, ProcessDaemon] = {}
    runtime_kwargs: dict[str, Any] = {}
    if "env" in selected:
        if not args.task:
            raise ValueError("--task is required when starting R2 env runtime.")
        daemon, rpc = try_spawn_server(
            owned_daemons,
            dashboard_events,
            "env",
            lambda: _spawn_env_server(args, output_dir),
        )
        timeout_s = 30.0 if args.dummy else 240.0
        env_kwargs = try_wait_server(
            owned_daemons,
            dashboard_events,
            "env",
            rpc,
            daemon,
            timeout_s,
            post_fn=partial(_connect_env_client, args, rpc),
        )
        runtime_kwargs.update(env_kwargs)
    return list(owned_daemons.values()), runtime_kwargs
