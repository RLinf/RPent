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

"""MetaWorld factories using common runtime, RPC, memory and result contracts."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from components.sim.metaworld.config import CAMERAS, TASKS, validate
from robots.metaworld.prompt_bundle import (
    code_system_prompt,
    system_prompt,
    user_prompt,
)
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import write_json_atomic
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import try_spawn_server, try_wait_server
from rpent.tools.toolkit import Toolkit
from rpent.utils.config import (
    add_cuda_device_arg,
    get_memory_dir,
    get_repo_root,
    resolve_cuda_device,
)
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.lifecycle import LifecycleScope
from rpent.utils.rpc import make_rpc_client


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool = False) -> None:
    parser.add_argument("--task", choices=TASKS, default="reach-v3")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--camera", choices=CAMERAS, default="corner2")
    parser.add_argument("--env-endpoint", default=None)
    parser.add_argument(
        "--am-endpoint", default=None, help="Compatible external MetaWorld WAM service"
    )
    parser.add_argument("--sim-python", default=sys.executable)
    add_cuda_device_arg(parser)
    parser.add_argument(
        "--env-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local MetaWorld environment; may share GPUs with "
        "other services. Defaults to --cuda-device, then the service default.",
    )
    parser.set_defaults(memory_profile="local")


def _validate(args) -> None:
    validate(args.task, args.seed, args.max_episode_steps, args.camera)
    if args.memory_profile != "local":
        raise ValueError("MetaWorld supports only --memory-profile local")


def _parse_config(args) -> RunConfig:
    validate(args.task, args.seed, args.max_episode_steps, args.camera)
    tag = f"{args.task}_s{args.seed}"
    memory = Path(args.memory_dir or get_memory_dir("metaworld")).expanduser().resolve()
    output = Path(
        args.output_dir
        or get_repo_root() / "runs" / f"metaworld-{tag}-{datetime.now():%Y%m%d-%H%M%S}"
    )
    return RunConfig(
        recipe_tag=tag,
        output_dir=output,
        prompt_vars={
            "instruction": TASKS[args.task],
            "seed": args.seed,
            "max_episode_steps": args.max_episode_steps,
            "memory_dir": str(memory),
        },
        task_desc={
            "task": args.task,
            "seed": args.seed,
            "camera": args.camera,
            "max_episode_steps": args.max_episode_steps,
            "benchmark": "MT1",
        },
    )


def _prepare_memory(args, config) -> None:
    if not config.use_memory:
        return
    if args.memory_profile != "local":
        raise ValueError(
            "MetaWorld currently uses local memory; pass --memory-profile local"
        )
    Path(config.prompt_vars["memory_dir"]).mkdir(parents=True, exist_ok=True)


def _spawn(args, output_dir):
    if args.env_endpoint:
        return None, make_rpc_client(args.env_endpoint)
    host, port = "127.0.0.1", pick_free_port()
    device = resolve_cuda_device(args, "env")
    daemon = ProcessDaemon(
        name="metaworld_env_server",
        cmd=[
            args.sim_python,
            str(get_repo_root() / "components" / "sim" / "metaworld" / "env_server.py"),
            "--task",
            args.task,
            "--seed",
            str(args.seed),
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--camera",
            args.camera,
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            "--video-dir",
            str(output_dir / "videos"),
            *(["--cuda-device", str(device)] if device is not None else []),
        ],
        env_overrides={"MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")},
        cwd=str(get_repo_root()),
        log_path=str(output_dir / "env_server.log"),
    )
    daemon.start()
    try:
        rpc = make_rpc_client(f"http://{host}:{port}")
    except BaseException:
        try:
            daemon.stop()
        except Exception:
            pass
        raise
    return daemon, rpc


def _connect_wam(endpoint: str, dashboard_events) -> Any:
    """Bind the borrowed WAM worker; its owner keeps the service running."""
    from components.sim.metaworld.wam_client import MetaWorldWAMClient

    _, probe = try_spawn_server(
        {}, dashboard_events, "wam", lambda: (None, make_rpc_client(endpoint))
    )
    try:
        return try_wait_server(
            {},
            dashboard_events,
            "wam",
            probe,
            None,
            30,
            post_fn=lambda: MetaWorldWAMClient.connect(endpoint),
        )
    finally:
        probe.close()


def _init_runtime(args, output_dir, dashboard_events, components=None):
    """Bind the external WAM before starting or borrowing the environment."""
    from robots.metaworld.env_client import MetaWorldEnvClient

    available = {"env", "wam"} if args.am_endpoint else {"env"}
    selected = available if components is None else set(components)
    if unknown := selected - available:
        raise ValueError(
            f"expected MetaWorld runtime components in {sorted(available)}, "
            f"got {sorted(unknown)}"
        )
    runtime_kwargs: dict[str, Any] = {}
    daemons: dict[str, ProcessDaemon] = {}
    with LifecycleScope("metaworld.init_runtime") as rollback:
        if "wam" in selected:
            wam_client = _connect_wam(args.am_endpoint, dashboard_events)
            # Register event emission before close() so LIFO closes the client
            # first and still emits "pending" even if close() fails.
            rollback.register(
                "wam.pending",
                lambda: dashboard_events.emit(RuntimeStatusEvent("wam", "pending")),
            )
            rollback.defer(wam_client, name="wam_client", critical=True)
            runtime_kwargs["wam_client"] = wam_client
        if "env" in selected:
            expected = {
                "task": args.task,
                "seed": args.seed,
                "max_episode_steps": args.max_episode_steps,
                "camera": args.camera,
            }
            daemon, rpc = try_spawn_server(
                daemons, dashboard_events, "env", lambda: _spawn(args, output_dir)
            )
            if daemon is not None:

                def _stop_env_daemon() -> None:
                    remaining = daemons.pop("env", None)
                    if remaining is not None:
                        remaining.stop()

                rollback.register("env.daemon.stop", _stop_env_daemon, critical=True)
            if callable(getattr(rpc, "close", None)):
                rollback.defer(rpc, name="env.rpc.close", critical=True)

            def connect() -> MetaWorldEnvClient:
                client = MetaWorldEnvClient(rpc, expected_meta=expected)
                write_json_atomic(
                    output_dir / "environment.json", client.get_runtime_info()
                )
                return client

            runtime_kwargs["env_client"] = try_wait_server(
                daemons,
                dashboard_events,
                "env",
                rpc,
                daemon,
                120,
                post_fn=connect,
            )
        rollback.transfer_to(LifecycleScope("metaworld.init_runtime.handed_off"))
    return list(daemons.values()), runtime_kwargs


def _finalize(context) -> Path:
    return write_json_atomic(
        context.output_dir / "result.json",
        {
            **context.task_desc,
            "success": context.environment_success,
            "environment_result_available": context.environment_success is not None,
            "agent_error_present": context.agent_error is not None,
            "elapsed_s": round(context.elapsed_s, 2),
            "planner": context.planner,
            "model": context.model,
            "reasoning_effort": context.reasoning_effort,
            "max_turns": context.max_turns,
            "planner_timeout_s": context.planner_timeout_s,
            "planner_finish": context.finish_result,
        },
    )


METAWORLD_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task> <seed>",
        "fields": (
            {"name": "task", "choices": tuple(TASKS)},
            {"name": "seed", "kind": "integer", "minimum": 0},
        ),
        "display": "{task} / seed {seed}",
        "output_slug": "{task}_s{seed}",
    },
    "runtime_components": ({"name": "env", "label": "ENV", "scope": "unique"},),
    "primitives": ("move_to", "set_gripper"),
}


def _resolve_dashboard(args) -> DashboardSpec:
    spec = dict(METAWORLD_DASHBOARD_SPEC)
    if args.am_endpoint:
        # Each TaskRun binds its own worker session, released with the TaskRun runtime.
        spec["runtime_components"] = (
            *spec["runtime_components"],
            {"name": "wam", "label": "WAM", "scope": "unique"},
        )
        spec["primitives"] = (*spec["primitives"], "wam_act")
    return spec


def get_robot_spec() -> RobotSpec:
    """Describe the MetaWorld CLI and its env and optional WAM Dashboard runtime."""
    return RobotSpec(
        name="metaworld",
        prompts=PromptBundle(
            system=system_prompt,
            user=user_prompt,
            code_system=code_system_prompt,
        ),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        validate_args=_validate,
        prepare_memory=_prepare_memory,
        finalize_run=_finalize,
        resolve_dashboard=_resolve_dashboard,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
    **kwargs: Any,
) -> Toolkit:
    """Build a composed visual toolkit for one fixed episode."""
    from robots.metaworld.adapter import build_metaworld_toolkit

    if mode != "evaluation":
        raise ValueError("MetaWorld currently supports fixed evaluation episodes only")
    return build_metaworld_toolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=(
            MemoryManager(root=Path(config.prompt_vars["memory_dir"]))
            if config.use_memory
            else None
        ),
        state_output_dir=state_output_dir or config.output_dir,
        in_memory=bool(kwargs.get("in_memory", False)),
        image_delivery=kwargs.get("image_delivery", "all"),
    )
