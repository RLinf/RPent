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

"""BEHAVIOR registration and runtime hooks."""

from __future__ import annotations

import sys
from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.behavior.prompt_bundle import system_prompt, user_prompt
from rpent.components.models.backends import add_am_args, select_am
from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.memory import MemoryManager
from rpent.memory.source import prepare_explicit_source
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import try_spawn_server, try_wait_server
from rpent.utils.config import (
    add_cuda_device_arg,
    get_memory_dir,
    get_repo_root,
    get_rlinf_repo_path,
)
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import RpcClient, make_rpc_client

if TYPE_CHECKING:
    from robots.behavior.toolkit import BehaviorToolkit


_DASHBOARD_TASKS = {
    "radio": "turning_on_radio",
    "popcorn": "make_microwave_popcorn",
    "trash": "picking_up_trash",
}

BEHAVIOR_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task> <instance_id>",
        "fields": (
            {"name": "task", "choices": tuple(_DASHBOARD_TASKS)},
            {"name": "instance_id", "kind": "integer", "minimum": 0},
        ),
        "display": "{task} / instance {instance_id}",
        "output_slug": "{task}_i{instance_id}",
    },
    "runtime_components": (
        {"name": "env", "label": "ENV", "scope": "unique"},
        {"name": "vla", "label": "VLA", "scope": "shared", "role": "action_model"},
    ),
    "primitives": ("view_env_state", "navigate_to", "move_to", "vla_act"),
}


def get_robot_spec() -> RobotSpec:
    """Expose BEHAVIOR through the shared RPent runner."""
    return RobotSpec(
        name="behavior",
        prompts=PromptBundle(system_prompt, user_prompt, code_system=system_prompt),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        prepare_memory=_prepare_memory,
        init_runtime=_init_runtime,
        resolve_dashboard=_resolve_dashboard,
        validate_args=_validate_args,
        finalize_run=finalize_run,
    )


def _resolve_dashboard(args: Namespace) -> DashboardSpec:
    primitives = list(BEHAVIOR_DASHBOARD_SPEC["primitives"])
    if args.disable_move_to:
        primitives.remove("move_to")
    if not args.enable_navigate_to:
        primitives.remove("navigate_to")
    return {**BEHAVIOR_DASHBOARD_SPEC, "primitives": tuple(primitives)}


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
) -> BehaviorToolkit:
    """Create the BEHAVIOR toolkit for one planner run."""
    from robots.behavior.toolkit import BehaviorToolkit

    return BehaviorToolkit(
        **runtime_kwargs,
        enable_move_to=config.prompt_vars.get("enable_move_to", True),
        enable_navigate_to=config.prompt_vars.get("enable_navigate_to", False),
        output_dir=config.output_dir,
        dashboard_events=dashboard_events,
        memory=MemoryManager(root=config.prompt_vars["memory_dir"])
        if config.use_memory
        else None,
    )


def _add_cli_args(parser: ArgumentParser, use_dashboard: bool) -> None:
    if use_dashboard:
        parser.set_defaults(env_config=None)
        parser.add_argument(
            "--env-config-dir",
            type=Path,
            default=Path("."),
            help="Directory with BEHAVIOR task YAMLs named after the RLinf activities.",
        )
    else:
        parser.add_argument(
            "--env-config",
            type=Path,
            default=get_rlinf_repo_path()
            / "evaluations/behavior/behavior_openpi_pi05_eval_2026.yaml",
            help="Override RLinf's default BEHAVIOR 2026 evaluation YAML.",
        )
        parser.add_argument(
            "--instance-id", type=int, help="Cached instance to reset to."
        )
    parser.add_argument(
        "--sim-python", type=Path, default=Path(sys.executable), help="Env interpreter."
    )
    parser.add_argument("--env-endpoint", help="Connect to a running BEHAVIOR Env RPC.")
    parser.add_argument("--env-slot", type=int, default=0, help="Shared Env RPC slot.")
    parser.add_argument(
        "--disable-move-to", action="store_true", help="Hide move_to from the planner."
    )
    parser.add_argument(
        "--enable-navigate-to", action="store_true", help="Enable base waypoints."
    )
    add_cuda_device_arg(parser)
    add_am_args(parser, platform="behavior")


def _validate_args(args: Namespace) -> None:
    am = select_am(args, "behavior")
    if not am.endpoint and not am.checkpoint:
        raise ValueError("Pi0.5 requires --am-checkpoint or PI05_CHECKPOINT_PATH")


def _env_config_path(args: Namespace) -> Path:
    path = args.env_config
    if path is None:
        path = args.env_config_dir / f"{_DASHBOARD_TASKS[args.task]}.yaml"
    return path.expanduser().resolve()


def _parse_config(args: Namespace) -> RunConfig:
    from components.sim.behavior.env_server import build_config

    cfg = build_config(
        _env_config_path(args),
        instance_id=args.instance_id,
        single_env=not args.env_endpoint,
    )
    if not 0 <= args.env_slot < cfg.total_num_envs:
        raise ValueError("--env-slot must index an environment in the RLinf YAML.")
    if cfg.total_num_envs > 1 and not args.env_endpoint:
        raise ValueError("Shared BEHAVIOR evaluation requires --env-endpoint.")
    task = cfg.omni_config.task
    if args.env_config is None and task.activity_name != _DASHBOARD_TASKS[args.task]:
        raise ValueError(
            f"Expected {_DASHBOARD_TASKS[args.task]!r} for {args.task!r}, "
            f"found {task.activity_name!r} in the task YAML."
        )
    identity = {
        "task": task.activity_name,
        "task_id": int(task.activity_definition_id),
        "instance": (
            args.instance_id
            if args.instance_id is not None
            else task.get("activity_instance_id")
        ),
        "seed": int(cfg.seed),
    }
    recipe_tag = f"{identity['task']}_i{identity['instance']}_s{identity['seed']}"
    output_dir = args.output_dir or (
        get_repo_root()
        / "logs"
        / f"{datetime.now():%Y%m%d-%H%M%S}_behavior_{recipe_tag}"
    )
    memory_dir = args.memory_dir or get_memory_dir("behavior")
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=Path(output_dir),
        prompt_vars={
            **identity,
            "task": identity["task"].replace("_", " "),
            "memory_dir": str(Path(memory_dir).expanduser().resolve()),
            "enable_move_to": not args.disable_move_to,
            "enable_navigate_to": args.enable_navigate_to,
        },
        task_desc=identity,
    )


def _prepare_memory(args: Namespace, config: RunConfig) -> None:
    """Use local notes by default and fetch only an explicitly selected corpus."""
    if args.memory_repo is not None:
        args.memory_dir = str(prepare_explicit_source(args.memory_repo, "behavior"))
        config.prompt_vars["memory_dir"] = args.memory_dir
    else:
        Path(config.prompt_vars["memory_dir"]).mkdir(parents=True, exist_ok=True)

    notes = Path(config.prompt_vars["memory_dir"]).resolve() / "task-specific"
    note = (notes / f"{config.task_desc['task']}.md").resolve()
    if config.use_memory and note.parent == notes and note.is_file():
        config.prompt_vars["task_memory"] = note.read_text(encoding="utf-8")


def _spawn_env_server(
    args: Namespace, config_path: Path, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    if args.env_endpoint:
        return None, make_rpc_client(args.env_endpoint)
    host = "127.0.0.1"
    port = pick_free_port(host)
    daemon = ProcessDaemon(
        name="behavior_env_server",
        cmd=[
            str(args.sim_python.expanduser().absolute()),
            "-u",
            "-m",
            "components.sim.behavior.env_server",
            "--env-config",
            str(config_path),
            "--single-env",
            *(
                ["--instance-id", str(args.instance_id)]
                if getattr(args, "instance_id", None) is not None
                else []
            ),
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
        ],
        log_path=str(output_dir / "env_server.log"),
        env_overrides={"CUDA_VISIBLE_DEVICES": str(args.cuda_device)}
        if args.cuda_device is not None
        else None,
    )
    daemon.start()
    return daemon, make_rpc_client(f"http://{host}:{port}")


def _spawn_vla_server(
    args: Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    am = select_am(args, "behavior")
    if am.endpoint:
        return None, make_rpc_client(am.endpoint)
    host, port = "127.0.0.1", pick_free_port()
    daemon = am.spawn_worker(
        [
            "-u",
            "-m",
            "components.models.openpi.server",
            "--embodiment",
            "behavior",
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            "--model-path",
            am.checkpoint,
            *am.model_arguments,
        ],
        output_dir,
        name="vla_server",
    )
    return daemon, make_rpc_client(f"http://{host}:{port}")


def _init_runtime(
    args: Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    from components.models.openpi.client import Pi05VLAClient
    from components.sim.behavior.env_server import build_config, env_config_meta
    from robots.behavior.env_client import BehaviorEnvClient

    starters = {
        "vla": lambda: _spawn_vla_server(args, output_dir),
        "env": lambda: _spawn_env_server(args, _env_config_path(args), output_dir),
    }
    connectors = {
        "vla": lambda rpc: {"model": Pi05VLAClient(rpc, embodiment="behavior")},
        "env": lambda rpc: {
            "env": BehaviorEnvClient(
                rpc,
                expected_meta=env_config_meta(
                    build_config(
                        _env_config_path(args), single_env=not args.env_endpoint
                    )
                ),
                slot=args.env_slot,
                instance_id=args.instance_id,
            )
        },
    }
    selected = set(starters) if components is None else components
    unknown = selected.difference(starters)
    if unknown:
        raise ValueError(f"Unsupported BEHAVIOR runtime components: {unknown}.")
    # A cold OmniGibson startup can exceed 15 minutes.
    timeouts = {"vla": 300.0, "env": 1800.0}
    owned: dict[str, ProcessDaemon] = {}
    pending = {
        name: try_spawn_server(owned, dashboard_events, name, start)
        for name, start in starters.items()
        if name in selected
    }
    runtime_kwargs: dict[str, Any] = {}
    for name, (daemon, rpc) in pending.items():
        runtime_kwargs.update(
            try_wait_server(
                owned,
                dashboard_events,
                name,
                rpc,
                daemon,
                timeouts[name],
                post_fn=lambda: connectors[name](rpc),
            )
        )
    return list(owned.values()), runtime_kwargs


def finalize_run(context: RunFinalizationContext) -> Path:
    """Write the native episode result separately from the planner transcript."""
    metrics = context.environment_metrics
    ended = not metrics.get("execution_unknown") and (
        metrics.get("terminated") or metrics.get("truncated")
    )
    success = context.environment_success if ended else None
    return write_json_atomic(
        context.output_dir / "result.json",
        {
            **context.task_desc,
            **metrics,
            "success": success,
            "environment_result_available": success is not None,
            "agent_error_present": context.agent_error is not None,
            "planner": context.planner,
            "model": context.model,
            "error": context.agent_error,
            "tool_calls": context.stats.get("tool_calls", 0),
        },
    )
