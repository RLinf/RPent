# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""YAM robot extension runner hooks."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from robots.yam.contracts import (
    MODEL_SPEC,
    env_runtime_contract,
    vla_runtime_contract,
)
from robots.yam.evaluation import finalize_run
from robots.yam.prompt_bundle import code_system_prompt, system_prompt, user_prompt
from robots.yam.tasks import TASK_INSTRUCTIONS, resolve_task_language
from rpent.components.models.backends import add_am_args, select_optional_am
from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.spec import DashboardSpec
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import select_runtime_components, try_wait_server
from rpent.utils.config import get_memory_dir, get_repo_root
from rpent.utils.rpc import make_rpc_client

if TYPE_CHECKING:
    from rpent.utils.daemon import ProcessDaemon


YAM_DASHBOARD_SPEC: DashboardSpec = {
    "external_env": True,
    "operator_commands": {
        **{
            command: "Use the operator terminal: python -m robots.yam.operator_control "
            f"--robot-config <site.yaml> --endpoint <env> --command {command} "
            "--episode-id <current-id> --note <evidence>"
            for command in ("/done", "/success", "/failure", "/abort")
        },
        "/continue": None,
    },
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task_id> <seed>",
        "fields": (
            {
                "name": "task_id",
                "kind": "integer",
                "minimum": 0,
                "choices": tuple(str(key) for key in TASK_INSTRUCTIONS),
            },
            {"name": "seed", "kind": "integer", "minimum": 0},
        ),
        "display": "YAM task {task_id} / seed {seed}",
        "output_slug": "yam_t{task_id}_s{seed}",
    },
    "runtime_components": (
        {"name": "env", "label": "ENV", "scope": "unique"},
        {"name": "vla", "label": "VLA", "scope": "shared", "role": "action_model"},
    ),
    "primitives": (
        "status",
        "pi05_act",
        "move_to",
        "rotate_wrist",
        "set_gripper",
        "release",
    ),
}


def get_robot_spec() -> RobotSpec:
    return RobotSpec(
        name="yam",
        resolve_dashboard=lambda args: YAM_DASHBOARD_SPEC,
        supports_exploration=True,
        supports_no_am=True,
        is_real_robot=True,
        finalize_run=finalize_run,
        prompts=PromptBundle(
            system=system_prompt, user=user_prompt, code_system=code_system_prompt
        ),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 0,
    state_output_dir: Path | str | None = None,
):
    from robots.yam.toolkit import YamToolkit

    explore = mode == "exploration"
    memory = None
    if config.use_memory:
        memory = MemoryManager(
            root=config.prompt_vars.get("memory_dir") or get_memory_dir("yam"),
            memory_access="inbox_write" if explore else "read_only",
            inbox_cell_tag=config.recipe_tag if explore else None,
        )
    if config.prompt_vars["task_id"] == 0:
        runtime_kwargs = {
            key: value for key, value in runtime_kwargs.items() if key != "model"
        }
    runtime_kwargs = runtime_kwargs.copy()
    sam3_client = runtime_kwargs.pop("sam3_client", None)
    molmo_client = runtime_kwargs.pop("molmo_client", None)
    observer = runtime_kwargs.pop("observer", None)
    return YamToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
        run_output_dir=config.output_dir,
        operator_config_path=config.prompt_vars.get("operator_config_path"),
        sam3_client=sam3_client,
        molmo_client=molmo_client,
        observer=observer,
        dashboard_language=config.prompt_vars.get("dashboard_language", "en"),
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.set_defaults(memory_profile="local")
    _add_runtime_args(parser, required=not use_dashboard)
    parser.add_argument("--explore-attempts-per-session", type=int, default=5)
    parser.add_argument("--explore-sessions", type=int, default=1)
    parser.add_argument(
        "--auto-merge-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
    )


def _add_runtime_args(parser: argparse.ArgumentParser, *, required: bool) -> None:
    parser.add_argument(
        "--robot-config",
        help="Local YAM site YAML for Dashboard operator receipts",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        choices=tuple(TASK_INSTRUCTIONS),
        required=required,
        default=None,
    )
    parser.add_argument(
        "--sam3-endpoint",
        default=None,
        help="Optional SAM3 RPC service endpoint URL.",
    )
    parser.add_argument(
        "--molmo-endpoint",
        default=None,
        help="Optional Molmo RPC service endpoint URL.",
    )
    parser.add_argument("--task-language", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=1000)
    parser.add_argument(
        "--env-endpoint",
        required=required,
        help="YAM env_server endpoint. Use socket://host:port for pickle TCP.",
    )
    add_am_args(parser, platform="yam")
    parser.add_argument(
        "--without-vla",
        action="store_true",
        help="Run primitives-only wiring without starting or connecting a VLA server.",
    )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    am = select_optional_am(args, "yam")
    if args.task_id is None:
        raise ValueError("--task-id is required")
    instruction = resolve_task_language(args.task_id, args.task_language)
    robot_config = getattr(args, "robot_config", None)
    if robot_config is not None:
        from robots.yam.runtime_config import load_mapping

        load_mapping(robot_config)
    explore = bool(getattr(args, "explore", False))
    memory_profile = getattr(args, "memory_profile", None) or "local"
    args.memory_profile = memory_profile
    memory_dir_arg = getattr(args, "memory_dir", None)
    memory_dir = (
        Path(memory_dir_arg).expanduser().resolve()
        if memory_dir_arg
        else get_memory_dir("yam")
    )
    output_dir = getattr(args, "output_dir", None)
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S.%f")
        output_dir = (
            get_repo_root() / "logs" / f"{timestamp}_yam_t{args.task_id}_s{args.seed}"
        )
    recipe_tag = f"yam_t{args.task_id}_s{args.seed}_{uuid4().hex[:12]}"
    if getattr(args, "dashboard", False) and args.task_language is not None:
        raise ValueError(
            "Dashboard instructions are selected by task_id; omit --task-language"
        )
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=Path(output_dir),
        prompt_vars={
            "operator_config_path": robot_config,
            "dashboard_language": getattr(args, "dashboard_language", "en"),
            "recipe_tag": recipe_tag,
            "task_id": args.task_id,
            "seed": args.seed,
            "instruction": instruction,
            "mode": "explore" if explore else "eval",
            "vla_enabled": bool(
                args.task_id != 0 and am and am.endpoint and not args.without_vla
            ),
            "memory_profile": memory_profile,
            "memory_dir": str(memory_dir),
            "memory_inbox": str(memory_dir / "_internal" / "inbox" / recipe_tag),
            "session_number": 1,
            "session_max": max(1, int(getattr(args, "explore_sessions", 1) or 1)),
        },
        task_desc={
            "env": "yam",
            "task_id": args.task_id,
            "requested_seed": args.seed,
            "instruction": instruction,
            "policy_name": MODEL_SPEC.policy_name if am is not None else None,
            "action_layout": MODEL_SPEC.action_layout if am is not None else None,
            "camera_order": list(MODEL_SPEC.camera_order),
        },
    )


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list["ProcessDaemon"], dict[str, Any]]:
    am = select_optional_am(args, "yam")
    del output_dir
    if components is None and not args.am_endpoint:
        components = {"env"}
    selected = {
        component["name"]
        for component in select_runtime_components(
            args, YAM_DASHBOARD_SPEC["runtime_components"], components
        )
    }
    if getattr(args, "without_vla", False) or args.task_id == 0:
        selected = set(selected) - {"vla"}
    if "env" in selected and not args.env_endpoint:
        raise ValueError(
            "--env-endpoint is required for YAM; start env_server on the control machine first"
        )
    if "vla" in selected and not args.am_endpoint:
        raise ValueError("--am-endpoint or --without-vla is required for YAM")

    owned_daemons: dict[str, ProcessDaemon] = {}
    primitives_kwargs: dict[str, Any] = {}
    if "env" in selected:
        env_rpc = make_rpc_client(args.env_endpoint)
        primitives_kwargs.update(
            try_wait_server(
                owned_daemons,
                dashboard_events,
                "env",
                env_rpc,
                None,
                5.0 if getattr(args, "dashboard", False) else 300.0,
                post_fn=lambda: _build_env_runtime_kwargs(args, env_rpc),
            )
        )
    if "vla" in selected:
        assert am is not None
        vla_rpc = make_rpc_client(am.endpoint)
        primitives_kwargs.update(
            try_wait_server(
                owned_daemons,
                dashboard_events,
                "vla",
                vla_rpc,
                None,
                300.0,
                post_fn=lambda: _build_vla_runtime_kwargs(vla_rpc),
            )
        )
    sam3_endpoint = getattr(args, "sam3_endpoint", None)
    if sam3_endpoint:
        from components.models.sam3.client import Sam3Client

        sam3_rpc = make_rpc_client(sam3_endpoint)
        primitives_kwargs["sam3_client"] = Sam3Client(sam3_rpc)
    molmo_endpoint = getattr(args, "molmo_endpoint", None)
    if molmo_endpoint:
        from components.models.molmo.client import MolmoClient

        molmo_rpc = make_rpc_client(molmo_endpoint)
        primitives_kwargs["molmo_client"] = MolmoClient(molmo_rpc)
    observer_url = getattr(args, "observer_base_url", None)
    observer_model = getattr(args, "observer_model", None)
    if observer_url:
        from robots.yam.tasks import ObserverEndpointConfig

        primitives_kwargs["observer"] = ObserverEndpointConfig(
            url=observer_url,
            model_id=observer_model,
            api_key=getattr(args, "observer_api_key", None),
        )
    return list(owned_daemons.values()), primitives_kwargs


def _build_env_runtime_kwargs(args: argparse.Namespace, env_rpc: Any) -> dict[str, Any]:
    from robots.yam.env_client import YamEnvClient

    if getattr(args, "dashboard", False):
        if env_rpc.call("env.is_started", timeout_s=5) is not True:
            raise RuntimeError(
                "YAM is not started. In the operator terminal, use the selected "
                "site config and operator_control --event status to initialize "
                "hardware, then reset_pose and ready before submitting a task."
            )
        language = env_rpc.call("env.get_task_language", timeout_s=5)
        if language != TASK_INSTRUCTIONS[args.task_id]:
            raise ValueError(
                f"YAM task language mismatch. Stop the current run, remove held "
                f"objects, home/shutdown, then start env_server with "
                f"the site config for {args.task_id!r}."
            )

    return {
        "env": YamEnvClient(
            env_rpc,
            expected_meta=env_runtime_contract(
                task_id=args.task_id,
                seed=int(args.seed),
                max_episode_steps=int(args.max_episode_steps),
            ),
        ),
    }


def _build_vla_runtime_kwargs(vla_rpc: Any) -> dict[str, Any]:
    from components.models.openpi.client import Pi05VLAClient

    expected_meta = vla_runtime_contract()
    model = Pi05VLAClient(vla_rpc, embodiment="yam")
    if model.model_meta != expected_meta:
        raise RuntimeError(
            "YAM VLA metadata mismatch: "
            f"expected={expected_meta!r} actual={model.model_meta!r}. "
            "Connect to the Pi0.5 YAM qpos14 VLA server."
        )
    return {"model": model}
