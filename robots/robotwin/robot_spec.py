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

"""RoboTwin robot extension — runtime contracts and runtime hooks."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from components.models.lingbot.contracts import MODEL_SPEC, vla_runtime_contract
from components.sim.robotwin.contracts import (
    ROBOTWIN_TASK_CONFIGS,
    env_runtime_contract,
)
from robots.robotwin.memory import prepare_memory, validate_options
from rpent.components.models.backends import (
    WAM_BACKENDS,
    add_am_args,
    select_am,
    select_optional_am,
    start_wam_service,
)
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.memory import MemoryManager
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import (
    select_runtime_components,
    stop_owned_daemons,
    try_spawn_server,
    try_wait_server,
)
from rpent.utils.config import (
    add_cuda_device_arg,
    get_memory_dir,
    get_repo_root,
    resolve_cuda_device,
)

if TYPE_CHECKING:
    from rpent.utils.daemon import ProcessDaemon

#: Episode-status keys the RoboTwin env client requires in every status mapping.
ROBOTWIN_STATUS_KEYS = (
    "eval_success",
    "take_action_cnt",
    "step_lim",
    "actual_seed",
)

#: Per-call RPC read timeout (seconds) for idempotent env queries.
ROBOTWIN_READ_TIMEOUT_S = 120.0

#: Per-call RPC timeout (seconds) for env calls that mutate episode state.
ROBOTWIN_STATE_CHANGE_TIMEOUT_S = 600.0


FLYWHEEL_CONFIG = {
    "observation_format": "robotwin.observation",
    "layouts": {
        "robotwin.action.ee": {
            "state": {
                "dataset_key": "observation.state",
                "fields": (
                    {"path": ("robot_state", "left_eef_pose"), "shape": (7,)},
                    {
                        "path": ("robot_state", "left_gripper"),
                        "shape": (),
                        "dtype_from": 0,
                    },
                    {"path": ("robot_state", "right_eef_pose"), "shape": (7,)},
                    {
                        "path": ("robot_state", "right_gripper"),
                        "shape": (),
                        "dtype_from": 2,
                    },
                ),
            },
            "action": {
                "dataset_key": "action",
                "fields": ({"path": (), "shape": (16,)},),
            },
        },
        "robotwin.action.qpos": {
            "state": {
                "dataset_key": "observation.state",
                "fields": ({"path": ("robot_state", "qpos_target14"), "shape": (14,)},),
            },
            "action": {
                "dataset_key": "action",
                "fields": ({"path": (), "shape": (14,)},),
            },
        },
    },
    "images": {
        f"observation.images.{name}": {"path": ("observation", camera, "rgb")}
        for name, camera in (
            ("cam_high", "head_camera"),
            ("cam_left_wrist", "left_camera"),
            ("cam_right_wrist", "right_camera"),
        )
    },
    "result_format": "robotwin.step_result",
    "success": {"field": "terminated", "truncated": "truncated"},
    "fps": 20,
}


def _resolve_dashboard(args: argparse.Namespace) -> DashboardSpec:
    """Build the Dashboard configuration for the selected action model."""
    kind = "wam" if getattr(args, "am_backend", None) in WAM_BACKENDS else "vla"
    spec = {
        "task": {
            "command": "/rpent-task",
            "usage": "/rpent-task <task_name> <task_config> <seed>",
            "fields": (
                {"name": "task_name"},
                {
                    "name": "task_config",
                    "choices": ROBOTWIN_TASK_CONFIGS,
                },
                {"name": "seed", "kind": "integer", "minimum": 0},
            ),
            "display": "{task_name} / {task_config} / seed {seed}",
            "output_slug": "{task_name}_{task_config}_s{seed}",
        },
        "runtime_components": (
            {"name": "env", "label": "ENV", "scope": "unique"},
            {
                "name": kind,
                "label": kind.upper(),
                "scope": "shared",
                "role": "action_model",
            },
        ),
        "primitives": (
            "wam_act" if kind == "wam" else "lingbot_act",
            "move_to",
            "rotate_wrist",
            "set_gripper",
            "release",
        ),
    }

    if _lento(args):
        from robots.robotwin.lento.contracts import PRIMITIVES

        spec["runtime_components"] = (
            {"name": "env", "label": "ENV", "scope": "unique"},
            {"name": "molmo", "label": "Molmo", "scope": "shared"},
            *(
                ({"name": "semantic_map", "label": "Map", "scope": "shared"},)
                if args.map
                else ()
            ),
        )
        spec["primitives"] = (*PRIMITIVES, "parallel")
    return spec


def _lento(args: argparse.Namespace) -> bool:
    return getattr(args, "code_api", "default") == "lento"


def _validate_args(args: argparse.Namespace) -> None:
    if not _lento(args):
        validate_options(args)
        return
    from components.tools.lento.runtime import inference_config_from_args

    if args.planner != "stateless" or args.policy_mode != "code":
        raise ValueError(
            "--code-api lento requires --planner stateless --policy-mode code"
        )
    if (
        args.enable_direct_action
        or getattr(args, "explore", False)
        or getattr(args, "code_explanation", False)
    ):
        raise ValueError(
            "--code-api lento does not support --enable-direct-action, --explore or --code-explanation"
        )
    if args.max_episode_steps < 1 or (args.seed is not None and args.seed < 0):
        raise ValueError("expected positive --max-episode-steps and nonnegative --seed")
    cfg = inference_config_from_args(args)
    if not (cfg.ruainfer_url or (cfg.grounder and cfg.grounder.url)):
        raise ValueError("--code-api lento requires --grounder-url or --ruainfer-url")
    named = cfg.named_endpoints.get("perceive")
    if args.map and not (
        cfg.ruainfer_url
        or (cfg.segmenter and cfg.segmenter.url)
        or (named and named.url)
    ):
        raise ValueError(
            "--map requires --segmenter-url, --segmenter-perceive-url or --ruainfer-url"
        )
    if not args.map and named and named.url:
        raise ValueError("--segmenter-perceive-url cannot be combined with --no-map")
    args.no_am = True
    args.code_explanation = False


def _prepare_prompt_vars(
    args: argparse.Namespace, config: RunConfig, runtime_kwargs: dict[str, Any]
) -> dict[str, Any]:
    if not _lento(args):
        return {}
    instruction = runtime_kwargs["env"].get_task_language()
    config.task_desc["instruction"] = instruction
    return {"task_language": instruction}


def _finalize_run(context: RunFinalizationContext) -> Path | None:
    """Publish a native verdict only after a clean Lento stop and cleanup."""
    if context.task_desc.get("code_api") != "lento":
        return None
    from components.tools.lento.runtime import evaluate_stop_eligibility

    eligible, reason, _, stop_info = evaluate_stop_eligibility(context)
    record = dict(context.environment_metrics)
    verdict = record.get("task_status")
    valid = (
        eligible
        and isinstance(verdict, dict)
        and isinstance(verdict.get("task_success"), bool)
        and verdict["task_success"] is context.environment_success
    )
    record.update(
        task_status=verdict if valid else None,
        valid=valid,
        environment_success=context.environment_success if valid else None,
        termination_reason=context.cancelled_reason or reason,
        stop_info=stop_info,
    )
    return write_json_atomic(context.output_dir / "task_status.json", record)


def get_robot_spec() -> RobotSpec:
    from robots.robotwin.lento.prompts import build_robotwin_prompt_bundle

    return RobotSpec(
        name="robotwin",
        prompts=build_robotwin_prompt_bundle(),
        prepare_prompt_vars=_prepare_prompt_vars,
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        resolve_dashboard=_resolve_dashboard,
        flywheel=FLYWHEEL_CONFIG,
        supports_exploration=True,
        supports_no_am=True,
        validate_args=_validate_args,
        prepare_memory=prepare_memory,
        finalize_run=_finalize_run,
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
    """Return the RoboTwin toolkit for the current session."""
    if config.prompt_vars.get("code_api") == "lento":
        from robots.robotwin.lento.surface import LentoRoboTwinToolkit

        return LentoRoboTwinToolkit(
            runtime_kwargs=runtime_kwargs,
            dashboard_events=dashboard_events,
            state_output_dir=state_output_dir or config.output_dir,
            default_arm=config.prompt_vars["default_arm"],
        )

    from robots.robotwin.toolkit import RoboTwinToolkit

    memory = None
    if config.use_memory:
        memory = MemoryManager(
            root=config.prompt_vars.get("memory_dir") or get_memory_dir("robotwin"),
            memory_access="inbox_write" if mode == "exploration" else "read_only",
            inbox_cell_tag=config.recipe_tag if mode == "exploration" else None,
        )
    return RoboTwinToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        enable_direct_action=config.enable_direct_action,
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    add_am_args(parser, platform="robotwin")
    parser.add_argument("--code-api", choices=["default", "lento"], default="default")
    parser.add_argument("--pointing-mode", choices=["molmo"], default="molmo")
    parser.add_argument("--map", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--default-arm", choices=["left", "right"], default="right")
    parser.add_argument(
        "--native-planner-backend", choices=["curobo", "mplib"], default="curobo"
    )
    parser.add_argument(
        "--memory-version",
        default="auto",
        help="HF corpus directory under robotwin/; auto keeps the unversioned corpus.",
    )
    required = not use_dashboard
    parser.add_argument(
        "--enable-direct-action",
        action="store_true",
        help="Expose execute_action for one native environment action alongside existing primitives.",
    )
    parser.add_argument("--task-name", required=required)
    parser.add_argument(
        "--seed",
        type=int,
        required=required,
        help=(
            "Exact RoboTwin scene seed. For the standard demo_randomized "
            "evaluation, use a per-task seed from "
            "components/sim/robotwin/eval/demo_randomized.json."
        ),
    )
    parser.add_argument(
        "--task-config",
        choices=ROBOTWIN_TASK_CONFIGS,
        default="demo_randomized",
        help="Native RoboTwin task YAML.",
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
        default=5,
        help="Attempts per exploration session (default: 5; 0 disables limit).",
    )
    parser.add_argument(
        "--explore-sessions",
        type=int,
        default=3,
        help="Independent planner sessions per exploration run (default: 3).",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=10000,
        help=(
            "Episode action budget for the RPent RoboTwin agent runtime. "
            "Overrides the native per-task eval step limit so long agent "
            "rollouts are not capped at the baseline budget."
        ),
    )
    parser.add_argument(
        "--robotwin-assets-path",
        default=os.environ.get("ROBOTWIN_ASSETS_PATH"),
        help=("Path to the RoboTwin asset snapshot. Defaults to ROBOTWIN_ASSETS_PATH."),
    )
    parser.add_argument("--env-endpoint", default=None)
    parser.add_argument(
        "--env-cuda-device",
        default=None,
        help="CUDA_VISIBLE_DEVICES for the local RoboTwin environment; may share "
        "GPUs with other services. Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )
    add_cuda_device_arg(parser, device_type=str)


def _parse_config(args: argparse.Namespace) -> RunConfig:
    if not args.task_name:
        raise ValueError("--task-name is required")
    am = None if _lento(args) else select_optional_am(args, "robotwin")
    wam = am if am is not None and am.is_wam else None
    if wam is not None and wam.backend != "uniwam":
        if getattr(args, "explore", False) or getattr(args, "planner", None) == "flash":
            raise ValueError("WAM supports evaluation without Flash Mode only")
        if getattr(args, "memory_profile", None) == "hf":
            raise ValueError(
                "WAM requires --memory-profile local; no compatible HF corpus is configured"
            )
        args.memory_profile = "local"
    env_cuda_device, vla_cuda_device = _resolve_cuda_devices(args)
    task_config = getattr(args, "task_config", "demo_randomized")
    recipe_tag = f"robotwin_{args.task_name}_{task_config}_s{args.seed}"
    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = get_repo_root() / "logs" / f"{timestamp}_{recipe_tag}"
    output_dir = Path(output_dir)
    initial_seed = int(args.seed)
    default_memory_dir = get_memory_dir("robotwin")
    if wam is not None and wam.backend != "uniwam":
        default_memory_dir /= wam.backend
    memory_dir = (
        Path(args.memory_dir).expanduser().resolve()
        if args.memory_dir
        else default_memory_dir
    )
    explore = bool(getattr(args, "explore", False))
    memory_profile = getattr(args, "memory_profile", None) or (
        "local" if explore else "hf"
    )
    reference_tag = (
        f"robotwin_{args.task_name}_{task_config}_s0"
        if memory_profile == "local"
        else f"{args.task_name}_s0"
    )
    if wam is not None:
        policy_kind, policy_name, action_layout = "wam", wam.backend, "negotiated"
    elif am is not None:
        policy_kind = "vla"
        policy_name, action_layout = MODEL_SPEC.policy_name, MODEL_SPEC.action_layout
    else:
        policy_kind = policy_name = action_layout = None
    prompt_vars = {
        "policy_kind": policy_kind,
        "policy_backend": am.backend if am else None,
        "task_name": args.task_name,
        "seed": args.seed,
        "task_config": task_config,
        "instruction": "<native task_language from state_00>",
        "memory_dir": str(memory_dir),
        "mode": "explore" if explore else "eval",
        "memory_profile": memory_profile,
        "reference_tag": reference_tag,
        "recipe_tag": recipe_tag,
    }
    if _lento(args):
        prompt_vars.update(
            code_api="lento",
            pointing_mode="molmo",
            default_arm=args.default_arm,
            semantic_map_enabled=args.map,
        )
    if explore:
        prompt_vars.update(
            {
                "memory_inbox": str(memory_dir / "_internal" / "inbox" / recipe_tag),
                "session_number": 1,
                "session_max": max(1, int(getattr(args, "explore_sessions", 3))),
                "explore_attempts_per_session": int(
                    getattr(args, "explore_attempts_per_session", 5)
                ),
            }
        )
    return RunConfig(
        use_memory=not _lento(args),
        enable_direct_action=getattr(args, "enable_direct_action", False),
        recipe_tag=recipe_tag,
        output_dir=output_dir,
        prompt_vars=prompt_vars,
        task_desc={
            "env": "robotwin",
            **({"code_api": "lento"} if _lento(args) else {}),
            "task_name": args.task_name,
            "requested_seed": args.seed,
            "initial_native_seed": initial_seed,
            "seed_mode": "exact",
            "task_config": task_config,
            "instruction": None,
            "policy_name": policy_name,
            "action_layout": action_layout,
            "env_cuda_device": env_cuda_device,
            "vla_cuda_device": vla_cuda_device if am is not None else None,
        },
    )


def _wait_for_tcp(
    host: str,
    port: int,
    daemon: ProcessDaemon | None,
    timeout_s: float = 900.0,
) -> None:
    deadline = time.time() + timeout_s
    last_error = None
    while time.time() < deadline:
        if daemon is not None and daemon.poll() is not None:
            raise RuntimeError(
                f"{daemon.name} exited before listening; inspect its log"
            )
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError as error:
            last_error = error
            time.sleep(0.5)
    raise TimeoutError(f"LingBot server not ready: {last_error}")


def _parse_vla_endpoint(endpoint: str) -> tuple[str, int]:
    value = endpoint.split("://", 1)[-1]
    host, separator, port_text = value.rpartition(":")
    if not separator or not host or not port_text:
        raise ValueError("--am-endpoint must be [ws://]host:port")
    return host, int(port_text)


def _require_directory(path: Path, option: str) -> None:
    if not path.is_dir():
        raise ValueError(f"{option} directory not found: {path}")


def _resolve_env_runtime_path(args: argparse.Namespace) -> Path | None:
    assets_path: Path | None = None
    if args.env_endpoint is None:
        configured_assets = getattr(args, "robotwin_assets_path", None)
        if not configured_assets:
            raise ValueError(
                "--robotwin-assets-path is required when launching the local "
                "env server; set ROBOTWIN_ASSETS_PATH or pass the option explicitly"
            )
        assets_path = Path(configured_assets).expanduser().resolve()
        from robotwin.assets import validate_root

        validate_root(assets_path)
    return assets_path


def _resolve_vla_runtime_path(args: argparse.Namespace) -> Path | None:
    model_path: Path | None = None
    if args.am_endpoint is None:
        configured_model = select_am(args, "robotwin").checkpoint
        if not configured_model:
            raise ValueError(
                "--am-checkpoint is required when launching the local LingBot "
                "server; set LINGBOT_MODEL_PATH or pass the option explicitly"
            )
        model_path = Path(configured_model).expanduser().resolve()
        _validate_local_model_files(model_path)
        _resolve_lingbot_robot_config(args, model_path)
    return model_path


def _validate_local_model_files(model_path: Path) -> None:
    required = [
        model_path / "config.json",
        model_path / "lingbotvla_cli.yaml",
        model_path / MODEL_SPEC.norm_stats,
        model_path / MODEL_SPEC.qwen_base,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise ValueError(f"LingBot model snapshot is incomplete: {missing}")


def _resolve_lingbot_robot_config(
    args: argparse.Namespace,
    model_path: Path,
) -> Path:
    configured = getattr(args, "lingbot_robot_config", None) or os.environ.get(
        "LINGBOT_ROBOT_CONFIG"
    )
    path = (
        Path(configured).expanduser()
        if configured
        else model_path / MODEL_SPEC.robot_config_relpath
    ).resolve()
    if not path.is_file():
        raise ValueError(
            "LingBot robot config not found: "
            f"{path}. Pass --lingbot-robot-config or download the complete "
            "pinned model snapshot."
        )
    return path


def _resolve_cuda_devices(
    args: argparse.Namespace,
) -> tuple[str | None, str | None]:
    env_device = resolve_cuda_device(args, "env")
    vla_device = resolve_cuda_device(args, "am")
    return (
        str(env_device) if env_device is not None else None,
        str(vla_device) if vla_device is not None else None,
    )


def _connect_lento_services(
    args: argparse.Namespace, selected: set[str], dashboard_events: DashboardEventSink
) -> dict[str, Any]:
    from components.models.molmo.client import MolmoClient
    from components.tools.lento.runtime import connect_grounder, connect_role_client

    role_kwargs = {}
    ctx = args.inference_context
    if "molmo" in selected:
        if ctx.grounder is None:
            raise ValueError("expected a grounder for RoboTwin Lento")
        connect_grounder(dashboard_events, ctx.grounder)
        role_kwargs["molmo_client"] = MolmoClient(ctx.grounder, point_mode="surface")
    if "semantic_map" in selected:
        from components.models.fast_perception.client import FastPerceptionClient

        segmenter = ctx.named_segmenter("perceive")
        if segmenter is None:
            raise ValueError("expected a perception segmenter for --map")
        connect_role_client(
            dashboard_events,
            "semantic_map",
            segmenter,
            expected_role="segmenter",
            required_capability="perceive",
        )
        role_kwargs["semantic_map_frontend"] = FastPerceptionClient(segmenter)
    return role_kwargs


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list["ProcessDaemon"], dict[str, Any]]:
    """Initialize every RoboTwin component, or only ``components`` when given."""
    am = None if _lento(args) else select_optional_am(args, "robotwin")
    selected = {
        component["name"]
        for component in select_runtime_components(
            args, _resolve_dashboard(args)["runtime_components"], components
        )
    }

    owned_daemons: dict[str, ProcessDaemon] = {}
    env_pending: tuple[ProcessDaemon | None, Any] | None = None
    vla_pending: tuple[ProcessDaemon | None, tuple[str, int]] | None = None
    wam_pending = None

    runtime_kwargs = (
        _connect_lento_services(args, selected, dashboard_events)
        if _lento(args)
        else {}
    )

    if "env" in selected:
        env_pending = try_spawn_server(
            owned_daemons,
            dashboard_events,
            "env",
            lambda: _spawn_env_server(args, output_dir),
        )

    if "vla" in selected:
        dashboard_events.emit(RuntimeStatusEvent("vla", "starting"))
        try:
            vla_pending = _spawn_vla_server(args, output_dir)
            vla_daemon, _ = vla_pending
            if vla_daemon is not None:
                owned_daemons["vla"] = vla_daemon
        except Exception as exc:
            stop_owned_daemons(owned_daemons, dashboard_events)
            dashboard_events.emit(RuntimeStatusEvent("vla", "failed", error=exc))
            raise RuntimeError(f"[vla] spawn failed: {exc}") from exc

    if "wam" in selected:
        assert am is not None and am.is_wam
        wam_pending = try_spawn_server(
            owned_daemons,
            dashboard_events,
            "wam",
            lambda: start_wam_service(am, output_dir),
        )

    if env_pending is not None:
        env_daemon, env_rpc = env_pending
        env_kwargs = try_wait_server(
            owned_daemons,
            dashboard_events,
            "env",
            env_rpc,
            env_daemon,
            900.0 if env_daemon is not None else 300.0,
            post_fn=lambda: _build_env_runtime_kwargs(args, env_rpc),
        )
        runtime_kwargs.update(env_kwargs)

    if vla_pending is not None:
        vla_daemon, endpoint = vla_pending
        host, port = endpoint
        try:
            _wait_for_tcp(
                host,
                port,
                vla_daemon,
                timeout_s=900.0 if vla_daemon is not None else 300.0,
            )
            vla_kwargs = _build_vla_runtime_kwargs(endpoint)
        except Exception as exc:
            stop_owned_daemons(owned_daemons, dashboard_events)
            dashboard_events.emit(RuntimeStatusEvent("vla", "failed", error=exc))
            raise RuntimeError(f"[vla] wait / client connect failed: {exc}") from exc
        dashboard_events.emit(RuntimeStatusEvent("vla", "ready"))
        runtime_kwargs.update(vla_kwargs)

    if wam_pending is not None:
        daemon, rpc = wam_pending

        def connect_wam():
            from components.sim.robotwin.wam_client import RoboTwinWAMClient

            try:
                client = RoboTwinWAMClient(rpc)
                client.validate_robotwin()
            except Exception:
                rpc.close()
                raise
            return {"model": client, "policy_kind": "wam", "policy_backend": am.backend}

        runtime_kwargs.update(
            try_wait_server(
                owned_daemons,
                dashboard_events,
                "wam",
                rpc,
                daemon,
                900.0 if daemon else 300.0,
                post_fn=connect_wam,
            )
        )

    return list(owned_daemons.values()), runtime_kwargs


def _spawn_env_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple["ProcessDaemon | None", Any]:
    from rpent.utils.daemon import ProcessDaemon, pick_free_port

    env_cuda_device, _ = _resolve_cuda_devices(args)
    resolved_assets = _resolve_env_runtime_path(args)
    assets_path = str(resolved_assets) if resolved_assets else None
    initial_seed = int(args.seed)

    if args.env_endpoint is None:
        if assets_path is None:
            raise ValueError(
                "--robotwin-assets-path is required to launch the env server"
            )
        host, env_port = "127.0.0.1", pick_free_port()
        extra = []
        if _lento(args):
            extra = [
                "--native-planner-backend",
                args.native_planner_backend,
                "--render-device",
                "cuda:0",
            ]
        env_daemon = ProcessDaemon(
            "robotwin_env_server",
            [
                sys.executable,
                str(
                    get_repo_root()
                    / "components"
                    / "sim"
                    / "robotwin"
                    / "env_server.py"
                ),
                "--task-name",
                args.task_name,
                "--task-config",
                args.task_config,
                "--seed",
                str(initial_seed),
                "--max-episode-steps",
                str(args.max_episode_steps),
                "--assets-path",
                assets_path,
                *extra,
                "--transport",
                "http",
                "--host",
                host,
                "--port",
                str(env_port),
                "--parent-watch",
            ],
            env_overrides={
                "ROBOTWIN_ASSETS_PATH": assets_path,
                **(
                    {"CUDA_VISIBLE_DEVICES": env_cuda_device}
                    if env_cuda_device is not None
                    else {}
                ),
            },
            log_path=str(output_dir / "robotwin_env_server.log"),
        )
        from rpent.utils.rpc.http_rpc import HttpRpcClient

        env_rpc = HttpRpcClient(f"http://{host}:{env_port}")
        env_daemon.start()
        return env_daemon, env_rpc
    else:
        from rpent.utils.rpc import make_rpc_client

        return None, make_rpc_client(args.env_endpoint)


def _spawn_vla_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, tuple[str, int]]:
    from rpent.utils.daemon import pick_free_port

    am = select_am(args, "robotwin")
    if am.endpoint is not None:
        return None, _parse_vla_endpoint(am.endpoint)

    model_path = _resolve_vla_runtime_path(args)
    assert model_path is not None
    robot_config = _resolve_lingbot_robot_config(args, model_path)
    host, vla_port = "127.0.0.1", pick_free_port()
    norm_path = model_path / MODEL_SPEC.norm_stats
    qwen_path = model_path / MODEL_SPEC.qwen_base
    daemon = am.spawn_worker(
        [
            str(get_repo_root() / "components" / "models" / "lingbot" / "server.py"),
            "--model-path",
            str(model_path),
            "--use-length",
            str(MODEL_SPEC.use_length),
            "--port",
            str(vla_port),
            "--norm-path",
            str(norm_path),
            "--lingbot-robot-config",
            str(robot_config),
            "--parent-watch",
        ],
        output_dir,
        name="lingbot_vla_server",
        env_overrides={
            "QWEN25_PATH": str(qwen_path),
        },
    )
    return daemon, (host, vla_port)


def _build_env_runtime_kwargs(
    args: argparse.Namespace,
    env_rpc: Any,
) -> dict[str, Any]:
    from robots.robotwin.env_client import RoboTwinEnvClient

    initial_seed = int(args.seed)

    return {
        "env": RoboTwinEnvClient(
            env_rpc,
            expected_meta=env_runtime_contract(
                task_name=args.task_name,
                task_config=args.task_config,
                seed=initial_seed,
                max_episode_steps=int(args.max_episode_steps),
                native_planner_backend=args.native_planner_backend
                if _lento(args)
                else "curobo",
            ),
        ),
        "seed": initial_seed,
        "seed_mode": "exact",
    }


def _build_vla_runtime_kwargs(endpoint: tuple[str, int]) -> dict[str, Any]:
    from components.models.lingbot.client import LingBotVLAClient

    host, port = endpoint
    model = LingBotVLAClient(host=host, port=port)
    model.validate_contract(vla_runtime_contract())
    return {"model": model}
