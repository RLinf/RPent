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

"""RoboDojo robot extension — RobotSpec factory, toolkit factory, runtime hooks."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from contextlib import suppress
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.robodojo.lento.prompts import build_robodojo_prompt_bundle
from rpent.components.models.backends import (
    add_am_args,
    select_am,
    select_optional_am,
)
from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.inference import (
    InferenceConfig,
    InferenceContext,
    build_inference_context,
)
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
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import make_rpc_client
from rpent.utils.rpc.http_rpc import HttpRpcClient

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient


DEFAULT_TASK = "put_bottles_into_dustbin"
DEFAULT_ENV_CFG = "arx_x5"

ROBODOJO_TASK_SUGGESTIONS = (
    "put_bottles_into_dustbin",
    "fill_pen_holder",
    "stack_bowls_random",
)

ROBODOJO_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task> <layout>",
        "fields": (
            {"name": "task", "suggestions": ROBODOJO_TASK_SUGGESTIONS},
            {"name": "layout", "kind": "integer", "minimum": 0},
        ),
        "display": "{task} / layout {layout}",
        "output_slug": "{task}_l{layout}",
    },
    "runtime_components": (
        {"name": "env", "label": "ENV", "scope": "unique"},
        {"name": "sam3", "label": "SAM3", "scope": "shared"},
        {"name": "vla", "label": "VLA", "scope": "shared", "role": "action_model"},
    ),
    "frame_channels": (
        {
            "name": "head",
            "label": "head camera",
            "artifact": "cam_head.png",
        },
        {
            "name": "wrist_left",
            "label": "left wrist camera",
            "artifact": "cam_left_wrist.png",
        },
        {
            "name": "wrist_right",
            "label": "right wrist camera",
            "artifact": "cam_right_wrist.png",
        },
    ),
    "primitives": (
        "view_env_state",
        "back_project",
        "segment",
        "render",
        "sample_world_xyz",
        "query_world_map",
        "move_to",
        "rotate_wrist",
        "set_gripper",
        "release",
        "vpp2_act",
        "awomo05_act",
    ),
}


def _runtime_overrides(args: argparse.Namespace) -> dict[str, str]:
    """Resolve packaged code in the simulator interpreter, preserving overrides."""
    if args.source_root:
        source = Path(args.source_root).expanduser().resolve()
    else:
        source = Path(
            subprocess.check_output(
                [
                    str(Path(args.sim_python).expanduser()),
                    "-c",
                    "from robodojo_runtime import source_root; print(source_root())",
                ],
                text=True,
            ).strip()
        )
    xpolicy = (
        Path(args.xpolicylab_root).expanduser().resolve()
        if args.xpolicylab_root
        else source / "XPolicyLab"
    )
    overrides = {
        "ROBODOJO_SOURCE_ROOT": str(source),
        "ROBODOJO_ROOT": str(source),
        "PYTHONPATH": os.pathsep.join(
            [str(get_repo_root()), str(source), str(xpolicy)]
            + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
        ),
    }
    if os.environ.get("ROBODOJO_ASSETS_ROOT"):
        overrides["ROBODOJO_ASSETS_ROOT"] = os.environ["ROBODOJO_ASSETS_ROOT"]
    return overrides


_FLYWHEEL_JOINT_FIELDS = (
    ("left_arm_joint_state", 6),
    ("right_arm_joint_state", 6),
    ("left_ee_joint_state", 1),
    ("right_ee_joint_state", 1),
)

FLYWHEEL_CONFIG = {
    "observation_format": "robodojo.observation",
    "layouts": {
        "robodojo.action.joint": {
            "state": {
                "dataset_key": "observation.state",
                "raw_dtype": "float32",
                "fields": tuple(
                    {"path": ("state", name), "shape": (size,)}
                    for name, size in _FLYWHEEL_JOINT_FIELDS
                ),
            },
            "action": {
                "dataset_key": "action",
                "raw_dtype": "float32",
                "fields": tuple(
                    {"path": (name,), "shape": (size,)}
                    for name, size in _FLYWHEEL_JOINT_FIELDS
                ),
            },
        },
    },
    "images": {
        f"observation.images.{name}": {"path": ("vision", camera, "color")}
        for name, camera in (
            ("cam_high", "cam_head"),
            ("cam_left_wrist", "cam_left_wrist"),
            ("cam_right_wrist", "cam_right_wrist"),
        )
    },
    "result_format": "robodojo.step_result",
    "success": {"field": "done"},
    "fps": 25,
}


def _lento(args: argparse.Namespace) -> bool:
    return getattr(args, "code_api", "default") == "lento"


def _dashboard(args: argparse.Namespace) -> DashboardSpec:
    if not _lento(args):
        return ROBODOJO_DASHBOARD_SPEC
    from robots.robodojo.lento.prompts import LENTO_PRIMITIVE_NAMES

    return {
        **ROBODOJO_DASHBOARD_SPEC,
        "runtime_components": (
            {"name": "env", "label": "ENV", "scope": "unique"},
            {"name": "molmo", "label": "Molmo", "scope": "shared"},
            *(
                ({"name": "semantic_map", "label": "Map", "scope": "shared"},)
                if args.map
                else ()
            ),
        ),
        "frame_channels": tuple(
            {"name": name, "label": name, "artifact": f"{name}_rgb.png"}
            for name in ("head", "left_wrist", "right_wrist")
        ),
        "primitives": (*LENTO_PRIMITIVE_NAMES, "parallel"),
    }


def _prepare_prompt_vars(
    args: argparse.Namespace, config: RunConfig, runtime_kwargs: dict[str, Any]
) -> dict[str, Any]:
    if not _lento(args):
        return {}
    language = runtime_kwargs["env"].get_task_language()
    config.task_desc["instruction"] = language
    return {"task_language": language}


def get_robot_spec() -> RobotSpec:
    """Return the RoboDojo robot identity, prompt bundle, and runner hooks."""
    return RobotSpec(
        name="robodojo",
        prompts=build_robodojo_prompt_bundle(),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        resolve_dashboard=_dashboard,
        prepare_prompt_vars=_prepare_prompt_vars,
        flywheel=FLYWHEEL_CONFIG,
        validate_args=_validate_args,
        finalize_run=finalize_run,
        supports_exploration=True,
        supports_no_am=True,
    )


def finalize_run(context: RunFinalizationContext) -> Path:
    """Write RoboDojo task identity and environment-authoritative run results."""
    record = {
        "task": context.task_desc["task"],
        "layout": context.task_desc["layout"],
        "seed": context.task_desc.get("seed", 0),
        "mode": context.task_desc.get("mode", "dev"),
        "success": context.environment_success,
        "score": context.environment_metrics.get("score"),
        "score_available": context.environment_metrics.get("score") is not None,
        "environment_result_available": context.environment_success is not None,
        "agent_error_present": context.agent_error is not None,
        "elapsed_s": round(context.elapsed_s, 1),
        "planner": {
            "backend": context.planner,
            "model": context.model,
            "reasoning_effort": context.reasoning_effort,
            "max_turns": context.max_turns,
        },
        "planner_timeout_s": context.planner_timeout_s,
    }
    if context.task_desc.get("code_api") == "lento":
        from components.tools.lento.runtime import evaluate_stop_eligibility

        eligible, reason, _, stop = evaluate_stop_eligibility(
            context, reject_agent_error=False
        )
        metrics = context.environment_metrics
        verdict = metrics.get("sealed_verdict")
        available = bool(
            eligible
            and verdict
            and verdict["episode_id"] == metrics["episode_id"]
            and isinstance(verdict["task_success"], bool)
        )
        score = verdict["score"] if available else None
        record.update(
            code_api="lento",
            stop_info=stop,
            stop_reason=reason,
            success=verdict["task_success"] if available else None,
            score=score,
            score_available=score is not None,
            environment_result_available=available,
            execution_certain=bool(
                stop
                and stop["execution_certain"]
                and not metrics.get("execution_interrupted")
            ),
            environment_metrics=metrics,
        )
    if "score_error" in context.environment_metrics:
        record["score_error"] = context.environment_metrics["score_error"]
    return write_json_atomic(context.output_dir / "result.json", record)


def _validate_args(args: argparse.Namespace) -> None:
    """Reject unsupported replay and changing-scene exploration before startup."""
    if getattr(args, "planner", None) == "flash":
        raise ValueError(
            "RoboDojo legacy Flash replay is unavailable with the new motion tools"
        )
    if getattr(args, "explore", False) and getattr(args, "random", False):
        raise ValueError("exploration requires a fixed seed/layout; omit --random")
    for name in ("seed", "layout", "explore_attempts_per_session"):
        if getattr(args, name, 0) < 0:
            raise ValueError(f"{name} must be nonnegative")

    if _lento(args):
        from components.tools.lento.runtime import inference_config_from_args

        if (
            args.planner != "stateless"
            or args.policy_mode != "code"
            or getattr(args, "explore", False)
        ):
            raise ValueError(
                "RoboDojo Lento requires --planner stateless --policy-mode code without exploration"
            )
        if args.env_cfg_type != DEFAULT_ENV_CFG or args.action_type not in (
            None,
            "joint",
        ):
            raise ValueError("RoboDojo Lento requires arx_x5 joint control")
        if args.max_episode_steps < 1:
            raise ValueError("--max-episode-steps must be positive")
        inf = inference_config_from_args(args)
        if not (inf.ruainfer_url or (inf.grounder and inf.grounder.url)):
            raise ValueError("Molmo requires --ruainfer-url or --grounder-url")
        perceive = inf.named_endpoints.get("perceive")
        if args.map and not (
            inf.ruainfer_url
            or (inf.segmenter and inf.segmenter.url)
            or (perceive and perceive.url)
        ):
            raise ValueError(
                "--map requires a FastPerception endpoint or --ruainfer-url"
            )
        return

    if getattr(args, "no_am", False):
        if args.env_cfg_type != DEFAULT_ENV_CFG:
            raise ValueError(f"--no-am requires {DEFAULT_ENV_CFG} native controls")
        return

    backend = getattr(args, "am_backend", "vpp2")
    action_type = "ee" if backend == "vpp2" else "joint"
    if args.env_cfg_type != "arx_x5" or args.action_type not in (None, action_type):
        raise ValueError(f"{backend} requires arx_x5 with {action_type} actions")


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    attempts_per_session: int = 5,
    state_output_dir: Path | str | None = None,
):
    """Return the RoboDojo toolkit (common tools + RoboDojo primitives)."""
    if config.prompt_vars.get("code_api") == "lento":
        from robots.robodojo.lento.surface import LentoRoboDojoToolkit

        return LentoRoboDojoToolkit(
            runtime_kwargs=runtime_kwargs,
            dashboard_events=dashboard_events,
            default_arm=config.prompt_vars["default_arm"],
            state_output_dir=state_output_dir or config.output_dir,
        )
    from robots.robodojo.toolkit import RoboDojoToolkit

    memory = None
    if config.use_memory:
        memory = MemoryManager(
            root=config.prompt_vars.get("memory_dir") or get_memory_dir("robodojo"),
            memory_access="inbox_write" if mode == "exploration" else "read_only",
            inbox_cell_tag=config.recipe_tag if mode == "exploration" else None,
        )

    if config.prompt_vars.get("mode") == "eval-fair":
        from robots.robodojo.flash.replay import load_plan

        load_plan(memory.root, config.prompt_vars["task"])
    return RoboDojoToolkit(
        primitives_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        eval_fair=config.prompt_vars.get("mode") == "eval-fair",
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    add_cuda_device_arg(parser)
    parser.add_argument("--code-api", choices=("default", "lento"), default="default")
    parser.add_argument("--pointing-mode", choices=("molmo",), default="molmo")
    parser.add_argument("--map", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    required = not use_dashboard
    parser.add_argument(
        "--source-root",
        default=None,
        help="Override the source tree shipped by rlinf-robodojo-runtime",
    )
    parser.add_argument(
        "--xpolicylab-root",
        default=None,
        help="XPolicyLab checkout (default: SOURCE_ROOT/XPolicyLab)",
    )
    parser.add_argument(
        "--sim-python",
        default=sys.executable,
        help="Python executable with Isaac Sim and RoboDojo installed",
    )
    parser.add_argument(
        "--task",
        default=DEFAULT_TASK,
        required=required,
        help="RoboDojo task name, e.g. put_bottles_into_dustbin",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Official layout group (Eval_Layout seed directory)",
    )
    parser.add_argument(
        "--layout",
        type=int,
        default=0,
        help="Layout index within the selected seed group",
    )
    parser.add_argument(
        "--explore-attempts-per-session",
        type=int,
        default=5,
        help="Exploration attempts including the initial episode; 0 disables this limit",
    )
    parser.add_argument("--explore-sessions", type=int, default=3)
    parser.add_argument(
        "--auto-merge-memory", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--env-cfg-type", default=DEFAULT_ENV_CFG, help="RoboDojo env config (arx_x5)"
    )
    parser.add_argument(
        "--action-type",
        choices=["joint", "ee"],
        default=None,
        help="Policy action representation (VPP2: ee; Awomo05: joint); "
        "defaults to the selected model's representation",
    )
    parser.add_argument("--max-episode-steps", type=int, default=700)
    parser.add_argument(
        "--env-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local RoboDojo environment; may share GPUs with "
        "other services. Defaults to --cuda-device, then the service default.",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Sample a fresh random scene per episode (ignores --layout)",
    )
    parser.add_argument(
        "--env-endpoint",
        default=None,
        help="[protocol://]host:port of an existing env_server",
    )
    add_am_args(parser, platform="robodojo")


def _parse_config(args: argparse.Namespace) -> RunConfig:
    am = None if _lento(args) else select_optional_am(args, "robodojo")
    from components.sim.robodojo import tasks as robodojo_tasks

    source_root = getattr(args, "source_root", None)
    err = robodojo_tasks.validate_task(args.task, source_root)
    if err:
        raise ValueError(err)
    eval_fair = getattr(args, "planner", None) == "flash"
    summary = {} if eval_fair else robodojo_tasks.task_summary(args.task, source_root)
    seed = getattr(args, "seed", 0)
    explore = bool(getattr(args, "explore", False))
    recipe_tag = f"{args.task}_s{seed}_l{args.layout}"
    if getattr(args, "random", False):
        recipe_tag = f"{args.task}_random"
    memory_arg = getattr(args, "memory_dir", None)
    memory_dir = (
        Path(memory_arg).expanduser().resolve()
        if memory_arg
        else get_memory_dir("robodojo")
    )
    output_dir = args.output_dir
    if output_dir is None:
        ts = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = get_repo_root() / "logs" / f"{ts}_robodojo_{recipe_tag}"
    extra = (
        {
            "default_arm": args.arm,
            "code_api": "lento",
            "pointing_mode": "molmo",
            "semantic_map_enabled": args.map,
        }
        if _lento(args)
        else {}
    )
    return RunConfig(
        use_memory=not _lento(args),
        recipe_tag=recipe_tag,
        output_dir=Path(output_dir),
        prompt_vars={
            **extra,
            "task": args.task,
            "layout": args.layout,
            "seed": seed,
            "env_cfg_type": args.env_cfg_type,
            "recipe_tag": recipe_tag,
            "reference_tag": f"{args.task}_s0_l0",
            "task_summary": summary,
            "memory_dir": str(memory_dir),
            "vla_backend": am.backend if am else None,
            "mode": "explore" if explore else "eval-fair" if eval_fair else "dev",
            **(
                {
                    "memory_inbox": str(
                        memory_dir / "_internal" / "inbox" / recipe_tag
                    ),
                    "session_number": 1,
                    "session_max": getattr(args, "explore_sessions", 3),
                    "explore_attempts_per_session": getattr(
                        args, "explore_attempts_per_session", 5
                    ),
                }
                if explore
                else {}
            ),
        },
        task_desc={
            **extra,
            "task": args.task,
            "layout": args.layout,
            "seed": seed,
            **({"mode": "eval-fair"} if eval_fair else {}),
        },
    )


def _spawn_env_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple["ProcessDaemon | None", RpcClient]:
    """Spawn (or attach to) the RoboDojo Isaac Sim env_server."""
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)

    sim_python = str(Path(args.sim_python).expanduser())
    if not Path(sim_python).exists():
        raise RuntimeError(
            f"RoboDojo sim env python not found: {sim_python}; configure --sim-python"
        )

    host, port = "127.0.0.1", pick_free_port()
    device = resolve_cuda_device(args, "env")
    overrides = _runtime_overrides(args)
    if device is not None:
        overrides["CUDA_VISIBLE_DEVICES"] = str(device)
    daemon = ProcessDaemon(
        name="robodojo_env_server",
        cmd=[
            sim_python,
            "-u",
            str(get_repo_root() / "components" / "sim" / "robodojo" / "env_server.py"),
            "--task",
            args.task,
            "--layout",
            str(args.layout),
            "--seed",
            str(getattr(args, "seed", 0)),
            "--env-cfg-type",
            args.env_cfg_type,
            "--num-envs",
            "1",
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--host",
            host,
            "--port",
            str(port),
            "--video-dir",
            str(Path(output_dir) / "videos"),
            "--save-dir",
            str(output_dir),
            "--headless",
            "--enable_cameras",
            "--transport",
            "http",
            "--parent-watch",
            "--kit_args",
            "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera",
        ]
        + (["--cuda-device", str(device)] if device is not None else [])
        + (["--mode", "eval-fair"] if getattr(args, "planner", None) == "flash" else [])
        + (["--random"] if getattr(args, "random", False) else []),
        env_overrides=overrides,
        log_path=str(Path(output_dir) / "robodojo_env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _spawn_model_server(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    rpc_options: dict[str, Any],
) -> tuple["ProcessDaemon | None", RpcClient]:
    """Start the selected model with shared deployment settings, or borrow it."""
    am = select_am(args, "robodojo")
    if am.endpoint is not None:
        return None, make_rpc_client(am.endpoint, **rpc_options)
    host, port = "127.0.0.1", pick_free_port()
    daemon = am.spawn_worker(
        [
            "-u",
            "-m",
            f"components.models.{am.backend}.server",
            "--model-path",
            am.checkpoint,
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
        ],
        output_dir,
        name=f"robodojo_{am.backend}_server",
    )
    try:
        rpc = make_rpc_client(f"socket://{host}:{port}", **rpc_options)
    except BaseException:
        daemon.stop()
        raise
    return daemon, rpc


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Start default backend services or an explicitly requested component set."""
    _validate_args(args)
    from robots.robodojo.env_client import RoboDojoEnvClient

    selected = {
        component["name"]
        for component in select_runtime_components(
            args, _dashboard(args)["runtime_components"], components
        )
    }
    am = None if _lento(args) else select_optional_am(args, "robodojo")
    device = resolve_cuda_device(args, "env")
    starters = {
        "env": lambda: _spawn_env_server(args, output_dir),
    }
    connectors = {
        "env": lambda rpc: {
            "env": RoboDojoEnvClient(
                rpc,
                record_vpp2_history=am is not None and am.backend == "vpp2",
                expected_meta={
                    "action_protocol_version": 1,
                    "task": args.task,
                    "layout": args.layout,
                    "seed": getattr(args, "seed", 0),
                    "env_cfg_type": args.env_cfg_type,
                    "device_id": device if device is not None else 0,
                    "num_envs": 1,
                    "max_episode_steps": args.max_episode_steps,
                    "random": getattr(args, "random", False),
                    **(
                        {"mode": "eval-fair"}
                        if getattr(args, "planner", None) == "flash"
                        else {}
                    ),
                },
            )
        },
    }
    timeouts = {"env": 900.0, "vla": 1800.0}
    wait_order = ("env", "vla")
    if am is not None and "vla" in selected:
        if am.backend == "awomo05":
            from components.models.awomo05.client import Awomo05Client as VLAClient
            from components.models.awomo05.server import model_paths

            rpc_options = {"enable_sessions": True}
        elif am.backend == "vpp2":
            from components.models.vpp2.client import VPP2Client as VLAClient
            from components.models.vpp2.server import model_paths

            rpc_options = {}
        else:
            raise ValueError(f"unknown RoboDojo VLA backend: {am.backend}")
        if am.endpoint is None:
            model_paths(am.checkpoint)
        starters["vla"] = lambda: _spawn_model_server(
            args, output_dir, rpc_options=rpc_options
        )
        connectors["vla"] = lambda rpc: {"vla_client": VLAClient(rpc)}

    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    owned_daemons: dict[str, ProcessDaemon] = {}
    try:
        for component in ("env", "vla"):
            if component in selected:
                pending[component] = try_spawn_server(
                    owned_daemons,
                    dashboard_events,
                    component,
                    starters[component],
                )

        primitives_kwargs: dict[str, Any] = {}
        for component in (name for name in wait_order if name in pending):
            daemon, rpc = pending[component]
            component_kwargs = try_wait_server(
                owned_daemons,
                dashboard_events,
                component,
                rpc,
                daemon,
                timeouts[component],
                post_fn=partial(connectors[component], rpc),
            )
            primitives_kwargs.update(component_kwargs)

        if _lento(args):
            try:
                _connect_lento(args, selected, dashboard_events, primitives_kwargs)
            except Exception:
                stop_owned_daemons(owned_daemons, dashboard_events)
                raise
            return list(owned_daemons.values()), primitives_kwargs

        if "sam3" in selected:
            from components.models.sam3.client import Sam3Client

            ctx = getattr(args, "inference_context", None)
            if not isinstance(ctx, InferenceContext):
                cfg = getattr(args, "inference_config", None)
                if not isinstance(cfg, InferenceConfig):
                    cfg = InferenceConfig.from_args(args)
                ctx = build_inference_context(cfg)
            seg = ctx.named_segmenter("sam3")
            if seg is None:
                dashboard_events.emit(RuntimeStatusEvent("sam3", "ready"))
                primitives_kwargs["sam3_client"] = None
            else:
                dashboard_events.emit(RuntimeStatusEvent("sam3", "starting"))
                try:
                    seg.wait_for_ready(timeout_s=30.0)
                    primitives_kwargs["sam3_client"] = Sam3Client(seg)
                except Exception as exc:
                    stop_owned_daemons(owned_daemons, dashboard_events)
                    dashboard_events.emit(
                        RuntimeStatusEvent("sam3", "failed", error=exc)
                    )
                    raise RuntimeError(
                        f"[sam3] wait / role connect failed: {exc}"
                    ) from exc
                dashboard_events.emit(RuntimeStatusEvent("sam3", "ready"))
    except BaseException as exc:
        # Shared helpers clean up ordinary failures; interruption is owned here.
        if not isinstance(exc, Exception):
            stop_owned_daemons(owned_daemons, dashboard_events)
        for _, rpc in pending.values():
            with suppress(Exception):
                rpc.close()
        raise

    primitives_kwargs["task"] = args.task
    primitives_kwargs["vla_backend"] = am.backend if am else None
    return list(owned_daemons.values()), primitives_kwargs


def _connect_lento(
    args: argparse.Namespace,
    selected: set[str],
    events: DashboardEventSink,
    kw: dict[str, Any],
) -> None:
    from components.tools.lento.runtime import (
        connect_grounder,
        connect_role_client,
    )

    if not selected.intersection({"molmo", "semantic_map"}):
        return
    ctx = args.inference_context
    if "molmo" in selected:
        from components.models.molmo.client import MolmoClient

        if ctx.grounder is None:
            raise ValueError("expected a configured Molmo grounder")
        connect_grounder(events, ctx.grounder)
        kw["molmo_client"] = MolmoClient(ctx.grounder, point_mode="surface")
    if "semantic_map" in selected:
        from components.models.fast_perception.client import FastPerceptionClient

        seg = ctx.named_segmenter("perceive")
        if seg is None:
            raise ValueError("expected a configured FastPerception segmenter")
        connect_role_client(
            events,
            "semantic_map",
            seg,
            expected_role="segmenter",
            required_capability="perceive",
        )
        kw["semantic_map_frontend"] = FastPerceptionClient(seg)
