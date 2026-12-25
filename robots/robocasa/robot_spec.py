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

"""RoboCasa robot extension — RobotSpec factory, toolkit factory, and runtime hooks."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.robocasa.eval.result import finalize_cell_result
from robots.robocasa.memory import (
    MEMORY_VERSIONS,
    RoboCasaMemoryManager,
    TaskMemory,
    memory_from_variables,
    prepare_memory,
    validate_options,
)
from robots.robocasa.prompt_bundle import (
    RoboCasaPromptBundle,
    code_system_prompt,
    system_prompt,
    user_prompt,
)
from rpent.components.models.backends import (
    add_am_args,
    select_am,
    select_optional_am,
)
from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.spec import DashboardSpec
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


ROBOCASA_SPLITS = ("target", "pretrain", "all")

ROBOCASA_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task_name> <split> <seed>",
        "fields": (
            {
                "name": "task_name",
                "suggestions": (
                    "CloseBlenderLid",
                    "CloseFridge",
                    "CloseToasterOvenDoor",
                    "CoffeeSetupMug",
                    "NavigateKitchen",
                    "OpenCabinet",
                    "OpenDrawer",
                    "OpenStandMixerHead",
                    "PickPlaceCounterToCabinet",
                    "PickPlaceCounterToStove",
                    "PickPlaceDrawerToCounter",
                    "PickPlaceSinkToCounter",
                    "PickPlaceToasterToCounter",
                    "SlideDishwasherRack",
                    "TurnOffStove",
                    "TurnOnElectricKettle",
                    "TurnOnMicrowave",
                    "TurnOnSinkFaucet",
                    "ScrubCuttingBoard",
                    "StackBowlsCabinet",
                    "WashLettuce",
                    "RinseSinkBasin",
                    "PreSoakPan",
                    "StirVegetables",
                    "LoadDishwasher",
                    "SteamInMicrowave",
                    "SetUpCuttingStation",
                    "GetToastedBread",
                    "DeliverStraw",
                    "KettleBoiling",
                    "PrepareCoffee",
                    "StoreLeftoversInBowl",
                    "SearingMeat",
                    "PackIdenticalLunches",
                    "ArrangeBreadBasket",
                    "ArrangeTea",
                    "BreadSelection",
                    "CategorizeCondiments",
                    "CuttingToolSelection",
                    "GarnishPancake",
                    "GatherTableware",
                    "HeatKebabSandwich",
                    "MakeIceLemonade",
                    "PanTransfer",
                    "PortionHotDogs",
                    "RecycleBottlesByType",
                    "SeparateFreezerRack",
                    "WaffleReheat",
                    "WashFruitColander",
                    "WeighIngredients",
                ),
            },
            {
                "name": "split",
                "choices": ROBOCASA_SPLITS,
            },
            {"name": "seed", "kind": "integer", "minimum": 0},
        ),
        "display": "{task_name} / {split} / seed {seed}",
        "output_slug": "{task_name}_{split}_s{seed}",
    },
    "runtime_components": (
        {"name": "env", "label": "ENV", "scope": "unique"},
        {"name": "vla", "label": "VLA", "scope": "shared", "role": "action_model"},
    ),
    "primitives": (
        "move_to",
        "move_delta",
        "rotate_pitch",
        "set_gripper",
        "release",
        "scripted_grasp",
        "rldx_skill",
        "rldx_arm",
        "navigate_to",
        "move_base",
    ),
}


FLYWHEEL_CONFIG = {
    "observation_format": "robocasa.observation",
    "layouts": {
        "robocasa.action": {
            "state": {
                "dataset_key": "observation.state",
                "fields": tuple(
                    {"name": name, "path": (source,), "shape": (size,)}
                    for name, source, size in (
                        ("end_effector_position_relative", "robot0_base_to_eef_pos", 3),
                        (
                            "end_effector_rotation_relative",
                            "robot0_base_to_eef_quat",
                            4,
                        ),
                        ("gripper_qpos", "robot0_gripper_qpos", 2),
                        ("base_position", "robot0_base_pos", 3),
                        ("base_rotation", "robot0_base_quat", 4),
                    )
                ),
            },
            "action": {
                "dataset_key": "action",
                "fields": ({"path": (), "shape": (12,)},),
                "value_maps": {6: {-1: 0, 1: 1}, 11: {-1: 0, 1: 1}},
                "groups": {
                    "end_effector_position": 3,
                    "end_effector_rotation": 3,
                    "gripper_close": 1,
                    "base_motion": 4,
                    "control_mode": 1,
                },
            },
        },
    },
    "images": {
        f"observation.images.{camera}": {"path": ("images", camera)}
        for camera in (
            "robot0_agentview_left",
            "robot0_agentview_right",
            "robot0_eye_in_hand",
        )
    },
    "result_format": "robocasa.step_result",
    "success": None,
    "fps": 20,
    "use_videos": True,
    "metadata": "rldx",
}


def get_robot_spec() -> RobotSpec:
    """Return the RoboCasa robot identity, prompt bundle, and runner hooks.

    Tool schemas, handlers, server lifecycle, and the MCP allowlist live on
    the RoboCasa toolkit (see :func:`get_toolkit`).
    """
    return RobotSpec(
        name="robocasa",
        prompts=RoboCasaPromptBundle(
            system=system_prompt,
            user=user_prompt,
            code_system=code_system_prompt,
        ),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        resolve_dashboard=_dashboard,
        prepare_prompt_vars=_prepare_prompt_vars,
        flywheel=FLYWHEEL_CONFIG,
        supports_exploration=True,
        supports_no_am=True,
        finalize_run=finalize_cell_result,
        prepare_memory=prepare_memory,
        validate_args=_validate_args,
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
    """Return the RoboCasa toolkit for the current session."""
    if config.prompt_vars.get("code_api") == "lento":
        from robots.robocasa.lento.surface import LentoRoboCasaToolkit

        return LentoRoboCasaToolkit(
            runtime_kwargs=runtime_kwargs,
            dashboard_events=dashboard_events,
            state_output_dir=state_output_dir,
        )
    from robots.robocasa.toolkit import RoboCasaToolkit

    memory: MemoryManager | None = None
    if config.use_memory and mode == "exploration":
        memory = MemoryManager(
            root=config.prompt_vars.get("memory_dir") or get_memory_dir("robocasa"),
            memory_access="inbox_write",
            inbox_cell_tag=config.recipe_tag,
        )
    elif config.use_memory:
        selection = memory_from_variables(
            {
                "memory_dir": str(get_memory_dir("robocasa")),
                **config.task_desc,
                **config.prompt_vars,
            }
        )
        memory = RoboCasaMemoryManager(selection, output_dir=config.output_dir)
    return RoboCasaToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=memory,
        enable_direct_action=config.enable_direct_action,
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    """Register RoboCasa CLI flags on the shared ``parser``."""
    add_cuda_device_arg(parser)
    parser.add_argument("--code-api", choices=("default", "lento"), default="default")
    parser.add_argument("--pointing-mode", choices=("molmo",), default="molmo")
    parser.add_argument("--map", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deterministic-reset", action="store_true")
    parser.add_argument(
        "--memory-version",
        choices=MEMORY_VERSIONS,
        default="auto",
        help="HF memory corpus: auto selects by model; explicit versions override.",
    )
    required = not use_dashboard
    parser.add_argument(
        "--enable-direct-action",
        action="store_true",
        help="Expose execute_action for one native environment action alongside existing primitives.",
    )
    parser.add_argument(
        "--task-name",
        default=None,
        required=required,
        help="RoboCasa task name, e.g. OpenDrawer",
    )
    parser.add_argument(
        "--split",
        default="target",
        choices=ROBOCASA_SPLITS,
        help="RoboCasa data split (default: target)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=None,
        help="Episode limit in control steps (>= 1) for --code-api lento. "
        "Defaults to the RoboCasa horizon.",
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
        "--hi-res", type=int, default=0, help="Hi-res agentview resolution (0=off)"
    )
    parser.add_argument(
        "--env-endpoint",
        default=None,
        help="[protocol://]host:port of an existing env_server",
    )
    add_am_args(parser, platform="robocasa")
    parser.add_argument(
        "--env-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local RoboCasa environment; may share GPUs with "
        "other services. Defaults to --cuda-device, then the service default.",
    )


def _lento(args: argparse.Namespace) -> bool:
    return getattr(args, "code_api", "default") == "lento"


def _dashboard(args: argparse.Namespace) -> DashboardSpec:
    if not _lento(args):
        return ROBOCASA_DASHBOARD_SPEC
    from robots.robocasa.lento.prompts import PRIMITIVES

    return {
        **ROBOCASA_DASHBOARD_SPEC,
        "primitives": (*PRIMITIVES, "parallel"),
        "runtime_components": (
            {"name": "env", "label": "ENV", "scope": "unique"},
            {"name": "molmo", "label": "Molmo", "scope": "shared"},
            *(
                ({"name": "semantic_map", "label": "Map", "scope": "shared"},)
                if args.map
                else ()
            ),
        ),
    }


def _prepare_prompt_vars(
    args: argparse.Namespace, config: RunConfig, runtime_kwargs: dict[str, Any]
) -> dict:
    if not _lento(args):
        return {}
    env_client = runtime_kwargs["env_client"]
    text = env_client.get_task_language() or args.task_name
    config.task_desc["instruction"] = text
    out: dict[str, Any] = {"task_language": text}
    from components.sim.robocasa.task_feedback import registry, render_rules

    task_name = env_client.task_name or args.task_name
    if task_name in registry():
        out["success_criteria"] = render_rules(task_name)
    return out


def _validate_args(args: argparse.Namespace) -> None:
    validate_options(args)
    max_steps = getattr(args, "max_episode_steps", None)
    if max_steps is not None and (isinstance(max_steps, bool) or max_steps < 1):
        raise ValueError(f"--max-episode-steps must be >= 1, got {max_steps!r}")
    if not _lento(args):
        if max_steps is not None:
            raise ValueError("--max-episode-steps requires --code-api lento")
        return
    from components.tools.lento.runtime import inference_config_from_args

    if args.planner != "stateless" or args.policy_mode != "code":
        raise ValueError(
            "--code-api lento requires --planner stateless --policy-mode code"
        )
    backend = getattr(args, "stateless_backend", "codex")
    if backend == "api" and sys.version_info < (3, 11):
        raise ValueError(
            "RoboCasa Lento --stateless-backend api requires Python 3.11 or newer, "
            f"got {sys.version_info[0]}.{sys.version_info[1]}. "
            "Run the simulator under Python 3.10 and connect the planner with --env-endpoint."
        )
    if getattr(args, "explore", False) or getattr(args, "enable_direct_action", False):
        raise ValueError(
            "--code-api lento does not support exploration or direct actions"
        )
    inf = inference_config_from_args(args)
    if not (inf.ruainfer_url or (inf.grounder and inf.grounder.url)):
        raise ValueError(
            "RoboCasa requires Molmo grounding via --ruainfer-url or --grounder-url"
        )
    map_on = bool(getattr(args, "map", True))
    explicit_p = bool(
        "perceive" in inf.named_endpoints and inf.named_endpoints["perceive"].url
    )
    has_p = bool(
        inf.ruainfer_url or (inf.segmenter and inf.segmenter.url) or explicit_p
    )
    if not map_on and explicit_p:
        raise ValueError("--segmenter-perceive-url cannot be combined with --no-map")
    if map_on and not has_p:
        raise ValueError(
            "RoboCasa with --map requires --ruainfer-url, --segmenter-url, or --segmenter-perceive-url"
        )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    """Validate final ``args`` and derive per-run identifiers."""
    _validate_args(args)
    if not _lento(args):
        select_optional_am(args, "robocasa")
    if not args.task_name:
        raise ValueError("--task-name is required")

    memory_arg = getattr(args, "memory_dir", None)
    memory_dir = (
        Path(memory_arg).expanduser().resolve()
        if memory_arg
        else get_memory_dir("robocasa")
    )

    recipe_tag = f"{args.task_name}_{args.split}_s{args.seed}"
    explore = bool(getattr(args, "explore", False))
    memory_profile = getattr(args, "memory_profile", None) or (
        "local" if explore else "hf"
    )
    reference_tag = (
        f"{args.task_name}_{args.split}_s0"
        if memory_profile == "local"
        else f"{args.task_name}_s0"
    )
    prompt_vars = {
        "task_name": args.task_name,
        "split": args.split,
        "seed": args.seed,
        "recipe_tag": recipe_tag,
        "mode": "explore" if explore else "eval",
        "memory_profile": memory_profile,
        "reference_tag": reference_tag,
        "memory_dir": str(memory_dir),
    }
    if explore:
        prompt_vars.update(
            {
                "memory_inbox": str(memory_dir / "_internal" / "inbox" / recipe_tag),
                "session_number": 1,
                "session_max": max(1, args.explore_sessions),
                "explore_attempts_per_session": args.explore_attempts_per_session,
            }
        )

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = (
            get_repo_root()
            / "logs"
            / f"{timestamp}_{args.task_name}_{args.split}_s{args.seed}"
        )
    output_dir = Path(output_dir)

    task_desc = {"task_name": args.task_name, "split": args.split, "seed": args.seed}
    if _lento(args):
        prompt_vars.update(
            code_api="lento", pointing_mode="molmo", semantic_map_enabled=args.map
        )
        task_desc["code_api"] = "lento"
        task_desc["max_episode_steps"] = getattr(args, "max_episode_steps", None)
    return RunConfig(
        use_memory=not _lento(args),
        enable_direct_action=getattr(args, "enable_direct_action", False),
        recipe_tag=recipe_tag,
        output_dir=output_dir,
        prompt_vars=prompt_vars,
        task_desc=task_desc,
    )


def _spawn_env_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Spawn (or attach to) the RoboCasa env_server.

    Returns ``(daemon, rpc)`` — the daemon is ``None`` when an external
    endpoint was attached (the caller must not own it).
    """
    if args.env_endpoint is None:
        host, port = "127.0.0.1", pick_free_port()
        device = resolve_cuda_device(args, "env")
        daemon = ProcessDaemon(
            name="env_server",
            cmd=[
                sys.executable,
                str(
                    get_repo_root()
                    / "components"
                    / "sim"
                    / "robocasa"
                    / "env_server.py"
                ),
                "--task-name",
                args.task_name,
                "--split",
                args.split,
                "--seed",
                str(args.seed),
                "--transport",
                "http",
                "--host",
                host,
                "--port",
                str(port),
                "--parent-watch",
                *(
                    ["--deterministic-reset"]
                    if getattr(args, "deterministic_reset", False)
                    else []
                ),
                *(
                    ["--max-episode-steps", str(args.max_episode_steps)]
                    if getattr(args, "max_episode_steps", None) is not None
                    else []
                ),
                *(["--cuda-device", str(device)] if device is not None else []),
            ],
            env_overrides={
                "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
                "ROBOT_PLATFORM": "ROBOCASA",
                # Standard RPent evaluation uses --seed directly. Do not let a
                # stale variable from legacy paired-scene runs change the reset.
                "RLDX_RESET_SEED": "",
            },
            log_path=str(Path(output_dir) / "env_server.log"),
        )
        daemon.start()
        return daemon, HttpRpcClient(f"http://{host}:{port}")
    return None, make_rpc_client(args.env_endpoint)


def _spawn_vla_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Spawn (or attach to) the RoboCasa vla_server.

    Returns ``(daemon, rpc)`` — the daemon is ``None`` when an external
    endpoint was attached (the caller must not own it).
    """
    am = select_am(args, "robocasa")
    if am.endpoint is None:
        if not am.checkpoint:
            raise ValueError(
                "--am-checkpoint is required when spawning a local RLDX server"
            )
        host, port = "127.0.0.1", pick_free_port()
        daemon = am.spawn_worker(
            [
                str(get_repo_root() / "components" / "models" / "rldx" / "server.py"),
                "--model-path",
                am.checkpoint,
                "--transport",
                "http",
                "--host",
                host,
                "--port",
                str(port),
                "--parent-watch",
            ],
            output_dir,
            name="vla_server",
        )
        return daemon, HttpRpcClient(f"http://{host}:{port}", enable_sessions=True)
    return None, make_rpc_client(am.endpoint, enable_sessions=True)


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Initialize every RoboCasa component, or only ``components`` when given.

    Each server can be spawned or attached-to independently: pass an
    endpoint to attach, or leave it unset to spawn a local subprocess.
    """
    if not _lento(args):
        select_optional_am(args, "robocasa")
        from components.models.rldx.client import RoboCasaVLAClient
    from robots.robocasa.env_client import RoboCasaEnvClient

    starters = {
        "env": lambda: _spawn_env_server(args, output_dir),
        "vla": lambda: _spawn_vla_server(args, output_dir),
    }
    connectors = {
        "env": lambda rpc: {
            "env_client": RoboCasaEnvClient(
                rpc,
                expected_meta={
                    "task_name": args.task_name,
                    "split": args.split,
                    "seed": args.seed,
                    "camera_h": 256,
                    "camera_w": 256,
                    **(
                        {"max_episode_steps": args.max_episode_steps}
                        if getattr(args, "max_episode_steps", None) is not None
                        else {}
                    ),
                },
            ),
            "workdir": str(output_dir),
            "hi_res": args.hi_res or None,
        },
        "vla": lambda rpc: {"vla_client": RoboCasaVLAClient(rpc)},
    }
    timeouts = {"env": 120.0, "vla": 300.0}
    selected = {
        component["name"]
        for component in select_runtime_components(
            args, _dashboard(args)["runtime_components"], components
        )
    }

    # HF selection waits for the Dashboard task's model. Local shared services
    # can validate their fixed root before a task is selected.
    if (
        not _lento(args)
        and hasattr(args, "memory_profile")
        and getattr(args, "policy_mode", "tools") != "code"
        and not getattr(args, "explore", False)
        and ("env" in selected or getattr(args, "memory_profile", None) == "local")
    ):
        TaskMemory.load(
            getattr(args, "memory_dir", None) or get_memory_dir("robocasa"),
            args.task_name,
            profile=getattr(args, "memory_profile", None) or "hf",
            split=getattr(args, "split", "target"),
        )

    pending: dict[str, tuple[ProcessDaemon | None, RpcClient]] = {}
    owned_daemons: dict[str, ProcessDaemon] = {}
    for component, starter in starters.items():
        if component in selected:
            pending[component] = try_spawn_server(
                owned_daemons,
                dashboard_events,
                component,
                starter,
            )

    runtime_kwargs: dict[str, Any] = {}
    for component, (daemon, rpc) in pending.items():
        component_kwargs = try_wait_server(
            owned_daemons,
            dashboard_events,
            component,
            rpc,
            daemon,
            timeouts[component],
            post_fn=partial(connectors[component], rpc),
        )
        runtime_kwargs.update(component_kwargs)

    if _lento(args):
        try:
            _connect_perception(args, selected, dashboard_events, runtime_kwargs)
        except BaseException:
            stop_owned_daemons(owned_daemons, dashboard_events)
            raise
    return list(owned_daemons.values()), runtime_kwargs


def _connect_perception(
    args: argparse.Namespace,
    selected: set[str],
    dashboard_events: DashboardEventSink,
    kw: dict,
) -> None:
    from components.models.molmo.client import MolmoClient
    from components.tools.lento.runtime import connect_grounder, connect_role_client
    from rpent.inference import InferenceContext

    ctx = getattr(args, "inference_context", None)
    grounder = perceive_seg = None
    if "molmo" in selected:
        if not isinstance(ctx, InferenceContext) or ctx.grounder is None:
            raise ValueError(
                "grounder endpoint not configured; pass --ruainfer-url or --grounder-url"
            )
        grounder = ctx.grounder
    if "semantic_map" in selected:
        perceive_seg = (
            ctx.named_segmenter("perceive")
            if isinstance(ctx, InferenceContext)
            else None
        )
        if perceive_seg is None:
            raise ValueError(
                "segmenter endpoint not configured for semantic map; pass "
                "--ruainfer-url, --segmenter-url, or --segmenter-perceive-url"
            )

    if grounder is not None:
        connect_grounder(dashboard_events, grounder)
        kw["molmo_client"] = MolmoClient(grounder, point_mode="surface")
    if perceive_seg is not None:
        from components.models.fast_perception.client import FastPerceptionClient

        connect_role_client(
            dashboard_events,
            "semantic_map",
            perceive_seg,
            expected_role="segmenter",
            required_capability="perceive",
        )
        kw["semantic_map_frontend"] = FastPerceptionClient(perceive_seg)
