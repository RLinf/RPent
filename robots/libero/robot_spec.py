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

"""LIBERO robot extension — RobotSpec factory, toolkit factory, and runtime hooks."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from components.sim.libero.suites import LIBERO_SUITE_NAMES, resolve_libero_type
from robots.libero.prompt_bundle import code_system_prompt, system_prompt, user_prompt
from rpent.components.models.backends import (
    WAM_BACKENDS,
    AMConfig,
    add_am_args,
    select_am,
    select_optional_am,
    start_wam_service,
)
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


FLASH_SUITES = frozenset(
    {
        "libero_10_swap",
        "libero_10_task",
        "libero_goal_swap",
        "libero_goal_task",
        "libero_object_task",
        "libero_object_swap",
        "libero_spatial_swap",
        "libero_spatial_task",
    }
)


def _resolve_dashboard(args: argparse.Namespace) -> DashboardSpec:
    """Build the Dashboard configuration for the selected action model."""
    task_spec = {
        "command": "/rpent-task",
        "usage": "/rpent-task <suite> <task> <seed>",
        "fields": (
            {"name": "suite", "suggestions": LIBERO_SUITE_NAMES},
            {"name": "task", "kind": "integer", "minimum": 0},
            {"name": "seed", "kind": "integer", "minimum": 0},
        ),
        "display": "{suite} / task {task} / seed {seed}",
        "output_slug": "{suite}_t{task}_s{seed}",
    }
    if getattr(args, "code_api", "default") == "lento":
        pointing_mode = getattr(args, "pointing_mode", "pixel")
        semantic_map_enabled = bool(getattr(args, "map", True))
        return {
            "task": task_spec,
            "runtime_components": (
                {"name": "env", "label": "ENV", "scope": "unique"},
                *(
                    ({"name": "molmo", "label": "Molmo", "scope": "shared"},)
                    if pointing_mode == "molmo"
                    else ()
                ),
                *(
                    ({"name": "semantic_map", "label": "Map", "scope": "shared"},)
                    if semantic_map_enabled
                    else ()
                ),
            ),
            "primitives": (
                "move_pose",
                "move_delta",
                "set_gripper",
                "ground",
                "finish",
            ),
        }
    kind = "wam" if getattr(args, "am_backend", None) in WAM_BACKENDS else "vla"
    no_am = getattr(args, "no_am", False)
    return {
        "task": task_spec,
        "runtime_components": (
            {"name": "env", "label": "ENV", "scope": "unique"},
            {
                "name": kind,
                "label": kind.upper(),
                "scope": "shared",
                "role": "action_model",
            },
            {"name": "sam3", "label": "SAM3", "scope": "shared"},
            {
                "name": "molmo",
                "label": "Molmo",
                "scope": "shared",
                **(
                    {} if getattr(args, "geometry", False) else {"planners": ("flash",)}
                ),
            },
        ),
        "primitives": (
            "move_to",
            *(("pi0_pick", "pi0_doubled", "wam_act") if not no_am else ()),
            "release",
            "set_gripper",
            "rotate_wrist",
            "rotate_pitch",
            "move_pose",
        ),
    }


FLYWHEEL_CONFIG = {
    "observation_format": "libero.observation",
    "layouts": {
        "libero.action": {
            "state": {
                "dataset_key": "state",
                "fields": ({"path": ("states",), "shape": (8,)},),
            },
            "action": {
                "dataset_key": "actions",
                "fields": ({"path": (), "shape": (7,)},),
            },
        },
    },
    "images": {
        "image": {"path": ("main_images",), "shape": (256, 256, 3)},
        "wrist_image": {"path": ("wrist_images",), "shape": (256, 256, 3)},
    },
    "result_format": "libero.step_result",
    "success": {"field": "terminated", "truncated": "truncated"},
    "fps": 20,
}


def _run_flash(toolkit, cell_tag: str, note) -> dict:
    """Run a recorded Flash plan for one cell. Imported late: it loads numpy."""
    from robots.libero.flash import run_flash

    return run_flash(toolkit, cell_tag, note)


def _prepare_prompt_vars(
    args: argparse.Namespace,
    config: RunConfig,
    runtime_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Expose task_language in prompt_vars for --code-api lento after env connects."""
    del config
    if getattr(args, "code_api", "default") != "lento":
        return {}
    env = runtime_kwargs.get("env")
    if env is None or not hasattr(env, "get_task_language"):
        return {}
    task_language = env.get_task_language()
    return {"task_language": str(task_language)} if task_language else {}


def get_robot_spec() -> RobotSpec:
    """Return the LIBERO robot identity, prompt bundle, and runner hooks.

    Tool schemas, handlers, server lifecycle, and the MCP allowlist live on
    the LIBERO toolkit (see :func:`get_toolkit`).
    """
    from robots.libero.memory import prepare_memory, validate_options
    from robots.libero.result import finalize_libero_result

    return RobotSpec(
        name="libero",
        prompts=PromptBundle(
            system=system_prompt,
            user=user_prompt,
            code_system=code_system_prompt,
        ),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        prepare_prompt_vars=_prepare_prompt_vars,
        resolve_dashboard=_resolve_dashboard,
        flywheel=FLYWHEEL_CONFIG,
        supports_exploration=True,
        supports_no_am=True,
        run_flash=_run_flash,
        validate_args=validate_options,
        prepare_memory=prepare_memory,
        finalize_run=finalize_libero_result,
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
    """Return the LIBERO toolkit for the current session."""
    code_api = config.task_desc.get("code_api") or config.prompt_vars.get(
        "code_api", "default"
    )
    if code_api == "lento":
        from robots.libero.lento.motion import DynamicMotionConfig
        from robots.libero.lento.surface import LentoLiberoToolkit

        pointing_mode = config.task_desc.get("pointing_mode") or config.prompt_vars.get(
            "pointing_mode", "pixel"
        )
        raw_dm = config.task_desc.get("dynamic_motion") or config.prompt_vars.get(
            "dynamic_motion"
        )
        if isinstance(raw_dm, DynamicMotionConfig):
            dynamic_motion = raw_dm
        elif isinstance(raw_dm, dict):
            dynamic_motion = DynamicMotionConfig(
                coarse_step_clip=raw_dm.get("coarse_step_clip"),
                dynamic_feedforward=bool(raw_dm.get("dynamic_feedforward", False)),
                compact_grasp_prompt=bool(raw_dm.get("compact_grasp_prompt", False)),
            )
        else:
            dynamic_motion = DynamicMotionConfig()
        return LentoLiberoToolkit(
            runtime_kwargs=dict(runtime_kwargs),
            dashboard_events=dashboard_events,
            pointing_mode=pointing_mode,
            mode=mode,
            state_output_dir=state_output_dir,
            dynamic_motion=dynamic_motion,
        )

    from robots.libero.toolkit import LiberoToolkit

    explore = mode == "exploration"

    memory = None
    if config.use_memory:
        memory = MemoryManager(
            root=config.prompt_vars.get("memory_dir") or get_memory_dir("libero"),
            memory_access="inbox_write" if explore else "read_only",
            inbox_cell_tag=config.recipe_tag if explore else None,
        )

    primitive_kwargs = dict(runtime_kwargs)
    geometry_grounder = primitive_kwargs.pop("geometry_grounder", None)

    return LiberoToolkit(
        runtime_kwargs=primitive_kwargs,
        generic_tools=config.prompt_vars.get("generic_tools", False),
        geometry_grounder=geometry_grounder,
        dashboard_events=dashboard_events,
        memory=memory,
        enable_direct_action=config.enable_direct_action,
        mode=mode,
        attempts_per_session=attempts_per_session,
        state_output_dir=state_output_dir,
        policy_kind=config.task_desc.get("policy_kind", "vla"),
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    """Register LIBERO CLI flags on the shared ``parser``.

    When ``use_dashboard`` is True, ``--suite`` / ``--task`` are made optional
    because each TaskRun supplies them through the Dashboard task command.
    Under CLI-only, they are required — argparse errors out early with the
    usual usage message.
    """
    from robots.libero.memory import MEMORY_VERSIONS

    required = not use_dashboard
    parser.add_argument(
        "--enable-direct-action",
        action="store_true",
        help="Expose execute_action for one native environment action alongside existing primitives.",
    )
    parser.add_argument(
        "--memory-version",
        choices=MEMORY_VERSIONS,
        default="auto",
        help="HF memory: auto selects by model; explicit versions override. Effort describes memory generation only.",
    )
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    add_cuda_device_arg(parser)
    add_am_args(parser, platform="libero")
    parser.add_argument(
        "--libero-type",
        default=None,
        choices=["standard", "pro", "plus"],
        help="LIBERO variant (auto-routed from suite suffix if not set).",
    )
    parser.add_argument(
        "--suite",
        default=None,
        required=required,
        help="e.g. libero_object_task, libero_spatial_swap",
    )
    parser.add_argument("--task", type=int, default=None, required=required)
    parser.add_argument("--seed", type=int, default=0)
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
        "--env-endpoint",
        default=None,
        help="[protocol://]host:port of an existing env_server "
        "(protocol=http|socket, defaults to http). "
        "If unset, a local env_server is spawned.",
    )
    parser.add_argument(
        "--rgbd-tools",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Replace LIBERO's back_project and segment with the generic RGB-D "
        "tools. Defaults to disabled.",
    )
    parser.add_argument(
        "--geometry",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable local geometry alongside generic back_project and segment; "
        "implies --rgbd-tools. Defaults to disabled.",
    )
    parser.add_argument(
        "--molmo-endpoint",
        default=None,
        help="[protocol://]host:port of an existing Molmo server "
        "(protocol=http|socket, defaults to http). "
        "If unset when Molmo is needed, a local Molmo server is spawned.",
    )
    parser.add_argument(
        "--molmo-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local Molmo service; may share GPUs with other "
        "services. Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--sam3-endpoint",
        default=None,
        help="[protocol://]host:port of an existing SAM3 server "
        "(protocol=http|socket, defaults to http). "
        "If unset, a local SAM3 server is spawned.",
    )
    parser.add_argument(
        "--fast-perception-endpoint",
        default=None,
        help="[protocol://]host:port of an existing FastPerception server "
        "(protocol=http|socket, defaults to http). Required by --code-api lento with --map.",
    )
    parser.add_argument(
        "--env-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local LIBERO environment; may share GPUs with "
        "other services. Defaults to --cuda-device, then the service default.",
    )
    parser.add_argument(
        "--sam3-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local SAM3 service; may share GPUs with other "
        "services. Defaults to --cuda-device, then inherits CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--reset-protocol",
        choices=["upstream", "seeded", "lento", "xr3"],
        default=None,
        help="LIBERO env reset protocol: lento (default under --code-api lento, "
        "idempotent Lento reference scene parity), upstream (default otherwise, "
        "bare RLinf reset), or seeded (v2 hard-reset sampler reseeding).",
    )
    parser.add_argument(
        "--code-api",
        choices=["default", "lento"],
        default="default",
        help="LIBERO code-policy primitive surface: default (#371 11-primitive API) "
        "or lento (Lento five-primitive surface with 512x512 boundary RGB-D observations).",
    )
    parser.add_argument(
        "--pointing-mode",
        choices=["pixel", "molmo"],
        default="pixel",
        help="Grounding mode for --code-api lento: pixel (direct [col,row] depth lookup) "
        "or molmo (surface pointing via --molmo-endpoint or local Molmo server).",
    )
    parser.add_argument(
        "--map",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Lento semantic map under --code-api lento "
        "(default: enabled; pass --no-map to disable for ablation).",
    )
    parser.add_argument(
        "--dynamic-opt",
        action="store_true",
        default=False,
        help="Enable tuned dynamic-target preset (coarse-to-fine servo, velocity "
        "feedforward, and compact grasp prompt) under --code-api lento.",
    )
    parser.add_argument(
        "--coarse-step-clip",
        type=float,
        default=None,
        help="Optional coarse-to-fine per-step translation cap (meters, <=0.05) "
        "for --code-api lento.",
    )
    parser.add_argument(
        "--dynamic-feedforward",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable XY velocity-lead feedforward under --code-api lento.",
    )
    parser.add_argument(
        "--compact-grasp-prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable compact dynamic grasp instructions under --code-api lento.",
    )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    """Validate final ``args`` and derive per-run identifiers.

    Under ``--dashboard``, ``_add_cli_args`` left ``--suite`` / ``--task``
    optional so the dashboard could fill them; this is where we enforce
    they're set now that any overrides have been applied.
    """
    if not args.suite:
        raise ValueError("--suite is required")
    if args.task is None:
        raise ValueError("--task is required")
    planner = getattr(args, "planner", None)
    args.libero_type = resolve_libero_type(args.suite, args.libero_type)
    code_api = getattr(args, "code_api", "default")
    pointing_mode = getattr(args, "pointing_mode", "pixel")
    no_am = getattr(args, "no_am", False)
    molmo_endpoint = getattr(args, "molmo_endpoint", None)
    fast_perception_endpoint = getattr(args, "fast_perception_endpoint", None)

    if code_api == "lento":
        if args.libero_type not in ("standard", "pro"):
            raise ValueError(
                "--code-api lento supports standard and pro environments only"
            )
        if getattr(args, "policy_mode", None) == "tools":
            raise ValueError(
                "--code-api lento requires code policy mode and cannot be used with --policy-mode tools"
            )
        if planner == "flash" or getattr(args, "explore", False):
            raise ValueError(
                "--code-api lento supports evaluation only and cannot be used with --planner flash or --explore"
            )
        if getattr(args, "rgbd_tools", False) or getattr(args, "geometry", False):
            raise ValueError(
                "--code-api lento cannot be combined with --rgbd-tools or --geometry"
            )
        if getattr(args, "enable_direct_action", False):
            raise ValueError(
                "--code-api lento cannot be combined with --enable-direct-action"
            )
        if pointing_mode == "pixel" and molmo_endpoint is not None:
            raise ValueError(
                "--molmo-endpoint requires --planner flash, --geometry, or --code-api lento --pointing-mode molmo"
            )
        if not getattr(args, "map", True) and fast_perception_endpoint is not None:
            raise ValueError(
                "--fast-perception-endpoint cannot be combined with --no-map"
            )
        if getattr(args, "map", True) and not fast_perception_endpoint:
            raise ValueError(
                "--code-api lento with --map requires --fast-perception-endpoint "
                "(or pass --no-map to disable semantic map)"
            )
        am = None
        wam = None
        policy_kind = None
        policy_backend = None
    else:
        if fast_perception_endpoint is not None:
            raise ValueError("--fast-perception-endpoint requires --code-api lento")
        if no_am and args.libero_type != "standard":
            raise ValueError("--no-am supports standard LIBERO")
        am = select_optional_am(args, "libero")
        wam = am if am is not None and am.is_wam else None
        policy_kind = None if no_am else "wam" if wam else "vla"
        policy_backend = am.backend if am is not None else None
        if wam:
            if planner == "flash" or getattr(args, "explore", False):
                raise ValueError("WAM supports evaluation without Flash Mode only")
            if args.libero_type not in ("standard", "pro"):
                raise ValueError("WAM supports standard and pro environments only")
            if getattr(args, "memory_profile", None) == "hf":
                raise ValueError(
                    "WAM requires --memory-profile local; no compatible HF corpus is configured"
                )
        if planner == "flash":
            if getattr(args, "explore", False):
                raise ValueError("Flash Mode is evaluation-only; remove --explore")
            if args.suite not in FLASH_SUITES:
                supported = ", ".join(sorted(FLASH_SUITES))
                raise ValueError(
                    f"--planner flash does not support --suite {args.suite!r}; "
                    f"supported suites: {supported}"
                )
        elif not getattr(args, "geometry", False) and molmo_endpoint is not None:
            raise ValueError("--molmo-endpoint requires --planner flash or --geometry")

    recipe_tag = f"{args.suite.replace('libero_', '')}_t{args.task}_s{args.seed}"
    explore = bool(getattr(args, "explore", False))
    requested_profile = getattr(args, "memory_profile", None)
    if explore and requested_profile == "hf":
        raise ValueError("--explore cannot be used with --memory-profile hf")
    if explore and args.explore_sessions <= 0:
        raise ValueError("--explore-sessions must be greater than 0")
    memory_profile = requested_profile or (
        "local" if explore or wam is not None else "hf"
    )
    if memory_profile == "hf" and args.memory_dir is not None:
        raise ValueError("--memory-dir requires --memory-profile local or --explore")
    args.memory_profile = memory_profile
    default_memory_dir = get_memory_dir("libero")
    if wam is not None:
        default_memory_dir /= wam.backend
    memory_dir = (
        Path(args.memory_dir).expanduser().resolve()
        if args.memory_dir
        else default_memory_dir
    )
    local_eval = (
        not explore
        and code_api != "lento"
        and memory_profile == "local"
        and getattr(args, "policy_mode", "tools") != "code"
    )
    if local_eval and wam is None:
        if planner == "flash":
            from robots.libero.memory import replay_directory

            replay_root = replay_directory(memory_dir)
            plan_name = recipe_tag.rsplit("_s", 1)[0]
            has_local_memory = all(
                (replay_root / f"{plan_name}_{suffix}.json").is_file()
                for suffix in ("plan", "anchors")
            )
            if not has_local_memory:
                raise ValueError(
                    f"no complete Flash plan for {plan_name} under {replay_root}; "
                    "both plan and anchors files are required"
                )
        else:
            has_local_memory = (memory_dir / "MEMORY.md").is_file() or any(
                path.is_file()
                for scope in ("global", "task-family", "task-specific")
                for path in (memory_dir / scope).rglob("*")
            )
        if not has_local_memory:
            raise ValueError(
                f"local memory corpus not found at {memory_dir}; "
                "run exploration first or use --memory-profile hf"
            )
    semantic_map_enabled = bool(code_api == "lento" and getattr(args, "map", True))
    prompt_vars = {
        "code_api": code_api,
        "pointing_mode": pointing_mode,
        "semantic_map_enabled": semantic_map_enabled,
        "generic_tools": bool(
            getattr(args, "rgbd_tools", False) or getattr(args, "geometry", False)
        ),
        "geometry": getattr(args, "geometry", False),
        "policy_backend": policy_backend,
        "policy_kind": policy_kind,
        "suite": args.suite,
        "task": args.task,
        "seed": args.seed,
        "recipe_tag": recipe_tag,
        "mode": "explore" if explore else "eval",
        "enable_direct_action": getattr(args, "enable_direct_action", False),
        "memory_profile": memory_profile,
        "reference_tag": f"{args.suite.replace('libero_', '')}_t{args.task}_s0",
        "session_number": 1,
        "session_max": max(1, args.explore_sessions) if explore else 1,
    }
    prompt_vars["memory_dir"] = str(memory_dir)
    # Per-cell inbox: parallel explore runs must not append to a shared file.
    prompt_vars["memory_inbox"] = str(memory_dir / "_internal" / "inbox" / recipe_tag)

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = (
            get_repo_root()
            / "logs"
            / f"{timestamp}_{args.suite}_t{args.task}_s{args.seed}"
        )
    output_dir = Path(output_dir)

    task_desc: dict[str, Any] = {
        "suite": args.suite,
        "task": args.task,
        "seed": args.seed,
        "policy_kind": policy_kind,
        "policy_backend": policy_backend,
    }
    dynamic_motion = _resolve_dynamic_motion_config(args)
    if code_api == "lento":
        dm_payload = {
            "coarse_step_clip": dynamic_motion.coarse_step_clip,
            "dynamic_feedforward": dynamic_motion.dynamic_feedforward,
            "compact_grasp_prompt": dynamic_motion.compact_grasp_prompt,
        }
        prompt_vars["dynamic_motion"] = dm_payload
        prompt_vars["compact_grasp_prompt"] = dynamic_motion.compact_grasp_prompt
        task_desc.update(
            {
                "code_api": code_api,
                "pointing_mode": pointing_mode,
                "semantic_map_enabled": semantic_map_enabled,
                "dynamic_motion": dm_payload,
            }
        )

    return RunConfig(
        enable_direct_action=getattr(args, "enable_direct_action", False),
        recipe_tag=recipe_tag,
        output_dir=output_dir,
        prompt_vars=prompt_vars,
        use_memory=code_api != "lento",
        task_desc=task_desc,
    )


def _sam3_cuda_args(args: argparse.Namespace) -> list[str]:
    device = resolve_cuda_device(args, "sam3")
    return ["--cuda-device", str(device)] if device is not None else []


def _molmo_cuda_args(args: argparse.Namespace) -> list[str]:
    device = resolve_cuda_device(args, "molmo")
    return ["--cuda-device", str(device)] if device is not None else []


def _resolve_dynamic_motion_config(args: argparse.Namespace) -> Any:
    from robots.libero.lento.motion import DynamicMotionConfig

    base = (
        DynamicMotionConfig.preset_dynamic_opt()
        if getattr(args, "dynamic_opt", False)
        else DynamicMotionConfig()
    )
    coarse = getattr(args, "coarse_step_clip", None)
    feedforward = getattr(args, "dynamic_feedforward", None)
    compact = getattr(args, "compact_grasp_prompt", None)
    return DynamicMotionConfig(
        coarse_step_clip=base.coarse_step_clip if coarse is None else coarse,
        dynamic_feedforward=(
            base.dynamic_feedforward if feedforward is None else bool(feedforward)
        ),
        compact_grasp_prompt=(
            base.compact_grasp_prompt if compact is None else bool(compact)
        ),
    )


def _spawn_vla_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Connect to Pi0.5 or launch its shared component server."""
    am = select_am(args, "libero")
    if am.endpoint:
        return None, make_rpc_client(am.endpoint)
    host, port = "127.0.0.1", pick_free_port()
    daemon = am.spawn_worker(
        [
            "-m",
            "components.models.openpi.server",
            "--embodiment",
            "libero",
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            *(["--model-path", am.checkpoint] if am.checkpoint else []),
            *am.model_arguments,
        ],
        output_dir,
        name="vla_server",
    )
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _make_model_client(rpc: RpcClient, wam: AMConfig | None) -> Any:
    """Bind the platform client and validate the worker before executing actions."""
    if wam is not None:
        from components.sim.libero.wam_client import LiberoWAMClient

        try:
            client = LiberoWAMClient(rpc)
            client.validate_libero()
        except Exception:
            rpc.close()
            raise
        return client
    from components.models.openpi.client import Pi05VLAClient

    return Pi05VLAClient(rpc, embodiment="libero")


def _resolve_cli_reset_protocol(args: argparse.Namespace) -> str:
    """Resolve effective reset protocol: lento defaults to 'xr3' parity, non-lento to 'upstream'."""
    explicit = getattr(args, "reset_protocol", None)
    if explicit is not None:
        return "xr3" if str(explicit) == "lento" else str(explicit)
    return "xr3" if getattr(args, "code_api", "default") == "lento" else "upstream"


def _spawn_env_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)

    host, port = "127.0.0.1", pick_free_port()
    device = resolve_cuda_device(args, "env")
    reset_protocol = _resolve_cli_reset_protocol(args)
    daemon = ProcessDaemon(
        name="env_server",
        cmd=[
            sys.executable,
            str(get_repo_root() / "components" / "sim" / "libero" / "env_server.py"),
            "--suite",
            args.suite,
            "--task",
            str(args.task),
            "--seed",
            str(args.seed),
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            "--reset-protocol",
            reset_protocol,
            *(["--cuda-device", str(device)] if device is not None else []),
        ],
        env_overrides={
            "LIBERO_TYPE": resolve_libero_type(args.suite, args.libero_type),
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
            "ROBOT_PLATFORM": "LIBERO",
        },
        log_path=str(output_dir / "env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _spawn_sam3_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    if getattr(args, "sam3_endpoint", None) is not None:
        return None, make_rpc_client(args.sam3_endpoint)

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


def _spawn_molmo_server(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Attach to an existing Molmo server or spawn a local Molmo daemon."""
    if getattr(args, "molmo_endpoint", None) is not None:
        return None, make_rpc_client(args.molmo_endpoint)

    host, port = "127.0.0.1", pick_free_port()
    daemon = ProcessDaemon(
        name="molmo_server",
        cmd=[
            sys.executable,
            str(get_repo_root() / "components" / "models" / "molmo" / "server.py"),
            "--transport",
            "http",
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            *_molmo_cuda_args(args),
        ],
        log_path=str(output_dir / "molmo_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _connect_fast_perception_server(
    args: argparse.Namespace,
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Attach to the FastPerception service used by Lento semantic mapping."""
    endpoint = getattr(args, "fast_perception_endpoint", None)
    if not endpoint:
        raise ValueError(
            "--code-api lento with --map requires --fast-perception-endpoint"
        )
    return None, make_rpc_client(endpoint)


def _molmo_clients(args: argparse.Namespace, rpc: RpcClient) -> dict[str, Any]:
    from components.models.molmo.client import MolmoClient

    clients: dict[str, Any] = {}
    if getattr(args, "planner", None) == "flash":
        clients["molmo_client"] = MolmoClient(rpc)
    elif (
        getattr(args, "code_api", "default") == "lento"
        and getattr(args, "pointing_mode", "pixel") == "molmo"
    ):
        clients["molmo_client"] = MolmoClient(rpc, point_mode="surface")
    if getattr(args, "geometry", False):
        from components.tools.rgbd.geometry.local_point_agent import LocalPointAgent

        clients["geometry_grounder"] = LocalPointAgent(
            MolmoClient(rpc, point_mode="native")
        )
    return clients


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Initialize every LIBERO component, or only ``components`` when given."""
    from components.models.fast_perception.client import FastPerceptionClient
    from components.models.sam3.client import Sam3Client
    from components.sim.libero.reset_seed import resolve_reset_protocol_id
    from robots.libero.env_client import LiberoEnvClient

    starters = {
        "env": lambda: _spawn_env_server(args, output_dir),
        "sam3": lambda: _spawn_sam3_server(args, output_dir),
        "molmo": lambda: _spawn_molmo_server(args, output_dir),
        "semantic_map": lambda: _connect_fast_perception_server(args),
    }
    is_lento = getattr(args, "code_api", "default") == "lento"
    is_local_env = getattr(args, "env_endpoint", None) is None
    reset_protocol = _resolve_cli_reset_protocol(args)
    expected_reset_protocol_id = resolve_reset_protocol_id(reset_protocol)
    required_reset_protocol = (
        expected_reset_protocol_id
        if (is_local_env or is_lento or reset_protocol != "upstream")
        else None
    )
    connectors = {
        "env": lambda rpc: {
            "env": LiberoEnvClient(
                rpc,
                expected_meta={
                    "suite": args.suite,
                    "task": args.task,
                    "seed": args.seed,
                    "max_episode_steps": args.max_episode_steps,
                },
                required_reset_protocol=required_reset_protocol,
            )
        },
        "sam3": lambda rpc: {"sam3_client": Sam3Client(rpc)},
        "molmo": lambda rpc: _molmo_clients(args, rpc),
        "semantic_map": lambda rpc: {
            "semantic_map_frontend": FastPerceptionClient(rpc)
        },
    }
    selected = {
        component["name"]
        for component in select_runtime_components(
            args, _resolve_dashboard(args)["runtime_components"], components
        )
    }
    wait_order = ["env", "sam3", "molmo", "semantic_map"]
    if selected.intersection({"vla", "wam"}):
        am = select_am(args, "libero")
        wam = am if am.is_wam else None
        policy_kind = "wam" if wam else "vla"
        starters[policy_kind] = lambda: (
            start_wam_service(wam, output_dir)
            if wam
            else _spawn_vla_server(args, output_dir)
        )
        connectors[policy_kind] = lambda rpc: {"model": _make_model_client(rpc, wam)}
        wait_order.append(policy_kind)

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
    for component in (name for name in wait_order if name in pending):
        daemon, rpc = pending[component]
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

    return list(owned_daemons.values()), runtime_kwargs
