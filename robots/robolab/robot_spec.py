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

"""RPent registration and process ownership for RoboLab."""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from robots.robolab.lento.prompts import PRIMITIVES, build_robolab_prompt_bundle
from rpent.components.models.backends import add_am_args, select_am
from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.memory import MemoryManager
from rpent.memory.source import prepare_explicit_source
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

ROBOLAB_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task> <seed>",
        "fields": (
            {"name": "task", "suggestions": ("BananaInBowlTask",)},
            {"name": "seed", "kind": "integer", "minimum": 0},
        ),
        "display": "{task} / seed {seed}",
        "output_slug": "{task}_s{seed}",
    },
    "runtime_components": (
        {"name": "env", "label": "ENV", "scope": "unique"},
        {"name": "vla", "label": "VLA", "scope": "shared", "role": "action_model"},
    ),
    "primitives": ("view_env_state", "pi05_act", "execute_action"),
}


def get_robot_spec() -> RobotSpec:
    """Register RoboLab as a simulated RPent robot."""
    return RobotSpec(
        name="robolab",
        supports_no_am=True,
        prompts=build_robolab_prompt_bundle(),
        prepare_prompt_vars=_prepare_prompt_vars,
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        prepare_memory=_prepare_memory,
        validate_args=_validate_args,
        resolve_dashboard=_resolve_dashboard,
        finalize_run=finalize_run,
    )


def _resolve_dashboard(args: argparse.Namespace) -> DashboardSpec:
    """Expose only the components and tools enabled for this session."""
    if args.code_api == "lento":
        return {
            **ROBOLAB_DASHBOARD_SPEC,
            "runtime_components": (
                ROBOLAB_DASHBOARD_SPEC["runtime_components"][0],
                {"name": "molmo", "label": "Molmo", "scope": "shared"},
                *(
                    ({"name": "semantic_map", "label": "Map", "scope": "shared"},)
                    if args.map
                    else ()
                ),
            ),
            "frame_channels": tuple(
                {"name": n, "label": n, "artifact": f"{n}_rgb.png"}
                for n in ("agentview", "wrist")
            ),
            "primitives": PRIMITIVES,
        }
    if args.policy_backend == "pi05" and not getattr(args, "no_am", False):
        return ROBOLAB_DASHBOARD_SPEC
    return {
        **ROBOLAB_DASHBOARD_SPEC,
        "runtime_components": tuple(
            component
            for component in ROBOLAB_DASHBOARD_SPEC["runtime_components"]
            if component["name"] != "vla"
        ),
        "primitives": tuple(
            name for name in ROBOLAB_DASHBOARD_SPEC["primitives"] if name != "pi05_act"
        ),
    }


def _prepare_prompt_vars(
    args: argparse.Namespace, config: RunConfig, runtime_kwargs: dict[str, Any]
) -> dict:
    if args.code_api != "lento":
        return {}
    return {"task_language": runtime_kwargs["env"].get_task_language()}


def finalize_run(context: RunFinalizationContext) -> Path:
    """Record benchmark success separately from the planner's finish status."""
    native_success = context.environment_metrics.get("success")
    record = {
        "task": context.task_desc["task"],
        "seed": context.task_desc["seed"],
        "success": native_success,
        "environment_result_available": native_success is not None,
        "agent_error_present": context.agent_error is not None,
        "elapsed_s": round(context.elapsed_s, 1),
        "planner": {"backend": context.planner, "model": context.model},
    }
    if context.task_desc.get("code_api") == "lento":
        from components.tools.lento.runtime import evaluate_stop_eligibility

        eligible, reason, _, stop = evaluate_stop_eligibility(
            context, reject_agent_error=False
        )
        metrics = context.environment_metrics
        verdict = metrics.get("sealed_verdict")
        available = bool(
            eligible and verdict and verdict["episode_id"] == metrics["episode_id"]
        )
        record.update(
            code_api="lento",
            stop_reason=reason,
            stop_info=stop,
            execution_certain=bool(
                stop
                and stop["execution_certain"]
                and not metrics.get("execution_interrupted")
            ),
            environment_result_available=available,
            success=(verdict["task_success"] is True) if available else None,
            native_task_success=verdict["task_success"] if available else None,
            environment_metrics=metrics,
        )
    return write_json_atomic(context.output_dir / "result.json", record)


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
):
    """Build the RoboLab toolkit for one episode."""
    if config.prompt_vars.get("code_api") == "lento":
        from robots.robolab.lento.surface import LentoRoboLabToolkit

        return LentoRoboLabToolkit(
            runtime_kwargs=runtime_kwargs,
            dashboard_events=dashboard_events,
            state_output_dir=config.output_dir,
        )
    from robots.robolab.toolkit import RoboLabToolkit

    return RoboLabToolkit(
        **runtime_kwargs,
        dashboard_events=dashboard_events,
        memory=MemoryManager(config.prompt_vars["memory_dir"])
        if config.use_memory
        else None,
        output_dir=config.output_dir,
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.add_argument(
        "--task", required=not use_dashboard, help="RoboLab benchmark task class"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sim-python",
        default=sys.executable,
        help="Python with Isaac Lab and an external RoboLab source checkout installed",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Isaac Lab device in the visible CUDA namespace; explicit service GPU "
        "selection uses cuda:0 within its mask",
    )
    add_cuda_device_arg(parser)
    parser.add_argument(
        "--env-cuda-device",
        type=int,
        default=None,
        help="GPU ordinal for the local RoboLab environment. Defaults to "
        "--cuda-device, then the service environment/default.",
    )
    parser.add_argument("--code-api", choices=("default", "lento"), default="default")
    parser.add_argument(
        "--map",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refresh the Lento semantic map",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=6000,
        help="Native control-step budget for Lento",
    )
    add_am_args(parser, platform="robolab")
    parser.add_argument(
        "--policy-backend",
        choices=("pi05", "none"),
        default="pi05",
        help="Use Pi0.5 or native direct actions only",
    )
    parser.add_argument("--env-endpoint", default=None)


def _parse_config(args: argparse.Namespace) -> RunConfig:
    if not args.task or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.task):
        raise ValueError("--task must be a RoboLab benchmark task class name")
    if args.seed < 0:
        raise ValueError("--seed must be nonnegative")

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = (
            get_repo_root() / "logs" / f"{timestamp}_robolab_{args.task}_s{args.seed}"
        )
    memory_dir = (
        Path(args.memory_dir).expanduser().resolve()
        if getattr(args, "memory_dir", None)
        else get_memory_dir("robolab")
    )
    lento = args.code_api == "lento"
    extra = (
        {
            "code_api": "lento",
            "semantic_map_enabled": args.map,
            "pointing_mode": "molmo",
        }
        if lento
        else {}
    )
    return RunConfig(
        use_memory=not lento,
        recipe_tag=f"{args.task}_s{args.seed}",
        output_dir=Path(output_dir),
        prompt_vars={
            **extra,
            "task": args.task,
            "seed": args.seed,
            "policy_backend": "none"
            if lento or getattr(args, "no_am", False)
            else args.policy_backend,
            "memory_dir": str(memory_dir),
            "output_dir": str(output_dir),
        },
        task_desc={"task": args.task, "seed": args.seed, **extra},
        enable_direct_action=not lento,
    )


def _validate_args(args: argparse.Namespace) -> None:
    if args.code_api == "lento":
        from components.tools.lento.runtime import inference_config_from_args

        if (
            args.planner != "stateless"
            or args.policy_mode != "code"
            or getattr(args, "explore", False)
        ):
            raise ValueError(
                "RoboLab Lento requires --planner stateless --policy-mode code without exploration"
            )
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
        return
    if args.policy_backend == "none":
        for field in (
            "am_endpoint",
            "am_checkpoint",
            "am_python",
            "am_root",
            "am_cuda_device",
            "pi05_repo_id",
            "pi05_norm_stats_path",
        ):
            if getattr(args, field, None) is not None:
                raise ValueError(
                    f"--{field.replace('_', '-')} requires --policy-backend pi05"
                )
        return
    am = select_am(args, "robolab")
    if not am.endpoint and not am.checkpoint:
        raise ValueError("Pi0.5 requires --am-checkpoint or PI05_CHECKPOINT_PATH")


def _prepare_memory(args: argparse.Namespace, config: RunConfig) -> None:
    """Use local notes by default, or materialize an explicit memory repository."""
    if getattr(args, "memory_repo", None) is not None:
        root = prepare_explicit_source(args.memory_repo, "robolab")
        config.prompt_vars["memory_dir"] = str(root)
        args.memory_dir = str(root)
        return
    Path(config.prompt_vars["memory_dir"]).mkdir(parents=True, exist_ok=True)


def _process_env(args: argparse.Namespace) -> dict[str, str]:
    paths = [str(get_repo_root())]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    result = {
        "PYTHONPATH": os.pathsep.join(paths),
        "OMNI_KIT_ACCEPT_EULA": "Y",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }
    device = resolve_cuda_device(args, "env")
    if device is not None:
        result["CUDA_VISIBLE_DEVICES"] = str(device)
    return result


def _spawn_env(args: argparse.Namespace, output_dir: Path):
    if args.env_endpoint:
        return None, make_rpc_client(args.env_endpoint)
    sim_python = Path(os.path.abspath(Path(args.sim_python).expanduser()))
    if not sim_python.is_file():
        raise FileNotFoundError(f"RoboLab simulator Python not found: {sim_python}")
    env_overrides = _process_env(args)
    device = args.device
    if resolve_cuda_device(args, "env") is not None and device.startswith("cuda"):
        device = "cuda:0"
    host, port = "127.0.0.1", pick_free_port()

    class RoboLabDaemon(ProcessDaemon):
        """Allow RLinf's 30-second actor close before the normal shutdown grace period."""

        def stop(self, timeout: float = 45.0) -> None:
            super().stop(timeout=timeout)

    daemon = RoboLabDaemon(
        name="env_server",
        cmd=[
            str(sim_python),
            str(get_repo_root() / "robots" / "robolab" / "env_server.py"),
            "--task",
            args.task,
            "--seed",
            str(args.seed),
            "--device",
            device,
            "--output-dir",
            str(output_dir / "native"),
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
            *(
                [
                    "--lento-extensions",
                    "--max-episode-steps",
                    str(args.max_episode_steps),
                ]
                if args.code_api == "lento"
                else []
            ),
        ],
        env_overrides=env_overrides,
        log_path=str(output_dir / "env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _spawn_vla(args: argparse.Namespace, output_dir: Path):
    am = select_am(args, "robolab")
    if am.endpoint:
        return None, make_rpc_client(am.endpoint)
    host, port = "127.0.0.1", pick_free_port()
    daemon = am.spawn_worker(
        [
            "-m",
            "components.models.openpi.server",
            "--embodiment",
            "robolab",
            "--model-path",
            am.checkpoint,
            *am.model_arguments,
            "--host",
            host,
            "--port",
            str(port),
            "--parent-watch",
        ],
        output_dir,
        name="vla_server",
        env_overrides={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
    )
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    from components.models.openpi.client import Pi05VLAClient
    from robots.robolab.env_client import RoboLabEnvClient

    lento = args.code_api == "lento"
    selected = {
        component["name"]
        for component in select_runtime_components(
            args, _resolve_dashboard(args)["runtime_components"], components
        )
    }
    starters = {"env": _spawn_env, "vla": _spawn_vla}
    pending = {}
    owned: dict[str, ProcessDaemon] = {}
    for name in ("env", "vla"):
        if name in selected:
            pending[name] = try_spawn_server(
                owned,
                dashboard_events,
                name,
                lambda name=name: starters[name](args, output_dir),
            )
    runtime: dict[str, Any] = {"model": None}
    for name in ("env", "vla"):
        if name not in pending:
            continue
        daemon, rpc = pending[name]
        if name == "env":
            post = partial(
                RoboLabEnvClient,
                rpc,
                expected_meta={
                    "task": args.task,
                    "seed": args.seed,
                    **({"max_episode_steps": args.max_episode_steps} if lento else {}),
                },
            )
        else:
            post = partial(Pi05VLAClient, rpc, embodiment="robolab")
        connected = try_wait_server(
            owned,
            dashboard_events,
            name,
            rpc,
            daemon,
            900.0 if name == "env" else 1800.0,
            post_fn=post,
        )
        runtime["env" if name == "env" else "model"] = connected
    if lento:
        try:
            _connect_lento(args, selected, dashboard_events, runtime)
        except BaseException:
            stop_owned_daemons(owned, dashboard_events)
            raise
    return list(owned.values()), runtime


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
