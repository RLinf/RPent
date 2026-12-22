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

"""RoboColiseum robot extension — RobotSpec, CLI/config, runtime, and finalizer."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from components.tools.lento.runtime import (
    connect_grounder,
    connect_role_client,
    evaluate_stop_eligibility,
    inference_config_from_args,
)
from robots.robocoliseum.lento.prompts import (
    LENTO_PRIMITIVE_NAMES,
    build_robocoliseum_prompt_bundle,
)
from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.inference import InferenceContext
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import (
    select_runtime_components,
    stop_owned_daemons,
    try_spawn_server,
    try_wait_server,
)
from rpent.utils.config import (
    add_cuda_device_arg,
    get_repo_root,
    resolve_cuda_device,
)

if TYPE_CHECKING:
    from rpent.utils.daemon import ProcessDaemon
    from rpent.utils.rpc import RpcClient

DEFAULT_TASK = "g2op_if_pick_block_color"
DEFAULT_SEED = 1
DEFAULT_INSTANCE = 0
DEFAULT_EPISODE = 0
DEFAULT_MAX_EPISODE_STEPS = 6000
DEFAULT_ARM = "right"
ROBOCOLISEUM_ROBOT = "G2_omnipicker"
LAUNCHED_SERVER_TIMEOUT_S = 900.0
EXTERNAL_SERVER_TIMEOUT_S = 300.0


def get_robot_spec() -> RobotSpec:
    """Return the RoboColiseum robot descriptor, prompt bundle, and runner hooks."""
    return RobotSpec(
        name="robocoliseum",
        prompts=build_robocoliseum_prompt_bundle(),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        prepare_prompt_vars=_prepare_prompt_vars,
        resolve_dashboard=_resolve_dashboard,
        validate_args=_validate_args,
        finalize_run=finalize_robocoliseum_result,
        supports_no_am=True,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    state_output_dir: Path | str | None = None,
    **_: Any,
):
    """Build the Lento RoboColiseum toolkit over the connected environment client."""
    if mode != "evaluation":
        raise ValueError(f"RoboColiseum supports evaluation only, got mode={mode!r}")
    from robots.robocoliseum.lento.surface import LentoRoboColiseumToolkit

    return LentoRoboColiseumToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        default_arm=config.task_desc.get("default_arm", DEFAULT_ARM),
        pointing_mode=config.task_desc.get("pointing_mode", "molmo"),
        state_output_dir=state_output_dir or config.output_dir,
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    del use_dashboard
    add = parser.add_argument
    add("--robocoliseum-task", default=DEFAULT_TASK, help="Genie Sim task config name.")
    add("--robocoliseum-instance", type=int, default=DEFAULT_INSTANCE)
    add("--robocoliseum-episode", type=int, default=DEFAULT_EPISODE)
    add("--seed", type=int, default=DEFAULT_SEED)
    add("--max-episode-steps", type=int, default=DEFAULT_MAX_EPISODE_STEPS)
    add("--arm", choices=["left", "right"], default=DEFAULT_ARM)
    add("--env-endpoint", default=None, help="Existing RoboColiseum HTTP RPC URL.")
    add(
        "--robocoliseum-asset-root",
        default=os.environ.get("GENIESIM_ASSETS_PATH") or os.environ.get("SIM_ASSETS"),
        help="Genie Sim assets directory.",
    )
    add(
        "--robocoliseum-python",
        default=os.environ.get("ROBOCOLISEUM_PYTHON"),
        help="Python interpreter for the env server (default: current Python).",
    )
    add("--sim-gpu", type=int, default=None, help="Physical GPU index for Kit/PhysX.")
    add("--env-cuda-device", default=None)
    add("--code-api", choices=["lento"], default="lento")
    add("--pointing-mode", default="molmo", help="Only molmo is supported.")
    add("--map", action=argparse.BooleanOptionalAction, default=True)
    add_cuda_device_arg(parser, device_type=str)


def _validate_args(args: argparse.Namespace) -> None:
    if getattr(args, "explore", False):
        raise ValueError("RoboColiseum does not support --explore")
    for attr, expected, flag in (
        ("code_api", "lento", "--code-api"),
        ("policy_mode", "code", "--policy-mode"),
        ("planner", "stateless", "--planner"),
        ("pointing_mode", "molmo", "--pointing-mode"),
    ):
        val = getattr(args, attr, None if attr == "planner" else expected)
        if val != expected:
            raise ValueError(f"RoboColiseum requires {flag} {expected}, got {val!r}")
    task = str(getattr(args, "robocoliseum_task", "") or "")
    if not task or not task.isidentifier():
        raise ValueError(
            "--robocoliseum-task must be a valid Genie Sim configuration identifier"
        )
    for flag, attr in (
        ("--robocoliseum-instance", "robocoliseum_instance"),
        ("--robocoliseum-episode", "robocoliseum_episode"),
        ("--seed", "seed"),
        ("--sim-gpu", "sim_gpu"),
    ):
        if (val := getattr(args, attr, None)) is not None and (
            type(val) is not int or val < 0
        ):
            raise ValueError(f"{flag} must be a nonnegative integer")
    if (
        type(ms := getattr(args, "max_episode_steps", DEFAULT_MAX_EPISODE_STEPS))
        is not int
        or ms < 1
    ):
        raise ValueError("--max-episode-steps must be a positive integer")
    inf = inference_config_from_args(args)
    if not (inf.ruainfer_url or (inf.grounder and inf.grounder.url)):
        raise ValueError(
            "RoboColiseum requires Molmo grounding via --ruainfer-url or --grounder-url"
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
            "RoboColiseum with --map requires --ruainfer-url, --segmenter-url, or --segmenter-perceive-url"
        )
    if not getattr(args, "env_endpoint", None) and not getattr(
        args, "robocoliseum_asset_root", None
    ):
        raise ValueError(
            "--robocoliseum-asset-root (or GENIESIM_ASSETS_PATH) is required to launch env server"
        )


def _task_selection(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "task": str(args.robocoliseum_task),
        "instance": int(args.robocoliseum_instance),
        "episode": int(args.robocoliseum_episode),
        "seed": int(args.seed),
        "max_episode_steps": int(args.max_episode_steps),
    }


def _parse_config(args: argparse.Namespace) -> RunConfig:
    sel = _task_selection(args)
    # Dashboard sets the task after ``_validate_args`` has run.
    if not sel["task"].isidentifier():
        raise ValueError(f"invalid --robocoliseum-task: {sel['task']!r}")
    shared = {
        "default_arm": str(getattr(args, "arm", DEFAULT_ARM)),
        "code_api": "lento",
        "pointing_mode": str(getattr(args, "pointing_mode", "molmo")),
        "semantic_map_enabled": bool(getattr(args, "map", True)),
    }
    tag = (
        f"robocoliseum_{sel['task']}_i{sel['instance']}"
        f"_e{sel['episode']}_s{sel['seed']}"
    )
    out = (
        Path(args.output_dir)
        if getattr(args, "output_dir", None) is not None
        else get_repo_root() / "logs" / f"{datetime.now():%Y%m%d-%H:%M:%S}_{tag}"
    )
    td: dict[str, Any] = {
        "env": "robocoliseum",
        "robot": ROBOCOLISEUM_ROBOT,
        **sel,
        "instruction": None,
        **shared,
    }
    if getattr(args, "env_endpoint", None):
        td["env_endpoint"] = str(args.env_endpoint)
    return RunConfig(
        recipe_tag=tag,
        output_dir=out,
        prompt_vars={
            "robocoliseum_task": sel["task"],
            "robocoliseum_instance": sel["instance"],
            "robocoliseum_episode": sel["episode"],
            "seed": sel["seed"],
            "mode": "eval",
            "recipe_tag": tag,
            **shared,
        },
        task_desc=td,
        use_memory=False,
    )


def _component_specs(args: argparse.Namespace) -> tuple[dict[str, Any], ...]:
    return (
        {"name": "env", "label": "ENV", "scope": "unique"},
        *(
            ({"name": "molmo", "label": "Molmo", "scope": "shared"},)
            if getattr(args, "pointing_mode", "molmo") == "molmo"
            else ()
        ),
        *(
            ({"name": "semantic_map", "label": "Map", "scope": "shared"},)
            if getattr(args, "map", True)
            else ()
        ),
    )


def _resolve_dashboard(args: argparse.Namespace) -> DashboardSpec:
    return {
        "task": {
            "command": "/rpent-task",
            "usage": "/rpent-task <robocoliseum_task> <robocoliseum_instance> <robocoliseum_episode> <seed>",
            "fields": (
                {"name": "robocoliseum_task"},
                {"name": "robocoliseum_instance", "kind": "integer", "minimum": 0},
                {"name": "robocoliseum_episode", "kind": "integer", "minimum": 0},
                {"name": "seed", "kind": "integer", "minimum": 0},
            ),
            "display": "{robocoliseum_task} / inst {robocoliseum_instance} / ep {robocoliseum_episode} / seed {seed}",
            "output_slug": "{robocoliseum_task}_i{robocoliseum_instance}_e{robocoliseum_episode}_s{seed}",
        },
        "runtime_components": _component_specs(args),
        "primitives": LENTO_PRIMITIVE_NAMES,
    }


def _bundled_jazzy_dir(python_bin: str) -> Path | None:
    """Locate Isaac Sim's bundled ROS 2 Jazzy tree unless a Jazzy environment is sourced."""
    if os.environ.get("ROS_DISTRO") == "jazzy":
        return None
    rel = "lib/python*/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy"
    for base in dict.fromkeys(
        (Path(python_bin).parent.parent, Path(python_bin).resolve().parent.parent)
    ):
        for cand in sorted(base.glob(rel)):
            if cand.is_dir():
                return cand
    return None


def _env_server_env(python_bin: str, asset_root: Path) -> dict[str, str]:
    env = {"GENIESIM_ASSETS_PATH": str(asset_root), "SIM_ASSETS": str(asset_root)}
    if (jazzy := _bundled_jazzy_dir(python_bin)) is not None:
        for key, sub in (("LD_LIBRARY_PATH", "lib"), ("PYTHONPATH", "rclpy")):
            if (path := jazzy / sub).is_dir():
                existing = os.environ.get(key, "").split(os.pathsep)
                env[key] = os.pathsep.join(
                    dict.fromkeys(p for p in (str(path), *existing) if p)
                )
        env["ROS_DISTRO"] = os.environ.get("ROS_DISTRO") or "jazzy"
        env["RMW_IMPLEMENTATION"] = (
            os.environ.get("RMW_IMPLEMENTATION") or "rmw_fastrtps_cpp"
        )
    return env


def spawn_env_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Connect to ``--env-endpoint`` or spawn the Genie Sim RPC server subprocess."""
    from rpent.utils.daemon import ProcessDaemon, pick_free_port
    from rpent.utils.rpc import make_rpc_client
    from rpent.utils.rpc.http_rpc import HttpRpcClient

    if getattr(args, "env_endpoint", None) is not None:
        return None, make_rpc_client(str(args.env_endpoint))
    raw_assets = getattr(args, "robocoliseum_asset_root", None)
    if not raw_assets:
        raise ValueError(
            "--robocoliseum-asset-root (or GENIESIM_ASSETS_PATH) is required"
        )
    python_bin = str(getattr(args, "robocoliseum_python", None) or sys.executable)
    asset_root = Path(str(raw_assets)).expanduser().resolve()
    host, port = "127.0.0.1", pick_free_port()
    server_out = output_dir / "robocoliseum_env"
    server_out.mkdir(parents=True, exist_ok=True)
    sel = _task_selection(args)
    flags = {
        "host": host,
        "port": port,
        **sel,
        "output_dir": server_out,
        **(
            {"sim_gpu": args.sim_gpu}
            if getattr(args, "sim_gpu", None) is not None
            else {}
        ),
    }
    cmd = [
        python_bin,
        str(get_repo_root() / "components/sim/robocoliseum/env_server.py"),
        *(
            tok
            for k, v in flags.items()
            for tok in (f"--{k.replace('_', '-')}", str(v))
        ),
        "--parent-watch",
    ]
    env_overrides = _env_server_env(python_bin, asset_root)
    sim_gpu = getattr(args, "sim_gpu", None)
    dev = resolve_cuda_device(args, "env")
    if dev is not None and sim_gpu is None:
        env_overrides["CUDA_VISIBLE_DEVICES"] = str(dev)
    daemon = ProcessDaemon(
        "robocoliseum_env_server",
        cmd,
        env_overrides=env_overrides,
        log_path=str(output_dir / "robocoliseum_env_server.log"),
    )
    if sim_gpu is not None:
        daemon.subprocess_env.pop("CUDA_VISIBLE_DEVICES", None)
    daemon.subprocess_env.pop("SIM_REPO_ROOT", None)
    rpc = HttpRpcClient(f"http://{host}:{port}")
    daemon.start()
    return daemon, rpc


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[Any], dict[str, Any]]:
    """Start or connect RoboColiseum runtime components using the CLI-injected InferenceContext."""
    from components.models.molmo.client import MolmoClient
    from robots.robocoliseum.env_client import RoboColiseumEnvClient

    selected = {
        c["name"]
        for c in select_runtime_components(args, _component_specs(args), components)
    }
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

    owned: dict[str, ProcessDaemon] = {}
    kw: dict[str, Any] = {}
    try:
        if "env" in selected:
            daemon, rpc = try_spawn_server(
                owned,
                dashboard_events,
                "env",
                lambda: spawn_env_server(args, output_dir),
            )
            expected = _task_selection(args)
            kw.update(
                try_wait_server(
                    owned,
                    dashboard_events,
                    "env",
                    rpc,
                    daemon,
                    LAUNCHED_SERVER_TIMEOUT_S
                    if daemon is not None
                    else EXTERNAL_SERVER_TIMEOUT_S,
                    post_fn=lambda: {
                        "env": RoboColiseumEnvClient(rpc, expected_meta=expected)
                    },
                )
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
    except BaseException:
        if (env := kw.get("env")) is not None:
            try:
                env.close()
            except Exception:
                pass
        stop_owned_daemons(owned, dashboard_events)
        raise
    return list(owned.values()), kw


def _prepare_prompt_vars(
    args: argparse.Namespace, config: RunConfig, runtime_kwargs: dict[str, Any]
) -> dict[str, Any]:
    del args
    env = runtime_kwargs.get("env")
    if (
        env is None
        or not hasattr(env, "get_task_language")
        or not (text := env.get_task_language())
    ):
        return {}
    instr = str(text)
    config.task_desc["instruction"] = config.task_desc.get("instruction") or instr
    return {"task_language": instr}


def finalize_robocoliseum_result(context: RunFinalizationContext) -> Path:
    """Validate the toolkit's sealed verdict against stop evidence and write result.json."""
    metrics = dict(context.environment_metrics)
    eligible, reason, _, stop_info = evaluate_stop_eligibility(
        context, reject_agent_error=False
    )
    sealed = metrics.pop("sealed_verdict", None)
    expected_ep = metrics.get("episode_id")
    verdict_ok = (
        isinstance(sealed, Mapping)
        and isinstance(sealed.get("task_success"), bool)
        and (expected_ep is None or sealed.get("episode_id") == expected_ep)
    )
    if eligible and verdict_ok:
        from robots.robocoliseum.lento.surface import project_verdict_fields

        assert isinstance(sealed, Mapping)
        env_ok: bool | None = bool(sealed["task_success"])
        metrics["native_task_status"] = project_verdict_fields(sealed)
        for k in ("control_steps", "scores", "termination"):
            if sealed.get(k) is not None:
                metrics[k] = (
                    dict(sealed[k]) if isinstance(sealed[k], Mapping) else sealed[k]
                )
    else:
        env_ok = None
        metrics["execution_interrupted"] = True
        metrics["unclean_stop_reason"] = metrics.get("unclean_stop_reason") or (
            (
                "scoring_failed"
                if metrics.get("scoring_error")
                else "missing_sealed_verdict"
            )
            if eligible
            else (context.cancelled_reason or reason)
        )
        diag = (
            bool(sealed["task_success"])
            if (not eligible and verdict_ok and isinstance(sealed, Mapping))
            else (
                bool(context.environment_success)
                if context.environment_success is not None
                else None
            )
        )
        if diag is not None:
            metrics.setdefault("diagnostic_native_task_success", diag)

    record: dict[str, Any] = {
        "robot": context.robot_name,
        "task": dict(context.task_desc),
        "environment_success": env_ok,
        "environment_result_available": env_ok is not None,
        "agent_error": context.agent_error,
        "elapsed_s": round(context.elapsed_s, 1),
        "planner": {
            "backend": context.planner,
            "model": context.model,
            "reasoning_effort": context.reasoning_effort,
            "max_turns": context.max_turns,
        },
        "planner_timeout_s": context.planner_timeout_s,
        "finish": dict(context.finish_result) if context.finish_result else None,
        "stats": dict(context.stats),
        "metrics": metrics,
    }
    if stop_info is not None:
        record["stop_info"] = stop_info
    return write_json_atomic(context.output_dir / "result.json", record)
