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

"""VLABench RobotSpec: CLI options, validation, runtime launch, and finalization."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from components.sim.vlabench.contracts import (
    DEFAULT_EPISODE_STEPS,
    DEFAULT_TRACK,
    VLABENCH_ROBOT,
)
from components.tools.lento.runtime import (
    connect_grounder,
    connect_role_client,
    evaluate_stop_eligibility,
    inference_config_from_args,
)
from robots.vlabench.env_client import VLABenchEnvClient
from robots.vlabench.lento.prompts import (
    NO_GROUND_PRIMITIVES,
    PRIMITIVES,
    build_vlabench_prompt_bundle,
)
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import (
    select_runtime_components,
    stop_owned_daemons,
    try_spawn_server,
    try_wait_server,
)
from rpent.utils.config import add_cuda_device_arg, get_repo_root, resolve_cuda_device

if TYPE_CHECKING:
    from rpent.dashboard.events import DashboardEventSink
    from rpent.tools.toolkit import Toolkit
    from rpent.utils.daemon import ProcessDaemon
    from rpent.utils.rpc import RpcClient

LAUNCHED_SERVER_TIMEOUT_S, EXTERNAL_SERVER_TIMEOUT_S = 900.0, 300.0
# (planner, policy_mode): Python cells, or direct tool calls to the same primitives.
_SUPPORTED_MODES = frozenset((("stateless", "code"), ("api", "tools")))
_GRADEABLE = frozenset(
    (
        "finish_requested",
        "native_task_success",
        "budget_exhausted",
        "environment_terminal",
        "cell_budget",
    )
)


def add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    """Add VLABench task, resource, and service CLI options."""
    add = parser.add_argument
    add("--task-name", required=not use_dashboard, help="VLABench task name.")
    add("--track", default=DEFAULT_TRACK, help="Official evaluation track.")
    add("--episode-index", type=int, default=0, help="Episode index within track.")
    add("--seed", type=int, default=42, help="Run seed.")
    add("--eval-unseen", action="store_true", help="Use the unseen-object split.")
    add("--max-episode-steps", type=int, default=None, help="Episode step budget.")
    add("--vlabench-root", default=os.environ.get("VLABENCH_ROOT"))
    add("--vlabench-asset-root", default=os.environ.get("VLABENCH_ASSET_ROOT"))
    add("--vlabench-python", default=os.environ.get("VLABENCH_PYTHON"))
    add("--env-endpoint", default=None, help="Existing env server URL.")
    add("--env-cuda-device", default=None, help="CUDA_VISIBLE_DEVICES for env server.")
    add("--code-api", choices=["lento"], default="lento")
    add("--pointing-mode", choices=["molmo", "none"], default="molmo")
    add("--map", action=argparse.BooleanOptionalAction, default=True)
    add_cuda_device_arg(parser, device_type=str)


def _validate_policy_and_roles(args: argparse.Namespace) -> None:
    mode = (getattr(args, "planner", None), getattr(args, "policy_mode", "tools"))
    if getattr(args, "explore", False) or mode not in _SUPPORTED_MODES:
        raise ValueError(
            "VLABench supports evaluation with --planner stateless --policy-mode "
            f"code or --planner api --policy-mode tools, got {mode}"
        )
    cfg = inference_config_from_args(args)
    exp_g = bool(cfg.grounder and cfg.grounder.url)
    exp_p = bool(
        "perceive" in cfg.named_endpoints and cfg.named_endpoints["perceive"].url
    )
    if args.pointing_mode == "molmo" and not (cfg.ruainfer_url or exp_g):
        raise ValueError(
            "--pointing-mode molmo requires --ruainfer-url or --grounder-url"
        )
    if args.pointing_mode == "none" and exp_g:
        raise ValueError("--grounder-url requires --pointing-mode molmo")
    if not args.map and exp_p:
        raise ValueError("--segmenter-perceive-url cannot be combined with --no-map")
    has_seg = bool(cfg.ruainfer_url or (cfg.segmenter and cfg.segmenter.url) or exp_p)
    if args.map and not has_seg:
        raise ValueError("--map requires --ruainfer-url, --segmenter-url, or --no-map")


def validate_args(args: argparse.Namespace) -> None:
    """Reject incomplete or inconsistent CLI options before any service starts."""
    if args.episode_index is not None and args.episode_index < 0:
        raise ValueError("--episode-index must be nonnegative")
    if args.seed is not None and args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    if args.max_episode_steps is not None and args.max_episode_steps <= 0:
        raise ValueError("--max-episode-steps must be a positive integer")
    _validate_policy_and_roles(args)
    if args.env_endpoint is None:
        req = (
            ("--vlabench-root", args.vlabench_root),
            ("--vlabench-asset-root", args.vlabench_asset_root),
        )
        if missing := [flag for flag, val in req if not val]:
            raise ValueError(f"{' and '.join(missing)} required to launch env server")


def parse_config(args: argparse.Namespace) -> RunConfig:
    """Derive run identifiers, prompt variables, and task description."""
    if not args.task_name:
        raise ValueError("--task-name is required")
    tag = f"vlabench_{args.task_name}_e{args.episode_index}_s{args.seed}"
    raw = getattr(args, "output_dir", None)
    out = (
        Path(raw)
        if raw is not None
        else get_repo_root() / "logs" / f"{datetime.now():%Y%m%d-%H:%M:%S}_{tag}"
    )
    common = {
        "task_name": args.task_name,
        "track": args.track,
        "episode_index": args.episode_index,
        "seed": args.seed,
        "code_api": args.code_api,
        "pointing_mode": args.pointing_mode,
        "semantic_map_enabled": bool(args.map),
    }
    return RunConfig(
        recipe_tag=tag,
        output_dir=out,
        prompt_vars={
            **common,
            "mode": "eval",
            "recipe_tag": tag,
            "stateless_backend": getattr(args, "stateless_backend", "codex"),
        },
        use_memory=False,
        task_desc={
            "env": "vlabench",
            "robot": VLABENCH_ROBOT,
            **common,
            "eval_unseen": args.eval_unseen,
            "instruction": None,
            "max_episode_steps": args.max_episode_steps or DEFAULT_EPISODE_STEPS,
        },
    )


def finalize_run(context: RunFinalizationContext) -> Path:
    """Write VLABench task identity and environment-authoritative run results."""
    metrics = dict(context.environment_metrics)
    clean, reason, cat, stop_info = evaluate_stop_eligibility(context)
    fin = context.finish_result or {}
    acc = fin.get("_finish") is True and fin.get("stop_reason") == "finish_requested"
    raw = fin.get("status") if acc else None
    fin_st = str(raw) if raw in ("success", "failure", "stuck") else (raw and "other")
    elig = clean and reason in _GRADEABLE and (reason != "finish_requested" or acc)
    eff_ok = context.environment_success if elig else None
    if not elig:
        metrics["execution_interrupted"] = True
        unclean = metrics.get("unclean_stop_reason") or context.cancelled_reason
        metrics["unclean_stop_reason"] = unclean or reason
        if context.environment_success is not None:
            metrics.setdefault(
                "diagnostic_native_task_success", bool(context.environment_success)
            )
    txs = sorted(
        p.name for p in context.output_dir.glob("transcript*.json") if p.is_file()
    )
    return write_json_atomic(
        context.output_dir / "result.json",
        {
            "schema_version": "1.0",
            "robot": "vlabench",
            "task": dict(context.task_desc),
            "success": eff_ok,
            "environment_success": eff_ok,
            "environment_result_available": eff_ok is not None,
            "valid": elig and isinstance(eff_ok, bool),
            "finish_accepted": acc,
            "finish_status": fin_st,
            "planner_error": cat == "error",
            "termination_reason": reason,
            "termination_category": cat,
            "stop_info": stop_info,
            "elapsed_s": round(context.elapsed_s, 3),
            "planner": {
                "backend": context.planner,
                "model": context.model,
                "reasoning_effort": context.reasoning_effort,
                "max_turns": context.max_turns,
                "timeout_s": context.planner_timeout_s,
            },
            "metrics": metrics,
            "evidence": {"transcripts": txs},
        },
    )


def _runtime_component_specs(args: argparse.Namespace) -> tuple[dict[str, Any], ...]:
    specs = [{"name": "env", "label": "ENV", "scope": "unique"}]
    if args.pointing_mode == "molmo":
        specs.append({"name": "molmo", "label": "Molmo", "scope": "shared"})
    if args.map:
        specs.append({"name": "semantic_map", "label": "Map", "scope": "shared"})
    return tuple(specs)


def spawn_env_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    """Launch the VLABench environment server or connect to ``--env-endpoint``."""
    from rpent.utils.daemon import ProcessDaemon, pick_free_port
    from rpent.utils.rpc import make_rpc_client
    from rpent.utils.rpc.http_rpc import HttpRpcClient

    if args.env_endpoint is not None:
        return None, make_rpc_client(args.env_endpoint)
    host, port = "127.0.0.1", pick_free_port()
    srv = str(get_repo_root() / "components/sim/vlabench/env_server.py")
    cmd = [args.vlabench_python or sys.executable, srv]
    for flag, val in (
        ("--task-name", args.task_name),
        ("--track", args.track),
        ("--episode-index", args.episode_index),
        ("--seed", args.seed),
        ("--vlabench-root", Path(args.vlabench_root).expanduser()),
        ("--asset-root", Path(args.vlabench_asset_root).expanduser()),
        ("--transport", "http"),
        ("--host", host),
        ("--port", port),
    ):
        cmd.extend((flag, str(val)))
    if args.max_episode_steps is not None:
        cmd.extend(("--max-episode-steps", str(args.max_episode_steps)))
    cmd.append("--parent-watch")
    if args.eval_unseen:
        cmd.append("--eval-unseen")
    dev = resolve_cuda_device(args, "env")
    ov = {"CUDA_VISIBLE_DEVICES": str(dev)} if dev is not None else {}
    log = str(output_dir / "vlabench_env_server.log")
    d = ProcessDaemon("vlabench_env_server", cmd, env_overrides=ov, log_path=log)
    d.start()
    return d, HttpRpcClient(f"http://{host}:{port}")


def init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[Any], dict[str, Any]]:
    """Start selected VLABench runtime components and return owned daemons + kwargs."""
    from components.models.fast_perception.client import FastPerceptionClient
    from components.models.molmo.client import MolmoClient

    specs = _runtime_component_specs(args)
    selected = {c["name"] for c in select_runtime_components(args, specs, components)}
    roles, grounder, seg = selected & {"molmo", "semantic_map"}, None, None
    if roles:
        ctx = getattr(args, "inference_context", None)
        if ctx is None:
            raise ValueError("inference_context not configured; pass --ruainfer-url")
        if "molmo" in roles and (grounder := ctx.grounder) is None:
            raise ValueError("grounder endpoint not configured; pass --grounder-url")
        if "semantic_map" in roles and (seg := ctx.named_segmenter("perceive")) is None:
            raise ValueError("segmenter endpoint not configured; pass --segmenter-url")
    owned: dict[str, ProcessDaemon] = {}
    kw: dict[str, Any] = {}
    ev = dashboard_events
    try:
        if "env" in selected:
            d, rpc = try_spawn_server(
                owned, ev, "env", lambda: spawn_env_server(args, output_dir)
            )
            t = LAUNCHED_SERVER_TIMEOUT_S if d else EXTERNAL_SERVER_TIMEOUT_S
            ec_kw = {
                "task_name": args.task_name,
                "track": args.track,
                "episode_index": args.episode_index,
                "seed": args.seed,
                "eval_unseen": args.eval_unseen,
                "max_episode_steps": args.max_episode_steps,
            }

            def _mk_env() -> dict[str, Any]:
                return {"env": VLABenchEnvClient(rpc, **ec_kw)}

            kw.update(try_wait_server(owned, ev, "env", rpc, d, t, post_fn=_mk_env))
        if grounder is not None:
            connect_grounder(ev, grounder)
            kw["molmo_client"] = MolmoClient(grounder, point_mode="surface")
        if seg is not None:
            connect_role_client(
                ev,
                "semantic_map",
                seg,
                expected_role="segmenter",
                required_capability="perceive",
            )
            kw["semantic_map_frontend"] = FastPerceptionClient(seg)
    except BaseException:
        if "env" in kw:
            with suppress(Exception):
                kw["env"].close()
        if owned:
            stop_owned_daemons(owned, ev)
        raise
    return list(owned.values()), kw


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
    mode: str = "evaluation",
    state_output_dir: Path | str | None = None,
    **_: Any,
) -> Toolkit:
    """Return the VLABench toolkit for the current evaluation session."""
    from robots.vlabench.lento.surface import VLABenchToolkit

    p = config.task_desc.get("pointing_mode") or config.prompt_vars.get(
        "pointing_mode", "molmo"
    )
    return VLABenchToolkit(
        runtime_kwargs=runtime_kwargs,
        dashboard_events=dashboard_events,
        pointing_mode=p,
        state_output_dir=state_output_dir or config.output_dir,
        mode=mode,
    )


def _prepare_prompt_vars(
    args: argparse.Namespace, config: RunConfig, runtime_kwargs: dict[str, Any]
) -> dict[str, Any]:
    env = runtime_kwargs.get("env")
    if args.max_episode_steps is None and env is not None:
        srv_steps = (getattr(env, "server_meta", None) or {}).get("max_episode_steps")
        if type(srv_steps) is int and srv_steps > 0:
            config.task_desc["max_episode_steps"] = srv_steps
    lang = env.get_task_language() if env and hasattr(env, "get_task_language") else ""
    if not lang:
        return {}
    instr = str(lang)
    config.task_desc["instruction"] = config.task_desc.get("instruction") or instr
    return {"task_language": instr}


def resolve_dashboard(args: argparse.Namespace) -> DashboardSpec:
    """Describe the Dashboard task form and runtime components."""
    prims = NO_GROUND_PRIMITIVES if args.pointing_mode == "none" else PRIMITIVES
    return {
        "task": {
            "command": "/rpent-task",
            "usage": "/rpent-task <task_name> <episode_index> <seed>",
            "fields": (
                {"name": "task_name"},
                {"name": "episode_index", "kind": "integer", "minimum": 0},
                {"name": "seed", "kind": "integer", "minimum": 0},
            ),
            "display": "{task_name} / episode {episode_index} / seed {seed}",
            "output_slug": "{task_name}_e{episode_index}_s{seed}",
        },
        "runtime_components": _runtime_component_specs(args),
        "primitives": prims,
    }


def get_robot_spec() -> RobotSpec:
    """Return the VLABench robot spec."""
    return RobotSpec(
        name="vlabench",
        prompts=build_vlabench_prompt_bundle(),
        add_cli_args=add_cli_args,
        parse_config=parse_config,
        init_runtime=init_runtime,
        prepare_prompt_vars=_prepare_prompt_vars,
        resolve_dashboard=resolve_dashboard,
        validate_args=validate_args,
        finalize_run=finalize_run,
    )
