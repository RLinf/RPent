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

"""RoboPaint robot extension — RobotSpec factory, toolkit factory, and runtime hooks."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from components.tools.lento.runtime import (
    connect_grounder,
    inference_config_from_args,
)
from robots.robopaint.env_client import DEFAULT_COLLECT_TIMEOUT_S, validate_grading_args
from robots.robopaint.lento.prompts import build_robopaint_prompt_bundle
from robots.robopaint.result import finalize_robopaint_result
from rpent.dashboard.events import DashboardEventSink
from rpent.inference import InferenceContext
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.utils.config import get_repo_root

if TYPE_CHECKING:
    from rpent.utils.daemon import ProcessDaemon

ROBOPAINT_DEFAULT_MAX_CELLS = 800


def get_robot_spec() -> RobotSpec:
    """Return the RoboPaint robot descriptor, prompt bundle, and runner hooks."""
    return RobotSpec(
        name="robopaint",
        prompts=build_robopaint_prompt_bundle(),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        prepare_prompt_vars=_prepare_prompt_vars,
        resolve_dashboard=None,
        validate_args=_validate_args,
        finalize_run=finalize_robopaint_result,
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
    """Build the RoboPaint toolkit over the connected service client."""
    if mode != "evaluation":
        raise ValueError(f"RoboPaint supports evaluation only, got {mode!r}")
    if (api := config.task_desc.get("code_api", "lento")) != "lento":
        raise ValueError(f"RoboPaint only supports --code-api lento, got {api!r}")
    from robots.robopaint.lento.surface import LentoRoboPaintToolkit

    td = config.task_desc
    instr = str(
        config.prompt_vars.get("task_instruction") or td.get("task_instruction") or ""
    )
    env = runtime_kwargs["env"]
    try:
        return LentoRoboPaintToolkit(
            env=env,
            target_image=td["target_image"],
            dashboard_events=dashboard_events,
            task_instruction=instr,
            task_id=config.recipe_tag,
            pointing_mode=td.get("pointing_mode", "molmo"),
            molmo_client=runtime_kwargs.get("molmo_client"),
            state_output_dir=state_output_dir or config.output_dir,
            collect_python=td.get("collect_python"),
        )
    except BaseException:
        try:
            env.close()
        except Exception:
            pass
        raise


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    req, add = not use_dashboard, parser.add_argument
    add("--code-api", choices=["lento"], default="lento")
    add("--env-endpoint", default=None, required=req, help="RoboPaint HTTP URL.")
    add("--target-image", type=Path, default=None, required=req, help="Target PNG.")
    add("--task-instruction", default="", help="Override /spec task_text.")
    add("--task-name", default=None, help="Task label for output dir.")
    add("--pointing-mode", choices=["molmo", "none"], default="molmo")
    add("--robopaint-collect-script", type=Path, default=None)
    add("--robopaint-data-dir", type=Path, default=None)
    add("--robopaint-collect-timeout", type=int, default=DEFAULT_COLLECT_TIMEOUT_S)
    add("--robopaint-collect-python", default=None)
    add("--map", action=argparse.BooleanOptionalAction, default=False)
    parser.set_defaults(max_cells=ROBOPAINT_DEFAULT_MAX_CELLS)


def _expand_python(py: str | None) -> str | None:
    return str(Path(py).expanduser()) if py and py.startswith("~") else py


def _validate_args(args: argparse.Namespace) -> None:
    if getattr(args, "map", False):
        raise ValueError("RoboPaint does not support --map; use --no-map")
    if args.code_api != "lento":
        raise ValueError(
            f"RoboPaint only supports --code-api lento, got {args.code_api!r}"
        )
    planner = getattr(args, "planner", None)
    # The simulator CI walks tools with --planner api --policy-mode tools
    # and --pointing-mode none.
    ci_tools = (
        planner,
        getattr(args, "policy_mode", "tools"),
        args.pointing_mode,
    ) == ("api", "tools", "none")
    if planner != "stateless" and not ci_tools:
        raise ValueError(
            f"RoboPaint only supports --planner stateless, got {planner!r}"
        )
    inf = inference_config_from_args(args)
    has_g = bool(inf.grounder and inf.grounder.url)
    if args.pointing_mode == "molmo" and not (inf.ruainfer_url or has_g):
        raise ValueError(
            "--pointing-mode molmo requires --ruainfer-url or --grounder-url"
        )
    if args.pointing_mode != "molmo" and has_g:
        raise ValueError("--grounder-url requires --pointing-mode molmo")
    if args.target_image and not Path(args.target_image).expanduser().is_file():
        raise ValueError(f"target image missing: {args.target_image}")
    tn = args.task_name
    if tn and (Path(tn).name != tn or tn in {".", ".."} or "\\" in tn):
        raise ValueError("--task-name must be a single filename")
    py = _expand_python(args.robopaint_collect_python)
    if py and not shutil.which(py):
        raise ValueError(f"grading interpreter not executable: {py}")
    validate_grading_args(
        args.robopaint_collect_script,
        args.robopaint_data_dir,
        args.robopaint_collect_timeout,
    )


def _parse_config(args: argparse.Namespace) -> RunConfig:
    if not args.env_endpoint or args.target_image is None:
        raise ValueError("--env-endpoint and --target-image are required")
    target = Path(args.target_image).expanduser().resolve(strict=True)
    task = args.task_name or target.parent.name or "robopaint"
    instr = str(args.task_instruction or "").strip()
    out = (
        Path(args.output_dir)
        if getattr(args, "output_dir", None) is not None
        else get_repo_root() / "logs" / f"{datetime.now():%Y%m%d-%H:%M:%S}_{task}"
    )
    return RunConfig(
        recipe_tag=task,
        output_dir=out,
        prompt_vars={
            "code_api": args.code_api,
            "pointing_mode": args.pointing_mode,
            "task_instruction": instr,
            "stateless_backend": getattr(args, "stateless_backend", "codex"),
        },
        task_desc={
            "task": task,
            "code_api": args.code_api,
            "env_endpoint": str(args.env_endpoint),
            "target_image": str(target),
            "pointing_mode": args.pointing_mode,
            "task_instruction": instr,
            "max_cells": getattr(args, "max_cells", ROBOPAINT_DEFAULT_MAX_CELLS),
            "collect_python": _expand_python(args.robopaint_collect_python),
        },
        use_memory=False,
    )


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    del output_dir, components
    from robots.robopaint.env_client import RoboPaintEnvClient

    env: Any = None
    try:
        grounder: Any = None
        if getattr(args, "pointing_mode", "molmo") == "molmo":
            ctx = getattr(args, "inference_context", None)
            grounder = ctx.grounder if isinstance(ctx, InferenceContext) else None
            if grounder is None:
                raise ValueError("grounder endpoint not configured")
        env = RoboPaintEnvClient(
            base_url=str(args.env_endpoint),
            collect_script=getattr(args, "robopaint_collect_script", None),
            data_dir=getattr(args, "robopaint_data_dir", None),
            collect_timeout=getattr(
                args, "robopaint_collect_timeout", DEFAULT_COLLECT_TIMEOUT_S
            ),
        )
        kw: dict[str, Any] = {"env": env}
        if grounder is not None:
            from components.models.molmo.client import MolmoClient

            connect_grounder(dashboard_events, grounder)
            kw["molmo_client"] = MolmoClient(grounder, point_mode="surface")
    except BaseException:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        raise
    return [], kw


def _prepare_prompt_vars(
    args: argparse.Namespace, config: RunConfig, runtime_kwargs: dict[str, Any]
) -> dict[str, Any]:
    if str(getattr(args, "task_instruction", "") or "").strip():
        return {}
    env = runtime_kwargs.get("env")
    text = env.spec().get("task_text") if env and hasattr(env, "spec") else None
    if not text:
        return {}
    instr = str(text)
    config.task_desc["task_instruction"] = (
        config.task_desc.get("task_instruction") or instr
    )
    return {"task_instruction": instr}
