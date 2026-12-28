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

"""Evaluate an operator-owned ARX5 station or inspect its calibration offline."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import closing
from datetime import datetime
from pathlib import Path

import yaml

from robots.rl.envs.real_arx_config import ArxEvaluation, Inference
from robots.rl.envs.real_arx_rpc import ArxStation
from robots.rl.envs.registry import default_max_turns
from robots.rl.real_robot.runner import build_sam3_client, run_toolkit_episode
from robots.rl.toolkit import RLToolkit
from robots.rl.units import default_image_size
from rpent.utils.logging import get_logger, init_output_dir

logger = get_logger("real_arx")


def _confirm(command: str) -> bool:
    answer = input(
        f"[CONFIRM ARX5] {command} (SDK base metres) | "
        "Press [Enter] to execute, [n] to stop: "
    )
    return answer.strip().lower() in {"", "y", "yes"}


def _settings(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> ArxEvaluation:
    """Resolve a trial before opening an RPC connection or creating artifacts."""
    overrides = {
        k: v
        for k, v in vars(args).items()
        if v is not None and k in ArxEvaluation.model_fields
    }
    inference = {
        k: v
        for k, v in vars(args).items()
        if v is not None and k in Inference.model_fields
    }
    overrides["inference"] = inference
    if args.capture_only:
        if (
            args.confirm
            or args.no_confirm
            or args.model is not None
            or "model_name" in inference
            or "model_url" in inference
        ):
            parser.error("--capture-only cannot be combined with motion or model flags")
        inference.update(model_url=None, model_name=None)
    try:
        settings = ArxEvaluation.load(
            args.config, overrides=overrides, model=args.model
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    for side in ("left", "right"):
        if f"{side}_close_rad" in overrides and settings.arm not in (side, "dual"):
            parser.error(f"--{side}-close-rad requires --arm {side} or --arm dual")
    if (args.confirm or args.no_confirm) and not settings.inference.model_url:
        parser.error("Motion requires --model-url or inference.model_url")
    return settings


def main(argv: list[str] | None = None) -> None:
    """Check a calibration, record one observation, or run a local V2 episode."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--capture-only",
        action="store_true",
        help="Record RGB-D without calling the model or SAM3.",
    )
    parser.add_argument("--arm", choices=("right", "left", "dual"))
    parser.add_argument(
        "--close-rad",
        dest="close_target_rad",
        type=float,
        help="Close to this motor position in radians on each active arm.",
    )
    for side in ("left", "right"):
        parser.add_argument(
            f"--{side}-close-rad",
            type=float,
            help=f"Override --close-rad for the {side} arm.",
        )
    parser.add_argument("--task", help="Override the configured task instruction.")
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration without connecting to any service.",
    )
    mode.add_argument(
        "--observe-only",
        action="store_true",
        help="Capture once or stop before the first model action (default).",
    )
    mode.add_argument(
        "--confirm", action="store_true", help="Ask before each physical command."
    )
    mode.add_argument(
        "--no-confirm", action="store_true", help="Allow autonomous physical commands."
    )
    parser.add_argument("--model", help="A configured alias or a served model ID.")
    parser.add_argument(
        "--model-name", help="Explicit served model ID. Takes precedence over --model."
    )
    parser.add_argument(
        "--model-url", help="Override the local OpenAI-compatible /v1 endpoint."
    )
    parser.add_argument("--sam3-endpoint", help="Override the local SAM3 RPC endpoint.")
    parser.add_argument("--max-turns", type=int)
    parser.add_argument(
        "--max-response-tokens", "--max-tokens", dest="max_tokens", type=int
    )
    parser.add_argument("--max-parallel-read-calls", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    motion = args.confirm or args.no_confirm

    settings = _settings(args, parser)
    env_name = "real_dual_arx" if settings.arm == "dual" else "real_arx"
    inf = settings.inference.model_dump()
    if inf["max_turns"] is None:
        inf["max_turns"] = default_max_turns(env_name)
    if inf["image_size"] is None:
        inf["image_size"] = default_image_size(env_name)
    with closing(ArxStation(settings, allow_motion=motion)) as station:
        experiment = settings.model_dump(exclude={"station", "can_ports"})
        experiment.update(
            batch=args.config.stem,
            mode=next(
                (
                    name
                    for name in ("check", "capture_only", "confirm", "no_confirm")
                    if getattr(args, name)
                ),
                "observe_only",
            ),
            inference=inf,
            station_sha256=station.station_sha256,
            depth_range_m=station.depth_ranges,
        )

        if args.check:
            init_output_dir(args.config.parent, file_log=False)
            logger.info(
                "ARX5 %s offline calibration %s",
                settings.arm,
                json.dumps(station.calibration),
            )
            logger.info("ARX5 evaluation settings %s", json.dumps(experiment))
            return
        output = args.output_dir or Path(
            os.environ.get("RPENT_RUNS_DIR", "runs/real_arx")
        ) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output.mkdir(parents=True, exist_ok=False)
        init_output_dir(output, file_log=True)
        (output / "station_check.json").write_text(
            json.dumps(station.calibration, indent=2)
        )
        (output / "experiment.json").write_text(
            json.dumps(experiment, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        sam3 = build_sam3_client(inf["sam3_endpoint"]) if inf.get("model_url") else None
        toolkit = RLToolkit(
            environment=env_name,
            runtime_kwargs={
                "env": station,
                "sam3_client": sam3,
                "confirm_move_fn": _confirm if args.confirm else None,
            },
            output_dir=output,
            record_artifacts=True,
            include_jaw_mm=False,
            image_size=inf["image_size"],
            max_actions_per_call=inf["max_actions_per_call"],
            reasoning=inf["thinking"],
        )
        if not inf.get("model_url"):
            with closing(toolkit):
                observation = toolkit.initial_observation()
                (output / "observation.json").write_text(
                    json.dumps(observation.data, indent=2)
                )
                logger.info("Recorded ARX5 observation at %s", output)
            return
        run_toolkit_episode(
            toolkit,
            inf,
            task=settings.task,
            observe_only=not motion,
            close_env=False,
            output_dir=output,
        )


if __name__ == "__main__":
    main()
