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

"""Reproduce RPent runs through the official RoboDojo evaluator."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from uuid import uuid4

import yaml

from robots.robodojo.xpolicylab.config import evaluation_profile, run_inputs
from robots.robodojo.xpolicylab.evaluator import (
    POLICY_NAME,
    check_runtime,
    checkout_env,
    episode_selection,
    evaluator_environment,
    register_local_policy,
    run_evaluator,
    verify_results,
    wait_for_policy,
)
from rpent.evaluation import write_json_atomic
from rpent.planner.base import REASONING_EFFORTS
from rpent.planner.check import CHECK_PLANNERS
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.logging import get_logger

logger = get_logger(__name__)


def run(args: argparse.Namespace) -> None:
    """Run one task through the official evaluator and check every selected layout."""
    root = args.runtime_root.resolve()
    output = args.output_dir.resolve()
    episodes, layouts = episode_selection(
        root, args.task, args.seed, args.layouts, args.episodes
    )
    check_runtime(root)
    register_local_policy(root)
    config = evaluation_profile(args)
    config.update(
        policy_name=POLICY_NAME,
        port=pick_free_port(),
        runtime_root=str(root),
        output_dir=str(output),
    )
    inputs, patches = run_inputs(root, config)
    output.mkdir(parents=True, exist_ok=False)
    (output / "policy.yml").write_text(yaml.safe_dump(config))
    for name, patch in patches.items():
        (output / f"{name}.patch").write_bytes(patch)
    packages = {
        dist.metadata["Name"]
        for dist in metadata.distributions()
        if dist.metadata["Name"]
    }
    write_json_atomic(
        output / "dependencies.json",
        {
            "python": sys.version,
            "packages": {name: metadata.version(name) for name in sorted(packages)},
        },
    )
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{uuid4().hex[:8]}"
    result_dir = (
        root
        / "eval_result/RoboDojo"
        / args.task
        / POLICY_NAME
        / config["env_cfg_type"]
        / f"{args.seed}_{output.name}"
        / run_id
    )
    write_json_atomic(
        output / "manifest.json",
        {
            **inputs,
            "task": args.task,
            "seed": args.seed,
            "layouts": layouts,
            "episodes": episodes,
            "run_id": run_id,
            "result_dir": str(result_dir),
            "env_cuda_device": args.env_cuda_device,
            "policy_cuda_device": args.policy_cuda_device,
        },
    )
    env = dict(
        checkout_env(root, root / "XPolicyLab"),
        ROBODOJO_RUN_ID=run_id,
        EVAL_NUM=str(episodes) if layouts is not None else "native",
        PATH=os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"])),
    )
    policy_env = dict(env, CUDA_VISIBLE_DEVICES=args.policy_cuda_device)
    policy = ProcessDaemon(
        "RoboDojo local policy",
        [
            sys.executable,
            "-u",
            "-m",
            "client_server.ws",
            "--config-path",
            str(output / "policy.yml"),
        ],
        cwd=str(root),
        env_overrides=policy_env,
        log_path=str(output / "policy.log"),
        prepend_rlinf=False,
    )
    command = [
        "bash",
        "scripts/eval_policy.sh",
        "--root_dir",
        str(root),
        "--task_name",
        args.task,
        "--env_cfg_type",
        config["env_cfg_type"],
        "--device_id",
        args.env_cuda_device,
        "--policy_name",
        POLICY_NAME,
        "--host",
        config["host"],
        "--port",
        str(config["port"]),
        "--protocol",
        config["protocol"],
        "--eval_batch",
        "false",
        "--additional_info",
        output.name,
        "--seed",
        str(args.seed),
    ]
    with evaluator_environment(env, layouts) as eval_env:
        try:
            policy.start()
            wait_for_policy(policy, root, config["port"])
            code = run_evaluator(command, root, eval_env, output, policy)
        finally:
            policy.stop()
    errors = sorted((result_dir / "rpent").glob("*/*/infrastructure-error.json"))
    if errors:
        message = json.loads(errors[0].read_text())["error"]
        raise RuntimeError(f"Policy infrastructure failed: {message}; see {errors[0]}")
    if code:
        raise RuntimeError(
            f"Official evaluator exited with code {code}; see environment.log"
        )
    verify_results(
        root,
        result_dir,
        output,
        task=args.task,
        seed=args.seed,
        layouts=layouts,
        episodes=episodes,
    )
    logger.info("Official result and videos: %s", result_dir)


def _nonempty_path(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError("path must not be empty")
    return Path(value)


def build_parser() -> argparse.ArgumentParser:
    """Build the single-task, batch and summary command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-root",
        type=_nonempty_path,
        required=True,
        help="Official RoboDojo checkout with XPolicyLab and assets",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--task")
    target.add_argument(
        "--dimensions",
        nargs="+",
        choices=("generalization", "memory", "long-horizon", "precision"),
    )
    target.add_argument(
        "--summarize",
        action="store_true",
        help="Recompute the official summary for an existing batch",
    )
    parser.add_argument("--tasks", nargs="+", help="Restrict the selected dimensions")
    parser.add_argument(
        "--seed", type=int, help="Layout seed (default: 1 or the saved batch seed)"
    )
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument(
        "--layouts", help="Official layout IDs, for example all, 0-9, or 2,7"
    )
    layouts.add_argument(
        "--episodes", type=int, help="Use only the first N official layouts"
    )
    parser.add_argument(
        "--am-endpoint", help="Running VPP2 RPC endpoint (required for evaluation)"
    )
    parser.add_argument("--sam3-endpoint")
    parser.add_argument(
        "--memory-dir",
        type=_nonempty_path,
        help="Use a local memory directory (default: fetch the pinned snapshot)",
    )
    parser.add_argument("--memory-revision", help="RoboDojo memory commit")
    parser.add_argument("--output-dir", type=_nonempty_path, required=True)
    parser.add_argument("--planner", choices=CHECK_PLANNERS)
    parser.add_argument("--model")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--record-trajectory", action="store_true")
    inherited_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    parser.add_argument(
        "--env-cuda-device", default=inherited_gpu, help="Evaluator GPU ordinal"
    )
    parser.add_argument(
        "--policy-cuda-device", default=inherited_gpu, help="Policy GPU"
    )
    parser.add_argument(
        "--worker",
        action="append",
        metavar="ENV_GPU:POLICY_GPU",
        help="Assign an evaluator and policy GPU pair; repeat for concurrent tasks",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Verify complete tasks and start pending tasks; interrupted and failed tasks require a new run",
    )
    return parser


def main() -> None:
    """Run a task or batch, or summarize existing official results."""
    parser = build_parser()
    args = parser.parse_args()
    if (args.seed is not None and args.seed < 0) or (
        args.episodes is not None and args.episodes < 1
    ):
        parser.error("seed must be nonnegative and episodes must be positive")

    if args.summarize:
        from robots.robodojo.xpolicylab.batch import summarize_batch

        print(summarize_batch(args.runtime_root, args.output_dir, seed=args.seed))
        return
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if args.am_endpoint is None:
        parser.error("--am-endpoint is required for evaluation")
    args.seed = 1 if args.seed is None else args.seed

    if args.dry_run and not args.worker:
        args.env_cuda_device = args.env_cuda_device or "0"
        args.policy_cuda_device = args.policy_cuda_device or "0"
    for pair in args.worker or [f"{args.env_cuda_device}:{args.policy_cuda_device}"]:
        evaluator_gpu, _, policy_gpu = pair.partition(":")
        if (
            not re.fullmatch(r"[0-9]+", evaluator_gpu)
            or not policy_gpu
            or ":" in policy_gpu
        ):
            parser.error(
                f"Invalid GPU pair {pair!r}. The evaluator requires a numeric GPU "
                "ordinal. Check CUDA_VISIBLE_DEVICES or the GPU flags."
            )

    def interrupt_run(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt_run)
    if args.task:
        if not re.fullmatch(r"[A-Za-z0-9_]+", args.task):
            parser.error("expected an official task name")
        if args.tasks or args.worker or args.dry_run or args.resume:
            parser.error(
                "--tasks, --worker, --dry-run and --resume require --dimensions"
            )
        run(args)
    else:
        from robots.robodojo.xpolicylab.batch import run_batch

        run_batch(args)


if __name__ == "__main__":
    main()
