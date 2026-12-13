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

"""Run the official task matrix with RPent's local policy processes."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

from robots.robodojo.xpolicylab.config import evaluation_profile, run_inputs
from robots.robodojo.xpolicylab.evaluator import (
    check_runtime,
    checkout_env,
    episode_selection,
    register_local_policy,
    verify_results,
)
from rpent.evaluation import write_json_atomic
from rpent.utils.daemon import ProcessDaemon
from rpent.utils.logging import get_logger

logger = get_logger(__name__)


def _summary_inputs(output: Path, seed: int | None) -> tuple[int, dict[str, Path]]:
    plan_path = output / "batch-plan.json"
    if not plan_path.is_file():
        return (1 if seed is None else seed), {
            path.parent.name: path
            for path in sorted(output.glob("*/_result.json"))
            if path.is_file()
        }

    plan = json.loads(plan_path.read_text())
    batch_seed = plan["seed"]
    if seed is not None and seed != batch_seed:
        raise ValueError(f"Batch seed is {batch_seed}, got --seed {seed}")
    statuses = json.loads((output / "batch-status.json").read_text())
    selected = {}
    for entry in plan["tasks"]:
        task = entry["task"]
        if not re.fullmatch(r"[A-Za-z0-9_]+", task):
            raise ValueError("Batch plan contains an invalid task name")
        if statuses[task] != "complete":
            continue
        directory = output / task
        manifest = json.loads((directory / "manifest.json").read_text())
        if (
            manifest["task"] != task
            or manifest["seed"] != batch_seed
            or manifest["layouts"] != entry["layouts"]
        ):
            raise ValueError(f"Result manifest disagrees with the batch for {task}")
        result = Path(manifest["result_dir"]) / "_result.json"
        if not result.is_file():
            copy = directory / "_result.json"
            if not copy.is_file():
                raise FileNotFoundError(
                    f"Missing official result {result}; copy it to {copy}"
                )
            result = copy
        receipt = json.loads((directory / "result-check.json").read_text())
        if receipt["task"] != task or receipt["seed"] != batch_seed:
            raise ValueError(
                f"Verified result identity disagrees with the batch for {task}"
            )
        verified = {row["layout"]: row for row in receipt["results"]}
        rows = json.loads(result.read_text())["details"].values()
        actual_layouts = sorted(row["layout_id"] for row in rows)
        if (
            len(actual_layouts) != entry["episodes"]
            or receipt["layouts"] != actual_layouts
            or sorted(verified) != actual_layouts
            or (entry["layouts"] is not None and entry["layouts"] != actual_layouts)
        ) or any(
            (saved := verified[row["layout_id"]])["success"] != row["success"]
            or not math.isclose(saved["score"], 100 * row["score"], abs_tol=1e-6)
            for row in rows
        ):
            raise ValueError(
                f"Official results disagree with verified episodes for {task}"
            )
        selected[task] = result
    return batch_seed, selected


def summarize_batch(runtime_root: Path, output: Path, *, seed: int | None) -> Path:
    """Generate the official summary for just the supplied batch's raw results."""
    output = output.resolve()
    seed, results = _summary_inputs(output, seed)
    if not results:
        raise ValueError(f"No batch _result.json files found in {output}")
    summary = output / "official-results" / "_summary.md"
    with TemporaryDirectory(prefix="rpent-summary-", dir=output) as directory:
        results_root = Path(directory)
        for task, result in results.items():
            run = results_root / task / "RPent" / "arx_x5" / f"{seed}_batch" / "run"
            run.parent.mkdir(parents=True)
            run.symlink_to(result.parent.resolve(), target_is_directory=True)
        with (output / "summarize.log").open("w") as log:
            subprocess.run(
                ["bash", "scripts/robodojo.sh", "summarize"],
                cwd=runtime_root,
                env=dict(os.environ, ROBODOJO_EVAL_ROOT=str(results_root)),
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        summary.parent.mkdir(exist_ok=True)
        (results_root / "_summary.md").replace(summary)
    return summary


def task_plan(args: argparse.Namespace) -> list[dict]:
    """Read the official inventory and record the exact task/seed/layout matrix."""
    inventory = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(args.runtime_root / "scripts/internal/task_inventory.py"),
                "--format",
                "json",
                "--dimension",
                ",".join(args.dimensions),
            ],
            text=True,
        )
    )
    tasks = inventory["tasks"]
    if args.tasks:
        unknown = set(args.tasks) - {entry["name"] for entry in tasks}
        if unknown:
            raise ValueError(f"Tasks outside selected dimensions: {sorted(unknown)}")
        tasks = [entry for entry in tasks if entry["name"] in args.tasks]
    if not tasks or any(not entry["runnable"] for entry in tasks):
        raise ValueError(
            "Selected official tasks are missing implementations or configs"
        )
    plan = []
    for entry in tasks:
        name = entry["name"]
        episodes, layouts = episode_selection(
            args.runtime_root, name, args.seed, args.layouts, args.episodes
        )
        plan.append(
            {
                "task": name,
                "seed": args.seed,
                "dimension": entry["dimension"],
                "episodes": episodes,
                "layouts": layouts,
            }
        )
    return plan


def task_command(
    args: argparse.Namespace, task: str, output: Path, worker: str
) -> list[str]:
    """Pass the selected task and its device pair to the local launcher."""
    env_gpu, policy_gpu = worker.split(":")
    command = [
        sys.executable,
        "-m",
        "robots.robodojo.xpolicylab",
        "--task",
        task,
        "--output-dir",
        str(output),
        "--env-cuda-device",
        env_gpu,
        "--policy-cuda-device",
        policy_gpu,
    ]
    for key in (
        "runtime_root",
        "seed",
        "layouts",
        "episodes",
        "am_endpoint",
        "sam3_endpoint",
        "memory_dir",
        "memory_revision",
        "planner",
        "model",
        "reasoning_effort",
        "max_turns",
        "timeout",
    ):
        value = getattr(args, key)
        if value is not None:
            command.extend(["--" + key.replace("_", "-"), str(value)])
    if args.record_trajectory:
        command.append("--record-trajectory")
    return command


def _plan_identity(plan: dict) -> dict:
    """Return the immutable evaluation identity, excluding scheduling metadata."""
    return {key: value for key, value in plan.items() if key != "workers"}


def run_batch(args: argparse.Namespace) -> None:
    """Assign one task at a time to each worker and keep the official results."""
    args.runtime_root = args.runtime_root.resolve()
    output = args.output_dir.resolve()
    if args.memory_dir is not None:
        args.memory_dir = args.memory_dir.resolve()
    workers = args.worker or [f"{args.env_cuda_device}:{args.policy_cuda_device}"]
    tasks = task_plan(args)
    check_runtime(args.runtime_root)
    profile = evaluation_profile(args)
    inputs, _ = run_inputs(args.runtime_root, profile)
    plan = {
        **inputs,
        "seed": args.seed,
        "layout_selection": args.layouts,
        "episode_limit": args.episodes,
        "workers": workers,
        "episodes": sum(entry["episodes"] for entry in tasks),
        "tasks": tasks,
        "record_trajectory": args.record_trajectory,
    }
    if args.dry_run:
        if args.resume:
            plan_path = output / "batch-plan.json"
            if _plan_identity(json.loads(plan_path.read_text())) != _plan_identity(
                plan
            ):
                raise ValueError("Batch inputs changed; use a new output directory")
        logger.info("Planned %d episodes across %d tasks", plan["episodes"], len(tasks))
        return
    if not args.resume:
        register_local_policy(args.runtime_root)
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"A batch is already running in {output}") from None
        _run_locked_batch(args, output, plan, profile, inputs)


def _run_locked_batch(
    args: argparse.Namespace, output: Path, plan: dict, profile: dict, inputs: dict
) -> None:
    by_task = {entry["task"]: entry for entry in plan["tasks"]}
    workers = plan["workers"]
    plan_path = output / "batch-plan.json"
    status_path = output / "batch-status.json"
    if args.resume:
        if _plan_identity(json.loads(plan_path.read_text())) != _plan_identity(plan):
            raise ValueError("Batch inputs changed; use a new output directory")
        statuses = json.loads(status_path.read_text())
    else:
        statuses = dict.fromkeys(by_task, "pending")
    if args.resume and "pending" in statuses.values():
        register_local_policy(args.runtime_root)
    if not args.resume:
        write_json_atomic(plan_path, plan)
        write_json_atomic(status_path, statuses)
    logger.info("Planned %d episodes across %d tasks", plan["episodes"], len(by_task))

    for task, entry in by_task.items():
        task_output = output / task
        if statuses[task] == "complete":
            manifest = json.loads((task_output / "manifest.json").read_text())
            verify_results(
                args.runtime_root,
                Path(manifest["result_dir"]),
                task_output,
                task=task,
                seed=entry["seed"],
                layouts=entry["layouts"],
                episodes=entry["episodes"],
            )
        elif statuses[task] == "running" or (
            statuses[task] == "pending" and task_output.exists()
        ):
            statuses[task] = "interrupted"

    pending = deque(task for task in by_task if statuses[task] == "pending")
    active = {}
    env = checkout_env()
    try:
        while pending or active:
            for index, worker in enumerate(workers):
                if not pending or index in active:
                    continue
                current_inputs, _ = run_inputs(args.runtime_root, profile)
                if current_inputs != inputs:
                    raise RuntimeError("Batch inputs changed during execution")
                task = pending.popleft()
                daemon = ProcessDaemon(
                    f"RoboDojo {task}",
                    task_command(args, task, output / task, worker),
                    cwd=env["RPENT_REPO_ROOT"],
                    env_overrides=env,
                    log_path=str(output / f"{task}.log"),
                    prepend_rlinf=False,
                )
                active[index] = task, daemon
                statuses[task] = "running"
                write_json_atomic(status_path, statuses)
                daemon.start()
            for index, (task, daemon) in list(active.items()):
                code = daemon.poll()
                if code is not None:
                    statuses[task] = "complete" if code == 0 else "error"
                    daemon.stop()
                    del active[index]
                    write_json_atomic(status_path, statuses)
            if active:
                time.sleep(0.25)
    finally:
        for task, daemon in active.values():
            daemon.stop(timeout=60)
            statuses[task] = "interrupted"
        write_json_atomic(status_path, statuses)
    if any(status != "complete" for status in statuses.values()):
        raise RuntimeError(
            f"Batch incomplete; inspect {status_path}. Resume starts pending tasks only. "
            "Run interrupted or failed tasks in a new output directory."
        )
    summary = summarize_batch(args.runtime_root, output, seed=args.seed)
    logger.info("Official batch summary: %s", summary)
