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

"""Launch the official evaluator and verify its recorded episodes."""

from __future__ import annotations

import json
import math
import os
import re
import runpy
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from rpent.evaluation import write_json_atomic
from rpent.utils.config import get_repo_root
from rpent.utils.daemon import ProcessDaemon

POLICY_NAME = "RPent"


def check_runtime(root: Path) -> None:
    """Require the official recorder and metric RGB-D observations."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH for official episode videos")
    observations = yaml.safe_load((root / "env_cfg/arx_x5.yml").read_text())[
        "observation"
    ]
    for field in ("depth", "intrinsic_matrix", "extrinsic_matrix"):
        if not observations["vision"].get(field):
            raise ValueError(f"Enable observation.vision.{field} in env_cfg/arx_x5.yml")
    if observations["vision"].get("approximate_depth", True):
        raise ValueError(
            "Set observation.vision.approximate_depth=false in env_cfg/arx_x5.yml"
        )
    cameras = yaml.safe_load((root / "env_cfg/camera/camera_config.yml").read_text())[
        "annotator"
    ]
    for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        capture = cameras[camera]
        if not capture.get("enabled") or not any(
            isinstance(value, dict)
            and value.get("type") == "distance_to_image_plane"
            and value.get("device") == "cpu"
            for value in capture.values()
        ):
            raise ValueError(
                f"Enable CPU distance_to_image_plane capture for {camera} "
                "in env_cfg/camera/camera_config.yml"
            )


def register_local_policy(root: Path) -> None:
    """Register the local adapter for the official evaluator and reuse its link."""
    package = Path(__file__).resolve().parent
    link = root / "XPolicyLab/policy" / POLICY_NAME
    try:
        link.symlink_to(package, target_is_directory=True)
    except FileExistsError:
        if link.resolve() != package:
            raise FileExistsError(
                f"{link} points to {link.resolve()}; expected {package}. "
                "Use a separate RoboDojo checkout for each registered adapter."
            ) from None


def checkout_env(*python_paths: Path) -> dict[str, str]:
    """Use the RPent checkout recorded in the run manifest for child imports."""
    repo = str(get_repo_root())
    paths = [repo, *(str(path) for path in python_paths)]
    if inherited := os.environ.get("PYTHONPATH"):
        paths.append(inherited)
    return dict(os.environ, RPENT_REPO_ROOT=repo, PYTHONPATH=os.pathsep.join(paths))


def wait_for_policy(policy: ProcessDaemon, root: Path, port: int) -> None:
    """Wait for the policy server to answer the episode-report RPC."""
    sys.path.insert(0, str(root / "XPolicyLab"))
    try:
        from client_server.ws import WsModelClient
    finally:
        sys.path.pop(0)

    deadline = time.monotonic() + 120
    while True:
        try:
            client = WsModelClient(
                url=f"ws://127.0.0.1:{port}",
                evaluation_id="rpent-startup",
                trial_id="health",
                connect_timeout_s=2,
                request_timeout_s=5,
                max_connect_attempts=1,
            )
            try:
                client.call(func_name="episode_report")
            finally:
                client.close()
            return
        except Exception as exc:
            if policy.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Local policy failed to start; see {policy.log_path}"
                ) from exc
            time.sleep(1)


def run_evaluator(
    command: list[str], root: Path, env: dict, output: Path, policy: ProcessDaemon
) -> int:
    """Run the official shell and stop it if the local policy exits."""
    # CI finds leftover processes by session ID.
    group_options = (
        {"process_group": 0}
        if sys.version_info >= (3, 11)
        else {"preexec_fn": os.setpgrp}
    )
    with (output / "environment.log").open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            **group_options,
        )
        try:
            while True:
                try:
                    return process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    if (code := policy.poll()) is not None:
                        raise RuntimeError(
                            f"Local policy exited with code {code}; see {policy.log_path}"
                        ) from None
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    process.poll()  # Reap the shell before checking for surviving children.
                    os.killpg(process.pid, 0)
                    time.sleep(0.1)
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise


def episode_selection(
    root: Path, task: str, seed: int, selection: str | None, episodes: int | None
) -> tuple[int, list[int] | None]:
    """Return the target count and any explicitly selected official layout IDs."""
    cfg = yaml.safe_load((root / "task/RoboDojo/config/_task.yml").read_text())
    native = int(
        cfg["tasks"].get(task, {}).get("eval_nums", cfg["common"]["eval_nums"])
    )
    if selection in (None, "all"):
        if episodes is None:
            return native, None
        layouts = list(range(min(native, episodes)))
        return len(layouts), layouts

    directory = root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed)
    pattern = re.compile(rf"{re.escape(task)}_\d+\.json")
    available = sum(
        pattern.fullmatch(path.name) is not None for path in directory.iterdir()
    )
    layouts = []
    for part in selection.split(","):
        bounds = part.split("-")
        if len(bounds) not in (1, 2) or not all(bound.isdecimal() for bound in bounds):
            raise ValueError("Use --layouts all, 0-9, or 2,7,9")
        first, last = int(bounds[0]), int(bounds[-1])
        if not 0 <= first <= last < available:
            raise ValueError(f"{task}: layout IDs must be within 0–{available - 1}")
        layouts.extend(range(first, last + 1))
    if len(layouts) != len(set(layouts)):
        raise ValueError("Duplicate layout IDs")
    if len(layouts) > native:
        raise ValueError(
            f"{task}: the official evaluator runs at most {native} episodes"
        )
    return len(layouts), sorted(layouts)


@contextmanager
def evaluator_environment(
    env: dict[str, str], layouts: list[int] | None
) -> Iterator[dict[str, str]]:
    """Keep the official shell restart loop for explicitly selected layouts."""
    if layouts is None:
        yield env
        return

    with TemporaryDirectory(prefix="rpent-robodojo-evaluator-") as directory:
        executable = Path(directory) / "python"
        executable.write_text(
            """#!/bin/sh
if [ "$1" = "-u" ] && [ "$2" = "src/eval_client/main.py" ]; then
    shift 2
    exec "$RPENT_XPL_PYTHON" -u -m robots.robodojo.xpolicylab.evaluator "$@"
fi
exec "$RPENT_XPL_PYTHON" "$@"
"""
        )
        executable.chmod(0o755)
        yield {
            **env,
            "PATH": os.pathsep.join((directory, env["PATH"])),
            "RPENT_XPL_PYTHON": sys.executable,
            "RPENT_XPL_LAYOUTS": json.dumps(layouts),
        }


def select_seed_queue(manager: Any, layouts: list[int]) -> None:
    """Restrict the native queue while preserving official IDs and resumed work."""
    missing = set(layouts) - manager.seed_info.keys()
    if missing:
        raise ValueError(f"Requested layouts unavailable: {sorted(missing)}")
    selected = set(layouts)
    manager.seed_list = [layout for layout in manager.seed_list if layout in selected]
    manager.ed_idx = len(manager.seed_list)


def _verify_episode(
    result_dir: Path, output: Path, *, task: str, seed: int, record: str, entry: dict
) -> dict:
    layout = entry["layout_id"]
    layout_dir = result_dir / "rpent" / f"layout_{layout}"
    marker = layout_dir / f"record_{int(record)}.json"
    attempts = sorted(layout_dir.glob("*/native-result.json"))
    if marker.is_file():
        selected = json.loads(marker.read_text())
        attempts = [
            path for path in attempts if path.parent.name == selected["attempt"]
        ]
    if len(attempts) != 1:
        raise RuntimeError(
            f"Expected one native trace for record {record}, layout {layout}; "
            f"found {[path.parent.name for path in attempts]}"
        )
    trace = attempts[0]
    native = json.loads(trace.read_text())
    identity = {
        "task": task,
        "seed": seed,
        "layout": layout,
        "attempt": trace.parent.name,
    }
    if any(native[key] != value for key, value in identity.items()):
        raise RuntimeError("The native trace does not match the requested episode")
    episode = output / "episodes" / f"{task}_s{seed}_l{layout}" / identity["attempt"]
    report = json.loads((episode / "report.json").read_text())
    instruction = json.loads((episode / "task-instruction.json").read_text())
    if (
        report["episode"] != identity
        or report["status"] != "completed"
        or report["native_steps"] != native["step"]
        or report["history_steps"] != native["step"]
        or instruction["source"] != "observation.instruction"
        or native["instruction"] != instruction["instruction"]
    ):
        raise RuntimeError("The planner trace does not match the native episode")
    if native["success"] != entry["success"] or not math.isclose(
        native["score"], 100 * entry["score"], abs_tol=1e-6
    ):
        raise RuntimeError(
            "The official verdict disagrees with the native episode trace"
        )
    steps = 0
    with (trace.parent / "actions.jsonl").open() as actions:
        for steps, line in enumerate(actions, start=1):
            action = json.loads(line)
            if (action["step_before"], action["step_after"]) != (steps - 1, steps):
                raise RuntimeError(
                    f"Noncontiguous official action log for layout {layout}"
                )
    if steps != native["step"]:
        raise RuntimeError(
            f"Official action count disagrees with layout {layout} result"
        )
    return {
        **identity,
        "scene": native["scene"],
        "instruction": native["instruction"],
        "success": entry["success"],
        "score": native["score"],
        "step": native["step"],
    }


def verify_results(
    root: Path,
    result_dir: Path,
    output: Path,
    *,
    task: str,
    seed: int,
    layouts: list[int] | None,
    episodes: int | None = None,
) -> None:
    """Match each expected layout to its official and planner records."""
    details = json.loads((result_dir / "_result.json").read_text())["details"]
    actual_layouts = sorted(entry["layout_id"] for entry in details.values())
    if layouts is None:
        if len(actual_layouts) != episodes or len(set(actual_layouts)) != episodes:
            raise RuntimeError(
                f"Expected {episodes} distinct official layouts; recorded {actual_layouts}"
            )
    elif actual_layouts != sorted(layouts):
        raise RuntimeError(
            f"Expected layouts {sorted(layouts)}; official evaluator recorded {actual_layouts}"
        )
    summary = runpy.run_path(str(root / "scripts/internal/summarize_result.py"))
    cameras, _ = summary["video_inventory"](str(result_dir))
    for record in details:
        missing = summary["EXPECTED_CAMERAS"] - cameras.get(str(int(record)), set())
        if missing:
            raise RuntimeError(
                f"Missing official recordings for record {record}: {sorted(missing)}"
            )
    results = [
        _verify_episode(
            result_dir, output, task=task, seed=seed, record=record, entry=entry
        )
        for record, entry in details.items()
    ]
    write_json_atomic(
        output / "result-check.json",
        {
            **(results[0] if len(results) == 1 else {}),
            "task": task,
            "seed": seed,
            "result_dir": str(result_dir),
            "layouts": actual_layouts,
            "episodes": len(results),
            "successes": sum(result["success"] for result in results),
            "results": results,
            "videos_complete": True,
        },
    )


def main() -> None:
    """Apply the selector after native initialization, then run native evaluation."""
    from env.seed_manager.seed_manager import SeedManager

    layouts = json.loads(os.environ["RPENT_XPL_LAYOUTS"])
    native_init = SeedManager.init_eval

    def init_selected(self, *args, **kwargs):
        native_init(self, *args, **kwargs)
        select_seed_queue(self, layouts)

    SeedManager.init_eval = init_selected
    # Native restarts use argv[0] to re-enter this wrapper.
    runpy.run_module("src.eval_client.main", run_name="__main__")


if __name__ == "__main__":
    main()
