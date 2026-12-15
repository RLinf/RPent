# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoboDojo XPolicyLab batch scheduling, resume, and summary."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
from pathlib import Path

import pytest

from robots.robodojo.xpolicylab import batch
from robots.robodojo.xpolicylab.__main__ import build_parser


def _init_fake_runtime_checkout(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a minimal RoboDojo + XPolicyLab checkout layout for batch tests."""
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    arx_cfg = root / "env_cfg/arx_x5.yml"
    arx_cfg.parent.mkdir(parents=True)
    arx_cfg.write_text(
        "observation:\n"
        "  vision:\n"
        "    depth: true\n"
        "    intrinsic_matrix: true\n"
        "    extrinsic_matrix: true\n"
        "    approximate_depth: false\n",
        encoding="utf-8",
    )
    cam_cfg = root / "env_cfg/camera/camera_config.yml"
    cam_cfg.parent.mkdir(parents=True)
    cam_entry = (
        "    enabled: true\n"
        "    depth:\n"
        "      type: distance_to_image_plane\n"
        "      device: cpu\n"
    )
    cam_cfg.write_text(
        "annotator:\n"
        + "".join(
            f"  {cam}:\n{cam_entry}"
            for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        ),
        encoding="utf-8",
    )
    policy_dir = root / "XPolicyLab/policy"
    policy_dir.mkdir(parents=True)
    (policy_dir / ".keep").write_text("", encoding="utf-8")

    for repo in (root, root / "XPolicyLab"):
        subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True)
        subprocess.run(
            ["git", "commit", "-q", "-m", "init"], cwd=repo, env=git_env, check=True
        )

    bin_dir = root.parent / "fake_bin"
    bin_dir.mkdir(exist_ok=True)
    ffmpeg = bin_dir / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ffmpeg.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return root


def test_official_task_counts_and_worker_arguments(tmp_path, monkeypatch):
    cfg = tmp_path / "task/RoboDojo/config/_task.yml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        "common:\n  eval_nums: 50\ntasks:\n  stack_blocks:\n    eval_nums: 25\n"
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    args = build_parser().parse_args(
        [
            "--runtime-root",
            str(tmp_path),
            "--dimensions",
            "generalization",
            "memory",
            "--am-endpoint",
            "socket://vpp2:9100",
            "--output-dir",
            str(tmp_path / "out"),
            "--worker",
            "0:2",
            "--worker",
            "1:3",
            "--model",
            "test-model",
        ]
    )
    monkeypatch.setattr(
        batch.subprocess,
        "check_output",
        lambda *a, **k: json.dumps(
            {
                "tasks": [
                    {
                        "name": "stack_blocks",
                        "dimension": "generalization",
                        "runnable": True,
                    },
                    {"name": "swap_T", "dimension": "memory", "runnable": True},
                ]
            }
        ),
    )
    assert [t["episodes"] for t in batch.task_plan(args)] == [25, 50]
    assert (args.env_cuda_device, args.policy_cuda_device) == ("3", "3")
    assert [t["layouts"] for t in batch.task_plan(args)] == [None, None]
    args.seed = 1
    layouts = tmp_path / "Assets/Eval_Layout/RoboDojo/arx_x5/1"
    layouts.mkdir(parents=True)
    for task in ("stack_blocks", "swap_T"):
        for layout in range(10):
            (layouts / f"{task}_{layout}.json").touch()
    args.episodes = 30
    assert [t["episodes"] for t in batch.task_plan(args)] == [25, 30]
    args.tasks = ["swap_T"]
    assert [t["task"] for t in batch.task_plan(args)] == ["swap_T"]
    args.tasks = ["unknown"]
    with pytest.raises(ValueError, match="outside selected dimensions"):
        batch.task_plan(args)
    args.tasks = None
    args.episodes = None
    args.layouts = "2,7,9"
    assert [t["layouts"] for t in batch.task_plan(args)] == [[2, 7, 9]] * 2
    command = batch.task_command(args, "swap_T", tmp_path / "out", "1:3")
    single = build_parser().parse_args(command[3:])
    assert (single.task, single.seed, single.model) == ("swap_T", 1, "test-model")
    assert (single.env_cuda_device, single.policy_cuda_device) == ("1", "3")
    assert single.layouts == "2,7,9"
    assert single.am_endpoint == args.am_endpoint
    assert single.reasoning_effort == args.reasoning_effort


def test_batch_resume_does_not_rerun_failed_or_completed_tasks(tmp_path, monkeypatch):
    runtime_root = _init_fake_runtime_checkout(tmp_path / "runtime", monkeypatch)
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text("seed memory\n", encoding="utf-8")

    args = build_parser().parse_args(
        [
            "--runtime-root",
            str(runtime_root),
            "--dimensions",
            "memory",
            "--am-endpoint",
            "socket://vpp2:9100",
            "--output-dir",
            str(tmp_path / "out"),
            "--memory-dir",
            str(memory_dir),
            "--worker",
            "0:0",
            "--worker",
            "1:1",
            "--dry-run",
        ]
    )
    args.seed = 1
    tasks = [
        {"task": t, "seed": 1, "dimension": "memory", "episodes": 1, "layouts": [0]}
        for t in ("a", "b", "c")
    ]
    tasks[0]["layouts"] = None
    monkeypatch.setattr(batch, "task_plan", lambda _: tasks)
    batch.run_batch(args)
    assert not args.output_dir.exists()
    started = []

    class Worker:
        def __init__(self, name, command, **kwargs):
            self.task = command[command.index("--task") + 1]
            self.output = Path(command[command.index("--output-dir") + 1])
            self.subprocess_env = {}

        def start(self):
            started.append(self.task)
            self.output.mkdir()
            result = tmp_path / "results" / self.task
            result.mkdir(parents=True)
            layout = 50 if self.task == "a" else 0
            identity = {"task": self.task, "seed": 1}
            (self.output / "manifest.json").write_text(
                json.dumps(
                    {
                        **identity,
                        "layouts": None if self.task == "a" else [layout],
                        "result_dir": str(result),
                    }
                )
            )
            (self.output / "result-check.json").write_text(
                json.dumps(
                    {
                        **identity,
                        "layouts": [layout],
                        "results": [{"layout": layout, "success": False, "score": 25}],
                    }
                )
            )
            (result / "_result.json").write_text(
                json.dumps(
                    {
                        "details": {
                            "0": {"layout_id": layout, "success": False, "score": 0.25}
                        }
                    }
                )
            )

        def poll(self):
            return 1 if self.task == "b" else 0

        def stop(self, **kwargs):
            pass

    monkeypatch.setattr(batch, "ProcessDaemon", Worker)
    verified = []
    monkeypatch.setattr(
        batch, "verify_results", lambda *a, **k: verified.append(k["task"])
    )
    args.dry_run, args.resume = False, False
    with pytest.raises(RuntimeError, match="Batch incomplete"):
        batch.run_batch(args)
    assert started == ["a", "b", "c"]
    args.resume = True
    with (args.output_dir / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already running"):
            batch.run_batch(args)
    with pytest.raises(RuntimeError, match="Batch incomplete"):
        batch.run_batch(args)
    assert started == ["a", "b", "c"]
    assert verified == ["a", "c"]
    status_file = args.output_dir / "batch-status.json"
    status_file.write_text(json.dumps(dict.fromkeys(("a", "b", "c"), "complete")))
    copied = args.output_dir / "a/_result.json"
    copied.write_text(
        json.dumps({"details": {"0": {"layout_id": 50, "success": True, "score": 1}}})
    )
    script = runtime_root / "scripts/robodojo.sh"
    script.parent.mkdir()
    script.write_text(
        'cat "$ROBODOJO_EVAL_ROOT"/a/RPent/arx_x5/1_batch/run/_result.json > "$ROBODOJO_EVAL_ROOT/_summary.md"'
    )
    args.worker = ["2:2"]
    batch.run_batch(args)
    original = tmp_path / "results/a/_result.json"
    assert (
        args.output_dir / "official-results/_summary.md"
    ).read_bytes() == original.read_bytes()
    assert started == ["a", "b", "c"]
    raw = original.read_bytes()
    original.unlink()
    with pytest.raises(ValueError, match="verified episodes"):
        batch.summarize_batch(runtime_root, args.output_dir, seed=1)
    copied.write_bytes(raw)
    assert (
        batch.summarize_batch(runtime_root, args.output_dir, seed=1).read_bytes() == raw
    )
    (memory_dir / "MEMORY.md").write_text("changed memory\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inputs changed"):
        batch.run_batch(args)


def test_run_batch_checks_runtime_before_creating_output_dir(tmp_path, monkeypatch):
    out_dir = tmp_path / "batch_out"
    args = build_parser().parse_args(
        [
            "--runtime-root",
            str(tmp_path),
            "--dimensions",
            "memory",
            "--am-endpoint",
            "socket://vpp2:9100",
            "--output-dir",
            str(out_dir),
            "--memory-dir",
            str(tmp_path),
            "--dry-run",
        ]
    )
    args.seed = 1
    monkeypatch.setattr(
        batch,
        "task_plan",
        lambda _: [
            {
                "task": "a",
                "seed": 1,
                "dimension": "memory",
                "episodes": 1,
                "layouts": [0],
            }
        ],
    )
    monkeypatch.setattr(
        batch,
        "check_runtime",
        lambda _: (_ for _ in ()).throw(RuntimeError("ffmpeg missing")),
    )
    with pytest.raises(RuntimeError, match="ffmpeg missing"):
        batch.run_batch(args)
    assert not out_dir.exists()
