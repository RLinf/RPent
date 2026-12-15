# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoboDojo XPolicyLab evaluator launching and result verification."""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robots.robodojo.xpolicylab import evaluator
from robots.robodojo.xpolicylab.evaluator import (
    episode_selection,
    select_seed_queue,
    verify_results,
)


def test_single_result_checks_layout_native_instruction_and_score(
    tmp_path, monkeypatch
):
    attempt_id = "20261201-12:34:56_a1b2c3d4"
    identity = {"task": "stack_blocks", "seed": 1, "layout": 50, "attempt": attempt_id}
    instruction = "The evaluator's native instruction."
    details = {"layout_id": 50, "success": False, "score": 0.25}
    result_dir = tmp_path / "official"
    output = tmp_path / "planner"
    attempt = result_dir / "rpent/layout_50" / attempt_id
    episode = output / "episodes/stack_blocks_s1_l50" / attempt_id
    attempt.mkdir(parents=True)
    episode.mkdir(parents=True)
    (result_dir / "_result.json").write_text(json.dumps({"details": {"0": details}}))
    (attempt / "native-result.json").write_text(
        json.dumps(
            {
                **identity,
                "instruction": instruction,
                "scene": {"file": "stack_blocks_50.json"},
                "success": False,
                "score": 25.0,
                "step": 3,
            }
        )
    )
    (episode / "report.json").write_text(
        json.dumps(
            {
                "episode": identity,
                "status": "completed",
                "native_steps": 3,
                "history_steps": 3,
            }
        )
    )
    (attempt / "actions.jsonl").write_text(
        "".join(
            json.dumps({"step_before": step, "step_after": step + 1}) + "\n"
            for step in range(3)
        )
    )
    instruction_path = episode / "task-instruction.json"
    instruction_path.write_text(
        json.dumps({"instruction": instruction, "source": "observation.instruction"})
    )
    cameras = {"head", "left_wrist", "right_wrist"}
    inventory = {"0": cameras.copy()}
    monkeypatch.setattr(
        evaluator.runpy,
        "run_path",
        lambda _: {
            "video_inventory": lambda _: (inventory, 3),
            "EXPECTED_CAMERAS": cameras,
        },
    )

    verify_results(
        tmp_path, result_dir, output, task="stack_blocks", seed=1, layouts=[50]
    )
    verify_results(
        tmp_path,
        result_dir,
        output,
        task="stack_blocks",
        seed=1,
        layouts=None,
        episodes=1,
    )
    with pytest.raises(RuntimeError, match="2 distinct official layouts"):
        verify_results(
            tmp_path,
            result_dir,
            output,
            task="stack_blocks",
            seed=1,
            layouts=None,
            episodes=2,
        )
    receipt = json.loads((output / "result-check.json").read_text())
    assert receipt["score"] == 25.0 and receipt["instruction"] == instruction
    assert receipt["successes"] == 0 and receipt["layouts"] == [50]
    with pytest.raises(RuntimeError, match="Expected layout"):
        verify_results(
            tmp_path, result_dir, output, task="stack_blocks", seed=1, layouts=[2]
        )
    with pytest.raises(RuntimeError, match="requested episode"):
        verify_results(
            tmp_path, result_dir, output, task="stack_blocks", seed=0, layouts=[50]
        )
    stale = attempt.parent / "unconfirmed-retry"
    stale.mkdir()
    (stale / "native-result.json").write_text("{}")
    with pytest.raises(RuntimeError, match="unconfirmed-retry"):
        verify_results(
            tmp_path, result_dir, output, task="stack_blocks", seed=1, layouts=[50]
        )
    (attempt.parent / "record_0.json").write_text(json.dumps(identity))
    verify_results(
        tmp_path, result_dir, output, task="stack_blocks", seed=1, layouts=[50]
    )
    inventory["0"].remove("head")
    with pytest.raises(RuntimeError, match="head"):
        verify_results(
            tmp_path, result_dir, output, task="stack_blocks", seed=1, layouts=[50]
        )
    inventory["0"].add("head")
    instruction_path.write_text(
        json.dumps(
            {
                "instruction": "Wrong instruction",
                "source": "observation.instruction",
            }
        )
    )
    with pytest.raises(RuntimeError, match="planner trace"):
        verify_results(
            tmp_path, result_dir, output, task="stack_blocks", seed=1, layouts=[50]
        )


def test_layout_selection_preserves_official_ids_and_resume_exclusions(tmp_path):
    cfg = tmp_path / "task/RoboDojo/config/_task.yml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        "common:\n  eval_nums: 50\ntasks:\n  stack_blocks:\n    eval_nums: 25\n"
    )
    directory = tmp_path / "Assets/Eval_Layout/RoboDojo/arx_x5/1"
    directory.mkdir(parents=True)
    for layout in range(30):
        (directory / f"stack_blocks_{layout}.json").touch()
    assert episode_selection(tmp_path, "stack_blocks", 1, "all", None) == (25, None)
    assert episode_selection(tmp_path, "swap_T", 1, "all", None) == (50, None)
    assert episode_selection(tmp_path, "stack_blocks", 1, "27,2-3", None) == (
        3,
        [2, 3, 27],
    )
    for invalid in ("", "-1", "2,2", "3-2", "0-25", "x", "0-999999999"):
        with pytest.raises(ValueError):
            episode_selection(tmp_path, "stack_blocks", 1, invalid, None)
    mapping = {i: {"scene_layout": f"scene_{i}.json"} for i in range(10)}
    manager = SimpleNamespace(seed_info=mapping, seed_list=list(range(10)), idx=0)
    select_seed_queue(manager, [2, 7])
    assert manager.seed_list == [2, 7]
    assert manager.ed_idx == 2 and manager.idx == 0
    assert manager.seed_info is mapping
    assert manager.seed_info[7]["scene_layout"] == "scene_7.json"
    manager.seed_list = [i for i in range(10) if i != 2]
    select_seed_queue(manager, [2, 7])
    assert manager.seed_list == [7]
    with pytest.raises(ValueError, match="unavailable"):
        select_seed_queue(manager, [10])


@pytest.mark.parametrize("legacy", [False, True], ids=["native", "python310"])
def test_evaluator_inherits_session_with_own_group_and_devnull(
    tmp_path, monkeypatch, legacy
):
    if legacy:
        monkeypatch.setattr(evaluator, "sys", SimpleNamespace(version_info=(3, 10)))
    popen = Mock(wraps=evaluator.subprocess.Popen)
    monkeypatch.setattr(evaluator.subprocess, "Popen", popen)
    probe = (
        "import json, os; print(json.dumps([os.getsid(0), os.getpgrp(), os.getpid(), "
        "os.path.samestat(os.fstat(0), os.stat(os.devnull))]))"
    )
    assert (
        evaluator.run_evaluator(
            [sys.executable, "-c", probe], tmp_path, {}, tmp_path, Mock()
        )
        == 0
    )
    if legacy or sys.version_info < (3, 11):
        assert popen.call_args.kwargs["preexec_fn"] is os.setpgrp
    else:
        assert popen.call_args.kwargs["process_group"] == 0
    session, group, pid, devnull = json.loads(
        (tmp_path / "environment.log").read_text()
    )
    assert session == os.getsid(0)
    assert group == pid
    assert group != os.getpgrp()
    assert devnull


def test_evaluator_interrupt_cleans_up_grandchild(tmp_path):
    ready = tmp_path / "child.pid"
    # The evaluator reaps its child after the group receives SIGTERM.
    parent = """
import os, signal, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(8)"])
def stop(signum, frame):
    child.wait(timeout=3)
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
Path("child.pid").write_text(f"{os.getpid()} {child.pid}")
time.sleep(10)
"""

    def interrupt():
        if ready.exists():
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        evaluator.run_evaluator(
            [sys.executable, "-c", parent], tmp_path, {}, tmp_path, Mock(poll=interrupt)
        )
    for pid in ready.read_text().split():
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid), 0)
