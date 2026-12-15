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

"""Offline CLI attended exploration: multi-session, operator verdicts, and memory merge."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robots.dual_franka import robot_spec
from robots.dual_franka.runtime_config import DEFAULT_CONFIG
from robots.franka.runtime_config import set_robot_config_path
from rpent.cli import main as cli


def _write_eye_on_base_calib(path: Path, tracking_frame: str) -> str:
    path.write_text(
        yaml.safe_dump(
            {
                "parameters": {
                    "eye_on_hand": False,
                    "robot_base_frame": "right_base",
                    "tracking_base_frame": tracking_frame,
                },
                "transformation": {
                    "qw": 1.0,
                    "qx": 0.0,
                    "qy": 0.0,
                    "qz": 0.0,
                    "x": 0.2,
                    "y": 0.3,
                    "z": 0.8,
                },
            },
            sort_keys=False,
        )
    )
    return str(path)


class _FakeEnv:
    def __init__(self):
        self.meta = {}
        self.resets = 0
        self.moves = []
        self.reset_result = {"ok": True}

    def reset(self):
        self.resets += 1
        return self.reset_result

    def get_observation(self):
        return {
            "main_images": np.full((8, 8, 3), self.resets, dtype=np.uint8),
            "extra_view_images": np.zeros((2, 8, 8, 3), dtype=np.uint8),
            "main_depths": np.ones((8, 8), dtype=np.float32),
            "extra_view_depths": np.ones((2, 8, 8), dtype=np.float32),
            "d455_images": np.zeros((8, 8, 3), dtype=np.uint8),
            "d455_depths": np.ones((8, 8), dtype=np.float32),
        }

    def get_robot_state(self):
        return {
            "left_arm": {"tcp_pose": [0.5, 0, 0.5, 0, 0, 0, 1]},
            "right_arm": {"tcp_pose": [0.5, 0, 0.5, 0, 0, 0, 1]},
        }

    def get_camera_meta(self):
        return {"cameras": {}}

    def move_delta(self, arm, delta):
        self.moves.append((arm, list(delta)))
        return {"ok": True}


@pytest.fixture
def dual_franka_robot_config(tmp_path: Path):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["perception"]["calibration"] = {
        "base_camera": _write_eye_on_base_calib(
            tmp_path / "base_calib.yaml", "third_camera_color_optical_frame"
        ),
        "d455_camera": _write_eye_on_base_calib(
            tmp_path / "d455_calib.yaml", "d455_color_optical_frame"
        ),
    }
    path = tmp_path / "dual_franka.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    try:
        yield path
    finally:
        set_robot_config_path(None)


def _call(toolkit, name, **arguments):
    return toolkit.execute_tool(name, arguments).data


@pytest.mark.parametrize("interactive", [False, True])
def test_cli_two_sessions_operator_feedback_and_memory_pipeline(
    tmp_path, monkeypatch, interactive, dual_franka_robot_config
):
    env = _FakeEnv()
    runtimes = []
    planners = []
    replies = iter(["done", "failure dropped", "done", "success lifted"])

    class Operator:
        def __init__(self, **kwargs):
            assert kwargs["interactive"] is False

        def __call__(self, prompt, cancelled):
            cancelled()
            return next(replies)

        def close(self):
            pass

    class Planner:
        def __init__(self, *args, **kwargs):
            self.number = len(planners) + 1
            planners.append(self)

        def solve(self, *, toolkit, system_prompt, user_message, **kwargs):
            assert "scope: global" in system_prompt
            if self.number == 2:
                assert "not automatically reset" in user_message
                assert "task_name:" in user_message
                assert "Original operator task instruction:" in user_message
            assert not toolkit._scene_ready
            assert "error" not in _call(
                toolkit, "request_scene_reset", reason="new attempt"
            )
            _call(
                toolkit, "move_delta", arm="left", delta_xyz=[self.number * 0.01, 0, 0]
            )
            _call(toolkit, "request_operator_verdict")
            if self.number == 2:
                inbox = toolkit.memory.root / "_internal/inbox/dual_franka_t0"
                _call(
                    toolkit,
                    "write_text_file",
                    path=str(inbox / "new_global_strategy_cli.md"),
                    content="""---
id: cli
scope: global
kind: strategy
title: CLI lesson
applies_when: Same setup
confidence: single-shot
evidence:
  cells: [dual_franka_t0]
---
Observed success in session 2.
""",
                )
            finish = _call(
                toolkit, "finish", status="success", summary="attempt completed"
            )
            assert finish["_finish"]
            return SimpleNamespace(
                finish_result=finish, messages=[], stats={}, error=None
            )

    def init_runtime(*args):
        runtimes.append(args)
        return [], {"env": env, "model": None, "task_description": "test"}

    spec = replace(robot_spec.get_robot_spec(), init_runtime=init_runtime)
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "build_planner", Planner)
    monkeypatch.setattr("rpent.tools.human_in_the_loop.HumanInTheLoopInput", Operator)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "dual_franka",
            "--explore",
            "--explore-sessions",
            "2",
            "--explore-attempts-per-session",
            "1",
            "--output-dir",
            str(tmp_path / "run"),
            "--memory-dir",
            str(tmp_path / "memory"),
            "--robot-config",
            str(dual_franka_robot_config),
            "--auto-merge-memory",
            *(["--interactive"] if interactive else []),
        ],
    )
    assert cli.main() == 0
    assert len(planners) == 2 and len(runtimes) == 1 and env.resets == 2
    traces = [
        json.loads((tmp_path / f"run/sessions/session_{i:03d}/states.json").read_text())
        for i in (1, 2)
    ]
    for trace in traces:
        assert any(
            r.get("command", {}).get("action") == "move_delta" for r in trace["steps"]
        )
    recipe = (tmp_path / "run/dual_franka_t0_recipe.jsonl").read_text()
    assert "0.02" in recipe and "0.01" not in recipe
    audit = json.loads(
        (tmp_path / "memory/task-specific/dual_franka_t0.json").read_text()
    )
    assert (
        "session_002" in audit["state_trace"] and audit["success_source"] == "operator"
    )
    assert (tmp_path / "memory/global/cli.md").exists()
    assert (tmp_path / "memory/MEMORY.md").exists()


@pytest.mark.parametrize("dashboard", [False, True])
def test_invalid_operator_transport_rejected_before_runtime(
    monkeypatch, capsys, dashboard
):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: dashboard))
    argv = ["rpent", "--robot", "dual_franka", "--explore"]
    if dashboard:
        argv.extend(["--dashboard", "--interactive"])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        cli, "build_planner", lambda *a, **k: pytest.fail("planner should not start")
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert (
        "cannot be used together" if dashboard else "TTY"
    ) in capsys.readouterr().err


@pytest.mark.parametrize(
    ("robot_name", "verdict", "planner_error", "auto_merge"),
    [
        ("dual_franka", "success", None, True),
        ("dual_franka", "success", None, False),
        ("dual_franka", "failure", None, True),
        ("dual_franka", "abort", None, True),
        ("dual_franka", "success", "planner transport failed", True),
        ("libero", "success", None, True),
    ],
)
def test_cli_direct_verdict_finalizes_and_merges_only_without_errors(
    tmp_path,
    monkeypatch,
    dual_franka_robot_config,
    verdict,
    planner_error,
    robot_name,
    auto_merge,
):
    env = _FakeEnv()
    handlers = {}

    def reader(input_queue, **kwargs):
        handlers["line"] = kwargs["line_handler"]
        input_queue.put("test task")

    monkeypatch.setattr("rpent.cli.tui.start_interactive_reader", reader)

    class Planner:
        def solve(self, *, toolkit, input_queue, **kwargs):
            toolkit._operator_input = lambda *args: "done"
            _call(toolkit, "request_scene_reset", reason="test")
            _call(toolkit, "move_delta", arm="right", delta_xyz=[0.01, 0, 0])
            inbox = toolkit.memory.root / "_internal/inbox/dual_franka_t0"
            inbox.mkdir(parents=True, exist_ok=True)
            (inbox / "new_global_strategy_lesson.md").write_text(
                "---\nid: lesson\nscope: global\nkind: strategy\ntitle: Lesson\n"
                "applies_when: Same setup\nconfidence: single-shot\n"
                "evidence:\n  cells: [dual_franka_t0]\n---\nObserved attempt.\n"
            )
            assert handlers["line"]("/" + verdict)
            assert input_queue.get(timeout=1) is None
            return SimpleNamespace(
                finish_result=None, messages=[], stats={}, error=planner_error
            )

    spec = replace(
        robot_spec.get_robot_spec(),
        init_runtime=lambda *args: (
            [],
            {"env": env, "model": None, "task_description": "test"},
        ),
    )
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    original_toolkit_factory = cli.get_toolkit
    monkeypatch.setattr(
        cli,
        "get_toolkit",
        lambda name, **kwargs: original_toolkit_factory("dual_franka", **kwargs),
    )
    monkeypatch.setattr(cli, "build_planner", lambda *args, **kwargs: Planner())
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            robot_name,
            "--planner",
            "codex",
            "--explore",
            "--interactive",
            "--output-dir",
            str(tmp_path / "run"),
            "--memory-dir",
            str(tmp_path / "memory"),
            "--robot-config",
            str(dual_franka_robot_config),
            *([] if auto_merge else ["--no-auto-merge-memory"]),
        ],
    )
    assert cli.main() == (1 if planner_error else 0)
    assert (tmp_path / "memory/task-specific/dual_franka_t0.json").is_file() == (
        auto_merge and verdict == "success" and planner_error is None
    )
    assert (
        tmp_path / "memory/task-specific/dual_franka_t0_recipe.jsonl"
    ).is_file() == (auto_merge and verdict == "success" and planner_error is None)
    assert (tmp_path / "memory/global/lesson.md").is_file() == (
        auto_merge and verdict != "abort" and planner_error is None
    )
    events = json.loads(
        (tmp_path / "run/sessions/session_001/operator_events.json").read_text()
    )
    assert events[-1]["status"] == ("failure" if verdict == "abort" else verdict)
    assert events[-1]["operator_finished"] is True
