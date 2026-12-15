# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoboDojo XPolicyLab model episode lifecycle and session cleanup."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Event

import pytest
from pydantic_ai.models.test import TestModel

from robots.robodojo.xpolicylab import model as model_mod
from robots.robodojo.xpolicylab import session
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.api_loop import ApiAgentLoop
from rpent.planner.base import PlannerResult
from rpent.session import EnvState, planner_capture

from .conftest import make_episode_observation


@pytest.mark.parametrize("with_details", [False, True])
def test_two_episodes_clear_history_targets_and_use_actual_layout(
    tmp_path, monkeypatch, with_details
):
    calls = []

    class Planner:
        def solve(self, **kwargs):
            for key in ("system_prompt", "user_message"):
                assert "Official public task details." not in kwargs[key]
                assert "Public scoring rules." not in kwargs[key]
            toolkit = kwargs["toolkit"]
            env = toolkit._primitives.env
            assert env.history_step == env.inference_count == 0
            assert env._client.held is None
            tools = {tool.name: tool.description for tool in toolkit.list_tools()}
            assert "reset" not in tools
            assert "not measured opening" in tools["set_gripper"]
            view = toolkit.execute_tool("view_env_state", {"step": -1})
            assert len(view.images) == 3
            visible = json.dumps(view.data)
            assert "Test public feedback" in visible
            assert "Official public task details." not in visible
            assert "Public scoring rules." not in visible
            result = toolkit.execute_tool(
                "set_gripper", {"arm": "right", "val": 0, "steps": 2}
            )
            assert not result.is_error, result
            assert result.data["log"]["result"]["gripper_target"] == 0
            assert "gripper_val" not in result.data["log"]["result"]
            env.policy_observation()
            assert env.inference_count == 1
            calls.append(env)
            return PlannerResult(
                finish_result={"status": "partial"}, messages=[], stats={}
            )

    monkeypatch.setattr(session, "build_planner", lambda *a, **kw: Planner())
    model = model_mod.Model(
        {
            "env_cfg_type": "arx_x5",
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    for layout in (0, 1):
        model.reset()
        initial = make_episode_observation(layout=layout)
        expected_output = tmp_path / "episodes" / f"stack_blocks_s1_l{layout}"
        if layout == 1:
            attempt = "retry.2"
            initial["rpent_episode"]["attempt"] = attempt
            expected_output /= attempt
        if with_details:
            initial["extra_info"]["scoring"] = ["Public scoring rules."]
        else:
            initial.pop("extra_info")
        model.update_obs(initial)
        try:
            while model.worker.is_alive():
                actions = model.get_action()
                for action in actions:
                    obs = deepcopy(model.bridge.obs)
                    if not action.get("_rpent_capture"):
                        obs["episode_status"]["step"] += 1
                        obs["state"]["right_ee_joint_state"] = action[
                            "right_ee_joint_state"
                        ]
                    model.update_obs(obs)
            model.worker.join(5)
            assert model.report["status"] == "completed", model.report
            assert model.report["native_steps"] == model.report["history_steps"] == 2
            assert model.report["inference_count"] == 1
            assert model.report["episode"]["layout"] == layout
            assert model.output == expected_output
            assert json.loads((model.output / "task-instruction.json").read_text()) == {
                "instruction": "Test public feedback",
                "source": "observation.instruction",
            }
        finally:
            model.abort()
    assert calls[0] is not calls[1]
    assert len(list((tmp_path / "episodes").rglob("report.json"))) == 2


@pytest.mark.parametrize("reason", ["finish", "tool_limit", "cancelled"])
def test_terminal_status_waits_for_cleanup(tmp_path, monkeypatch, reason):
    closing, finish_cleanup = Event(), Event()

    class Toolkit:
        def __init__(self, **kwargs):
            pass

        def close(self):
            closing.set()
            assert finish_cleanup.wait(5)

    class Planner:
        def solve(self, **kwargs):
            if reason == "cancelled":
                raise asyncio.CancelledError("planner cancelled")
            return PlannerResult(
                finish_result={"_finish": True, "status": "stuck"}
                if reason == "finish"
                else None,
                stop_reason=reason,
            )

    monkeypatch.setattr(session, "PolicyToolkit", Toolkit)
    monkeypatch.setattr(session, "build_planner", lambda *a, **kw: Planner())
    model = model_mod.Model(
        {
            "env_cfg_type": "arx_x5",
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    model.reset()
    model.update_obs(make_episode_observation())
    try:
        assert closing.wait(5)
        assert model.episode_report()["status"] == "running"
    finally:
        finish_cleanup.set()
        model.worker.join(5)
    report = json.loads((model.output / "report.json").read_text())
    assert (
        report["status"]
        == model.episode_report()["status"]
        == ("failed" if reason == "cancelled" else "completed")
    )
    assert report["stop_reason"] == reason


def test_reset_cancels_planner_waiting_for_provider(tmp_path, monkeypatch):
    waiting = Event()
    cancelled = Event()

    async def wait_for_provider(*args, **kwargs):
        waiting.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    class Toolkit:
        def __init__(self, **kwargs):
            pass

        def set_tool_budget(self, budget):
            pass

        def close(self):
            pass

    planner = ApiAgentLoop(model=TestModel(), dashboard_events=NullDashboardEventSink())
    monkeypatch.setattr(planner, "_solve", wait_for_provider)
    monkeypatch.setattr(session, "PolicyToolkit", Toolkit)
    monkeypatch.setattr(session, "build_planner", lambda *a, **kw: planner)
    model = model_mod.Model(
        {
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    model.reset()
    model.update_obs(make_episode_observation())
    assert waiting.wait(5)
    output, worker = model.output, model.worker
    with ThreadPoolExecutor() as executor:
        executor.submit(model.reset).result(timeout=5)
    assert cancelled.is_set() and not worker.is_alive()
    assert (
        json.loads((output / "report.json").read_text())["stop_reason"] == "cancelled"
    )
    assert model.episode_report()["status"] == "waiting"


def test_model_clean_stop_after_native_end_and_capture_close_order(
    tmp_path, monkeypatch
):
    events = []

    class FakeEnvClient:
        history_step = 3
        inference_count = 1

        def __init__(self, *_args, **_kwargs):
            pass

        def close(self):
            events.append("env.close")

    class FakeToolkit:
        state = EnvState(tmp_path)

        def list_tools(self):
            return ()

        def close(self):
            events.append("toolkit.close")

    def fake_build_session(*, config, episode, output, env, cancellation):
        (output / "system_prompt.txt").write_text("Use the RoboDojo tools.")
        toolkit = FakeToolkit()

        def solve():
            task = toolkit.state.get_task()
            assert task.instruction == "stack the bowls"
            assert task.config.data["system_prompt"] == "Use the RoboDojo tools."
            assert task.config.data["tools"] == []
            events.append("solve")
            model.bridge.terminated = True
            return PlannerResult(
                finish_result=None,
                stop_reason="model_output",
                stats={"turns": 1},
            )

        return toolkit, solve

    monkeypatch.setattr(model_mod, "RoboDojoEnvClient", FakeEnvClient)
    monkeypatch.setattr(model_mod, "build_xpolicylab_session", fake_build_session)
    monkeypatch.setattr(
        planner_capture,
        "end_planner_task",
        lambda *args, **kwargs: events.append("capture.end"),
    )

    model = model_mod.Model(
        {
            "output_dir": str(tmp_path),
            "am_endpoint": "socket://vpp2:9201",
            "memory_dir": str(tmp_path),
            "record_trajectory": True,
        }
    )
    model.reset()
    model.update_obs(
        {
            "instruction": "stack the bowls",
            "episode_status": {
                "step": 0,
                "step_limit": 100,
                "terminated": False,
                "truncated": False,
            },
            "rpent_episode": {
                "task": "stack_bowls",
                "seed": 1,
                "layout": 0,
                "attempt": "a1",
            },
        }
    )
    model.worker.join(timeout=5)
    assert model.report["status"] == "completed"
    assert model.report["history_steps"] == 3
    assert model.report["inference_count"] == 1
    assert events == ["solve", "toolkit.close", "env.close", "capture.end"]


def test_model_init_initializes_output_root_for_shared_run_log(tmp_path, monkeypatch):
    recorded = []
    monkeypatch.setattr(
        model_mod,
        "init_output_dir",
        lambda path: recorded.append(Path(path)) or Path(path),
    )
    out_root = tmp_path / "run_root"
    model = model_mod.Model(
        {
            "output_dir": str(out_root),
            "am_endpoint": "socket://vpp2:9201",
            "memory_dir": str(tmp_path),
        }
    )
    assert model.output_root == out_root.resolve()
    assert recorded == [out_root.resolve()]
