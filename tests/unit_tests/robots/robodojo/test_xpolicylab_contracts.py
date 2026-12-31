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

import asyncio
import fcntl
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.primitives import RoboDojoPrimitives
from robots.robodojo.xpolicylab import evaluator
from robots.robodojo.xpolicylab.bridge import Bridge, ExternalEnvironment
from robots.robodojo.xpolicylab.motion import MotionPlanner
from robots.robodojo.xpolicylab.toolkit import set_gripper_target


def make_primitives(bridge):
    return RoboDojoPrimitives(
        env=RoboDojoEnvClient(
            ExternalEnvironment(bridge, lambda *_: {}),
            expected_meta={"mode": "xpolicylab"},
        ),
        check_cancelled=bridge.check,
    )


def observation():
    return {
        "instruction": "Test public feedback",
        "episode_status": {
            "step": 0,
            "step_limit": 100,
            "terminated": False,
            "truncated": False,
        },
        "vision": {
            c: {"color": np.zeros((2, 2, 3), dtype=np.uint8)}
            for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        },
        "state": {
            **{f"{a}_arm_joint_state": [0.0] * 6 for a in ("left", "right")},
            **{f"{a}_ee_joint_state": [1.0] for a in ("left", "right")},
            **{
                f"{a}_ee_pose": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
                for a in ("left", "right")
            },
        },
    }


def feedback(bridge, action, step):
    obs = deepcopy(bridge.obs)
    for arm in ("left", "right"):
        obs["state"][f"{arm}_ee_joint_state"] = action[f"{arm}_ee_joint_state"]
        if f"{arm}_arm_joint_state" in action:
            # Simulate joint tracking error.
            obs["state"][f"{arm}_arm_joint_state"] = (
                np.asarray(action[f"{arm}_arm_joint_state"]) * 0.8
            ).tolist()
    obs["episode_status"]["step"] = step
    bridge.observe(obs)


def test_gripper_target_is_not_reported_as_measured_opening():
    b = Bridge()
    b.observe(observation())
    p = make_primitives(b)
    with ThreadPoolExecutor(1) as pool:
        try:
            f = pool.submit(set_gripper_target, p, arm="right", val=0.0, steps=3)
            targets = []
            for i in range(3):
                action = b.actions.get(timeout=3)
                targets.append(action["right_ee_joint_state"][0])
                feedback(b, action, i + 1)
            result = f.result(timeout=3).data
            assert result["completed"]
            assert result["executed_steps"] == p.env._history_step == 3
            assert result["gripper_target"] == 0
            assert "gripper_val" not in result
            assert np.allclose(targets, [2 / 3, 1 / 3, 0])
        finally:
            b.stop()


def test_hold_commanded_joints_then_relatch_actual_after_ee_action():
    b = Bridge()
    b.observe(observation())
    p = make_primitives(b)
    with ThreadPoolExecutor(1) as pool:
        try:
            f = pool.submit(
                p.env.step_joint_update, arm="left", arm_qpos=[0.1] * 6, capture=True
            )
            a = b.actions.get(timeout=3)
            before = b.obs
            feedback(b, a, 1)
            receipt = f.result(timeout=3)
            assert receipt["before_observation"] is before
            assert receipt["action"] == a
            assert receipt["action_type"] == "joint"
            assert receipt["step_result"][3]["executed_actions"] == 1
            f = pool.submit(set_gripper_target, p, arm="right", val=0.0, steps=1)
            a = b.actions.get(timeout=3)
            assert np.allclose(a["left_arm_joint_state"], 0.1)
            feedback(b, a, 2)
            f.result(timeout=3)
            ee = {
                f"{arm}_{field}": b.obs["state"][f"{arm}_{field}"]
                for arm in ("left", "right")
                for field in ("ee_pose", "ee_joint_state")
            }
            f = pool.submit(p.env.step, ee, capture=True)
            a = b.actions.get(timeout=3)
            before = b.obs
            feedback(b, a, 3)
            receipt = f.result(timeout=3)
            assert receipt["before_observation"] is before
            assert receipt["action"] == ee
            assert receipt["action_type"] == "ee"
            assert receipt["step_result"][3]["executed_actions"] == 1
            f = pool.submit(set_gripper_target, p, arm="right", val=1.0, steps=1)
            a = b.actions.get(timeout=3)
            assert np.allclose(a["left_arm_joint_state"], 0.08)
            feedback(b, a, 4)
            f.result(timeout=3)
            assert p.env._history_step == 4
        finally:
            b.stop()


def test_unacknowledged_action_does_not_enter_history():
    b = Bridge()
    b.observe(observation())
    p = make_primitives(b)
    with ThreadPoolExecutor(1) as pool:
        f = pool.submit(set_gripper_target, p, arm="left", val=0.0, steps=1)
        b.actions.get(timeout=3)
        b.stop()
        outcome = f.result(timeout=3)
    assert outcome.execution_uncertain
    result = outcome.data
    assert not result["completed"]
    assert result["executed_steps"] == 0
    assert p.env._history_step == 0
    with pytest.raises(RuntimeError):
        p.env.policy_observation()


def observed(step=0, layout=0):
    obs = observation()
    obs["episode_status"]["step"] = step
    obs["rpent_episode"] = {"task": "stack_blocks", "seed": 1, "layout": layout}
    obs["extra_info"] = {"detailed_instruction": "Official public task details."}
    return obs


@pytest.mark.parametrize("with_details", [False, True])
def test_two_episodes_clear_history_targets_and_use_actual_layout(
    tmp_path, monkeypatch, with_details
):
    from robots.robodojo.xpolicylab import model as module
    from robots.robodojo.xpolicylab import session
    from rpent.planner.base import PlannerResult

    calls = []

    class Planner:
        def solve(self, **kwargs):
            for key in ("system_prompt", "user_message"):
                assert "Official public task details." not in kwargs[key]
                assert "Public scoring rules." not in kwargs[key]
            toolkit = kwargs["toolkit"]
            assert toolkit.is_frozen
            env = toolkit._primitives.env
            assert env._history_step == env._inference_index == 0
            assert toolkit._primitives.env._client.held is None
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
            assert env._inference_index == 1
            calls.append(env)
            return PlannerResult(
                finish_result={"status": "partial"}, messages=[], stats={}
            )

    monkeypatch.setattr(session, "build_planner", lambda *a, **kw: Planner())
    model = module.Model(
        {
            "env_cfg_type": "arx_x5",
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    for layout in (0, 1):
        model.reset()
        initial = observed(layout=layout)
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


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "native_success_at_limit",
        "native_failure_at_limit",
        "planner",
        "rpc",
        "physx",
    ],
)
def test_official_finish_score_and_infrastructure_separation(tmp_path, failure):
    from robots.robodojo.xpolicylab.deploy import eval_one_episode

    class Reward:
        def get_score(self):
            return [25.0]

    class PhysXFatalError(Exception):
        pass

    fault = PhysXFatalError("native PhysX failure")
    scene_path = tmp_path / "stack_blocks_7.json"
    scene_path.write_text("{}")

    class Env:
        task_name = "stack_blocks"
        eval_seed = 1
        env_seeds = [7]
        success_nums = 2
        fail_nums = 3
        save_dir = tmp_path
        seed_manager = SimpleNamespace(
            eval_seed=1, seed_info={7: {"scene_layout": str(scene_path)}}
        )
        current_env_seed_map = {0: 7}
        scene_manager = SimpleNamespace(
            layout_manager=SimpleNamespace(saved_layouts=[{}])
        )
        step_lim = 100
        at_limit = failure in {"native_success_at_limit", "native_failure_at_limit"}
        take_action_cnt = [step_lim if at_limit else 0]
        success = [failure != "native_failure_at_limit"]
        reward_manager = Reward()
        closed = False

        def is_episode_end(self):
            return self.at_limit or not self.success[0]

        def get_obs(self):
            if failure == "physx":
                raise fault
            return observed()

        def get_score(self):
            raise AssertionError(
                "Scoring rules were already registered before the episode"
            )

        def close(self):
            self.closed = True

    class Client:
        closed = False
        aborted = False

        def call(self, func_name, **kw):
            if func_name == "get_action":
                if failure == "rpc":
                    raise ConnectionError("connection lost")
                return []
            if func_name == "abort":
                self.aborted = True
            if func_name == "episode_report":
                return {
                    "status": "failed" if failure == "planner" else "completed",
                    "timeout_s": 4800,
                    "error": "planner failed" if failure == "planner" else None,
                }
            if func_name == "update_obs":
                if env.at_limit:
                    status = kw["obs"]["episode_status"]
                    assert (
                        status["truncated"] and status["terminated"] is env.success[0]
                    )
                episode = kw["obs"]["rpent_episode"]
                assert episode["task"] == "stack_blocks"
                assert (episode["seed"], episode["layout"]) == (1, 7)
                assert (layout_dir / episode["attempt"]).is_dir()

        def close(self):
            self.closed = True

    env, client = Env(), Client()
    layout_dir = tmp_path / "rpent/layout_7"
    if failure == "physx":
        with pytest.raises(PhysXFatalError) as exc:
            eval_one_episode(env, client)
        assert exc.value is fault
        assert not client.aborted and not env.closed and not client.closed
        (output,) = layout_dir.iterdir()
        assert not (output / "infrastructure-error.json").exists()
    elif failure in {"planner", "rpc"}:
        with pytest.raises(SystemExit) as exc:
            eval_one_episode(env, client)
        assert exc.value.code == 2
        assert client.aborted and env.closed and client.closed
        (output,) = layout_dir.iterdir()
        assert not (output / "native-result.json").exists()
        assert (output / "infrastructure-error.json").exists()
    else:
        eval_one_episode(env, client)
        selected = json.loads((layout_dir / "record_5.json").read_text())
        output = layout_dir / selected["attempt"]
        result = json.loads((output / "native-result.json").read_text())
        success = failure == "native_success_at_limit"
        assert result["success"] is success
        assert result["score"] == (100 if success else 25)
        assert result["layout"] == 7


def test_public_status_never_exposes_partial_score():
    b = Bridge()
    obs = observed()
    obs["episode_status"].update(terminated=True, success=True, score=75)
    b.observe(obs)
    assert b.status == {"step": 0, "step_limit": 100, "success": True}


@pytest.mark.parametrize("reason", ["finish", "tool_limit", "cancelled"])
def test_terminal_status_waits_for_cleanup(tmp_path, monkeypatch, reason):
    from threading import Event

    from robots.robodojo.xpolicylab import model as module
    from robots.robodojo.xpolicylab import session
    from rpent.planner.base import PlannerResult

    closing, finish_cleanup = Event(), Event()

    class Toolkit:
        def __init__(self, **kwargs):
            pass

        def freeze(self):
            pass

        def stop_calls(self):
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
    model = module.Model(
        {
            "env_cfg_type": "arx_x5",
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    model.reset()
    model.update_obs(observed())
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
    from pydantic_ai.models.test import TestModel

    from robots.robodojo.xpolicylab import model as module
    from robots.robodojo.xpolicylab import session
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.api_loop import ApiAgentLoop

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

        def freeze(self):
            pass

        def set_tool_budget(self, budget):
            pass

        def close(self):
            pass

    planner = ApiAgentLoop(model=TestModel(), dashboard_events=NullDashboardEventSink())
    monkeypatch.setattr(planner, "_solve", wait_for_provider)
    monkeypatch.setattr(session, "PolicyToolkit", Toolkit)
    monkeypatch.setattr(session, "build_planner", lambda *a, **kw: planner)
    model = module.Model(
        {
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    model.reset()
    model.update_obs(observed())
    assert waiting.wait(5)
    output, worker = model.output, model.worker
    with ThreadPoolExecutor() as executor:
        executor.submit(model.reset).result(timeout=5)
    assert cancelled.is_set() and not worker.is_alive()
    assert (
        json.loads((output / "report.json").read_text())["stop_reason"] == "cancelled"
    )
    assert model.episode_report()["status"] == "waiting"


def test_model_cleanup_preserves_session_error_when_env_close_raises(
    tmp_path, monkeypatch
):
    from robots.robodojo.xpolicylab import model as module
    from rpent.planner.base import PlannerResult

    closed: list[str] = []

    class FakeSession:
        def close(self):
            closed.append("session")
            raise RuntimeError("session close boom")

    class FakeEnv:
        history_step = 0
        inference_count = 0

        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            closed.append("env")
            raise RuntimeError("env close boom")

    monkeypatch.setattr(module, "RoboDojoEnvClient", FakeEnv)
    monkeypatch.setattr(
        module,
        "build_xpolicylab_session",
        lambda **kwargs: (
            FakeSession(),
            lambda: PlannerResult(
                finish_result={"_finish": True}, stop_reason="finish"
            ),
        ),
    )
    model = module.Model(
        {
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    model.reset()
    model.update_obs(observed())
    model.worker.join(5)
    assert closed == ["session", "env"]
    report = json.loads((model.output / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["cleanup_error"] == "session close boom"


def test_model_cleanup_does_not_swallow_session_interrupt_when_env_close_raises(
    tmp_path, monkeypatch
):
    from robots.robodojo.xpolicylab import model as module
    from rpent.planner.base import PlannerResult
    from rpent.utils.teardown import GracefulTermination

    closed: list[str] = []
    thread_exc: list[BaseException] = []

    class FakeSession:
        def close(self):
            closed.append("session")
            raise GracefulTermination(15)

    class FakeEnv:
        history_step = 0
        inference_count = 0

        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            closed.append("env")
            raise RuntimeError("env close boom")

    monkeypatch.setattr(module, "RoboDojoEnvClient", FakeEnv)
    monkeypatch.setattr(
        module,
        "build_xpolicylab_session",
        lambda **kwargs: (
            FakeSession(),
            lambda: PlannerResult(
                finish_result={"_finish": True}, stop_reason="finish"
            ),
        ),
    )
    model = module.Model(
        {
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    model.reset()
    model.bridge.observe(observed())
    model.context = {"task": "stack_blocks", "seed": 1, "layout": 0}
    model.output = tmp_path / "episodes" / "sync_interrupt"
    model.output.mkdir(parents=True)
    model.report = {"status": "running", "episode": model.context}
    try:
        model._run_episode()
    except BaseException as exc:
        thread_exc.append(exc)
    assert closed == ["session", "env"]
    assert len(thread_exc) == 1
    assert isinstance(thread_exc[0], GracefulTermination)
    report = json.loads((model.output / "report.json").read_text())
    assert report["status"] == "failed"
    assert "GracefulTermination" in report["cleanup_error"]


def test_single_result_checks_layout_native_instruction_and_score(
    tmp_path, monkeypatch
):
    from robots.robodojo.xpolicylab import evaluator
    from robots.robodojo.xpolicylab.evaluator import verify_results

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


def test_evaluation_profile_resolves_pinned_and_local_memory(tmp_path, monkeypatch):
    from robots.robodojo.xpolicylab import config
    from robots.robodojo.xpolicylab.__main__ import build_parser

    monkeypatch.setenv("CODEX_MODEL", "ambient-model")
    args = build_parser().parse_args(
        ["--task", "stack_blocks", "--runtime-root", ".", "--output-dir", "out"]
    )
    calls = []

    def prepare(source, robot):
        calls.append(source)
        path = tmp_path / source.split("@")[1] / robot
        path.mkdir(parents=True)
        return path

    monkeypatch.setattr(config, "prepare_explicit_source", prepare)
    profile = config.evaluation_profile(args)
    assert (profile["planner"], profile["model"], profile["reasoning_effort"]) == (
        "codex",
        "gpt-6.2-astra",
        "high",
    )
    assert (profile["max_turns"], profile["timeout"]) == (10000, 4800)
    record = config.memory_input(profile)
    assert calls == ["RLinf/RPent-memory@da70381c8b105a191d353acf9f5fcb095f89b5c8"]
    assert record["source"] == record["expected_source"]
    args.memory_dir = tmp_path
    args.planner, args.model = "api", "test-model"
    local = config.evaluation_profile(args)
    assert local["model"] == "test-model"
    assert config.memory_input(local)["source"] is None
    (tmp_path / ".rpent-source.json").write_text(json.dumps(record["source"]))
    assert config.memory_input(local)["source"] == record["source"]
    with pytest.raises(ValueError, match="expected"):
        config.memory_input({**local, "memory_revision": "wrong-revision"})
    assert len(calls) == 1


def test_official_task_counts_and_worker_arguments(tmp_path, monkeypatch):
    from robots.robodojo.xpolicylab import batch
    from robots.robodojo.xpolicylab.__main__ import build_parser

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
    from robots.robodojo.xpolicylab import batch
    from robots.robodojo.xpolicylab.__main__ import build_parser

    args = build_parser().parse_args(
        [
            "--runtime-root",
            str(tmp_path),
            "--dimensions",
            "memory",
            "--am-endpoint",
            "socket://vpp2:9100",
            "--output-dir",
            str(tmp_path / "out"),
            "--memory-dir",
            str(tmp_path),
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
    monkeypatch.setattr(batch, "check_runtime", lambda _: None)
    monkeypatch.setattr(batch, "run_inputs", lambda *_: ({"sha": "fixed-inputs"}, {}))
    (tmp_path / "XPolicyLab/policy").mkdir(parents=True)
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
    monkeypatch.setattr(batch.time, "sleep", lambda _: None)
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
    script = tmp_path / "scripts/robodojo.sh"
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
        batch.summarize_batch(tmp_path, args.output_dir, seed=1)
    copied.write_bytes(raw)
    assert batch.summarize_batch(tmp_path, args.output_dir, seed=1).read_bytes() == raw
    monkeypatch.setattr(batch, "run_inputs", lambda *_: ({"sha": "changed-inputs"}, {}))
    with pytest.raises(ValueError, match="inputs changed"):
        batch.run_batch(args)


def test_layout_selection_preserves_official_ids_and_resume_exclusions(tmp_path):
    from robots.robodojo.xpolicylab.evaluator import (
        episode_selection,
        select_seed_queue,
    )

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


def test_deployment_config_validates_planner_reasoning_model_and_revision():
    from robots.robodojo.xpolicylab.config import deployment_config

    with pytest.raises(ValueError, match="Unsupported planner"):
        deployment_config({"planner": "flash"})
    with pytest.raises(ValueError, match="Unsupported planner"):
        deployment_config({"planner": "unknown"})
    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        deployment_config({"reasoning_effort": "extreme"})
    with pytest.raises(ValueError, match="--model is required"):
        deployment_config({"planner": "api"})
    with pytest.raises(ValueError, match="40-character lowercase hex"):
        deployment_config({"memory_revision": "main"})

    switched = deployment_config({"planner": "opencode"})
    assert switched["model"] is None
    assert switched["reasoning_effort"] == "none"

    api_cfg = deployment_config({"planner": "api", "model": "openai:gpt-5.4"})
    assert api_cfg["reasoning_effort"] == "high"


def test_set_gripper_target_clips_initial_state_and_rejects_nonfinite():
    from robots.robodojo.primitives import RoboDojoPrimitives
    from robots.robodojo.xpolicylab.toolkit import set_gripper_target

    sent = []

    class FakeEnv:
        def __init__(self, initial):
            self.initial = initial

        def get_motion_state(self):
            return {"left_gripper_target": self.initial}

    class FakePrimitives(RoboDojoPrimitives):
        def __init__(self, initial):
            self.env = FakeEnv(initial)

        def _check_cancelled(self):
            pass

        def _execute(self, actions):
            sent.extend(a["gripper"] for a in actions)
            return {"steps": len(actions)}

    set_gripper_target(FakePrimitives(1.2), arm="left", val=0.0, steps=2)
    assert sent == [pytest.approx(0.5), pytest.approx(0.0)]

    with pytest.raises(ValueError, match="Non-finite"):
        set_gripper_target(FakePrimitives(float("nan")), arm="left", val=0.0, steps=2)


def test_model_clean_stop_after_native_end_and_capture_close_order(
    tmp_path, monkeypatch
):
    from robots.robodojo.xpolicylab import model as model_mod
    from rpent.planner.base import PlannerResult
    from rpent.session import EnvState, planner_capture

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

    class FakeSession:
        def __init__(self, toolkit):
            self.toolkit = toolkit

        def close(self):
            events.append("session.close")

    def fake_build_session(*, config, episode, output, env, cancellation):
        (output / "system_prompt.txt").write_text("Use the RoboDojo tools.")
        toolkit = FakeToolkit()
        session = FakeSession(toolkit)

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

        return session, solve

    monkeypatch.setattr(
        model_mod, "MotionPlanner", lambda _root: SimpleNamespace(plan_arm_path=None)
    )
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
    assert events == ["solve", "session.close", "env.close", "capture.end"]


def test_build_xpolicylab_session_closes_rpc_and_primitives_lifo(tmp_path, monkeypatch):
    from robots.robodojo.xpolicylab import session as session_mod

    events = []

    class FakeRpc:
        def __init__(self, endpoint):
            self.endpoint = endpoint

        def close(self):
            events.append(f"close:{self.endpoint}")

    class FakePrimitives:
        def __init__(self):
            self._check_cancelled = lambda: None

        def close(self):
            events.append("close:primitives")

    class FakePolicyToolkit:
        def __init__(self, *, primitives, **_kwargs):
            self._primitives = primitives

        def freeze(self):
            events.append("freeze")

        def stop_calls(self):
            events.append("stop_calls")

    monkeypatch.setattr(session_mod, "make_rpc_client", FakeRpc)
    monkeypatch.setitem(
        sys.modules,
        "components.models.vpp2.client",
        SimpleNamespace(VPP2Client=lambda rpc: rpc),
    )
    monkeypatch.setitem(
        sys.modules,
        "components.models.sam3.client",
        SimpleNamespace(Sam3Client=lambda rpc: rpc),
    )
    monkeypatch.setattr(
        session_mod, "build_robodojo_primitives", lambda **_kw: FakePrimitives()
    )
    monkeypatch.setattr(session_mod, "PolicyToolkit", FakePolicyToolkit)
    session, _solve = session_mod.build_xpolicylab_session(
        config={
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://vpp2",
            "sam3_endpoint": "socket://sam3",
            "planner": "api",
            "model": "m",
            "reasoning_effort": "low",
            "timeout": 10,
            "max_turns": 1,
        },
        episode={"task": "stack_bowls", "seed": 0, "layout": 0},
        output=tmp_path,
        env=SimpleNamespace(get_obs=lambda: {}),
        cancellation=SimpleNamespace(),
    )
    session.close()
    assert events == [
        "freeze",
        "stop_calls",
        "close:primitives",
        "close:socket://sam3",
        "close:socket://vpp2",
    ]


def test_build_xpolicylab_session_cleans_opened_resources_on_init_failure(
    tmp_path, monkeypatch
):
    from robots.robodojo.xpolicylab import session as session_mod

    events = []

    class FakeRpc:
        def __init__(self, endpoint):
            self.endpoint = endpoint

        def close(self):
            events.append(f"close:{self.endpoint}")

    class FakePrimitives:
        def close(self):
            events.append("close:primitives")

    def fail_toolkit(**_kwargs):
        raise RuntimeError("toolkit init boom")

    monkeypatch.setattr(session_mod, "make_rpc_client", FakeRpc)
    monkeypatch.setitem(
        sys.modules,
        "components.models.vpp2.client",
        SimpleNamespace(VPP2Client=lambda rpc: rpc),
    )
    monkeypatch.setitem(
        sys.modules,
        "components.models.sam3.client",
        SimpleNamespace(Sam3Client=lambda rpc: rpc),
    )
    monkeypatch.setattr(
        session_mod, "build_robodojo_primitives", lambda **_kw: FakePrimitives()
    )
    monkeypatch.setattr(session_mod, "PolicyToolkit", fail_toolkit)

    with pytest.raises(RuntimeError, match="toolkit init boom"):
        session_mod.build_xpolicylab_session(
            config={
                "memory_dir": str(tmp_path / "memory"),
                "am_endpoint": "socket://vpp2",
                "sam3_endpoint": "socket://sam3",
                "planner": "api",
                "model": "m",
                "reasoning_effort": "low",
                "timeout": 10,
                "max_turns": 1,
            },
            episode={"task": "stack_bowls", "seed": 0, "layout": 0},
            output=tmp_path,
            env=SimpleNamespace(get_obs=lambda: {}),
            cancellation=SimpleNamespace(),
        )
    assert events == [
        "close:primitives",
        "close:socket://sam3",
        "close:socket://vpp2",
    ]


def test_run_batch_checks_runtime_before_creating_output_dir(tmp_path, monkeypatch):
    from robots.robodojo.xpolicylab import batch
    from robots.robodojo.xpolicylab.__main__ import build_parser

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


def test_model_init_initializes_output_root_for_shared_run_log(tmp_path, monkeypatch):
    from robots.robodojo.xpolicylab import model as model_mod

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


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--memory-dir", ""),
        ("--memory-dir", "   "),
        ("--runtime-root", ""),
        ("--output-dir", ""),
    ],
)
def test_build_parser_rejects_empty_path_arguments(tmp_path, flag, value):
    from robots.robodojo.xpolicylab.__main__ import build_parser

    argv = {
        "--runtime-root": str(tmp_path),
        "--output-dir": str(tmp_path / "out"),
    }
    argv[flag] = value
    args_list = ["--task", "stack_bowls"]
    for key, val in argv.items():
        args_list.extend([key, val])
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(args_list)
    assert exc_info.value.code == 2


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


def test_motion_planner_loads_configuration_once_and_uses_each_arm_pose(
    tmp_path, monkeypatch
):
    robots = [
        {"default_root_pos": [x, 0, 0.1], "default_root_rot": [1, 0, 0, 0]}
        for x in [-1, 1]
    ]
    for name, config in {
        "env_cfg/robot/dual_x5.yml": {"robots": robots},
        "env_cfg/sim/sim_config.yml": {"dt": 0.02},
        "Assets/Robots/x5/robot_config.yml": {
            "arm_joints_name": ["joint"],
            "gripper_joints_name": ["grip"],
        },
    }.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(config))
    factory = Mock()
    monkeypatch.setitem(
        sys.modules,
        "env.planner_manager.curobo_planner",
        SimpleNamespace(CuroboPlanner=factory),
    )
    motion = MotionPlanner(tmp_path)
    factory.assert_not_called()
    plan = factory.return_value.plan_path
    for arm, robot in zip(("left", "right"), robots, strict=True):
        assert (
            motion.plan_arm_path(arm, [1, 2, 3, 0, 2, 0, 0], [0.5]) is plan.return_value
        )
        plan.assert_called_with(
            curr_joint_pos=[0.5],
            target_ee_pose=[1, 2, 3, 0, 1, 0, 0],
            real_robot_pose=robot["default_root_pos"] + robot["default_root_rot"],
        )
    factory.assert_called_once_with(
        robot_origin_pose=[0, 0, 0, 1, 0, 0, 0],
        active_joints_name=["joint"],
        all_joints=["joint", "grip"],
        dt=0.02,
        yml_path=str(tmp_path / "Assets/Robots/x5/curobo.yml"),
        table_height=pytest.approx(0.64),
    )
    with pytest.raises(ValueError, match="nonzero"):
        motion.plan_arm_path("left", [0] * 7, [0.5])
    assert plan.call_count == 2
