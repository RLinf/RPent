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

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.xpolicylab.bridge import Bridge, PublicPrimitives


def make_primitives(bridge):
    return PublicPrimitives(
        env=RoboDojoEnvClient(bridge, expected_meta={"mode": "xpolicylab"}),
        check_cancelled=bridge.check,
    )


def observation():
    return {
        "instruction": "Test public feedback",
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
            # Simulate imperfect tracking, so commanded and measured differ.
            obs["state"][f"{arm}_arm_joint_state"] = (
                np.asarray(action[f"{arm}_arm_joint_state"]) * 0.8
            ).tolist()
    bridge.observe(obs)
    assert bridge.status["step"] == step


def test_gripper_target_is_not_reported_as_measured_opening():
    b = Bridge(100)
    b.observe(observation())
    p = make_primitives(b)
    with ThreadPoolExecutor(1) as pool:
        try:
            f = pool.submit(p.set_gripper, arm="right", val=0.0, steps=3)
            targets = []
            for i in range(3):
                action = b.next_action(timeout=3)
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
    b = Bridge(100)
    b.observe(observation())
    p = make_primitives(b)
    with ThreadPoolExecutor(1) as pool:
        try:
            f = pool.submit(p.env.step_joint_update, arm="left", arm_qpos=[0.1] * 6)
            a = b.next_action(timeout=3)
            feedback(b, a, 1)
            f.result(timeout=3)
            f = pool.submit(p.set_gripper, arm="right", val=0.0, steps=1)
            a = b.next_action(timeout=3)
            assert np.allclose(a["left_arm_joint_state"], 0.1)
            feedback(b, a, 2)
            f.result(timeout=3)
            ee = {
                f"{arm}_{field}": b.obs["state"][f"{arm}_{field}"]
                for arm in ("left", "right")
                for field in ("ee_pose", "ee_joint_state")
            }
            f = pool.submit(p.env.step, ee)
            a = b.next_action(timeout=3)
            feedback(b, a, 3)
            f.result(timeout=3)
            f = pool.submit(p.set_gripper, arm="right", val=1.0, steps=1)
            a = b.next_action(timeout=3)
            assert np.allclose(a["left_arm_joint_state"], 0.08)
            feedback(b, a, 4)
            f.result(timeout=3)
            assert p.env._history_step == 4
        finally:
            b.stop()


def test_unacknowledged_action_does_not_enter_history():
    b = Bridge(100)
    b.observe(observation())
    p = make_primitives(b)
    with ThreadPoolExecutor(1) as pool:
        f = pool.submit(p.set_gripper, arm="left", val=0.0, steps=1)
        b.next_action(timeout=3)
        b.stop()
        result = f.result(timeout=3).data
    assert not result["completed"]
    assert result["executed_steps"] == 0
    assert p.env._history_step == 0
    with pytest.raises(RuntimeError):
        p.env.policy_observation()


@pytest.mark.parametrize("delivered", [False, True])
def test_action_feedback_timeout_fails_episode(tmp_path, monkeypatch, delivered):
    import asyncio
    from threading import Event

    from robots.robodojo.xpolicylab import model as module

    class Planner:
        def solve(self, *, toolkit, **kwargs):
            bridge = toolkit._primitives.env._client

            async def run():
                with bridge.planner_turn():
                    await asyncio.to_thread(bridge.send, bridge.targets(), 0)

            asyncio.run(run())

    monkeypatch.setattr(module, "build_planner", lambda *a, **kw: Planner())
    model = module.Model(
        {
            "env_cfg_type": "arx_x5",
            "task": "stack_blocks",
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    model.reset()
    bridge = model.bridge
    waiting, expire = Event(), Event()
    wait_for = bridge.condition.wait_for

    def feedback_timeout(predicate, timeout):
        waiting.set()
        assert wait_for(expire.is_set, timeout=5)
        return predicate()

    monkeypatch.setattr(bridge.condition, "wait_for", feedback_timeout)
    model.update_obs(observation())
    try:
        assert waiting.wait(5)
        if delivered:
            assert model.get_action() == [bridge.targets()]
    finally:
        with bridge.condition:
            expire.set()
            bridge.condition.notify_all()
        model.worker.join(5)
    assert not model.worker.is_alive()
    report = json.loads((model.output / "report.json").read_text())
    assert report["status"] == "failed" and "feedback" in report["error"]
    with pytest.raises(RuntimeError, match="feedback"):
        model.get_action()
    if not delivered:
        with pytest.raises(TimeoutError, match="feedback"):
            bridge.next_action(timeout=0)
    with pytest.raises(TimeoutError, match="feedback"):
        model.update_obs(observation())
    assert bridge.status["step"] == 0


def observed(step=0, layout=0):
    obs = observation()
    obs["extra_info"] = {"detailed_instruction": "Official public task details."}
    return obs


@pytest.mark.parametrize("with_details", [False, True])
def test_two_episodes_clear_history_targets_and_omit_scheduling_labels(
    tmp_path, monkeypatch, with_details
):
    from robots.robodojo.xpolicylab import model as module
    from rpent.planner.base import PlannerResult

    calls = []

    class Planner:
        def solve(self, **kwargs):
            for key in ("system_prompt", "user_message"):
                assert "stack_blocks" not in kwargs[key]
                assert str(tmp_path) not in kwargs[key]
                assert (
                    "seed group:" not in kwargs[key] and "- layout:" not in kwargs[key]
                )
                assert "Official public task details." not in kwargs[key]
                assert "Public scoring rules." not in kwargs[key]
            system = kwargs["system_prompt"]
            for name in ("audit.json", "recipe.jsonl", "family.md"):
                assert f"references/current/{name}" in system
            assert "missing references" in system and "native_success" not in system
            toolkit = kwargs["toolkit"]
            assert "estimate_rgb_xyz" in toolkit._tools
            assert "query_world_map" not in toolkit._tools
            listing = next(
                tool for tool in toolkit.list_tools() if tool.name == "list_dir"
            )
            assert "episode" in listing.description
            assert (
                listing.input_schema["properties"]["path"]["description"]
                == "Default: episode"
            )
            env = toolkit._primitives.env
            assert env._history_step == env._inference_index == 0
            assert toolkit._primitives.env._client.held is None
            assert "reset" not in toolkit._tools
            assert "not measured opening" in toolkit._tools["set_gripper"].description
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

    monkeypatch.setattr(module, "build_planner", lambda *a, **kw: Planner())
    model = module.Model(
        {
            "env_cfg_type": "arx_x5",
            "task": "stack_blocks",
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    for layout in (0, 1):
        model.reset()
        initial = observed(layout=layout)
        if with_details:
            initial["extra_info"]["scoring"] = ["Public scoring rules."]
        else:
            initial.pop("extra_info")
        model.update_obs(initial)
        try:
            while model.bridge.status["step"] < 2 and model.worker.is_alive():
                actions = model.get_action()
                for action in actions:
                    obs = deepcopy(model.bridge.obs)
                    obs["state"]["right_ee_joint_state"] = action[
                        "right_ee_joint_state"
                    ]
                    model.update_obs(obs)
            model.worker.join(5)
            assert model.report["status"] == "completed", model.report
            assert model.report["native_steps"] == model.report["history_steps"] == 2
            assert model.report["inference_count"] == 1
            assert model.report["episode"] == {"task": "stack_blocks"}
            assert model.output.name.startswith("episode-")
            assert json.loads((model.output / "task-instruction.json").read_text()) == {
                "instruction": "Test public feedback",
                "source": "observation.instruction",
            }
        finally:
            model.abort()
    assert calls[0] is not calls[1]
    assert len(list((tmp_path / "episodes").glob("*/report.json"))) == 2


def test_observation_does_not_publish_evaluator_verdict():
    bridge = Bridge(100)
    obs = observation()
    obs["episode_status"] = {"success": True, "step": 90, "step_limit": 2}
    bridge.observe(obs)
    assert bridge.status == {"step": 0, "step_limit": 100}


def test_terminal_status_waits_for_cleanup(tmp_path, monkeypatch):
    from threading import Event

    from robots.robodojo.xpolicylab import model as module
    from rpent.planner.base import PlannerResult

    closing, finish_cleanup = Event(), Event()

    class Toolkit:
        def __init__(self, **kwargs):
            pass

        def close(self):
            closing.set()
            assert finish_cleanup.wait(5)

    class Planner:
        def solve(self, **kwargs):
            return PlannerResult(
                finish_result={"status": "failure"}, messages=[], stats={}
            )

    monkeypatch.setattr(module, "ExternalToolkit", Toolkit)
    monkeypatch.setattr(module, "build_planner", lambda *a, **kw: Planner())
    model = module.Model(
        {
            "env_cfg_type": "arx_x5",
            "task": "stack_blocks",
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
    assert model.episode_report()["status"] == "completed"
    assert (model.output / "report.json").is_file()
    obs = observed()
    obs["state"]["left_arm_joint_state"] = [0.25] * 6
    obs["state"]["right_ee_joint_state"] = [0.4]
    model.update_obs(obs)
    hold = model.get_action()
    assert hold == [model.bridge.targets()]
    assert model.bridge.status["step"] == 0
    for step in (1, 2):
        model.update_obs(observed())
        assert model.bridge.status["step"] == step
        assert model.get_action() == hold
    report = json.loads((model.output / "report.json").read_text())
    assert report["status"] == model.episode_report()["status"] == "completed"
    assert report["finish"] == {"status": "failure"}


@pytest.mark.parametrize(
    ("flags", "rgb_only"),
    [([], True), (["--rgb-only"], True), (["--no-rgb-only"], False)],
)
def test_official_task_counts_and_worker_arguments(
    tmp_path, monkeypatch, flags, rgb_only
):
    from robots.robodojo.xpolicylab import batch
    from robots.robodojo.xpolicylab.__main__ import build_parser

    cfg = tmp_path / "task/RoboDojo/config/_task.yml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        "common:\n  eval_nums: 50\ntasks:\n  stack_blocks:\n    eval_nums: 25\n"
    )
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
            *flags,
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
    args.episodes = 30
    assert [t["episodes"] for t in batch.task_plan(args)] == [25, 30]
    args.tasks = ["swap_T"]
    assert [t["task"] for t in batch.task_plan(args)] == ["swap_T"]
    args.tasks = ["unknown"]
    with pytest.raises(ValueError, match="outside selected dimensions"):
        batch.task_plan(args)
    args.tasks = None
    args.episodes = 3
    assert args.rgb_only is rgb_only
    command = batch.task_command(args, "swap_T", tmp_path / "out", "1:3")
    single = build_parser().parse_args(command[3:])
    assert (single.task, single.seed, single.model) == ("swap_T", 1, "test-model")
    assert (single.env_cuda_device, single.policy_cuda_device) == ("1", "3")
    assert single.episodes == 3
    assert single.rgb_only is rgb_only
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
    (tmp_path / "XPolicyLab/policy").mkdir(parents=True)
    tasks = [{"task": t, "dimension": "memory", "episodes": 1} for t in ("a", "b", "c")]
    monkeypatch.setattr(batch, "task_plan", lambda _: tasks)
    monkeypatch.setattr(batch, "fingerprint", lambda _: "fixed-inputs")
    batch.run_batch(args)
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
            (self.output / "manifest.json").write_text(
                json.dumps({"result_dir": str(result)})
            )

        def poll(self):
            return 1 if self.task == "b" else 0

        def stop(self, **kwargs):
            pass

    monkeypatch.setattr(batch, "ProcessDaemon", Worker)
    monkeypatch.setattr(batch.time, "sleep", lambda _: None)
    monkeypatch.setattr(batch.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(batch, "verify_results", lambda *a, **k: None)
    args.dry_run, args.resume = False, True
    with pytest.raises(RuntimeError, match="Batch incomplete"):
        batch.run_batch(args)
    assert started == ["a", "b", "c"]
    with pytest.raises(RuntimeError, match="Batch incomplete"):
        batch.run_batch(args)
    assert started == ["a", "b", "c"]
    monkeypatch.setattr(batch, "fingerprint", lambda _: "changed-inputs")
    with pytest.raises(ValueError, match="inputs changed"):
        batch.run_batch(args)


def test_result_check_uses_layouts_recorded_by_evaluator(tmp_path):
    from robots.robodojo.xpolicylab.__main__ import verify_results

    parser = tmp_path / "scripts/internal/summarize_result.py"
    parser.parent.mkdir(parents=True)
    parser.write_text(
        "def load_entries(root): return [(True, 100), (False, 0)]\n"
        "EXPECTED_CAMERAS = {'head', 'left', 'right'}\n"
        "def video_inventory(root): return {'0': EXPECTED_CAMERAS, '1': EXPECTED_CAMERAS}, 6\n"
    )
    (tmp_path / "_result.json").write_text(
        json.dumps({"details": {"0": {"layout_id": 7}, "1": {"layout_id": 2}}})
    )
    for status in ("completed", "closed"):
        episode = tmp_path / "episodes" / status
        episode.mkdir(parents=True)
        (episode / "report.json").write_text(json.dumps({"status": status}))
    verify_results(tmp_path, tmp_path, tmp_path, 2)
    check = json.loads((tmp_path / "result-check.json").read_text())
    assert check["layout_ids"] == [7, 2] and check["successes"] == 1
    with pytest.raises(RuntimeError, match="Expected 3 episodes"):
        verify_results(tmp_path, tmp_path, tmp_path, 3)
    failed = tmp_path / "episodes" / "failed" / "report.json"
    failed.parent.mkdir()
    failed.write_text(json.dumps({"status": "failed", "error": "feedback timeout"}))
    with pytest.raises(RuntimeError, match="feedback timeout") as exc:
        verify_results(tmp_path, tmp_path, tmp_path, 2)
    assert str(failed) in str(exc.value)


def test_episode_file_tool_boundaries(tmp_path):
    from robots.robodojo.xpolicylab.model import EpisodeFiles
    from rpent.tools.common import CommonTools

    output, memory = tmp_path / "seed-42-layout-77", tmp_path / "mem"
    output.mkdir()
    memory.mkdir()
    (memory / "MEMORY.md").write_text("published")
    (memory / "_internal").mkdir()
    files = EpisodeFiles(memory, output, "stack_blocks")
    for alias, target in files.references.items():
        target.parent.mkdir(exist_ok=True)
        target.write_text(str(target.name))
        assert files.authorize_read(alias) == target
    from types import SimpleNamespace

    common = CommonTools(memory=files)
    tools = SimpleNamespace(
        **{
            name: files.file_tool(getattr(common, name))
            for name in ("read_text_file", "write_text_file", "list_dir")
        }
    )
    assert tools.list_dir("references/current").data["files"] == [
        "audit.json",
        "family.md",
        "recipe.jsonl",
    ]
    for alias, target in files.references.items():
        result = tools.read_text_file(str(alias)).data
        assert result["path"] == str(alias) and result["content"] == target.read_text()
    assert tools.read_text_file("references/MEMORY.md").data["content"] == "published"
    assert tools.read_text_file(str(files.GUIDE)).data["size"] > 0
    assert tools.list_dir("references").data["files"] == [
        "MEMORY.md",
        "current",
        "task-family",
        "task-specific",
    ]
    assert (
        tools.write_text_file("episode/a.json", content="{}").data["path"]
        == "episode/a.json"
    )
    assert tools.read_text_file("episode/a.json").data["content"] == "{}"
    (files.audit / "outside").symlink_to(tmp_path, target_is_directory=True)
    (memory / "global").symlink_to(tmp_path, target_is_directory=True)
    for path in (str(tmp_path), "episode/..", "episode/outside", "references/global"):
        with pytest.raises(PermissionError):
            tools.list_dir(path)
        with pytest.raises(PermissionError):
            tools.read_text_file(path + "/example")
        with pytest.raises(PermissionError):
            tools.write_text_file(path + "/example", content="denied")
    for path in ("references/MEMORY.md", str(files.GUIDE)):
        with pytest.raises(PermissionError):
            tools.write_text_file(path, content="denied")
    assert tools.list_dir("episode").data["files"] == ["a.json"]


def test_only_a_delivered_action_advances_local_budget():
    from robots.robodojo.access import public_episode_budget

    bridge = Bridge(100)
    obs = observation()
    bridge.observe(obs)
    with ThreadPoolExecutor(1) as pool:
        try:
            future = pool.submit(bridge.send, {"joint": [0.1]}, 0)
            # Even an observation after queuing cannot acknowledge an undelivered target.
            bridge.observe(obs)
            bridge.next_action(timeout=3)
            assert bridge.status["step"] == 0
            bridge.observe(obs)
            assert future.result(timeout=3)["executed_actions"] == 1
            bridge.observe(obs)
            assert public_episode_budget(bridge.status) == {
                "step": 1,
                "step_limit": 100,
                "remaining_steps": 99,
            }
        finally:
            bridge.stop()


def test_cached_observations_preserve_synchronized_rgb_and_calibration():
    bridge = Bridge(100)
    for revision in (3, 9):
        obs = observation()
        for index, camera in enumerate(obs["vision"].values()):
            camera["color"][:] = revision + index
            camera["intrinsic_matrix"] = np.eye(3) * (index + 1)
            camera["extrinsic_matrix"] = np.eye(4)
        bridge.observe(obs)
        for _ in range(2):
            frame = bridge.call("env.get_obs")
            assert frame is obs
            for name, camera in obs["vision"].items():
                for key, value in camera.items():
                    np.testing.assert_array_equal(frame["vision"][name][key], value)
        assert bridge.actions.empty() and bridge.status["step"] == 0


def test_native_terminal_action_without_feedback_releases_worker(tmp_path, monkeypatch):
    import asyncio
    from threading import Event

    from robots.robodojo.xpolicylab import model as module

    waiting = Event()

    class Planner:
        def solve(self, *, toolkit, **kwargs):
            bridge = toolkit._primitives.env._client

            async def infer():
                with bridge.planner_turn():
                    waiting.set()
                    await asyncio.sleep(3)
                    raise AssertionError(
                        "Expected reset to cancel the pending inference"
                    )

            asyncio.run(infer())

    monkeypatch.setattr(module, "build_planner", lambda *args, **kwargs: Planner())
    model = module.Model(
        {
            "env_cfg_type": "arx_x5",
            "task": "stack_blocks",
            "output_dir": str(tmp_path),
            "memory_dir": str(tmp_path / "memory"),
            "am_endpoint": "socket://127.0.0.1:1",
        }
    )
    model.reset()
    model.update_obs(observation())
    assert waiting.wait(5)
    bridge, worker, output = model.bridge, model.worker, model.output
    with ThreadPoolExecutor(1) as pool:
        last = pool.submit(bridge.send, bridge.targets(), 0)
        try:
            assert len(model.get_action()) == 1
        finally:
            model.reset()
        with pytest.raises(Exception, match="Official episode closed"):
            last.result(timeout=3)
    assert not worker.is_alive()
    assert bridge.status["step"] == 0
    assert json.loads((output / "report.json").read_text())["status"] == "closed"
    assert model.bridge.obs is None and model.bridge.actions.empty()
