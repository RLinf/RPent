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

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from components.sim.robodojo import env_server
from components.sim.robodojo.access import public_observation
from robots.robodojo import robot_spec
from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.flash.generate import generate_plan
from robots.robodojo.flash.grounding import ANCHOR_METHOD, mask_geometry
from robots.robodojo.flash.plan import validate_plan
from robots.robodojo.flash.replay import replay, run_flash
from robots.robodojo.toolkit import RoboDojoToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.planner.flash import FlashPlanner
from rpent.tools import ToolResult


def trace():
    return [
        {
            "action": "segment",
            "arguments": {"text_prompt": "bottle"},
            "result": {
                "found": True,
                "box_px": [0, 0, 2, 2],
                **mask_geometry([[0, 0], [0, 1]]),
            },
        },
        {
            "action": "back_project",
            "arguments": {"row": 1, "col": 1},
            "result": {"world_xyz": [0.1, 0.2, 0.7]},
        },
        {
            "action": "move_to",
            "arguments": {"xyz": [0.12, 0.23, 0.8], "arm": "left"},
            "result": {"reached": True, "reward": 999},
        },
    ]


class FakeToolkit:
    eval_fair = True

    def __init__(self):
        self.calls = []
        self.pick_results = iter([True])
        self.fine = [0.2, 0.3, 0.8]

    def flash_observation(self):
        return {
            "state": {"left_ee_pose": [0.2, 0.3, 0.8], "left_ee_joint_state": [0.2]}
        }

    def execute_tool(self, name, args):
        self.calls.append((name, args))
        if name == "segment":
            result = {"found": True, **mask_geometry([[0, 0], [0, 1]])}
        elif name == "back_project":
            result = {
                "world_xyz": [0.2, 0.3, 0.8]
                if args["camera"] == "cam_head"
                else self.fine
            }
        elif name == "move_to":
            result = {"log": {"result": {"reached": True}}}
        elif name == "pi0_pick":
            result = {"log": {"result": {"success": next(self.pick_results)}}}
        else:
            raise AssertionError(name)
        return ToolResult(data=result)


def test_generate_and_replay_translates_waypoints_without_feedback():
    plan = generate_plan(trace(), "pick")
    assert plan["actions"][0]["offset"] == [0.02, 0.03, 0.1]
    assert "reward" not in json.dumps(plan)
    assert "xyz" not in json.dumps(plan)
    toolkit = FakeToolkit()
    assert replay(toolkit, plan, lambda _: None)["done"]
    np.testing.assert_allclose(toolkit.calls[-1][1]["xyz"], [0.22, 0.33, 0.9])


def test_replay_relocalizes_the_anchor_before_every_move():
    """Export measures each waypoint from its own observation, so replay must too."""
    trace = []
    for target in ([0.12, 0.23, 0.8], [0.18, 0.23, 0.8]):
        trace.extend(
            [
                {
                    "action": "segment",
                    "arguments": {"text_prompt": "bottle"},
                    "result": {
                        "found": True,
                        "box_px": [0, 0, 2, 2],
                        **mask_geometry([[0, 0], [0, 1]]),
                    },
                },
                {
                    "action": "back_project",
                    "arguments": {"row": 1, "col": 1},
                    "result": {"world_xyz": [0.1, 0.2, 0.7]},
                },
                {
                    "action": "move_to",
                    "arguments": {"xyz": target, "arm": "left"},
                    "result": {"reached": True},
                },
            ]
        )
    plan = generate_plan(trace, "pick")

    class DriftingToolkit(FakeToolkit):
        """The head anchor drifts, as it does after a preceding action."""

        def __init__(self):
            super().__init__()
            self.head = iter([[0.2, 0.3, 0.8], [0.25, 0.3, 0.8], [0.3, 0.3, 0.8]])

        def execute_tool(self, name, args):
            if name == "back_project" and args["camera"] == "cam_head":
                self.calls.append((name, args))
                return ToolResult(data={"world_xyz": next(self.head)})
            return super().execute_tool(name, args)

    toolkit = DriftingToolkit()
    replay(toolkit, plan, lambda _: None)
    moves = [args["xyz"] for name, args in toolkit.calls if name == "move_to"]
    # Reusing the start-of-run anchor would leave both moves at 0.22.
    assert moves[0][0] == pytest.approx(0.27)
    assert moves[1][0] == pytest.approx(0.38)


def test_mask_centroid_not_box_center_and_tampering_is_rejected():
    recorded = trace()
    recorded[0]["result"].update(mask_geometry([[1, 1, 0], [1, 0, 0], [0, 0, 1]]))
    recorded[1]["arguments"] = {"row": 0, "col": 0}
    plan = validate_plan(generate_plan(recorded, "pick"))
    assert plan["version"] == 2
    assert plan["anchors"]["bottle"]["method"] == ANCHOR_METHOD
    recorded[0]["result"]["centroid_rc"] = [1, 1]
    with pytest.raises(ValueError, match="centroid does not match"):
        generate_plan(recorded, "pick")
    recorded[0]["result"]["centroid_rc"] = [0, 0]
    recorded[1]["arguments"] = {"row": 1, "col": 1}
    with pytest.raises(ValueError, match="mask centroid"):
        generate_plan(recorded, "pick")


def test_legacy_anchor_plan_is_not_silently_reinterpreted():
    plan = generate_plan(trace(), "pick")
    plan["version"] = 1
    with pytest.raises(ValueError, match="Unsupported Flash plan"):
        validate_plan(plan)


@pytest.mark.parametrize("fine,passes", [([0.21, 0.3, 0.8], True), ([2, 3, 4], False)])
def test_wrist_refinement_cannot_overwrite_inconsistent_anchor(fine, passes):
    plan = generate_plan(trace(), "pick")
    plan["anchors"]["bottle"]["refine_camera"] = "cam_left_wrist"
    toolkit = FakeToolkit()
    toolkit.fine = fine
    if passes:
        replay(toolkit, plan, lambda _: None)
        np.testing.assert_allclose(toolkit.calls[-1][1]["xyz"], [0.23, 0.33, 0.9])
    else:
        with pytest.raises(RuntimeError, match="disagreement"):
            replay(toolkit, plan, lambda _: None)
        assert not any(name == "move_to" for name, _ in toolkit.calls)


@pytest.mark.parametrize(
    "results,passes", [([False, True], True), ([False] * 3, False)]
)
def test_grasp_retry_is_bounded_and_relocalizes(results, passes):
    plan = generate_plan(trace(), "pick")
    plan["actions"].append(
        {
            "action": "pi0_pick",
            "arguments": {"prompt": "pick bottle"},
            "anchor": "bottle",
            "offset": None,
        }
    )
    toolkit = FakeToolkit()
    toolkit.pick_results = iter(results)
    if passes:
        replay(toolkit, plan, lambda _: None)
    else:
        with pytest.raises(RuntimeError, match="not held"):
            replay(toolkit, plan, lambda _: None)
    assert sum(name == "pi0_pick" for name, _ in toolkit.calls) == len(results)
    assert sum(name == "move_to" for name, _ in toolkit.calls) == len(results)


def test_plan_rejects_unanchored_moves_and_privileged_actions():
    with pytest.raises(ValueError, match="fresh"):
        generate_plan(trace()[2:], "pick")
    plan = generate_plan(trace(), "pick")
    plan["actions"][0]["action"] = "get_reward_details"
    with pytest.raises(ValueError, match="Unsupported"):
        validate_plan(plan)


def test_legacy_flash_planner_offline_memory_smoke(tmp_path, monkeypatch):
    # The retained replay implementation is no longer a production robot hook.
    monkeypatch.setattr(
        "rpent.planner.flash.get_robot_spec",
        lambda _: SimpleNamespace(run_flash=run_flash),
    )
    plan = generate_plan(trace(), "pick")
    root = tmp_path / "robodojo"
    (root / "flash").mkdir(parents=True)
    (root / "flash/pick_plan.json").write_text(json.dumps(plan))
    toolkit = FakeToolkit()
    toolkit.memory = MemoryManager(root)
    toolkit._task_name = "pick"
    result = FlashPlanner(recipe_tag="pick_l2", robot_name="robodojo").solve(
        system_prompt="unused", user_message="unused", toolkit=toolkit, max_turns=0
    )
    assert result.error is None
    assert result.stats["total_input_tokens"] == 0
    assert result.stats["turns_used"] == 0
    np.testing.assert_allclose(toolkit.calls[-1][1]["xyz"], [0.22, 0.33, 0.9])
    with pytest.raises(ValueError, match="identity"):
        run_flash(toolkit, "other_l2", lambda _: None)


def test_flash_planner_cannot_replay_robodojo_actions():
    toolkit = FakeToolkit()
    result = FlashPlanner(recipe_tag="pick_l2", robot_name="robodojo").solve(
        system_prompt="unused", user_message="unused", toolkit=toolkit, max_turns=0
    )
    assert result.error is not None
    assert "nothing to replay" in result.error
    assert toolkit.calls == []


@pytest.mark.parametrize(
    "action,arguments,offset",
    [
        ("move_to", {"arm": "left", "gripper": 0}, [0.0, 0.0, 0.1]),
        ("set_gripper", {"arm": "right", "gripper": -1}, None),
    ],
)
def test_historical_motion_schema_stays_strict(action, arguments, offset):
    from jsonschema import ValidationError

    plan = generate_plan(trace(), "pick")
    plan["actions"][0].update(action=action, arguments=arguments, offset=offset)
    assert validate_plan(plan) == plan
    invalid = copy.deepcopy(plan)
    invalid["actions"][0]["arguments"]["arm"] = "third"
    with pytest.raises(ValidationError):
        validate_plan(invalid)
    invalid = copy.deepcopy(plan)
    invalid["actions"][0]["arguments"]["hidden_option"] = True
    with pytest.raises(ValidationError):
        validate_plan(invalid)


@pytest.mark.parametrize("stop", ["budget", "end_flag"])
def test_eval_facade_never_queries_privileged_feedback(
    monkeypatch, agent_module, make_agent, stop
):
    raw = {
        "reward": 999,
        "instruction": "pick",
        "state": {"object_world_xyz": [9, 9, 9], "left_ee_pose": [0, 0, 1]},
        "vision": {"cam_head": {"color": np.zeros((2, 2, 3)), "object_id": 77}},
    }
    env = SimpleNamespace(
        take_action_cnt=[0],
        step_lim=2 if stop == "budget" else 100,
        end_flag=[False],
        apply_target=lambda *a: None,
    )

    def apply(action, action_type, *, eval_fair):
        assert eval_fair
        env.take_action_cnt[0] += 1
        if stop == "end_flag" and env.take_action_cnt[0] == 2:
            env.end_flag[0] = True

    agent = make_agent(
        env,
        meta={"mode": "eval-fair"},
        slot=SimpleNamespace(env=env, apply_action=apply),
    )
    facade = env_server.RoboDojoEnvFacade(agent)
    monkeypatch.setattr(agent_module, "_obs_dict", lambda *a: copy.deepcopy(raw))
    monkeypatch.setattr(
        agent_module, "_reward_details", lambda *a: pytest.fail("reward read")
    )
    agent.bottle_mon.check = lambda *a: pytest.fail("truth monitor read")
    for method in (
        "env.get_reward_details",
        "env.get_safety_status",
        "env.is_success",
        "env.reset",
    ):
        assert method not in facade._rpc
    obs, reward, done, info = facade.step({})
    assert reward == 0 and done is False
    assert info == {
        "status": {"step": 1, "step_limit": env.step_lim},
        "executed_actions": 1,
        "step_before": 0,
        "step_after": 1,
        "terminated": False,
        "truncated": False,
    }
    assert obs == public_observation(obs)
    assert "object_world_xyz" not in obs["state"]
    assert "object_id" not in obs["vision"]["cam_head"]
    _, _, done, info = facade.step({})
    assert not done and not info["terminated"] and info["truncated"]
    if stop == "budget":
        with pytest.raises(RuntimeError, match="budget"):
            facade.step({})
    else:
        _, _, done, info = facade.step({})
        assert not done and info["truncated"] and info["executed_actions"] == 0
    assert env.take_action_cnt == [2]


def test_dev_diagnostics_remain_callable_through_client_rpc(
    monkeypatch, agent_module, make_agent
):
    from robots.robodojo import tools

    agent = make_agent(
        SimpleNamespace(is_success=lambda **kw: True), meta={"mode": "dev"}
    )
    facade = env_server.RoboDojoEnvFacade(agent)
    monkeypatch.setattr(agent_module, "_reward_details", lambda *a: {"score": 100})
    monkeypatch.setattr(agent.bottle_mon, "status", lambda: {"rolling": []})
    facade._rpc["env.get_status"] = lambda: {
        "step": 0,
        "step_limit": 100,
        "success": False,
    }
    facade._rpc["env.reset"] = lambda: {
        "vision": {
            name: {"color": np.zeros((2, 2, 3), dtype=np.uint8)}
            for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        }
    }

    def call(method, *, args=(), kwargs=None, **options):
        return facade._rpc[method](*args, **(kwargs or {}))

    client = RoboDojoEnvClient(
        SimpleNamespace(call=call), expected_meta={"mode": "dev"}
    )
    primitives = SimpleNamespace(env=client)
    assert client.get_reward_details() == {"score": 100}
    assert client.get_safety_status() == {"rolling": []}
    assert tools.get_reward_details(primitives, None) == {"score": 100}
    assert tools.get_safety_status(primitives, None) == {"rolling": []}
    toolkit = object.__new__(RoboDojoToolkit)
    toolkit.eval_fair = False
    toolkit._primitives = primitives
    assert toolkit.solved() is True


def test_agent_close_flushes_video_before_runtime(make_agent):
    events = []
    agent = make_agent(
        SimpleNamespace(),
        recorder=SimpleNamespace(close=lambda: events.append("writer")),
    )
    agent.venv.close = lambda clear_cache: events.append(("runtime", clear_cache))
    facade = env_server.RoboDojoEnvFacade(agent)
    facade.request_close()
    assert facade._shutdown_event.is_set()
    assert events == []
    facade.close()
    facade.close()
    assert events == ["writer", ("runtime", True)]


def test_eval_client_rejects_dev_service_and_does_not_reset():
    calls = []

    def call(method, **kwargs):
        calls.append(method)
        return {"mode": "eval-fair"}

    RoboDojoEnvClient(
        SimpleNamespace(call=call),
        expected_meta={"mode": "eval-fair"},
        record_vpp2_history=False,
    )
    assert calls == ["env.get_env_meta"]
    with pytest.raises(AssertionError, match="mismatch"):
        RoboDojoEnvClient(
            SimpleNamespace(call=lambda *a, **kw: {}),
            expected_meta={"mode": "eval-fair"},
        )


@pytest.mark.parametrize("eval_fair", [False, True])
def test_mode_tools_state_and_prompt_gate(monkeypatch, tmp_path, eval_fair, fake_env):
    from rpent.utils import logging

    monkeypatch.setattr(logging, "_output_dir", tmp_path)
    env = fake_env(limit=10)
    env.eval_fair = eval_fair
    env.get_obs = lambda: {
        "vision": {},
        "state": {"object_world_xyz": [9, 9, 9], "left_ee_pose": [0, 0, 1, 1, 0, 0, 0]},
    }
    env.get_status = lambda: {
        "step": 0,
        "step_limit": 10,
        "success": True,
        "score": 100,
    }
    env.get_task_language = lambda: "pick"
    toolkit = RoboDojoToolkit(
        primitives_kwargs={"env": env, "task": "pick"},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        eval_fair=eval_fair,
    )
    names = {s.name for s in toolkit.list_tools()}
    assert {"view_env_state", "segment", "back_project", "finish"} <= names
    assert {
        "move_to",
        "set_gripper",
        "rotate_wrist",
        "release",
        "render",
        "sample_world_xyz",
        "query_world_map",
    } <= names
    assert "reset" not in names
    for name in ("pi0_pick", "stabilize", "place_in_bin"):
        assert name not in names
        assert toolkit.execute_tool(name, {}).data == {"error": f"unknown tool: {name}"}
    state = toolkit.execute_tool("view_env_state", {}).data
    assert "terminated" not in state
    assert ("tcp" in state["state"]) is not eval_fair
    assert "object_world_xyz" not in state["state"]["state"]
    assert not toolkit._state.latest_record().terminated
    for name in ("get_reward_details", "get_safety_status"):
        assert name not in names
        assert "unknown tool" in toolkit.execute_tool(name, {}).data["error"]
    bundle = robot_spec.get_robot_spec().prompts
    variables = {
        "mode": "eval-fair" if eval_fair else "dev",
        "task": "put_bottles_into_dustbin",
        "layout": 0,
        "output_dir": str(tmp_path),
        "memory_dir": str(tmp_path / "memory"),
        "env_cfg_type": "arx_x5",
        "action_type": "joint",
        "task_summary": "scene",
        "recipe_tag": "pick",
        "reference_tag": "put_bottles_into_dustbin_s0_l0",
        "seed": 0,
    }
    prompt = bundle.render("system", variables=variables) + bundle.render(
        "user", variables=variables
    )
    for name in ("get_reward_details", "get_safety_status", "privileged"):
        assert name not in prompt
    assert ("read_text_file" in names) is not eval_fair
    assert ("move_delta" in names) is not eval_fair
    assert ("move_delta" in prompt) is not eval_fair
    assert (
        "gripper" in toolkit._tools["set_gripper"].input_schema["properties"]
    ) is not eval_fair
    if eval_fair:
        assert "get_safety_status" not in names
        assert (
            "unknown tool"
            in toolkit.execute_tool("get_reward_details", {}).data["error"]
        )
        bundle = robot_spec.get_robot_spec().prompts
        variables = {"mode": "eval-fair", "task": "pick", "layout": 0}
        prompt = bundle.render("system", variables=variables) + bundle.render(
            "user", variables=variables
        )
        for word in ("get_reward_details", "get_safety_status", "predicate"):
            assert word not in prompt
        assert not toolkit.solved()


def test_recording_exports_perception_with_historical_motion_metadata(
    monkeypatch, tmp_path, fake_env
):
    from robots.robodojo.flash.generate import trace_from_states
    from rpent.utils import logging

    monkeypatch.setattr(logging, "_output_dir", tmp_path)
    obs = {
        "vision": {
            "cam_head": {
                "color": np.zeros((2, 2, 3), dtype=np.uint8),
                "depth": np.ones((2, 2)),
                "intrinsic_matrix": np.eye(3),
                "extrinsic_matrix": np.eye(4),
            }
        },
        "state": {"left_ee_pose": [1, 1, -1], "right_ee_pose": [0, 0, 1]},
    }
    env = fake_env(limit=10)
    env.get_obs = lambda: obs
    env.get_task_language = lambda: "pick"
    toolkit = RoboDojoToolkit(
        primitives_kwargs={
            "env": env,
            "sam3_client": SimpleNamespace(
                segment=lambda *a, **kw: SimpleNamespace(
                    found=True, score=0.9, box=[0, 0, 2, 2], mask=[[0, 0], [0, 1]]
                )
            ),
        },
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    toolkit.execute_tool("segment", {"text_prompt": "bottle"})
    toolkit.execute_tool("back_project", {"row": 1, "col": 1})
    # Retain coverage of historical trace data without registering or executing
    # the removed motion implementation.
    command = {"action": "move_to", "xyz": [1, 1, -1], "arm": "left"}
    toolkit.get_env_state(command=command, result={"reached": True}, elapsed_s=0.0)
    manifest = json.loads((tmp_path / "states.json").read_text())
    recorded = trace_from_states(manifest)
    assert not (tmp_path / "flash_trace.json").exists()
    assert len(manifest["steps"]) == 2  # Initial observation and a synthetic record.
    observed = toolkit.execute_tool("view_env_state", {})
    state = observed.data
    assert state["log"]["command"] == {
        "action": "move_to",
        "xyz": [1, 1, -1],
        "arm": "left",
    }
    assert state["task_language"] == "pick"
    assert state["state"]["eef"]["left"] == [1, 1, -1]
    assert "cam_head.png" in state["artifacts"]
    assert observed.images == [toolkit.state.load_bytes("cam_head.png")]
    plan = generate_plan(recorded, "pick")
    # Identity intrinsics put the principal point at (0, 0), so row 1 sits below
    # it and projects to -Y; the recorded target therefore measures 2 m above.
    assert plan["actions"][0]["offset"] == [0, 2, 0]
    manifest["steps"].append(
        {"command": {"action": "finish"}, "result": {"done": True}}
    )
    assert generate_plan(trace_from_states(manifest), "pick") == plan
    toolkit.get_env_state(command=command, result={"reached": True}, elapsed_s=0.0)
    manifest = json.loads((tmp_path / "states.json").read_text())
    assert "perception" not in manifest["steps"][-1]["extras"]
    with pytest.raises(ValueError, match="fresh measured"):
        generate_plan(trace_from_states(manifest), "pick")


def test_flash_config_selects_mode_without_task_summary(monkeypatch, tmp_path):
    import argparse

    from components.sim.robodojo import tasks

    parser = argparse.ArgumentParser()
    robot_spec._add_cli_args(parser, False)
    args = parser.parse_args(["--task", "pick"])
    args.planner = "flash"
    args.output_dir = tmp_path
    monkeypatch.setattr(
        tasks, "task_summary", lambda *a: pytest.fail("dev context read")
    )
    config = robot_spec._parse_config(args)
    assert config.prompt_vars["mode"] == "eval-fair"
    assert config.prompt_vars["task_summary"] == {}
