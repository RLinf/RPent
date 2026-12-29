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

"""Student API, current-state boundaries and interrupted execution."""

import argparse
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from threading import Event
from types import SimpleNamespace

import pytest
from pydantic.version import version_short

from components.tools.lento.state_format import decode_ndarray_wire
from robots.robocasa import get_robot_spec, get_toolkit, robot_spec
from robots.robocasa.eval.result import finalize_cell_result
from robots.robocasa.lento.prompts import PRIMITIVES, render_lento_system
from robots.robocasa.lento.surface import LentoRoboCasaToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.prompt.stateless_code import adapt_stateless_system_prompt
from rpent.stateless.history import project_step_feedback
from rpent.tools import iter_tools
from rpent.tools.toolkit import ToolCancelled, current_tool_operation
from tests.unit_tests.robots.robocasa.test_lento_motion_parallel import FakeEnv
from tests.unit_tests.robots.robocasa.test_lento_sim_sensors import snapshot


class Env(FakeEnv):
    def __init__(self, *, task_name: str | None = None):
        super().__init__()
        self.task_name = task_name
        self.task_feedback_available = task_name is not None
        self.success = False
        self.done = False
        self.truncated = False
        self.episode = "ep"
        self.captures = 0
        self.queries = 0
        self.feedback_calls = 0

    def get_task_language(self):
        return "Open the drawer"

    def get_task_feedback(self):
        self.feedback_calls += 1
        return {
            "episode_id": self.episode,
            "control_steps": self.control_steps,
            "schema": "rpent.robocasa.manual_feedback.v1",
            "task": self.task_name or "ScrubCuttingBoard",
            "conditions": [
                {
                    "id": "enough_distinct_contacts",
                    "text": "c1",
                    "satisfied": self.control_steps > 0,
                },
                {"id": "enough_scrubbing_coverage", "text": "c2", "satisfied": False},
                {"id": "gripper_clear_of_sponge", "text": "c3", "satisfied": True},
            ],
            "diagnostic_conditions": [],
            "counters": [
                {
                    "id": "distinct_contact_locations",
                    "text": "cnt",
                    "value": 2 + self.control_steps,
                    "threshold": 5,
                }
            ],
            "guidance": [],
        }

    def task_status(self):
        self.queries += 1
        return {
            "episode_id": self.episode,
            "task_success": self.success,
            "terminated": self.done,
            "truncated": self.truncated,
        }

    def sensor_snapshot(self):
        self.captures += 1
        return {
            **snapshot(self.control_steps),
            "terminated": self.done,
            "truncated": self.truncated,
            "episode_terminated": bool(self.control_steps and self.success),
        }

    def ground_surface(self, rgb, query):
        return SimpleNamespace(
            found=query != "absent", image_size=(3, 2), point_xy=[0, 1]
        )


def build(tmp_path, *, task_name: str | None = None):
    env = Env(task_name=task_name)
    return LentoRoboCasaToolkit(
        runtime_kwargs={"env_client": env, "molmo_client": env},
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=tmp_path,
    ), env


@pytest.mark.parametrize(
    ("enabled", "digest"),
    [
        (True, "8d797fbf9ae363c8f22805ffa2a724f06a47a377837444f777d2e4afc22f2800"),
        (False, "cafdf655e4aceb8861c38eadbd7e11672b2ad1ee1fb36486aedd532134a624c2"),
    ],
)
def test_student_prompt(tmp_path, enabled, digest):
    toolkit, _ = build(tmp_path)
    tools = list(iter_tools(toolkit))
    for explanation in (False, True):
        raw = render_lento_system(
            {
                "task_language": "Open the drawer",
                "semantic_map_enabled": enabled,
                "code_explanation": explanation,
                "_stateless_robot_tools": [
                    t for t in tools if t.name in (*PRIMITIVES, "parallel")
                ],
                "_stateless_data_tools": [
                    t for t in tools if t.name.startswith("data_")
                ],
                "_stateless_limits": {
                    "timeout_s": 600.0,
                    "max_act_calls": 32,
                    "max_cells": 60,
                    "max_data_bytes": 268435456,
                },
            }
        )
        text = adapt_stateless_system_prompt(raw, transport="api", model="Qwen")
        assert text.count("═" * 71) == 36
        api = json.loads(
            next(line for line in text.splitlines() if line.startswith('{"methods"'))
        )
        assert set(api["methods"]) == set(PRIMITIVES)
        actions = api["composition"]["parallel"]["properties"]["actions"]
        assert actions["minItems"] == 2 and actions["maxItems"] == 3
        assert len(actions["items"]["oneOf"]) == 6
        assert (
            "robot.base" in api["data"]["state()"]
            and "robot.torso" in api["data"]["state()"]
        )
        assert "explanation" not in text
        assert hashlib.sha256(text.encode()).hexdigest() == digest


def test_unregistered_task_has_no_feedback_and_native_seal(tmp_path, monkeypatch):
    stale = property(lambda _: pytest.fail("capture read the client obs cache"))
    monkeypatch.setattr(Env, "current_raw_obs", stale)
    toolkit, env = build(tmp_path)
    env.success = True
    capture = toolkit.execute_tool("observe", {})
    assert [m["label"] for m in capture.data["images"]] == [
        "Current camera: " + c for c in ("agentview", "wrist", "navview")
    ]
    state = capture.data["state"]
    assert not state["task_success"] and env.queries == 0
    assert len(state["observation_refs"]) == 12
    assert state["robot"]["base_motion_exposed"]
    assert "task_progress" not in state and "task_feedback" not in state
    assert env.feedback_calls == 0
    state["robot"]["base"].clear()
    assert toolkit.execute_tool("data_state", {}).data["robot"]["base"]
    assert toolkit.solved() is True
    env.success = False
    assert toolkit.solved() is True and env.queries == 1


def test_unavailable_feedback_is_left_out_of_prompt_and_state(tmp_path):
    env = Env(task_name="ScrubCuttingBoard")
    env.task_feedback_available = False
    toolkit = LentoRoboCasaToolkit(
        runtime_kwargs={"env_client": env, "molmo_client": env},
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=tmp_path,
    )
    moved = toolkit.execute_tool("set_gripper", {"gripper": 1, "steps": 1})
    assert not moved.is_error and env.feedback_calls == 0
    for state in (
        moved.data["state"],
        toolkit.execute_tool("data_state", {}).data,
        toolkit.execute_tool("observe", {}).data["state"],
    ):
        assert "task_feedback" not in state and "task_progress" not in state
        assert state["task_success"] is False
    args = argparse.Namespace(code_api="lento", task_name="ScrubCuttingBoard")
    config = SimpleNamespace(task_desc={})
    prompt_vars = robot_spec._prepare_prompt_vars(args, config, {"env_client": env})
    tools = list(iter_tools(toolkit))
    prompt = render_lento_system(
        {
            **prompt_vars,
            "_stateless_robot_tools": [
                t for t in tools if t.name in (*PRIMITIVES, "parallel")
            ],
            "_stateless_data_tools": [t for t in tools if t.name.startswith("data_")],
            "_stateless_limits": {},
        }
    )
    assert "Success requirements" not in prompt
    assert "state.task_feedback" not in prompt and "allowed inputs" not in prompt


def test_finish_requires_live_success(tmp_path):
    toolkit, env = build(tmp_path)
    env.done = True
    res = toolkit.execute_tool("finish", {"status": "success", "summary": "done"}).data
    assert "_finish" not in res and res["result"]["status"] == "task_not_complete"
    assert toolkit.execute_tool("finish", {"status": "stuck", "summary": "ended"}).data[
        "_finish"
    ]
    assert toolkit.solved() is False


def test_drift_cannot_report_success(tmp_path):
    toolkit, env = build(tmp_path)
    env.episode = "another"
    env.success = True
    assert toolkit.solved() is None
    obs = toolkit.execute_tool("observe", {})
    assert obs.execution_uncertain and obs.data["_finish"]
    assert obs.data["stop_reason"] == "execution_state_unknown"
    assert obs.data["state"]["observation_id"] == "obs0" and env.queries == 1


@pytest.mark.parametrize(
    ("success", "truncated"), [(True, False), (False, True), (True, True)]
)
def test_episode_stop_after_confirmed_step(tmp_path, success, truncated):
    toolkit, env = build(tmp_path)
    env.success = success
    env.truncated = truncated
    result = toolkit.execute_tool("set_gripper", {"gripper": 1, "steps": 1}).data
    assert result["_finish"] and result["state"]["environment_terminal"]
    assert result["state"]["task_success"] is success
    assert toolkit.solved() is success
    toolkit.execute_tool("move_base", {"relative_delta": [1, 0, 0]})
    assert len(env.actions) == 1


ARM = {"primitive": "set_gripper", "gripper": 1, "steps": 3}
BASE = {"primitive": "move_base", "relative_delta": [0, 0, 0], "steps": 2}
TORSO = {"primitive": "move_torso", "delta_m": 0.01, "max_steps": 4}


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("move_pose", {"xyz": [0, 0, 1]}),
        ("navigate_to", {"xy": [1, 2]}),
        ("move_pose", {"target": {"query": "handle"}, "quaternion_xyzw": [0, 0, 0, 0]}),
        ("move_torso", {"position_m": 0.1, "delta_m": 0.2}),
        ("parallel", {"actions": [ARM, ARM]}),
        ("parallel", {"actions": [BASE, {**BASE, "gripper": 1}]}),
        ("parallel", {"actions": [ARM, {**BASE, "gripper": 1}]}),
        ("parallel", {"actions": [TORSO, {"primitive": "ground", "query": "floor"}]}),
        ("parallel", {"actions": [ARM, {"primitive": "navigate_to", "xy": [1, 2]}]}),
        ("ground", {"query": "handle", "explanation": "test"}),
        ("parallel", {"actions": [BASE, {**ARM, "explanation": "grip"}]}),
    ],
)
def test_bad_arguments_do_not_move(tmp_path, name, args):
    toolkit, env = build(tmp_path)
    env.ground_surface = lambda *_: pytest.fail(
        "Invalid arguments must not trigger grounding"
    )
    result = toolkit.execute_tool(name, args)
    assert result.data["result"]["status"] == "argument_error"
    state = result.data["state"]
    if name != "parallel":
        assert state["actions_executed"] == 0 and state["step_feedback"] == []
    assert not state["measurements"] and not env.actions and env.captures == 1


@pytest.mark.parametrize(
    ("name", "args", "digest"),
    [
        (
            "move_pose",
            {"target": {"query": "handle"}, "quaternion_xyzw": [0, 0, 0, 0]},
            "850424c1e641f9531a380e6277b836c41d0d89e3138398b4be9d8f32a114ee63",
        ),
        (
            "move_torso",
            {"position_m": 0.2, "delta_m": 0.1},
            "bf072cc66f2972edfccac6db74d3b27deb1ee1a84b5634352f1c819aa7132dd7",
        ),
    ],
)
def test_student_validation_receipt_in_next_turn(tmp_path, name, args, digest):
    toolkit, _ = build(tmp_path)
    reply = toolkit.execute_tool(name, args).data
    call = {"tool": name, "arguments": args, "result": reply}
    feedback = project_step_feedback([{"calls": [call]}])
    error = feedback[0]["result"]["error"]
    assert error == reply["result"]["error"]
    url = f"https://errors.pydantic.dev/{version_short()}/v/value_error"
    assert error.endswith(url)
    assert hashlib.sha256(error.removesuffix(url).encode()).hexdigest() == digest


@pytest.mark.parametrize("other", [ARM, {**BASE, "gripper": 1}])
def test_rejected_composition_records_group_without_grounding(tmp_path, other):
    toolkit, env = build(tmp_path)
    env.ground_surface = lambda *_: pytest.fail("Rejected composition called Molmo")
    pose = {"primitive": "move_pose", "target": {"query": "handle"}}
    reply = toolkit.execute_tool("parallel", {"actions": [pose, other]}).data
    result, state = reply["result"], reply["state"]
    assert result["status"] == "argument_error" and not result["motion_attempted"]
    assert all(c["status"] == "not_executed" for c in result["children"])
    assert state["actions_executed"] == 2 and len(state["step_feedback"]) == 1
    assert not state["measurements"] and not env.actions


@pytest.mark.parametrize("grouped", [False, True])
def test_unreachable_torso_is_preparation_failure(tmp_path, grouped):
    toolkit, env = build(tmp_path)
    args = {"position_m": 0.36}
    if grouped:
        actions = [
            {"primitive": "move_pose", "target": {"query": "handle"}},
            {"primitive": "move_torso", **args},
        ]
        reply = toolkit.execute_tool("parallel", {"actions": actions})
    else:
        reply = toolkit.execute_tool("move_torso", args)
    result, state = reply.data["result"], reply.data["state"]
    assert (
        result["status"] == "execution_failed"
        and result["stop_reason"] == "preparation_failed"
    )
    assert result["source_observation_id"] == "obs0" and not result["motion_attempted"]
    assert all(c["status"] == "not_executed" for c in result["children"])
    assert state["actions_executed"] == (2 if grouped else 1)
    assert len(state["step_feedback"]) == 1
    assert len(state["measurements"]) == int(grouped)
    assert not env.actions and env.captures == 1


def test_move_base_setup_error_is_preparation_failure(tmp_path):
    toolkit, env = build(tmp_path)
    mobile = env.mobile_model_state()
    mobile["probes"][3]["q"] = mobile["probes"][0]["q"]
    env.mobile_model_state = lambda: mobile
    args = {"relative_delta": [0.1, 0, 0], "steps": 2}
    result = toolkit.execute_tool("move_base", args).data["result"]
    assert result["status"] == "execution_failed"
    assert result["stop_reason"] == "preparation_failed"
    assert result["error"] == "invalid yaw calibration probe"
    assert not result["motion_attempted"] and not env.actions


def test_shared_budget(tmp_path):
    toolkit, env = build(tmp_path)
    result = toolkit.execute_tool("parallel", {"actions": [BASE, ARM, TORSO]}).data
    group = result["result"]
    assert group["shared_step_limit"] == len(env.actions) == 2
    assert [c["act"] for c in group["children"]] == [BASE, ARM, TORSO]
    assert group["gripper_owner"] == "arm" and result["state"]["actions_executed"] == 3
    assert group["children"][1]["commands_completed"] is False
    assert "pose_hold_reached" in group["children"][1]
    recorded = toolkit.state.latest_record().result["children"]
    assert all(c["motion_attempted"] and c["executed_steps"] == 2 for c in recorded)
    assert env.captures == 2


def test_localization_failure_is_atomic(tmp_path):
    toolkit, env = build(tmp_path)
    result = toolkit.execute_tool(
        "parallel",
        {"actions": [TORSO, {"primitive": "move_pose", "target": {"query": "absent"}}]},
    ).data
    assert result["result"]["status"] == "localization_failed"
    assert not env.actions and env.captures == 1


def test_commit_precedes_refresh(tmp_path, monkeypatch):
    toolkit, env = build(tmp_path)
    refreshed = []

    def fail(obs):
        refreshed.append(toolkit.state.latest_record().state["observation_id"])
        raise RuntimeError("map offline")

    toolkit._semantic_map = SimpleNamespace(
        refresh=fail, view=lambda: {"observation_id": "obs0"}
    )
    result = toolkit.execute_tool("set_gripper", {"gripper": 1, "steps": 1}).data
    assert (
        refreshed == ["obs1"]
        and result["state"]["semantic_map"]["status"] == "historical"
    )
    point = toolkit.execute_tool("ground", {"query": "handle"}).data["result"]
    assert point["found"] and point["observation_id"] == "obs1"
    monkeypatch.setattr(toolkit.state, "save", lambda *_: None)
    failure = toolkit.execute_tool("set_gripper", {"gripper": 1, "steps": 1})
    assert failure.execution_uncertain and refreshed == ["obs1"]
    assert toolkit.solved() is None


@pytest.mark.parametrize("failure", [ToolCancelled("pending"), TimeoutError("unknown")])
def test_pending_lock(tmp_path, failure):
    toolkit, env = build(tmp_path)

    token = toolkit.execute_tool("observe", {}).data["state"]["observation_refs"][0][
        "ref"
    ]

    def pending(_):
        raise failure

    env.step_lento = pending
    result = toolkit.execute_tool("parallel", {"actions": [ARM, TORSO]})
    assert (
        result.execution_uncertain
        and result.data["stop_reason"] == "execution_state_unknown"
    )
    assert toolkit.solved() is None
    for name in (*PRIMITIVES, "parallel"):
        locked = toolkit.execute_tool(name, {})
        assert locked.execution_uncertain and locked.data["_finish"]
    obs = _cached_diagnostics(toolkit, token, "obs0")
    assert (
        obs.execution_uncertain and obs.data["stop_reason"] == "execution_state_unknown"
    )
    assert env.captures == 1 and not env.queries


def _cached_diagnostics(toolkit, token, obs_id):
    state = toolkit.execute_tool("data_state", {}).data
    assert state["observation_id"] == obs_id
    obs = toolkit.execute_tool("observe", {})
    assert (
        obs.data["state"] == state and len(obs.data["images"]) == len(obs.images) == 3
    )
    wire = toolkit.execute_tool("data_read", {"ref": token}).data
    assert decode_ndarray_wire(wire).shape == (2, 3, 3)
    return obs


def test_idle_pause_preserves_verdict_and_rejects_invalid_action(tmp_path):
    toolkit, env = build(tmp_path)
    token = toolkit.execute_tool("observe", {}).data["state"]["observation_refs"][0]
    toolkit.cancel_active_and_wait()
    assert (
        toolkit.execute_tool("move_pose", {"xyz": [0, 0, 0]}).data["code"]
        == "tool_cancelled"
    )
    assert not _cached_diagnostics(toolkit, token, "obs0").execution_uncertain
    assert env.captures == 1 and not env.queries
    assert toolkit.solved() is False
    assert not toolkit.evaluation_metrics()["execution_interrupted"]


def test_real_cancel_keeps_cached_refs_and_locks_all_actions(tmp_path):
    toolkit, env = build(tmp_path)
    token = toolkit.execute_tool("observe", {}).data["state"]["observation_refs"][0][
        "ref"
    ]
    entered = Event()
    step = env.step_lento

    def slow_step(action):
        step(action)
        entered.set()
        assert current_tool_operation().cancel_event.wait(5)

    env.step_lento = slow_step
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            toolkit.execute_tool, "set_gripper", {"gripper": 1, "steps": 4}
        )
        assert entered.wait(5)
        toolkit.cancel_active_and_wait()
        reply = future.result(timeout=5)
    assert reply.data["code"] == "tool_cancelled" and not reply.execution_uncertain
    assert reply.data["result"]["executed_control_steps"] == 1
    assert toolkit.state.latest_record().result["status"] == "interrupted"
    assert not _cached_diagnostics(toolkit, token, "obs1").execution_uncertain
    assert toolkit.solved() is None
    toolkit.resume_calls()
    for name in (*PRIMITIVES, "parallel"):
        assert toolkit.execute_tool(name, {}).data["code"] == "tool_cancelled"
    assert len(env.actions) == 1 and env.captures == 2 and not env.queries


def test_cancel_between_steps(tmp_path):
    toolkit, env = build(tmp_path)
    refreshed = []
    toolkit._semantic_map = SimpleNamespace(
        refresh=lambda obs: refreshed.append(obs.observation_id),
        view=lambda: {"observation_id": "obs0"},
        last_timing={"refresh_s": 0.0},
    )

    def cancel():
        if env.control_steps:
            raise ToolCancelled("stop")

    toolkit._motion.check = cancel
    result = toolkit.execute_tool("parallel", {"actions": [ARM, TORSO]})
    assert not result.execution_uncertain and result.data["code"] == "tool_cancelled"
    assert result.data["result"]["executed_control_steps"] == 1
    assert all(c["status"] == "interrupted" for c in result.data["result"]["children"])
    recorded = toolkit.state.latest_record().result
    assert recorded["status"] == "interrupted" and recorded["executed_control_steps"]
    assert all(
        (c["status"], c["motion_attempted"], c["executed_steps"])
        == ("interrupted", True, 1)
        for c in recorded["children"]
    )
    assert toolkit.solved() is None and env.captures == 2 and not refreshed
    for name in (*PRIMITIVES, "parallel"):
        assert toolkit.execute_tool(name, {}).data["code"] == "tool_cancelled"
    assert toolkit.execute_tool("data_state", {}).data["observation_id"] == "obs1"
    toolkit.execute_tool("observe", {})
    assert refreshed == ["obs1"] and len(env.actions) == 1


def test_cancel_after_motion_refreshes_task_feedback(tmp_path):
    toolkit, env = build(tmp_path, task_name="ScrubCuttingBoard")

    def cancel():
        if env.control_steps:
            raise ToolCancelled("stop")

    toolkit._motion.check = cancel
    result = toolkit.execute_tool("set_gripper", {"gripper": 1, "steps": 3})
    assert result.data["code"] == "tool_cancelled" and env.control_steps == 1
    state = toolkit.execute_tool("data_state", {}).data
    assert state["observation_id"] == "obs1"
    assert state["task_progress"]["distinct_contact_locations"] == 3
    assert state["task_progress"]["enough_distinct_contacts"] is True


@pytest.mark.parametrize("trigger", ["init", "act", "cancelled_act", "host_refresh"])
@pytest.mark.parametrize("failure", ["read", "render"])
def test_failed_feedback_read_only_omits_feedback(
    tmp_path, monkeypatch, caplog, trigger, failure
):
    def unavailable(self):
        if failure == "read":
            raise TimeoutError("task feedback timed out")
        return {"task": "missing from the registry"}

    def cancel():
        if env.control_steps:
            raise ToolCancelled("stop")

    def states():
        yield toolkit.execute_tool("data_state", {}).data
        yield toolkit.execute_tool("observe", {}).data["state"]

    with caplog.at_level(logging.WARNING, logger="rpent.robocasa_lento"):
        if trigger == "init":
            monkeypatch.setattr(Env, "get_task_feedback", unavailable)
        toolkit, env = build(tmp_path, task_name="ScrubCuttingBoard")
        monkeypatch.setattr(Env, "get_task_feedback", unavailable)
        # The env server gives every capture its own observation ID.
        ids = count()
        env.sensor_snapshot = lambda: {
            **snapshot(env.control_steps),
            "observation_id": f"s{next(ids)}",
        }
        if trigger == "cancelled_act":
            toolkit._motion.check = cancel
        for _ in range(2):
            if trigger == "host_refresh":
                assert not toolkit.refresh_observation().execution_uncertain
            elif trigger != "init":
                act = {"gripper": 1, "steps": 1}
                result = toolkit.execute_tool("set_gripper", act)
                assert not result.execution_uncertain
    for state in states():
        assert "task_feedback" not in state and "task_progress" not in state
    assert not toolkit.is_state_unknown
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    if trigger == "cancelled_act":
        assert result.data["code"] == "tool_cancelled"
        return
    assert toolkit.solved() is False

    monkeypatch.undo()
    toolkit.refresh_observation()
    for state in states():
        assert "task_feedback" in state and "task_progress" in state


@pytest.mark.parametrize("trigger", ["act", "host_refresh"])
def test_failed_capture_still_makes_the_state_unknown(tmp_path, trigger):
    toolkit, env = build(tmp_path, task_name="ScrubCuttingBoard")

    def unavailable():
        raise OSError("camera disconnected")

    env.sensor_snapshot = unavailable
    if trigger == "act":
        act = {"gripper": 1, "steps": 1}
        assert toolkit.execute_tool("set_gripper", act).execution_uncertain
    else:
        with pytest.raises(RuntimeError, match="Failed to refresh"):
            toolkit.refresh_observation()
    assert toolkit.is_state_unknown and toolkit.solved() is None


def test_cancel_keeps_completed_part_and_rejects_replay(tmp_path):
    toolkit, env = build(tmp_path)

    def cancel():
        if env.control_steps:
            raise ToolCancelled("stop")

    toolkit._motion.check = cancel
    receipt = toolkit.execute_tool("parallel", {"actions": [BASE, ARM]}).data["result"]
    assert [child["status"] for child in receipt["children"]] == [
        "completed",
        "interrupted",
    ]
    assert receipt["control_steps_delta"] == 1
    toolkit.resume_calls()
    assert (
        toolkit.execute_tool("set_gripper", {"gripper": 1}).data["code"]
        == "tool_cancelled"
    )
    assert len(env.actions) == 1


def test_failed_cancel_recapture_locks_observation(tmp_path):
    toolkit, env = build(tmp_path)

    def cancel():
        raise ToolCancelled("external stop")

    def unavailable():
        raise OSError("camera disconnected")

    toolkit._motion.check = cancel
    env.sensor_snapshot = unavailable
    result = toolkit.execute_tool("set_gripper", {"gripper": 1})
    assert result.execution_uncertain
    assert result.data["code"] == "tool_cancelled" and result.data["interrupted"]
    assert result.data["stop_reason"] == "execution_state_unknown"
    assert result.data["result"]["status"] == "infrastructure_error"
    assert toolkit.execute_tool("observe", {}).execution_uncertain
    assert not env.actions and toolkit.solved() is None


def test_shutdown_blocks_cached_reads(tmp_path):
    toolkit, env = build(tmp_path)
    toolkit.close()
    for name in ("data_state", "observe", "finish", "ground", "parallel"):
        assert toolkit.execute_tool(name, {}).data["code"] == "tool_cancelled"
    assert env.captures == 1 and env.queries == 0


def test_grounding_and_refs_follow_observation_boundaries(tmp_path):
    toolkit, env = build(tmp_path)
    initial = toolkit.execute_tool("observe", {}).data["state"]
    token = initial["observation_refs"][0]
    measurement = toolkit.execute_tool("ground", {"query": "handle"}).data
    assert measurement["state"]["measurements"] == [measurement["result"]]
    assert env.captures == 1
    assert (
        toolkit.execute_tool("set_gripper", {"gripper": 1, "steps": 1}).data["state"][
            "observation_id"
        ]
        == "obs1"
    )
    assert not toolkit.execute_tool("data_read", {"ref": token}).is_error
    toolkit.execute_tool("observe", {})
    assert toolkit.execute_tool("data_read", {"ref": token}).is_error


def test_attempted_group_does_not_replay_after_step_error(tmp_path):
    toolkit, env = build(tmp_path)

    def lost_acknowledgment(action):
        env.actions.append(action)
        raise ValueError("invalid episode id in response")

    env.step_lento = lost_acknowledgment
    reply = toolkit.execute_tool("parallel", {"actions": [ARM, TORSO]})
    assert reply.execution_uncertain and reply.data["result"]["motion_attempted"]
    assert reply.data["result"]["executed_control_steps"] == 0
    assert toolkit.execute_tool("move_torso", {"delta_m": 0.01}).execution_uncertain
    assert len(env.actions) == 1 and env.captures == 1


@pytest.mark.parametrize("interrupted", [False, True])
def test_lento_result_withholds_unclean_success(tmp_path, interrupted):
    stop = {"reason": "finish_requested", "category": "finish"}
    stop |= dict.fromkeys(
        ("execution_certain", "result_delivery_complete", "cleanup_complete"), True
    )
    stop |= {"allow_new_session": False, "process_interrupted": False}
    task = {"task_name": "OpenDrawer", "split": "target", "seed": 1}
    context = RunFinalizationContext(
        **dict.fromkeys(("agent_error", "model", "finish_result", "planner_timeout_s")),
        output_dir=tmp_path,
        robot_name="robocasa",
        task_desc={**task, "code_api": "lento", "max_episode_steps": 300},
        environment_success=True,
        environment_metrics={"execution_interrupted": interrupted},
        elapsed_s=1.0,
        planner="stateless",
        reasoning_effort="none",
        max_turns=10,
        stats={},
        stop_info=stop,
        stop_reason="finish_requested",
    )
    result = json.loads(finalize_cell_result(context).read_text())
    assert result["valid"] is not interrupted
    assert result["success"] is (None if interrupted else True)
    assert result["stop_info"]["reason"] == "finish_requested"
    assert result["runtime"]["max_episode_steps"] == 300


def _lento_args(tmp_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    get_robot_spec().add_cli_args(parser, use_dashboard=False)
    args = parser.parse_args(
        [
            "--code-api",
            "lento",
            "--task-name",
            "OpenDrawer",
            "--output-dir",
            str(tmp_path),
        ]
    )
    args.planner, args.policy_mode, args.stateless_backend = "stateless", "code", "api"
    args.ruainfer_url = "http://127.0.0.1:18080"
    return args


def test_lento_args_select_the_student_surface(tmp_path, monkeypatch):
    # Patch only robot_spec's view of the interpreter version.
    py = SimpleNamespace(version_info=(3, 11))
    monkeypatch.setattr(robot_spec, "sys", py)
    spec, args = get_robot_spec(), _lento_args(tmp_path)
    config = spec.parse_config(args)
    assert config.task_desc["code_api"] == "lento" and not config.use_memory
    assert "parallel" in spec.resolve_dashboard(args)["primitives"]
    toolkit = get_toolkit(
        runtime_kwargs={"env_client": Env(), "molmo_client": Env()},
        dashboard_events=NullDashboardEventSink(),
        config=config,
        state_output_dir=tmp_path / "run",
    )
    assert isinstance(toolkit, LentoRoboCasaToolkit)
    for field, value, match in (
        ("policy_mode", "tools", "--planner stateless"),
        ("explore", True, "exploration"),
        ("ruainfer_url", None, "Molmo grounding"),
    ):
        with pytest.raises(ValueError, match=match):
            spec.validate_args(argparse.Namespace(**{**vars(args), field: value}))
    py.version_info = (3, 10)
    with pytest.raises(ValueError, match="Python 3.11"):
        spec.validate_args(args)


def test_lento_runtime_stops_owned_env_when_perception_fails(tmp_path, monkeypatch):
    stopped = []
    daemon = SimpleNamespace(stop=lambda: stopped.append("env"))
    monkeypatch.setattr(robot_spec, "_spawn_env_server", lambda *_: (daemon, None))
    monkeypatch.setattr(robot_spec, "try_wait_server", lambda *_, **__: {})
    with pytest.raises(ValueError, match="grounder endpoint"):
        robot_spec._init_runtime(
            _lento_args(tmp_path), tmp_path, NullDashboardEventSink(), None
        )
    assert stopped == ["env"]


def test_episode_limit_reaches_env_server_and_client(tmp_path, monkeypatch):
    from robots.robocasa import env_client

    commands, metas = [], []

    class Daemon:
        def __init__(self, *, cmd, **_):
            commands.append(cmd)

        def start(self):
            pass

    monkeypatch.setattr(robot_spec, "ProcessDaemon", Daemon)
    monkeypatch.setattr(robot_spec, "HttpRpcClient", lambda url: url)
    monkeypatch.setattr(robot_spec, "_connect_perception", lambda *_: None)
    monkeypatch.setattr(
        robot_spec, "try_wait_server", lambda *_, post_fn, **__: post_fn()
    )
    monkeypatch.setattr(
        env_client,
        "RoboCasaEnvClient",
        lambda rpc, *, expected_meta: metas.append(expected_meta),
    )
    args = _lento_args(tmp_path)
    for limit in (None, 300):
        args.max_episode_steps = limit
        robot_spec._init_runtime(args, tmp_path, NullDashboardEventSink(), {"env"})
    assert "--max-episode-steps" not in commands[0]
    assert commands[1][commands[1].index("--max-episode-steps") + 1] == "300"
    assert "max_episode_steps" not in metas[0]
    assert metas[1] == {**metas[0], "max_episode_steps": 300}


def test_task_feedback_and_success_criteria_prompt(tmp_path, monkeypatch):
    # Match test_lento_args_select_the_student_surface so Python 3.10 CI passes
    # when exercising --stateless-backend api config validation.
    monkeypatch.setattr(robot_spec, "sys", SimpleNamespace(version_info=(3, 11)))
    # Public toolkit contract: registered task refreshes feedback at init capture,
    # while cached diagnostic reads (data_state / observe) make ZERO live RPCs.
    toolkit, env = build(tmp_path / "fb", task_name="ScrubCuttingBoard")
    try:
        assert env.feedback_calls == 1
        ds1 = toolkit.execute_tool("data_state", {}).data
        ds2 = toolkit.execute_tool("observe", {}).data["state"]
        assert env.feedback_calls == 1  # Strictly cached on read-only paths
        assert ds1["task_feedback"]["task"] == "ScrubCuttingBoard"
        assert ds1["task_progress"]["distinct_contact_locations"] == 2
        assert ds1["task_progress"]["gripper_clear_of_sponge"] is True
        assert ds2["task_progress"] == ds1["task_progress"]

        # Motion ACT advances boundary once and records newly_satisfied transitions.
        act_res = toolkit.execute_tool(
            "set_gripper", {"gripper": -1.0, "steps": 1}
        ).data
        assert env.feedback_calls == 2
        fb_after = act_res["state"]["task_feedback"]
        assert fb_after["newly_satisfied"]
        assert act_res["state"]["task_progress"]["distinct_contact_locations"] == 3

        # _prepare_prompt_vars renders static reviewed rules without leaking _check_success source.
        args = _lento_args(tmp_path / "fb")
        args.task_name = "ScrubCuttingBoard"
        cfg = robot_spec._parse_config(args)
        pvars = robot_spec._prepare_prompt_vars(args, cfg, {"env_client": env})
        assert (
            "# Manually reviewed native success requirements"
            in pvars["success_criteria"]
        )
        assert "def _check_success" not in pvars["success_criteria"]

        tools = list(iter_tools(toolkit))
        raw = render_lento_system(
            {
                "task_language": pvars["task_language"],
                "success_criteria": pvars["success_criteria"],
                "semantic_map_enabled": True,
                "_stateless_robot_tools": [
                    t for t in tools if t.name in (*PRIMITIVES, "parallel")
                ],
                "_stateless_data_tools": [
                    t for t in tools if t.name.startswith("data_")
                ],
                "_stateless_limits": {
                    "timeout_s": 600.0,
                    "max_act_calls": 32,
                    "max_cells": 800,
                    "max_data_bytes": 268435456,
                },
            }
        )
        assert "Success requirements" in raw
        assert "state.task_feedback and state.task_progress" in raw
        assert "state.task_progress are allowed inputs" in raw
        assert "base_blocked_or_stalled" not in raw
        assert "target_dist_from_arm_mount_m" not in raw
    finally:
        toolkit.close()

    # --max-episode-steps validation rejects <= 0 in both default and Lento modes.
    bad_lento = _lento_args(tmp_path / "bad_horizon")
    bad_lento.max_episode_steps = 0
    with pytest.raises(ValueError, match="--max-episode-steps"):
        robot_spec._validate_args(bad_lento)

    bad_default = _lento_args(tmp_path / "bad_horizon_def")
    bad_default.code_api = "default"
    bad_default.max_episode_steps = -5
    with pytest.raises(ValueError, match="--max-episode-steps"):
        robot_spec._validate_args(bad_default)

    # Only Lento stops at the horizon, so default mode rejects a valid limit too.
    bad_default.max_episode_steps = 300
    with pytest.raises(ValueError, match="requires --code-api lento"):
        robot_spec._validate_args(bad_default)

    limited = _lento_args(tmp_path / "limited")
    limited.max_episode_steps = 300
    assert robot_spec._parse_config(limited).task_desc["max_episode_steps"] == 300
