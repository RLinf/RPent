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

"""Exercise move_to export and replay using recorded RPent trajectories."""

import json
import subprocess
import sys
import tracemalloc
from argparse import Namespace
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from textwrap import dedent
from unittest.mock import Mock

import numpy as np
import pytest

from rpent.cli import tool_cases, tool_eval
from rpent.evaluation import (
    EvalCase,
    EvalInfrastructureError,
    EvalRuntime,
    ReplayBundle,
    export_replay_cases,
    load_replay_bundle,
    run_tool_eval,
)
from rpent.evaluation.motion import get_move_to_eval_spec
from rpent.robots import get_robot_spec
from rpent.session import EnvState, MissingInfo, Payload
from rpent.session.env_capture import CapturingEnvClient, ToolCallCapture
from rpent.tools import Toolkit, ToolResult, tool


class _Trajectory:
    def __init__(self, path, robot="libero", **scene):
        self.state = EnvState(path)
        config = {
            "arguments": {"robot_name": robot, **scene},
            "run": {"recipe_tag": "move"},
        }
        self.state.start_task(
            instruction="Move", config=Payload(f"{robot}.config", config)
        )
        self.planner = self.state.register_planner(backend="api")

    def call(self, name="move_to", *, status="completed", receipt=None, **args):
        return self.state.register_tool_call(
            planner_id=self.planner,
            name=name,
            status=status,
            arguments=Payload("json", args),
            raw_result=Payload("rpent.tool_result", {"data": receipt})
            if receipt is not None
            else None,
        )

    def set_execution_order(self, *calls):
        if not calls:
            calls = [call.tool_call_id for call in self.state.tool_call_records()]
        for index, call in enumerate(calls):
            self.state.update_tool_call(
                call,
                started_at=datetime.fromtimestamp(2 * index, timezone.utc),
                ended_at=datetime.fromtimestamp(2 * index + 1, timezone.utc),
            )

    def action(self, call, action, *, before=None, after=None, result=None):
        self.state.register_action(
            tool_call_id=call,
            source="tool_computed",
            action=action,
            result=result,
            before_observation_id=self.state.register_observation(payload=before)
            if before
            else None,
            after_observation_id=self.state.register_observation(payload=after)
            if after
            else None,
        )

    def save(self):
        self.state.end_task(status="completed", stop_reason="finish")
        return self.state.save_planner_trajectory()


def _export(root, *options):
    output = root / "cases.json"
    args = ["move_to", "--input", str(root), "--output", str(output)]
    assert tool_cases.main([*args, *options]) == 0
    return output


def test_discovery_defers_controllers_and_replay_until_needed(pytestconfig):
    script = dedent("""
        import sys
        from argparse import Namespace

        for sdk in ("torch", "mujoco", "robosuite", "sapien", "isaacsim", "rlinf", "pydantic_ai"):
            sys.modules[sdk] = None

        from rpent.evaluation import RunFinalizer, write_json_atomic
        from rpent.robots import get_robot_spec

        names = ("libero", "robocasa", "robotwin", "robodojo")
        robots = [get_robot_spec(name) for name in names]
        deferred = {"rpent.evaluation.tool", "rpent.evaluation.runner",
                    "rpent.evaluation.replay", "rpent.session.trajectory_reader"}
        assert deferred.isdisjoint(sys.modules), deferred.intersection(sys.modules)

        from rpent.evaluation import EvalCase
        assert "rpent.evaluation.replay" not in sys.modules
        assert "rpent.evaluation.runner" not in sys.modules

        from rpent.cli.tool_eval import available_eval_tools, load_eval_spec
        assert "move_to" in available_eval_tools()
        spec = load_eval_spec("move_to")
        for robot in robots:
            assert spec.create_evaluator(robot, Namespace()).metadata()["robot"] == robot.name
        assert "rpent.tools.move_to.controller" not in sys.modules
        assert "rpent.tools.motion.move_to" not in sys.modules
        assert "rpent.tools.motion.gripper" not in sys.modules
        assert "robots.libero.tools" not in sys.modules
        assert all(f"robots.{name}.primitives" not in sys.modules for name in names[1:])
    """)
    subprocess.run(
        [sys.executable, "-c", script], cwd=pytestconfig.rootpath, check=True
    )


def test_unsupported_robot_is_rejected_before_runtime_setup(tmp_path):
    logs = tmp_path / "logs"
    with pytest.raises(ValueError, match="yam.*does not support move_to replay"):
        run_tool_eval(
            get_move_to_eval_spec(),
            ReplayBundle("move_to", "yam", {}, ()),
            robot_spec=get_robot_spec("yam"),
            args=Namespace(),
            log_dir=logs,
        )
    assert not logs.exists()


def test_export_classifies_errors_and_skips_incomplete_calls(tmp_path):
    run = _Trajectory(tmp_path)
    run.call(status="failed")
    run.call(status="failed", receipt={"move_status": "not_reached"})
    run.call(receipt={"move_status": "not_reached", "error": "sync lost"})
    run.call(
        status="failed",
        receipt={"move_status": "degenerate_orientation", "error": "undefined yaw"},
    )
    run.call(status="cancelled")
    run.call(status="failed", receipt={"interrupted": True, "error": "cancelled"})
    run.call(receipt={"move_status": "episode_ended", "success": True})
    run.call()
    run.save()

    summary = json.loads(_export(tmp_path).read_text())["summary"]
    assert summary["bad_breakdown"] == {"call_failed": 3, "degenerate_orientation": 1}
    assert summary["ignored_breakdown"] == {
        "call_cancelled": 2,
        "episode_ended": 1,
        "missing_raw_result": 1,
    }


def test_export_distinguishes_motion_v2_from_unversioned_status(tmp_path):
    run = _Trajectory(tmp_path)
    target = [0.1, 0.0, 0.2]
    reached = {
        "action_contract": "rpent.motion.v2",
        "status": "reached",
        "reached": True,
        "distance_m": 0.0,
    }
    run.call(target_xyz=target, receipt=reached)
    run.call(
        target_xyz=target,
        receipt={
            **reached,
            "status": "not_reached",
            "reached": False,
            "distance_m": 0.03,
        },
    )
    run.call(receipt={**reached, "reached": False})
    run.call(receipt={**reached, "status": "episode_ended", "reached": False})
    run.call(receipt={"status": "reached", "reached": True})
    run.save()

    path = _export(tmp_path, "--good-sample", "1")
    summary = json.loads(path.read_text())["summary"]
    assert summary["bad_breakdown"] == {"not_reached": 1}
    assert summary["ignored_breakdown"] == {
        "episode_ended": 1,
        "missing_move_status": 1,
        "unexpected_move_status:reached": 1,
    }
    passed, missed = load_replay_bundle(path).cases
    assert passed.tags["bucket"] == "regression_pass"
    assert passed.source["orig_final_dist_m"] == 0.0
    assert missed.source["action_contract"] == "rpent.motion.v2"
    assert missed.source["orig_final_dist_m"] == 0.03
    assert missed.tool_args == {"target_xyz": target}


@pytest.fixture
def evaluator():
    return get_move_to_eval_spec().create_evaluator(
        get_robot_spec("libero"), Namespace()
    )


def test_replay_requires_a_toolkit_with_move_to(evaluator):
    case = EvalCase("missing", {})
    with pytest.raises(EvalInfrastructureError, match="requires a toolkit"):
        evaluator.evaluate_case(case, EvalRuntime())
    with closing(Toolkit(memory=None)) as toolkit:
        with pytest.raises(
            EvalInfrastructureError, match="libero did not register move_to"
        ):
            evaluator.evaluate_case(case, EvalRuntime(toolkit=toolkit))


def test_replay_grades_the_registered_replacement_and_keeps_its_raw_receipt(evaluator):
    receipt = {
        "action_contract": "rpent.motion.v2",
        "status": "reached",
        "reached": True,
        "distance_m": 0.0,
        "steps": 0,
        "rotation_error_rad": 0.02,
        "yaw_error_rad": -0.01,
    }

    @tool(readonly=True)
    def move_to(target_xyz: list[float]) -> ToolResult:
        pytest.fail("the original handler was replaced")

    case = EvalCase("at_target", {"target_xyz": [0.1, 0.0, 0.2]})
    replacement = Mock(return_value=ToolResult(data=receipt))
    with closing(Toolkit(memory=None)) as toolkit:
        toolkit.add_tool(move_to)
        toolkit.add_tool(move_to.with_handler(replacement), replace=True)
        result = evaluator.evaluate_case(case, EvalRuntime(toolkit=toolkit))
        replacement.assert_called_once_with(**case.tool_args)
        assert toolkit.tool_calls_used == 1

    assert result.success
    assert result.metrics["position_error_m"] == 0.0
    assert result.metrics["steps_used"] == 0
    assert result.metrics["orientation_error_rad"] == 0.02
    assert result.metrics["yaw_error_rad"] == 0.01
    assert result.details == {**receipt, "tool_args": case.tool_args}


def test_contract_mismatch_rejects_the_case_before_motion(evaluator):
    @tool
    def move_to(xyz: list[float]) -> ToolResult:
        pytest.fail("incompatible motion must not run")

    case = EvalCase(
        "incompatible",
        {"xyz": [0, 0, 0]},
        source={"action_contract": "rpent.motion.v2"},
    )
    with closing(Toolkit(memory=None)) as toolkit:
        toolkit.add_tool(move_to)
        result = evaluator.evaluate_case(case, EvalRuntime(toolkit=toolkit))
        assert toolkit.tool_calls_used == 0
    assert not result.success and result.failure_reason == "action_contract_mismatch"
    assert result.details == {
        "source_action_contract": "rpent.motion.v2",
        "target_action_contract": None,
        "tool_args": case.tool_args,
    }


@pytest.mark.parametrize(
    "outer,uncertain,reason",
    [
        ({"error": "capture failed"}, False, "call_failed"),
        ({"stop_reason": "cancelled"}, False, "call_cancelled"),
        ({"interrupted": True}, False, "call_cancelled"),
        ({"timed_out": True}, False, "call_failed"),
        ({}, True, "call_failed"),
    ],
)
def test_dispatch_failure_overrides_arrival_but_keeps_motion_feedback(
    evaluator, outer, uncertain, reason
):
    @tool
    def move_to() -> ToolResult:
        return ToolResult(
            data={"move_status": "reached", "reached": True, "executed_steps": 2}
        )

    class ObservedToolkit(Toolkit):
        def get_env_state(self, *, command, result, elapsed_s):
            return ToolResult(
                data={"log": {"result": result}, **outer}, execution_uncertain=uncertain
            )

    with closing(ObservedToolkit(memory=None)) as toolkit:
        toolkit.add_tool(move_to)
        result = evaluator.evaluate_case(
            EvalCase("failed", {}), EvalRuntime(toolkit=toolkit)
        )
    assert not result.success and result.failure_reason == reason
    assert result.details["reached"] and result.metrics["steps_used"] == 2
    assert outer.items() <= result.details.items()
    if uncertain:
        assert result.details["execution_uncertain"]


def test_replay_uses_the_wrapped_motion_provider_and_reports_capture_failures(
    monkeypatch,
):
    motion = pytest.importorskip("rpent.tools.robot")
    driver = Mock(spec=motion.BoundedMotionDriver)
    driver.spec = motion.ArmSpec()
    driver.execute_move_to.return_value = {
        "status": "reached",
        "reached": True,
        "distance_m": 0.003,
        "steps": 4,
    }
    hooks = Mock()
    hooks.capture.side_effect = [
        ToolResult(data={"state": {"scene": "camera"}, "log": {"result": {}}}),
        OSError("camera offline"),
    ]
    toolkits = []

    def build(**kwargs):
        toolkit = Toolkit(memory=None, hooks=hooks)
        toolkit.mount(motion.MotionToolProvider(arm=driver))
        wrapped = toolkit.get_tool("move_to").wrap(
            transform_result=lambda result: ToolResult(
                data={**result.data, "waypoints": 5}
            )
        )
        toolkit.replace_tool("move_to", wrapped)
        toolkits.append(toolkit)
        return toolkit

    monkeypatch.setattr("robots.libero.get_toolkit", build)
    robot = replace(
        get_robot_spec("libero"), init_runtime=Mock(return_value=([], {"env": Mock()}))
    )
    case = EvalCase(
        "provider",
        {"target_xyz": [0.1, 0, 0.2]},
        "episode",
        source={"action_contract": motion.MOTION_ACTION_CONTRACT},
    )
    invalid = EvalCase("legacy", {"xyz": [0.1, 0, 0.2]}, "episode")
    cases = (invalid, case, replace(case, case_id="capture"))
    report = run_tool_eval(
        get_move_to_eval_spec(),
        ReplayBundle("move_to", "libero", {"episode": {}}, cases),
        robot_spec=robot,
        args=Namespace(),
    )
    assert all(toolkit.is_frozen for toolkit in toolkits)
    assert [toolkit.tool_calls_used for toolkit in toolkits] == [0, 1, 1]
    assert driver.execute_move_to.call_count == 2
    rejected, passed, failed = report.cases
    assert rejected.failure_reason == "exception:ToolValidationError"
    assert ["target_xyz"] in [error["loc"] for error in rejected.details["errors"]]
    assert passed.success and passed.metrics["position_error_m"] == 0.003
    assert passed.metrics["waypoints"] == 5
    assert not {"state", "log", "tool_result"}.intersection(passed.details)
    assert not failed.success and failed.failure_reason == "call_failed"
    assert failed.metrics["steps_used"] == 4
    assert failed.details["state_capture_error"] == "camera offline"
    assert failed.details["execution_uncertain"]


def test_sampling_preserves_recording_order_for_calls_with_the_same_prefix(tmp_path):
    run = _Trajectory(tmp_path)
    ids = []
    for i in range(11):
        reached = i % 2 == 0
        receipt = {
            "move_status": "reached" if reached else "plan_failed",
            "reached": reached,
        }
        ids.append(run.call(xyz=[0, 0, 0], receipt=receipt))
    run.save()
    cases = load_replay_bundle(_export(tmp_path, "--good-sample", "6")).cases
    assert all(not case.prefix_actions for case in cases)
    assert [case.source["tool_call_id"] for case in cases] == ids


def test_export_follows_action_order_when_calls_execute_in_reverse(tmp_path):
    run = _Trajectory(tmp_path)
    first = run.call(receipt={"move_status": "not_reached"})
    second = run.call(receipt={"move_status": "not_reached"})
    run.action(second, Payload("libero.action", [1] * 7))
    run.action(second, Payload("libero.action", [2] * 7))
    run.action(first, Payload("libero.action", [3] * 7))
    run.save()

    cases = load_replay_bundle(_export(tmp_path)).cases
    prefixes = {
        case.source["tool_call_id"]: [a["data"] for a in case.prefix_actions]
        for case in cases
    }
    assert prefixes == {second: [], first: [[1] * 7, [2] * 7]}


def test_export_locates_call_without_actions_by_execution_time(tmp_path):
    run = _Trajectory(tmp_path)
    later = run.call("execute_action")
    target = run.call(receipt={"move_status": "plan_failed"})
    earlier = run.call("execute_action")
    run.set_execution_order(earlier, target, later)
    run.action(
        earlier,
        Payload("libero.action", [1] * 7),
        after=Payload("libero.observation", {"states": [0.05, 0, 0.2]}),
    )
    run.action(later, Payload("libero.action", [2] * 7))
    run.save()

    (case,) = load_replay_bundle(_export(tmp_path)).cases
    assert [a["data"] for a in case.prefix_actions] == [[1] * 7]
    assert case.expected["before_xyz"] == [0.05, 0, 0.2]


@pytest.mark.parametrize(
    "record,change,reason",
    [
        (0, {"started_at": None}, "unknown_target_boundary"),
        (0, {"started_at": "bad time"}, "unknown_target_boundary"),
        (0, {"started_at": "1970-01-01T00:00:00.500Z"}, "ambiguous_prefix_order"),
        (0, {"started_at": "1970-01-01T00:00:02", "ended_at": None}, None),
        (1, {"ended_at": None}, "unknown_action_boundary"),
        (1, {"started_at": "1970-01-01T00:00:05Z"}, "unknown_action_boundary"),
    ],
)
def test_export_needs_only_times_that_locate_a_no_action_call(
    tmp_path, record, change, reason
):
    run = _Trajectory(tmp_path)
    target = run.call(receipt={"move_status": "plan_failed"})
    earlier = run.call(receipt={"move_status": "not_reached"})
    run.set_execution_order(earlier, target)
    run.action(earlier, Payload("libero.action", [1] * 7))
    root = run.save()
    path = root / "planners.jsonl"
    planner = json.loads(path.read_text())
    planner["tool_calls"][record].update(change)
    path.write_text(json.dumps(planner) + "\n")

    data = json.loads(_export(tmp_path).read_text())
    assert data["summary"]["ignored_breakdown"] == ({reason: 1} if reason else {})
    assert [c["prefix_len"] for c in data["cases"]] == ([0] if reason else [0, 1])


def test_export_rejects_only_prefixes_that_include_an_unlinked_action(tmp_path):
    run = _Trajectory(tmp_path)
    first = run.call(receipt={"move_status": "not_reached"})
    action = Payload("libero.action", [1] * 7)
    run.action(first, action)
    run.action(run.call("step"), action)
    run.action(run.call("step"), action)
    run.call("reset")
    next_episode = run.call(receipt={"move_status": "not_reached"})
    run.action(next_episode, action)
    run.action(run.call("step"), action)
    run.action(run.call(receipt={"move_status": "not_reached"}), action)
    run.set_execution_order()
    path = run.save() / "actions.jsonl"
    lines = path.read_text().splitlines()
    for index in (1, 4):
        lines[index] = json.dumps({**json.loads(lines[index]), "tool_call_id": "T999"})
    path.write_text("\n".join(lines) + "\n")

    data = json.loads(_export(tmp_path).read_text())
    assert [c["source"]["tool_call_id"] for c in data["cases"]] == [first, next_episode]
    assert data["summary"]["ignored_breakdown"] == {"unknown_prefix_action": 1}


def test_unconfirmed_execution_invalidates_later_calls_until_reset(tmp_path):
    run = _Trajectory(tmp_path)
    lost = run.call(status="failed")
    before = run.call(receipt={"move_status": "not_reached"})
    after = run.call(receipt={"move_status": "not_reached"})
    reset = run.call("reset")
    retry = run.call(receipt={"move_status": "plan_failed"})
    run.set_execution_order(before, lost, after, reset, retry)
    run.state.update_tool_call(
        lost, missing={"after_observation_id": MissingInfo("capture_failed", "timeout")}
    )
    for call in (before, after):
        run.action(call, Payload("libero.action", [1] * 7))
    run.save()

    data = json.loads(_export(tmp_path).read_text())
    assert data["summary"]["ignored_breakdown"] == {"unconfirmed_execution": 1}
    assert {c["source"]["tool_call_id"]: c["prefix_len"] for c in data["cases"]} == {
        before: 0,
        lost: 1,
        retry: 0,
    }


def test_unconfirmed_execution_with_no_actions_only_blocks_prefix_replay(tmp_path):
    run = _Trajectory(tmp_path)
    lost = run.call("step", status="failed")
    run.state.update_tool_call(
        lost, missing={"after_observation_id": MissingInfo("capture_failed", "timeout")}
    )
    run.call(receipt={"move_status": "plan_failed"})
    run.set_execution_order()
    root = run.save()

    summary = json.loads(_export(tmp_path).read_text())["summary"]
    assert summary["ignored_breakdown"] == {"unconfirmed_execution": 1}
    (root / "actions.jsonl").unlink()
    summary = export_replay_cases(
        root,
        tmp_path / "offline.json",
        spec=replace(get_move_to_eval_spec(), include_action_prefix=False),
    )
    assert summary["exported_cases"] == 1


@pytest.mark.parametrize("confirmed_first", [False, True])
def test_export_detects_a_lost_step_even_if_the_same_tool_recovers(
    tmp_path, confirmed_first
):
    run = _Trajectory(tmp_path)
    moving = run.call(receipt={"move_status": "not_reached"})
    retry = run.call(receipt={"move_status": "not_reached"})
    run.set_execution_order(moving, retry)

    def step(x):
        return {
            "result": x,
            "before_observation": {
                "format": "libero.observation",
                "data": {"states": [x, 0, 0]},
            },
            "steps": [
                {
                    "action": {"format": "libero.action", "data": [1] * 7},
                    "after_observation": {
                        "format": "libero.observation",
                        "data": {"states": [x + 1, 0, 0]},
                    },
                    "result": {"format": "libero.step_result", "data": {}},
                }
            ],
        }

    client = Mock()
    client.step.side_effect = [
        *([step(0)] if confirmed_first else []),
        TimeoutError(),
        step(2),
        step(3),
    ]
    env = CapturingEnvClient(client, run.state)
    with ToolCallCapture(run.state, moving).bind():
        if confirmed_first:
            env.step([1])
        with pytest.raises(TimeoutError):
            env.step([1])
        env.step([1])
        env.step([1])
    run.action(retry, Payload("libero.action", [1] * 7))
    run.save()

    data = json.loads(_export(tmp_path).read_text())
    assert data["summary"]["ignored_breakdown"] == {"unconfirmed_execution": 1}
    (case,) = data["cases"]
    assert case["source"]["tool_call_id"] == moving
    assert case["expected"] == ({"before_xyz": [0, 0, 0]} if confirmed_first else {})


def test_export_uses_completed_reset_in_execution_order(tmp_path):
    run = _Trajectory(tmp_path)
    last = run.call("execute_action")
    target = run.call(receipt={"move_status": "not_reached"})
    reset = run.call("reset_episode")
    step = run.call("execute_action")
    run.set_execution_order(last, reset, step, target)
    run.action(
        last,
        Payload("libero.action", [1] * 7),
        result=Payload("libero.step_result", {"terminated": True}),
    )
    run.action(step, Payload("libero.action", [2] * 7))
    run.action(target, Payload("libero.action", [3] * 7))
    run.save()

    (case,) = load_replay_bundle(_export(tmp_path)).cases
    assert [a["data"] for a in case.prefix_actions] == [[2] * 7]


def test_export_skips_move_when_reset_time_is_unknown(tmp_path):
    run = _Trajectory(tmp_path)
    step = run.call("execute_action")
    run.call("reset")
    target = run.call(receipt={"move_status": "not_reached"})
    run.set_execution_order(step, target)
    run.action(step, Payload("libero.action", [1] * 7))
    run.action(target, Payload("libero.action", [2] * 7))
    run.save()

    data = json.loads(_export(tmp_path).read_text())
    assert data["summary"]["ignored_breakdown"] == {"unknown_action_boundary": 1}
    assert data["cases"] == []


def test_export_skips_move_when_completed_resets_overlap(tmp_path):
    run = _Trajectory(tmp_path)
    first = run.call("reset")
    second = run.call("reset_episode")
    target = run.call(receipt={"move_status": "not_reached"})
    run.set_execution_order(first, second, target)
    run.state.update_tool_call(
        second, started_at=datetime.fromtimestamp(0.5, timezone.utc)
    )
    run.action(target, Payload("libero.action", [1] * 7))
    run.save()

    data = json.loads(_export(tmp_path).read_text())
    assert data["summary"]["ignored_breakdown"] == {"ambiguous_prefix_order": 1}
    assert data["cases"] == []


def test_export_filters_before_reading_actions_and_honors_last_reset(tmp_path, capsys):
    run = _Trajectory(
        tmp_path / "a", seed=7, memory_profile="local", env_endpoint="external"
    )
    for value in (1, 2):
        if value == 2:
            run.call("reset")
        action = Payload("libero.action", np.full(7, value), inline_array_paths=("",))
        run.action(run.call("execute_action"), action)
    run.call(xyz=[0, 0, 0], receipt={"move_status": "not_reached"})
    run.set_execution_order()
    selected = run.save()
    other = _Trajectory(tmp_path / "b", "robocasa")
    other.call(receipt={"move_status": "plan_failed"})
    filtered = other.save()

    output = tmp_path / "mixed.json"
    args = ["move_to", "--input", str(tmp_path), "--output", str(output)]
    assert tool_cases.main(args) == 1
    assert "Mixed robots" in capsys.readouterr().err

    (selected / "predictions.jsonl").unlink()
    (filtered / "actions.jsonl").unlink()
    path = _export(tmp_path, "--input", str(selected), "--robot", "LIBERO")
    bundle = load_replay_bundle(path)
    assert bundle.robot == "libero"
    (episode,) = bundle.episodes.values()
    assert episode["env_config"] == {"seed": 7}
    (case,) = bundle.cases
    assert [action["data"] for action in case.prefix_actions] == [[2] * 7]


def test_export_releases_large_observations_between_trajectories(tmp_path):
    get_robot_spec("libero")  # Exclude one-time imports from the memory measurement.
    roots = []
    for i in range(12):
        run = _Trajectory(tmp_path / str(i))
        obs = Payload("libero.observation", {"image": "x" * 128_000})
        run.action(run.call("step"), Payload("libero.action", [0] * 7), after=obs)
        run.call(receipt={"move_status": "not_reached"})
        run.set_execution_order()
        roots.append(run.save())

    def peak(inputs):
        tracemalloc.start()
        try:
            export_replay_cases(
                inputs, tmp_path / "cases.json", spec=get_move_to_eval_spec()
            )
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    single = peak(roots[0])
    assert peak(roots) < 3 * single


def test_sampling_skips_dynamic_scenes_and_preserves_distinct_runs_of_one_recipe(
    tmp_path,
):
    for seed in range(3):
        run = _Trajectory(
            tmp_path / str(seed),
            "robodojo",
            task="stack_blocks_random",
            random=seed == 0,
            seed=seed,
        )
        for status in ("reached", "plan_failed"):
            run.call(
                arm="right",
                xyz=[0.1, 0, 0.2],
                receipt={"move_status": status, "reached": status == "reached"},
            )
        run.save()

    data = json.loads(_export(tmp_path, "--good-sample", "1").read_text())
    summary = data["summary"]
    assert summary["skipped_trajectories"] == {"random": 1}
    assert summary["good_cases_total"] == summary["bad_cases"] == 2
    assert summary["good_cases_sampled"] == 1
    assert len({case["case_id"] for case in data["cases"]}) == len(data["cases"]) == 3
    assert {ep["env_config"]["seed"] for ep in data["episodes"].values()} == {1, 2}


@pytest.mark.parametrize(
    "robot,step_result",
    [
        ("libero", {"terminated": True}),
        ("libero", {"truncated": True}),
        ("robotwin", {"terminated": True}),
        ("robotwin", {"truncated": True}),
        ("robodojo", {"done": True}),
        ("robodojo", {"info": {"terminated": True}}),
        ("robodojo", {"done": False, "info": {"truncated": True}}),
    ],
)
def test_export_skips_calls_after_episode_end_until_reset(tmp_path, robot, step_result):
    run = _Trajectory(tmp_path, robot)
    action = {
        "libero": Payload("libero.action", [0.0] * 7),
        "robotwin": Payload("robotwin.action.qpos", [0.0] * 14),
        "robodojo": Payload("robodojo.action.joint", [0.0] * 14),
    }[robot]
    last = run.call(receipt={"move_status": "reached", "reached": True})
    run.action(last, action, result=Payload(f"{robot}.step_result", step_result))
    run.call(status="failed", receipt={"error": "Episode already ended"})
    run.call(receipt={"move_status": "plan_failed"})
    run.call("reset_episode" if robot == "libero" else "reset")
    after = run.call(status="failed", receipt={"error": "Controller failed"})
    run.set_execution_order()
    run.save()

    bundle = json.loads(_export(tmp_path, "--good-sample", "1").read_text())
    assert bundle["summary"]["ignored_breakdown"] == {"episode_ended": 2}
    assert bundle["summary"]["bad_breakdown"] == {"call_failed": 1}
    assert [c["source"]["tool_call_id"] for c in bundle["cases"]] == [last, after]
    assert all(c["prefix_len"] == 0 for c in bundle["cases"])


@pytest.mark.parametrize(
    "robot,data,missing_path",
    [
        ("robotwin", {"terminated": True}, ""),
        ("robotwin", {"truncated": True}, "/truncated"),
        ("robodojo", {"done": True}, "/done"),
        ("robodojo", {"info": {"terminated": True}}, "/info"),
        ("robodojo", {"done": False, "info": {"truncated": True}}, "/info/truncated"),
    ],
)
def test_replay_ignores_unconfirmed_episode_end(robot, data, missing_path):
    is_terminal = get_robot_spec(robot).replay.is_terminal_action
    result = {"format": f"{robot}.step_result", "data": data}
    assert not is_terminal({"result": {**result, "missing": {missing_path: {}}}})
    assert not is_terminal({"result": {**result, "format": "other.step_result"}})


def test_cli_exports_and_replays_libero_case(tmp_path, monkeypatch, capsys):
    from tests.unit_tests.robots.libero.test_motion_contracts import ReplayEnv

    run = _Trajectory(
        tmp_path, suite="libero_object", task=1, seed=0, max_episode_steps=300
    )
    states = np.array([0.05, 0, 0.2, 0, 0, 0, 0, 0], dtype=np.float32)
    run.action(
        run.call("pi0_pick"),
        Payload(
            "libero.action",
            np.array([1, 0, 0, 0, 0, 0, -1], dtype=np.float32),
            inline_array_paths=("",),
        ),
        after=Payload(
            "libero.observation", {"states": states}, inline_array_paths=("/states",)
        ),
    )
    run.call(
        xyz=[0.105, 0, 0.2], receipt={"move_status": "not_reached", "reached": False}
    )
    run.set_execution_order()
    run.save()
    cases = _export(tmp_path)
    assert json.loads(capsys.readouterr().out)["bad_breakdown"] == {"not_reached": 1}

    class LiberoEnv(ReplayEnv):
        def reset(self):
            self.xyz[:] = [0, 0, 0.2]
            self.last_obs = self.observation()
            return self.last_obs, {}

        def chunk_step(self, batch, *, return_all_frames):
            for action in batch:
                self.step(action)

    def init_runtime(args, _output, _events, components):
        assert args.no_am and components == {"env"}
        return [], {"env": LiberoEnv()}

    robot = replace(get_robot_spec("libero"), init_runtime=init_runtime)
    monkeypatch.setattr(tool_eval, "get_robot_spec", lambda _: robot)
    output = tmp_path / "report.json"
    assert (
        tool_eval.main(["move_to", "--cases", str(cases), "--output", str(output)]) == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["succeeded"] == 1
    (case,) = json.loads(output.read_text())["cases"]
    assert not {"state", "images", "log", "artifacts"}.intersection(case["details"])
    assert case["details"]["source"]["orig_reached"] is False
    assert case["details"]["reached"] is True
    assert case["details"]["final_eef_pos"] == pytest.approx([0.1, 0, 0.2])
    assert case["metrics"]["steps_used"] == 2
    assert case["metrics"]["position_error_m"] == pytest.approx(0.005)
    assert case["metrics"]["replay_before_error_m"] == pytest.approx(0)


def test_robocasa_exports_start_and_final_distance(tmp_path):
    run = _Trajectory(tmp_path, "robocasa")
    start = np.array([0.1, -0.2, 0.8])
    receipt = {"move_status": "not_reached", "reached": False, "final_dist": 0.035}
    call = run.call(xyz=[0.15, -0.2, 0.8], receipt=receipt)
    run.action(
        call,
        Payload("robocasa.action", [1.0] + [0.0] * 11),
        before=Payload(
            "robocasa.observation",
            {"robot0_eef_pos": start},
            inline_array_paths=("/robot0_eef_pos",),
        ),
    )
    run.save()
    (case,) = load_replay_bundle(_export(tmp_path)).cases
    assert case.expected["before_xyz"] == pytest.approx(start)
    assert case.source["orig_final_dist_m"] == 0.035
    assert "action_contract" not in case.source


def test_robotwin_prefers_selected_arms_start_pose_to_last_prefix_pose(tmp_path):
    def observation(xyz):
        poses = {
            "right_eef_pose": np.array([*xyz, 1, 0, 0, 0]),
            "left_eef_pose": np.zeros(7),
        }
        return Payload("robotwin.observation", {"robot_state": poses})

    run = _Trajectory(tmp_path, "robotwin")
    action = Payload("robotwin.action.qpos", np.zeros(14))
    run.action(run.call("execute_action"), action, after=observation([0, 0, 0]))
    target = [0.2, -0.1, 0.4]
    call = run.call(
        arm="right", xyz=target, receipt={"move_status": "reached", "reached": True}
    )
    run.action(call, action, before=observation(target))
    run.save()
    (case,) = load_replay_bundle(_export(tmp_path, "--good-sample", "1")).cases
    assert case.tags["bucket"] == "regression_pass"
    assert case.tags["arm"] == "right"
    assert case.expected["before_xyz"] == pytest.approx(target)
