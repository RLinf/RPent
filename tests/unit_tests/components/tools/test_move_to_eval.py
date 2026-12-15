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

"""Offline unit tests for :mod:`components.tools.move_to.eval_spec`."""

from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest

from components.tools.move_to.eval_spec import _classify_call, get_eval_spec
from rpent.cli import tool_cases, tool_eval
from rpent.evaluation import ReplayBundle, load_replay_bundle, run_tool_eval
from rpent.robots import get_robot_spec
from rpent.session import EnvState, Payload


@pytest.mark.parametrize(
    ("status", "receipt", "expected"),
    [
        (
            "completed",
            {"move_status": "reached", "reached": True},
            ("good_case", "reached"),
        ),
        (
            "completed",
            {"move_status": "not_reached", "completed": True},
            ("bad_case", "not_reached"),
        ),
        (
            "completed",
            {"move_status": "not_reached", "error": "sync lost"},
            ("bad_case", "call_failed"),
        ),
        ("failed", {"move_status": "not_reached"}, ("bad_case", "call_failed")),
        (
            "failed",
            {"move_status": "degenerate_orientation", "error": "undefined yaw"},
            ("bad_case", "degenerate_orientation"),
        ),
        ("failed", None, ("bad_case", "call_failed")),
        ("completed", None, ("ignored", "missing_raw_result")),
        ("cancelled", None, ("ignored", "call_cancelled")),
        (
            "failed",
            {"interrupted": True, "error": "cancelled"},
            ("ignored", "call_cancelled"),
        ),
        (
            "completed",
            {"move_status": "episode_ended", "success": True},
            ("ignored", "episode_ended"),
        ),
    ],
)
def test_classify_native_receipts(status, receipt, expected):
    call = {"status": status, "raw_result": {"data": {"data": receipt}}}
    assert _classify_call(call) == expected


def test_unsupported_robot_is_rejected_before_runtime_setup(tmp_path):
    log_dir = tmp_path / "logs"
    with pytest.raises(ValueError, match="yam.*does not support move_to replay"):
        run_tool_eval(
            get_eval_spec(),
            ReplayBundle(tool_name="move_to", robot="yam", episodes={}, cases=()),
            robot_spec=get_robot_spec("yam"),
            args=Namespace(),
            log_dir=log_dir,
        )
    assert not log_dir.exists()


def test_move_to_discovery_needs_no_simulator_or_planner_sdk(pytestconfig):
    script = dedent("""
        import sys
        from argparse import Namespace

        for sdk in ("torch", "mujoco", "robosuite", "sapien", "isaacsim", "rlinf", "pydantic_ai"):
            sys.modules[sdk] = None

        from rpent.robots import get_robot_spec

        robots = [get_robot_spec(name) for name in ("libero", "robocasa", "robodojo", "robotwin")]
        deferred = {
            "components.tools.move_to.controller",
            "rpent.evaluation.replay",
            "rpent.evaluation.runner",
            "rpent.evaluation.tool",
            "rpent.session.trajectory_reader",
        }
        assert deferred.isdisjoint(sys.modules), deferred.intersection(sys.modules)

        from rpent.cli.tool_eval import load_eval_spec

        spec = load_eval_spec("move_to", help_mode=True)
        for robot in robots:
            evaluator = spec.create_evaluator(robot, Namespace())
            assert evaluator.metadata()["robot"] == robot.name
        primitives = {"robots.libero.tools", "robots.robocasa.primitives",
                      "robots.robodojo.primitives", "robots.robotwin.primitives"}
        assert primitives.isdisjoint(sys.modules), primitives.intersection(sys.modules)
        assert "components.tools.move_to.controller" not in sys.modules

        from components.tools.move_to import planned_move_to, servo_move_to
        from components.tools.move_to import controller

        assert planned_move_to is controller.planned_move_to
        assert servo_move_to is controller.servo_move_to
    """)
    subprocess.run(
        [sys.executable, "-c", script], cwd=pytestconfig.rootpath, check=True
    )


@pytest.fixture
def zero_action_export(tmp_path):
    state = EnvState(tmp_path / "run")
    state.start_task(
        instruction="Move",
        config=Payload("libero.config", {"arguments": {"robot_name": "libero"}}),
    )
    planner = state.register_planner(backend="api")
    call_ids = []
    for index in range(11):
        call = state.register_tool_call(
            planner_id=planner,
            name="move_to",
            arguments=Payload("json", {"xyz": [0, 0, 0]}),
        )
        reached = index % 2 == 0
        state.update_tool_call(
            call,
            status="completed",
            raw_result=Payload(
                "rpent.tool_result",
                {
                    "data": {
                        "move_status": "reached" if reached else "plan_failed",
                        "reached": reached,
                    }
                },
            ),
        )
        call_ids.append(call)
    state.end_task(status="completed", stop_reason="finish")
    trajectory = state.save_planner_trajectory()
    output = tmp_path / "cases.json"
    args = ["move_to", "--input", str(trajectory), "--output", str(output)]
    return args, output, call_ids


def test_export_rejects_unknown_robot_before_writing(zero_action_export, capsys):
    args, output, _ = zero_action_export
    assert tool_cases.main([*args, "--robot", "librro"]) == 1
    assert "unknown robot: 'librro'" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(("name", "matches"), [("LIBERO", 1), ("robocasa", 0)])
def test_export_filters_by_canonical_robot_name(zero_action_export, name, matches):
    args, output, _ = zero_action_export
    assert tool_cases.main([*args, "--robot", name]) == 0
    bundle = json.loads(output.read_text())
    assert bundle["robot"] == name.lower()
    assert bundle["summary"]["trajectories"] == matches
    assert len(bundle["episodes"]) == matches


def test_export_orders_sampled_and_failed_calls_with_the_same_prefix(
    zero_action_export,
):
    args, output, call_ids = zero_action_export
    assert tool_cases.main([*args, "--good-sample", "6"]) == 0
    cases = load_replay_bundle(output).cases
    assert all(not case.prefix_actions for case in cases)
    assert [case.source["tool_call_id"] for case in cases] == call_ids


def test_export_skips_dynamic_robodojo_scenes_before_sampling(tmp_path):
    for task, dynamic in (("stack_blocks", True), ("stack_blocks_random", False)):
        state = EnvState(tmp_path / task)
        args = {"robot_name": "robodojo", "task": task, "random": dynamic}
        state.start_task(
            instruction="Move",
            config=Payload("robodojo.config", {"arguments": args}),
        )
        planner = state.register_planner(backend="api")
        for status in ("reached", "plan_failed"):
            call = state.register_tool_call(
                planner_id=planner,
                name="move_to",
                arguments=Payload("json", {"arm": "right", "xyz": [0.1, 0, 0.2]}),
            )
            receipt = {"move_status": status, "reached": status == "reached"}
            state.update_tool_call(
                call,
                status="completed",
                raw_result=Payload("rpent.tool_result", {"data": receipt}),
            )
        state.end_task(status="completed", stop_reason="finish")
        state.save_planner_trajectory()

    output = tmp_path / "cases.json"
    argv = ["move_to", "--input", str(tmp_path), "--output", str(output)]
    assert tool_cases.main([*argv, "--good-sample", "1"]) == 0
    summary = json.loads(output.read_text())["summary"]
    assert summary["trajectories"] == 2
    assert summary["skipped_trajectories"] == {"random": 1}
    assert summary["good_cases_total"] == summary["bad_cases"] == 1
    bundle = load_replay_bundle(output)
    assert len(bundle.cases) == 2
    (episode,) = bundle.episodes.values()
    assert episode["env_config"]["task"] == "stack_blocks_random"
    assert episode["env_config"]["random"] is False


@pytest.mark.parametrize(
    ("robot", "step_result"),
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
    state = EnvState(tmp_path / "run")
    state.start_task(
        instruction="Move",
        config=Payload(f"{robot}.config", {"arguments": {"robot_name": robot}}),
    )
    planner = state.register_planner(backend="api")
    action = {
        "libero": Payload("libero.action", [0.0] * 7),
        "robotwin": Payload("robotwin.action.qpos", [0.0] * 14),
        "robodojo": Payload("robodojo.action.joint", [0.0] * 14),
    }[robot]
    move_args = {"xyz": [0.1, 0, 0]}
    if robot != "libero":
        move_args["arm"] = "right"

    def move(status, receipt):
        call = state.register_tool_call(
            planner_id=planner,
            name="move_to",
            arguments=Payload("json", move_args),
        )
        state.update_tool_call(
            call,
            status=status,
            raw_result=Payload("rpent.tool_result", {"data": receipt}),
        )
        return call

    last = move("completed", {"move_status": "reached", "reached": True})
    state.register_action(
        tool_call_id=last,
        source="tool_computed",
        action=action,
        result=Payload(f"{robot}.step_result", step_result),
        before_observation_id=None,
        after_observation_id=None,
    )
    move("failed", {"error": "Episode already ended"})
    move("completed", {"move_status": "plan_failed", "reached": False})
    reset = state.register_tool_call(
        planner_id=planner,
        name="reset_episode" if robot == "libero" else "reset",
        arguments=Payload("json", {}),
    )
    state.update_tool_call(reset, status="completed")
    after_reset = move("failed", {"error": "Controller failed"})
    state.end_task(status="completed", stop_reason="finish")

    output = tmp_path / "cases.json"
    args = ["move_to", "--input", str(state.save_planner_trajectory())]
    assert tool_cases.main([*args, "--output", str(output), "--good-sample", "1"]) == 0
    bundle = json.loads(output.read_text())
    assert bundle["summary"]["ignored_breakdown"] == {"episode_ended": 2}
    assert bundle["summary"]["bad_breakdown"] == {"call_failed": 1}
    assert [c["source"]["tool_call_id"] for c in bundle["cases"]] == [last, after_reset]
    assert all(c["prefix_len"] == 0 for c in bundle["cases"])


@pytest.mark.parametrize(
    ("robot", "data", "missing_path"),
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


def test_cli_exports_and_replays_libero_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "move_to" in (tool_eval.available_eval_tools() or ())
    state = EnvState(tmp_path / "libero_run")
    state.start_task(
        instruction="Move",
        config=Payload(
            "libero.config",
            {
                "arguments": {
                    "robot_name": "libero",
                    "suite": "libero_object",
                    "task": 1,
                    "seed": 0,
                    "max_episode_steps": 300,
                },
                "run": {"recipe_tag": "obj_t1_s0", "task_desc": {"seed": 0}},
            },
        ),
    )
    p = state.register_planner(backend="api")
    obs0 = state.register_observation(
        payload=Payload(
            "libero.observation",
            {"states": np.array([0.0, 0.0, 0.2, 0, 0, 0, 0, 0], dtype=np.float32)},
            inline_array_paths=("/states",),
        )
    )
    obs1 = state.register_observation(
        payload=Payload(
            "libero.observation",
            {"states": np.array([0.05, 0.0, 0.2, 0, 0, 0, 0, 0], dtype=np.float32)},
            inline_array_paths=("/states",),
        )
    )
    c_pre = state.register_tool_call(
        planner_id=p, name="pi0_pick", arguments=Payload("json", {})
    )
    state.register_action(
        tool_call_id=c_pre,
        source="vla",
        action=Payload(
            "libero.action",
            np.array([1.0, 0, 0, 0, 0, 0, -1.0], dtype=np.float32),
            inline_array_paths=("",),
        ),
        before_observation_id=obs0,
        after_observation_id=obs1,
    )
    state.update_tool_call(c_pre, status="completed")
    c_bad = state.register_tool_call(
        planner_id=p,
        name="move_to",
        arguments=Payload("json", {"xyz": [0.105, 0.0, 0.2]}),
    )
    state.update_tool_call(
        c_bad,
        status="completed",
        raw_result=Payload(
            "rpent.tool_result",
            {"data": {"move_status": "not_reached", "reached": False}},
        ),
    )
    state.end_task(status="completed", stop_reason="finish")
    libero_traj = state.save_planner_trajectory()

    cases_path = tmp_path / "libero_cases.json"
    assert (
        tool_cases.main(
            ["move_to", "--input", str(libero_traj), "--output", str(cases_path)]
        )
        == 0
    )
    capsys.readouterr()

    class _FakeLiberoEnv:
        terminated = truncated = False

        def reset(self) -> None:
            self.last_obs = {
                "states": np.array([0.0, 0.0, 0.2, 0, 0, 0, 0, 0], dtype=np.float32)
            }

        def step(self, action: np.ndarray):
            self.last_obs["states"][:3] += (
                np.asarray(action[:3], dtype=np.float32) * 0.05
            )
            return self.last_obs, 0.0, False, False, {}

        def chunk_step(self, batch: np.ndarray, *, return_all_frames: bool) -> None:
            del return_all_frames
            for action in batch:
                self.step(action)

    real_libero = get_robot_spec("libero")

    def init_runtime(args, _output, _events, components):
        assert args.no_am and components == {"env"}
        return [], {"env": _FakeLiberoEnv()}

    monkeypatch.setattr(
        tool_eval,
        "get_robot_spec",
        lambda _: replace(real_libero, init_runtime=init_runtime),
    )
    assert (
        tool_eval.main(
            [
                "move_to",
                "--cases",
                str(cases_path),
                "--output",
                str(tmp_path / "report.json"),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["succeeded"] == 1
    case = json.loads((tmp_path / "report.json").read_text())["cases"][0]
    assert case["details"]["source"]["orig_reached"] is False
    assert case["details"]["reached"] is True
    assert case["details"]["final_eef_pos"] == pytest.approx([0.1, 0.0, 0.2])
    assert case["metrics"]["steps_used"] == 2
    assert case["metrics"]["position_error_m"] == pytest.approx(0.005)
    assert summary["metrics_summary"]["replay_before_error_m"]["max"] == pytest.approx(
        0.0
    )


def test_cli_exports_robocasa_start_position_and_final_distance(tmp_path):
    state = EnvState(tmp_path / "run")
    state.start_task(
        instruction="Move",
        config=Payload("robocasa.config", {"arguments": {"robot_name": "robocasa"}}),
    )
    call = state.register_tool_call(
        planner_id=state.register_planner(backend="api"),
        name="move_to",
        arguments=Payload("json", {"xyz": [0.15, -0.2, 0.8], "max_steps": 1}),
    )
    start = np.array([0.1, -0.2, 0.8])
    before = state.register_observation(
        payload=Payload(
            "robocasa.observation",
            {"robot0_eef_pos": start},
            inline_array_paths=("/robot0_eef_pos",),
        )
    )
    state.register_action(
        tool_call_id=call,
        source="tool_computed",
        action=Payload("robocasa.action", [1.0] + [0.0] * 11),
        before_observation_id=before,
        after_observation_id=None,
    )
    receipt = {"move_status": "not_reached", "reached": False, "final_dist": 0.035}
    state.update_tool_call(
        call,
        status="completed",
        raw_result=Payload("rpent.tool_result", {"data": receipt}),
    )
    state.end_task(status="completed", stop_reason="finish")

    output = tmp_path / "cases.json"
    args = [
        "move_to",
        "--robot",
        "robocasa",
        "--input",
        str(state.save_planner_trajectory()),
    ]
    assert tool_cases.main([*args, "--output", str(output)]) == 0
    (case,) = load_replay_bundle(output, expected_tool="move_to").cases
    assert case.expected["before_xyz"] == pytest.approx(start)
    assert case.source["orig_final_dist_m"] == 0.035


def test_cli_samples_reached_calls_with_the_selected_arms_start_pose(tmp_path):
    state = EnvState(tmp_path)
    state.start_task(
        instruction="Position the right arm",
        config=Payload("robotwin.config", {"arguments": {"robot_name": "robotwin"}}),
    )
    planner = state.register_planner(backend="api")
    target = [0.2, -0.1, 0.4]

    def observation(xyz):
        poses = {
            "right_eef_pose": np.array([*xyz, 1, 0, 0, 0]),
            "left_eef_pose": np.zeros(7),
        }
        return state.register_observation(
            payload=Payload("robotwin.observation", {"robot_state": poses})
        )

    last_pose = observation([0, 0, 0])
    start_pose = observation(target)
    action = Payload("robotwin.action.qpos", np.zeros(14))
    prefix = state.register_tool_call(
        planner_id=planner, name="execute_action", arguments=Payload("json", {})
    )
    state.register_action(
        tool_call_id=prefix,
        source="direct",
        action=action,
        before_observation_id=last_pose,
        after_observation_id=last_pose,
    )
    state.update_tool_call(prefix, status="completed")
    call = state.register_tool_call(
        planner_id=planner,
        name="move_to",
        arguments=Payload("json", {"arm": "right", "xyz": target}),
    )
    state.register_action(
        tool_call_id=call,
        source="tool_computed",
        action=action,
        before_observation_id=start_pose,
        after_observation_id=start_pose,
    )
    state.update_tool_call(
        call,
        status="completed",
        raw_result=Payload(
            "rpent.tool_result", {"data": {"move_status": "reached", "reached": True}}
        ),
    )
    state.end_task(status="completed", stop_reason="finish")

    trajectory = state.save_planner_trajectory()
    output = tmp_path / "cases.json"
    assert (
        tool_cases.main(
            [
                "move_to",
                "--input",
                str(trajectory),
                "--output",
                str(output),
                "--good-sample",
                "1",
            ]
        )
        == 0
    )
    (case,) = load_replay_bundle(output, expected_tool="move_to").cases
    assert case.tags["bucket"] == "regression_pass"
    assert case.tags["arm"] == "right"
    assert case.expected["before_xyz"] == pytest.approx(target)
