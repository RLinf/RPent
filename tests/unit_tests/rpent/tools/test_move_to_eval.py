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
from dataclasses import replace
from textwrap import dedent

import numpy as np
import pytest

from rpent.cli import tool_cases, tool_eval
from rpent.evaluation import (
    ReplayBundle,
    export_replay_cases,
    load_replay_bundle,
    run_tool_eval,
)
from rpent.robots import get_robot_spec
from rpent.session import EnvState, Payload
from rpent.tools.move_to.eval_spec import get_eval_spec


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
            get_eval_spec(),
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
        run.call("pick")
        roots.append(run.save())

    def peak(inputs):
        tracemalloc.start()
        try:
            export_replay_cases(
                inputs,
                tmp_path / "cases.json",
                tool_name="pick",
                classify_call=lambda _: ("bad_case", "fail"),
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
    run.save()
    cases = _export(tmp_path)
    assert json.loads(capsys.readouterr().out)["bad_breakdown"] == {"not_reached": 1}

    class LiberoEnv:
        terminated = truncated = False

        def reset(self):
            self.last_obs = {
                "states": np.array([0, 0, 0.2, 0, 0, 0, 0, 0], dtype=np.float32)
            }

        def step(self, action):
            self.last_obs["states"][:3] += action[:3] * 0.05
            return self.last_obs, 0.0, False, False, {}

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
