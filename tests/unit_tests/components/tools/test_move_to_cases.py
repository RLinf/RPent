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

"""Offline CPU contracts for ``components.tools.flywheel.move_to_cases``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from components.tools.flywheel.move_to_cases import export_move_to_cases, main


def _ndarray(values: list[float], dtype: str = "float64") -> dict[str, Any]:
    return {
        "$type": "ndarray",
        "dtype": dtype,
        "shape": [len(values)],
        "value": values,
    }


def _write_trajectory(
    root: Path,
    *,
    task_id: str,
    arguments: dict[str, Any],
    run_cfg: dict[str, Any],
    planners: list[dict[str, Any]],
    actions: list[dict[str, Any]],
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    task_doc = {
        "schema_version": 5,
        "task": {
            "task_id": task_id,
            "instruction": "test task",
            "status": "completed",
            "config": {
                "format": "rpent.task_config",
                "data": {"arguments": arguments, "run": run_cfg},
            },
            "result": {
                "format": "rpent.task_result",
                "data": {"environment_success": False},
            },
        },
    }
    (root / "task.json").write_text(json.dumps(task_doc), encoding="utf-8")
    (root / "planners.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in planners), encoding="utf-8"
    )
    (root / "actions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in actions), encoding="utf-8"
    )
    (root / "predictions.jsonl").write_text("", encoding="utf-8")
    return root


def _tool_call(
    tool_call_id: str,
    name: str,
    args: dict[str, Any] | str,
    *,
    status: str = "completed",
    raw_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "tool_call_id": tool_call_id,
        "name": name,
        "status": status,
        "arguments": {"format": "pydantic_ai.tool_args", "data": args},
        "raw_result": (
            None
            if raw_data is None
            else {"format": "rpent.tool_result", "data": {"data": raw_data}}
        ),
    }


def _action_row(
    action_id: str,
    tool_call_id: str,
    *,
    fmt: str,
    data: Any,
    after_obs: dict[str, Any] | None = None,
    before_obs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "action_id": action_id,
        "tool_call_id": tool_call_id,
        "source": "tool_computed",
        "action": {"format": fmt, "data": data, "completeness": "complete"},
        "before_observation": before_obs,
        "after_observation": after_obs,
    }


def test_export_move_to_cases_filters_libero_recursively_and_samples_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def libero_obs(xyz: list[float]) -> dict[str, Any]:
        return {
            "observation_id": "O1",
            "payload": {
                "format": "libero.observation",
                "data": {
                    "states": _ndarray([*xyz, 0.0, 0.0, 0.0, 0.0, 0.0], "float32")
                },
            },
        }

    ep1 = tmp_path / "batch_a" / "ep01" / "trajectories" / "ep1_id"
    _write_trajectory(
        ep1,
        task_id="ep1_id",
        arguments={
            "robot_name": "libero",
            "suite": "libero_goal_swap",
            "task": 1,
            "seed": 4,
            "libero_type": "pro",
            "max_episode_steps": 10000,
            "model": "ignored-planner-arg",
        },
        run_cfg={
            "recipe_tag": "goal_swap_t1_s4",
            "task_desc": {"suite": "libero_goal_swap", "task": 1, "seed": 4},
        },
        planners=[
            {
                "planner_id": "P1",
                "tool_calls": [
                    _tool_call(
                        "T1",
                        "pi0_pick",
                        '{"prompt": "pick bowl"}',
                        raw_data={"success": True},
                    ),
                    _tool_call(
                        "T2",
                        "move_to",
                        json.dumps({"xyz": [0.1, 0.0, 0.5], "gripper": 1}),
                        raw_data={
                            "reached": True,
                            "move_status": "reached",
                            "final_dist_m": 0.005,
                        },
                    ),
                    _tool_call(
                        "T3",
                        "move_to",
                        json.dumps(
                            {"xyz": [0.2, -0.1, 0.5], "gripper": 1, "max_steps": 80}
                        ),
                        raw_data={
                            "reached": False,
                            "move_status": "not_reached",
                            "final_dist_m": 0.084,
                        },
                    ),
                    _tool_call(
                        "T4",
                        "move_to",
                        json.dumps({"xyz": [0.2, 0.0, 0.5], "target_yaw": 0.5}),
                        status="failed",
                        raw_data={
                            "error": "Cannot control yaw",
                            "reached": False,
                            "move_status": "degenerate_orientation",
                        },
                    ),
                    _tool_call(
                        "T5",
                        "move_to",
                        json.dumps({"xyz": [0.3, 0.0, 0.5]}),
                        raw_data={
                            "reached": False,
                            "move_status": "episode_ended",
                            "terminated": True,
                        },
                    ),
                    _tool_call(
                        "T6",
                        "move_to",
                        json.dumps({"xyz": [0.0, 0.0, 0.5]}),
                        status="cancelled",
                    ),
                ],
            }
        ],
        actions=[
            _action_row(
                "A1",
                "T1",
                fmt="libero.action",
                data=_ndarray([0.1] * 7, "float32"),
                after_obs=libero_obs([0.01, 0.02, 0.45]),
            ),
            _action_row(
                "A2",
                "T2",
                fmt="libero.action",
                data=_ndarray([0.2] * 7, "float32"),
                after_obs=libero_obs([0.10, 0.00, 0.50]),
            ),
            _action_row(
                "A3",
                "T3",
                fmt="libero.action",
                data=_ndarray([0.3] * 7, "float32"),
                after_obs=libero_obs([0.12, -0.02, 0.50]),
            ),
            _action_row(
                "A4",
                "T5",
                fmt="libero.action",
                data=_ndarray([0.4] * 7, "float32"),
                after_obs=libero_obs([0.25, 0.00, 0.50]),
            ),
        ],
    )

    ep2 = tmp_path / "batch_b" / "ep02" / "trajectories" / "ep2_id"
    _write_trajectory(
        ep2,
        task_id="ep2_id",
        arguments={
            "robot_name": "libero",
            "suite": "libero_object_swap",
            "task": 0,
            "seed": 1,
        },
        run_cfg={
            "recipe_tag": "object_swap_t0_s1",
            "task_desc": {"suite": "libero_object_swap", "task": 0, "seed": 1},
        },
        planners=[
            {
                "planner_id": "P1",
                "tool_calls": [
                    _tool_call(
                        "T1",
                        "move_to",
                        {"xyz": [0.0, 0.0, 0.3]},
                        raw_data={
                            "reached": True,
                            "move_status": "reached",
                            "final_dist_m": 0.004,
                        },
                    )
                ],
            }
        ],
        actions=[
            _action_row(
                "A1",
                "T1",
                fmt="libero.action",
                data=_ndarray([0.0] * 7, "float32"),
                before_obs=libero_obs([0.0, 0.0, 0.26]),
            )
        ],
    )

    out = tmp_path / "out" / "libero_cases.json"
    rc = main(
        [
            "--input-root",
            str(tmp_path / "batch_a"),
            "--input-root",
            str(tmp_path / "batch_b"),
            "--output",
            str(out),
            "--good-sample",
            "1",
            "--seed",
            "7",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["robot"] == "libero"

    doc = json.loads(out.read_text(encoding="utf-8"))
    summary = doc["summary"]
    assert summary["trajectories"] == 2
    assert summary["total_calls"] == 6
    assert summary["bad_cases"] == 2
    assert summary["good_cases_available"] == 2
    assert summary["regression_pass"] == 1
    assert summary["bad_breakdown"] == {
        "degenerate_orientation": 1,
        "not_reached": 1,
    }
    assert summary["ignored_breakdown"] == {"call_cancelled": 1, "episode_ended": 1}

    by_id = {case["case_id"]: case for case in doc["cases"]}
    t3 = by_id["goal_swap_t1_s4__T3"]
    assert t3["prefix_start"] == 0 and t3["prefix_len"] == 2
    assert t3["expected_before_xyz"] == pytest.approx([0.10, 0.00, 0.50])
    assert t3["tool_args"]["xyz"] == [0.2, -0.1, 0.5]
    assert t3["tags"]["bucket"] == "bad_case"

    t4 = by_id["goal_swap_t1_s4__T4"]
    assert t4["prefix_start"] == 0 and t4["prefix_len"] == 3
    assert t4["source"]["orig_status"] == "degenerate_orientation"

    # Trailing T5 action (A4) is not needed by any exported case, so actions are trimmed to 3.
    assert len(doc["episodes"]["ep1_id"]["actions"]) == 3
    assert "model" not in doc["episodes"]["ep1_id"]["env_config"]


def test_export_move_to_cases_handles_robotwin_zero_step_plan_failed_and_reset(
    tmp_path: Path,
) -> None:
    def rt_obs(right_xyz: list[float]) -> dict[str, Any]:
        return {
            "observation_id": "O1",
            "payload": {
                "format": "robotwin.observation",
                "data": {
                    "robot_state": {
                        "left_eef_pose": _ndarray(
                            [-0.3, -0.3, 0.9, 1.0, 0.0, 0.0, 0.0]
                        ),
                        "right_eef_pose": _ndarray([*right_xyz, 1.0, 0.0, 0.0, 0.0]),
                    }
                },
            },
        }

    traj = tmp_path / "ep05" / "trajectories" / "rt_ep"
    _write_trajectory(
        traj,
        task_id="rt_ep",
        arguments={
            "robot_name": "robotwin",
            "task_name": "move_stapler_pad",
            "task_config": "demo_randomized",
            "seed": 100003,
            "max_episode_steps": 10000,
        },
        run_cfg={
            "recipe_tag": "robotwin_move_stapler_pad_demo_randomized_s100003",
            "task_desc": {
                "task_name": "move_stapler_pad",
                "task_config": "demo_randomized",
            },
        },
        planners=[
            {
                "planner_id": "P1",
                "tool_calls": [
                    _tool_call(
                        "T1", "lingbot_act", {"chunks": 1}, raw_data={"completed": True}
                    ),
                    _tool_call("T2", "reset", {}, raw_data={"success": True}),
                    _tool_call(
                        "T3", "lingbot_act", {"chunks": 1}, raw_data={"completed": True}
                    ),
                    _tool_call(
                        "T4",
                        "set_gripper",
                        {"arm": "right", "gripper": 0.0},
                        raw_data={"success": True},
                    ),
                    _tool_call(
                        "T5",
                        "move_to",
                        {"arm": "right", "xyz": [0.13, 0.19, 0.99], "substeps": 25},
                        raw_data={
                            "reached": False,
                            "move_status": "plan_failed",
                            "success": False,
                        },
                    ),
                    _tool_call(
                        "T6",
                        "move_to",
                        {"arm": "right", "xyz": [0.10, -0.15, 0.87], "substeps": 12},
                        raw_data={
                            "reached": False,
                            "move_status": "not_reached",
                            "final_dist_m": 0.032,
                        },
                    ),
                ],
            }
        ],
        actions=[
            _action_row(
                "A1", "T1", fmt="robotwin.action.ee", data=_ndarray([0.0] * 16)
            ),
            _action_row(
                "A2",
                "T3",
                fmt="robotwin.action.ee",
                data=_ndarray([1.0] * 16),
                after_obs=rt_obs([0.25, -0.20, 0.92]),
            ),
            _action_row(
                "A3",
                "T4",
                fmt="robotwin.action.qpos",
                data=_ndarray([2.0] * 14),
                after_obs=rt_obs([0.26, -0.19, 0.91]),
            ),
            _action_row(
                "A4",
                "T6",
                fmt="robotwin.action.qpos",
                data=_ndarray([3.0] * 14),
                after_obs=rt_obs([0.11, -0.15, 0.87]),
            ),
        ],
    )

    out = tmp_path / "rt_cases.json"
    doc = export_move_to_cases(tmp_path, out)
    assert doc["robot"] == "robotwin"
    assert doc["summary"]["bad_cases"] == 2
    assert doc["summary"]["bad_breakdown"] == {"not_reached": 1, "plan_failed": 1}

    by_call = {case["source"]["tool_call_id"]: case for case in doc["cases"]}
    # T5 had 0 executed steps; prefix starts after T2 reset (index 1) and spans A2 + A3.
    t5 = by_call["T5"]
    assert t5["prefix_start"] == 1 and t5["prefix_len"] == 2
    assert t5["expected_before_xyz"] == pytest.approx([0.26, -0.19, 0.91])
    assert t5["tags"]["arm"] == "right"

    # T6 also starts after T2 reset with the same 2 prefix actions since T5 executed 0 steps.
    t6 = by_call["T6"]
    assert t6["prefix_start"] == 1 and t6["prefix_len"] == 2

    ep_actions = doc["episodes"]["rt_ep"]["actions"]
    assert [a["format"] for a in ep_actions] == [
        "robotwin.action.ee",
        "robotwin.action.ee",
        "robotwin.action.qpos",
    ]


def test_export_move_to_cases_supports_robocasa_robodojo_and_robot_filter(
    tmp_path: Path,
) -> None:
    _write_trajectory(
        tmp_path / "run_robocasa" / "trajectories" / "rc_ep",
        task_id="rc_ep",
        arguments={
            "robot_name": "robocasa",
            "task_name": "OpenDrawer",
            "split": "target",
            "seed": 3,
        },
        run_cfg={"recipe_tag": "OpenDrawer_target_s3", "task_desc": {}},
        planners=[
            {
                "planner_id": "P1",
                "tool_calls": [
                    _tool_call(
                        "T1", "move_base", {"forward": 0.1}, raw_data={"ok": True}
                    ),
                    _tool_call(
                        "T2",
                        "move_to",
                        {"xyz": [0.2, 0.1, 0.9], "gripper": "hold"},
                        raw_data={
                            "ok": False,
                            "reached": False,
                            "move_status": "not_reached",
                            "final_dist": 0.041,
                        },
                    ),
                ],
            }
        ],
        actions=[
            _action_row(
                "A1",
                "T1",
                fmt="robocasa.action",
                data=_ndarray([0.0] * 11 + [-1.0]),
                after_obs={
                    "observation_id": "O1",
                    "payload": {
                        "format": "robocasa.observation",
                        "data": {"robot0_eef_pos": _ndarray([0.1, 0.0, 0.85])},
                    },
                },
            )
        ],
    )
    _write_trajectory(
        tmp_path / "run_robodojo" / "trajectories" / "rd_ep",
        task_id="rd_ep",
        arguments={
            "robot_name": "robodojo",
            "task": "put_bottles_into_dustbin",
            "layout": "layout_0",
            "seed": 3,
            "mode": "dev",
            "env_cfg_type": "default",
            "random": False,
        },
        run_cfg={"recipe_tag": "robodojo_bottles_s3", "task_desc": {}},
        planners=[
            {
                "planner_id": "P1",
                "tool_calls": [
                    _tool_call(
                        "T1", "vpp2_act", {"chunks": 1}, raw_data={"completed": True}
                    ),
                    _tool_call(
                        "T2",
                        "move_to",
                        {"arm": "left", "xyz": [0.2, 0.1, 0.8]},
                        raw_data={
                            "reached": False,
                            "move_status": "not_reached",
                            "interrupted": True,
                            "stop_reason": "cancelled",
                        },
                    ),
                    _tool_call(
                        "T3",
                        "move_to",
                        {"arm": "right", "xyz": [0.3, -0.1, 0.85]},
                        raw_data={"reached": False, "move_status": "plan_failed"},
                    ),
                ],
            }
        ],
        actions=[
            _action_row(
                "A1",
                "T1",
                fmt="robodojo.action.joint",
                data={
                    "left_arm": _ndarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "float32"),
                    "left_gripper": [0.5],
                },
                after_obs={
                    "observation_id": "O1",
                    "payload": {
                        "format": "robodojo.observation",
                        "data": {
                            "state": {
                                "right_ee_pose": _ndarray(
                                    [0.25, -0.1, 0.8, 1.0, 0.0, 0.0, 0.0]
                                )
                            }
                        },
                    },
                },
            )
        ],
    )

    with pytest.raises(ValueError, match="Mixed robots"):
        export_move_to_cases(tmp_path, tmp_path / "mixed.json")

    rc_doc = export_move_to_cases(tmp_path, tmp_path / "rc.json", robot="robocasa")
    assert rc_doc["robot"] == "robocasa" and rc_doc["summary"]["bad_cases"] == 1
    assert rc_doc["cases"][0]["expected_before_xyz"] == pytest.approx([0.1, 0.0, 0.85])
    assert rc_doc["cases"][0]["source"]["orig_final_dist_m"] == pytest.approx(0.041)

    rd_doc = export_move_to_cases(tmp_path, tmp_path / "rd.json", robot="robodojo")
    assert rd_doc["robot"] == "robodojo" and rd_doc["summary"]["bad_cases"] == 1
    assert rd_doc["summary"]["ignored_breakdown"] == {"call_cancelled": 1}
    assert rd_doc["cases"][0]["expected_before_xyz"] == pytest.approx([0.25, -0.1, 0.8])
    ep = rd_doc["episodes"]["rd_ep"]
    assert ep["env_config"]["layout"] == "layout_0"
    assert ep["env_config"]["env_cfg_type"] == "default"
    assert ep["env_config"]["random"] is False
    assert ep["actions"] == [
        {
            "format": "robodojo.action.joint",
            "data": {
                "left_arm": pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
                "left_gripper": [0.5],
            },
        }
    ]
