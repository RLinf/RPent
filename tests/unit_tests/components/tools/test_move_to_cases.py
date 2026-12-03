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

from components.tools.flywheel import move_to_cases
from components.tools.flywheel.move_to_cases import export_move_to_cases, main
from components.tools.move_to import MoveToSpec


def _arr(values: list[float], dtype: str = "float64") -> dict[str, Any]:
    return {"$type": "ndarray", "dtype": dtype, "shape": [len(values)], "value": values}


def _obs(fmt: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"observation_id": "O1", "payload": {"format": fmt, "data": data}}


def _call(
    tid: str,
    name: str,
    args: dict[str, Any] | str,
    raw: dict[str, Any] | None = None,
    *,
    status: str = "completed",
) -> dict[str, Any]:
    return {
        "tool_call_id": tid,
        "name": name,
        "status": status,
        "arguments": {"format": "pydantic_ai.tool_args", "data": args},
        "raw_result": (
            None
            if raw is None
            else {"format": "rpent.tool_result", "data": {"data": raw}}
        ),
    }


def _act(
    aid: str,
    tid: str,
    fmt: str,
    data: Any,
    *,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "action_id": aid,
        "tool_call_id": tid,
        "source": "tool_computed",
        "action": {"format": fmt, "data": data, "completeness": "complete"},
        "before_observation": before,
        "after_observation": after,
    }


def _write_traj(
    root: Path,
    task_id: str,
    arguments: dict[str, Any],
    calls: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    *,
    recipe_tag: str = "tag",
    unlinked_calls: list[dict[str, Any]] | None = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    task_doc = {
        "schema_version": 5,
        "task": {
            "task_id": task_id,
            "instruction": "test",
            "status": "completed",
            "config": {
                "format": "rpent.task_config",
                "data": {"arguments": arguments, "run": {"recipe_tag": recipe_tag}},
            },
            "result": {
                "format": "rpent.task_result",
                "data": {"environment_success": False},
            },
        },
    }
    (root / "task.json").write_text(json.dumps(task_doc), encoding="utf-8")
    (root / "planners.jsonl").write_text(
        json.dumps({"planner_id": "P1", "tool_calls": calls}) + "\n", encoding="utf-8"
    )
    if unlinked_calls:
        (root / "unlinked_tool_calls.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in unlinked_calls), encoding="utf-8"
        )
    (root / "actions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in actions), encoding="utf-8"
    )
    (root / "predictions.jsonl").write_text("", encoding="utf-8")


def test_export_move_to_cases_filters_and_samples_libero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def lobs(xyz: list[float]) -> dict[str, Any]:
        return _obs(
            "libero.observation", {"states": _arr([*xyz, 0, 0, 0, 0, 0], "float32")}
        )

    _write_traj(
        tmp_path / "a" / "trajectories" / "ep1",
        "ep1",
        {
            "robot_name": "libero",
            "suite": "libero_goal",
            "task": 1,
            "seed": 4,
            "libero_type": "pro",
            "layout": "foreign_robot_arg",
            "model": "ignored",
        },
        [
            _call("T1", "pi0_pick", "{}", {"success": True}),
            _call(
                "T2",
                "move_to",
                json.dumps({"xyz": [0.1, 0.0, 0.5]}),
                {"reached": True, "move_status": "reached", "final_dist_m": 0.005},
            ),
            _call(
                "T3",
                "move_to",
                json.dumps({"xyz": [0.2, -0.1, 0.5], "max_steps": 80}),
                {"reached": False, "move_status": "not_reached", "final_dist_m": 0.084},
            ),
            _call(
                "T11",
                "move_to",
                json.dumps({"xyz": [0.3, 0.0, 0.5]}),
                {"reached": False, "move_status": "episode_ended", "terminated": True},
            ),
            _call(
                "T12",
                "move_to",
                json.dumps({"xyz": [0.0, 0.0, 0.5]}),
                status="cancelled",
            ),
        ],
        [
            _act(
                "A1",
                "T1",
                "libero.action",
                _arr([0.1] * 7, "float32"),
                after=lobs([0.01, 0.02, 0.45]),
            ),
            _act(
                "A2",
                "T2",
                "libero.action",
                _arr([0.2] * 7, "float32"),
                after=lobs([0.10, 0.00, 0.50]),
            ),
            _act(
                "A3",
                "T3",
                "libero.action",
                _arr([0.3] * 7, "float32"),
                after=lobs([0.12, -0.02, 0.50]),
            ),
            _act(
                "A4",
                "T11",
                "libero.action",
                _arr([0.4] * 7, "float32"),
                after=lobs([0.25, 0.00, 0.50]),
            ),
        ],
        recipe_tag="goal_t1_s4",
        unlinked_calls=[
            _call(
                "T10",
                "move_to",
                json.dumps({"xyz": [0.2, 0.0, 0.5], "target_yaw": 0.5}),
                {"reached": False, "move_status": "degenerate_orientation"},
                status="failed",
            )
        ],
    )
    _write_traj(
        tmp_path / "b" / "trajectories" / "ep2",
        "ep2",
        {"robot_name": "libero", "suite": "libero_object", "task": 0, "seed": 1},
        [
            _call(
                "T1",
                "move_to",
                {"xyz": [0.0, 0.0, 0.3]},
                {"reached": True, "move_status": "reached"},
            )
        ],
        [
            _act(
                "A1",
                "T1",
                "libero.action",
                _arr([0.0] * 7, "float32"),
                before=lobs([0.0, 0.0, 0.26]),
            )
        ],
        recipe_tag="obj_t0_s1",
    )

    out = tmp_path / "out" / "libero_cases.json"
    rc = main(
        [
            "--input-root",
            str(tmp_path / "a"),
            "--input-root",
            str(tmp_path / "b"),
            "--output",
            str(out),
            "--good-sample",
            "1",
            "--seed",
            "7",
        ]
    )
    assert rc == 0 and json.loads(capsys.readouterr().out)["robot"] == "libero"

    doc = json.loads(out.read_text(encoding="utf-8"))
    summary = doc["summary"]
    assert summary["bad_cases"] == 2 and summary["regression_pass"] == 1
    assert summary["bad_breakdown"] == {"degenerate_orientation": 1, "not_reached": 1}
    assert summary["ignored_breakdown"] == {"call_cancelled": 1, "episode_ended": 1}

    by_id = {case["case_id"]: case for case in doc["cases"]}
    assert by_id["goal_t1_s4__T3"]["prefix_len"] == 2
    assert by_id["goal_t1_s4__T3"]["expected_before_xyz"] == pytest.approx(
        [0.1, 0.0, 0.5]
    )
    assert by_id["obj_t0_s1__T1"]["prefix_len"] == 0
    assert by_id["obj_t0_s1__T1"]["expected_before_xyz"] == pytest.approx(
        [0.0, 0.0, 0.26]
    )
    assert by_id["goal_t1_s4__T10"]["prefix_len"] == 3
    assert len(doc["episodes"]["ep1"]["actions"]) == 3
    assert doc["episodes"]["ep1"]["env_config"] == {
        "libero_type": "pro",
        "robot_name": "libero",
        "seed": 4,
        "suite": "libero_goal",
        "task": 1,
    }

    # Exported replay bundle round-trips directly into load_replay_bundle and MoveToEvaluator.
    import numpy as np
    from scipy.spatial.transform import Rotation

    from components.tools.move_to.eval import MoveToEvaluator, load_replay_bundle
    from robots.libero.tool_spec import LIBERO_MOVE_TO_SPEC, replay_libero_actions

    class _RoundTripEnv:
        def __init__(self) -> None:
            self.terminated = self.truncated = False
            self.reset()

        def reset(self) -> None:
            self.xyz = np.array([0.0, 0.0, 0.4], dtype=np.float64)
            self.yaw = 0.0
            self.last_obs = {"states": np.concatenate((self.xyz, np.zeros(5)))}

        def raw_obs(self) -> dict[str, np.ndarray]:
            rot = Rotation.from_euler("z", self.yaw) * Rotation.from_euler("x", np.pi)
            return {"robot0_eef_quat": rot.as_quat()}

        def step(self, action: np.ndarray) -> None:
            self.xyz += np.asarray(action[:3], dtype=np.float64) * 0.05
            self.yaw += float(action[5]) * 0.1
            self.last_obs = {"states": np.concatenate((self.xyz, np.zeros(5)))}

        def chunk_step(
            self, actions: np.ndarray, *, return_all_frames: bool = False
        ) -> None:
            assert return_all_frames is False
            for row in actions:
                self.step(row)

    bundle = load_replay_bundle(out)

    def _switch(_ep_id: str):
        env = _RoundTripEnv()
        return (
            lambda: LIBERO_MOVE_TO_SPEC.bind_adapter(env=env),
            env.reset,
            lambda actions: replay_libero_actions(env, actions),
        )

    report = MoveToEvaluator(
        spec=LIBERO_MOVE_TO_SPEC, switch_episode_fn=_switch, robot_name="libero"
    ).evaluate(bundle.cases)
    assert report.total == 3 and report.succeeded == 3


def test_export_move_to_cases_robotwin_zero_step_and_post_reset(tmp_path: Path) -> None:
    def rtobs(right_xyz: list[float]) -> dict[str, Any]:
        return _obs(
            "robotwin.observation",
            {
                "robot_state": {
                    "left_eef_pose": _arr([-0.3, -0.3, 0.9, 1, 0, 0, 0]),
                    "right_eef_pose": _arr([*right_xyz, 1, 0, 0, 0]),
                }
            },
        )

    _write_traj(
        tmp_path / "ep" / "trajectories" / "rt_ep",
        "rt_ep",
        {
            "robot_name": "robotwin",
            "task_name": "move_stapler",
            "task_config": "demo",
            "seed": 7,
        },
        [
            _call("T1", "lingbot_act", {}, {"completed": True}),
            _call("T2", "reset", {}, {"success": True}),
            _call("T3", "lingbot_act", {}, {"completed": True}),
            _call("T4", "set_gripper", {"arm": "right"}, {"success": True}),
            _call(
                "T5",
                "move_to",
                {"arm": "right", "xyz": [0.13, 0.19, 0.99]},
                {"reached": False, "move_status": "plan_failed"},
            ),
            _call(
                "T6",
                "move_to",
                {"arm": "right", "xyz": [0.10, -0.15, 0.87]},
                {"reached": False, "move_status": "not_reached"},
            ),
        ],
        [
            _act("A1", "T1", "robotwin.action.ee", _arr([0.0] * 16)),
            _act(
                "A2",
                "T3",
                "robotwin.action.ee",
                _arr([1.0] * 16),
                after=rtobs([0.25, -0.20, 0.92]),
            ),
            _act(
                "A3",
                "T4",
                "robotwin.action.qpos",
                _arr([2.0] * 14),
                after=rtobs([0.26, -0.19, 0.91]),
            ),
            _act(
                "A4",
                "T6",
                "robotwin.action.qpos",
                _arr([3.0] * 14),
                after=rtobs([0.11, -0.15, 0.87]),
            ),
        ],
    )

    doc = export_move_to_cases(tmp_path, tmp_path / "rt.json")
    assert doc["summary"]["bad_breakdown"] == {"not_reached": 1, "plan_failed": 1}
    by_call = {case["source"]["tool_call_id"]: case for case in doc["cases"]}
    assert by_call["T5"]["prefix_start"] == 1 and by_call["T5"]["prefix_len"] == 2
    assert by_call["T5"]["expected_before_xyz"] == pytest.approx([0.26, -0.19, 0.91])
    assert by_call["T6"]["prefix_start"] == 1 and by_call["T6"]["prefix_len"] == 2


def test_export_move_to_cases_multi_robot_and_declarative_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # RoboCasa: uses world-frame robot0_eef_pos and never falls back to base-relative pos.
    _write_traj(
        tmp_path / "rc" / "trajectories" / "rc_ep",
        "rc_ep",
        {
            "robot_name": "robocasa",
            "task_name": "OpenDrawer",
            "split": "target",
            "seed": 3,
        },
        [
            _call("T1", "move_base", {}, {"ok": True}),
            _call(
                "T2",
                "move_to",
                {"xyz": [0.2, 0.1, 0.9], "gripper": "hold"},
                {
                    "ok": False,
                    "reached": False,
                    "move_status": "not_reached",
                    "final_dist": 0.041,
                },
            ),
            _call("T3", "move_base", {}, {"ok": True}),
            _call(
                "T4",
                "move_to",
                {"xyz": [0.25, 0.1, 0.9]},
                {"ok": False, "reached": False, "move_status": "not_reached"},
            ),
        ],
        [
            _act(
                "A1",
                "T1",
                "robocasa.action",
                _arr([0.0] * 11 + [-1.0]),
                after=_obs(
                    "robocasa.observation", {"robot0_eef_pos": _arr([0.1, 0.0, 0.85])}
                ),
            ),
            _act(
                "A2",
                "T3",
                "robocasa.action",
                _arr([0.0] * 11 + [-1.0]),
                after=_obs(
                    "robocasa.observation",
                    {"robot0_base_to_eef_pos": _arr([0.5, 0.4, 0.3])},
                ),
            ),
        ],
    )
    _write_traj(
        tmp_path / "rd" / "trajectories" / "rd_ep",
        "rd_ep",
        {"robot_name": "robodojo", "task": "bottles", "layout": "layout_0", "seed": 3},
        [
            _call("T1", "vpp2_act", {}, {"completed": True}),
            _call(
                "T2",
                "move_to",
                {"arm": "left", "xyz": [0.2, 0.1, 0.8]},
                {
                    "reached": False,
                    "move_status": "not_reached",
                    "interrupted": True,
                    "stop_reason": "cancelled",
                },
            ),
            _call(
                "T3",
                "move_to",
                {"arm": "right", "xyz": [0.3, -0.1, 0.85]},
                {"reached": False, "move_status": "plan_failed"},
            ),
        ],
        [
            _act(
                "A1",
                "T1",
                "robodojo.action.joint",
                {
                    "left_arm": _arr([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "float32"),
                    "left_gripper": [0.5],
                },
                after=_obs(
                    "robodojo.observation",
                    {"state": {"right_ee_pose": _arr([0.25, -0.1, 0.8, 1, 0, 0, 0])}},
                ),
            )
        ],
    )

    with pytest.raises(ValueError, match="Mixed robots"):
        export_move_to_cases(tmp_path, tmp_path / "mixed.json")

    rc_doc = export_move_to_cases(tmp_path, tmp_path / "rc.json", robot="robocasa")
    rc_by_call = {c["source"]["tool_call_id"]: c for c in rc_doc["cases"]}
    assert rc_by_call["T2"]["expected_before_xyz"] == pytest.approx([0.1, 0.0, 0.85])
    assert rc_by_call["T2"]["source"]["orig_final_dist_m"] == pytest.approx(0.041)
    assert rc_by_call["T4"]["expected_before_xyz"] is None

    rd_doc = export_move_to_cases(tmp_path, tmp_path / "rd.json", robot="robodojo")
    assert rd_doc["summary"]["ignored_breakdown"] == {"call_cancelled": 1}
    assert rd_doc["cases"][0]["expected_before_xyz"] == pytest.approx([0.25, -0.1, 0.8])
    assert rd_doc["episodes"]["rd_ep"]["actions"] == [
        {
            "format": "robodojo.action.joint",
            "data": {
                "left_arm": pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
                "left_gripper": [0.5],
            },
        }
    ]

    # Custom robot specs drive scene_arg_keys and obs_eef_xyz_path declaratively.
    custom_spec = MoveToSpec(
        mode="planned",
        arms=("primary", "secondary"),
        scene_arg_keys=("arena",),
        obs_eef_xyz_path=("nested", "{arm}_pose"),
    )
    monkeypatch.setattr(
        move_to_cases,
        "get_tool_specs",
        lambda name: {"move_to": custom_spec} if name == "custom_bot" else {},
    )
    _write_traj(
        tmp_path / "custom" / "trajectories" / "c1",
        "c1",
        {"robot_name": "custom_bot", "arena": "lab_a", "suite": "unrelated"},
        [
            _call("T1", "pre", {}, {"ok": True}),
            _call(
                "T2",
                "move_to",
                {"arm": "secondary", "xyz": [0.3, 0.2, 0.7]},
                {"reached": False, "move_status": "plan_failed"},
            ),
            # Missing tool_call_id is ignored cleanly instead of raising KeyError.
            {
                "name": "move_to",
                "status": "completed",
                "arguments": {"data": {"xyz": [0.1, 0.1, 0.5]}},
                "raw_result": {
                    "data": {"data": {"reached": False, "move_status": "not_reached"}}
                },
            },
        ],
        [
            _act(
                "A1",
                "T1",
                "custom.action",
                _arr([0.0] * 7),
                after=_obs(
                    "custom.observation",
                    {
                        "nested": {
                            "secondary_pose": _arr([0.11, 0.22, 0.33, 1, 0, 0, 0])
                        }
                    },
                ),
            )
        ],
    )
    custom_doc = export_move_to_cases(tmp_path / "custom", tmp_path / "custom.json")
    assert custom_doc["episodes"]["c1"]["env_config"] == {
        "arena": "lab_a",
        "robot_name": "custom_bot",
    }
    assert custom_doc["cases"][0]["expected_before_xyz"] == pytest.approx(
        [0.11, 0.22, 0.33]
    )
    assert custom_doc["summary"]["ignored_breakdown"] == {"missing_tool_call_id": 1}

    # A post-execution failure (e.g. get_env_state error) after move_status="reached"
    # must record "call_failed", never "reached", in bad_breakdown.
    assert move_to_cases.classify_move_to_call(
        _call(
            "T9",
            "move_to",
            {"xyz": [0.1, 0.2, 0.3]},
            {"reached": True, "move_status": "reached"},
            status="failed",
        )
    ) == ("bad_case", "call_failed")
    assert move_to_cases.classify_move_to_call(
        _call(
            "T10",
            "move_to",
            {"xyz": [0.1, 0.2, 0.3]},
            {
                "reached": False,
                "move_status": "degenerate_orientation",
                "error": "singular",
            },
            status="failed",
        )
    ) == ("bad_case", "degenerate_orientation")

    # Duplicate task_id across distinct directories is rejected explicitly.
    _write_traj(
        tmp_path / "custom" / "trajectories" / "c1_copy",
        "c1",
        {"robot_name": "custom_bot", "arena": "lab_a"},
        [],
        [],
    )
    with pytest.raises(ValueError, match="Duplicate task_id 'c1'"):
        export_move_to_cases(tmp_path / "custom", tmp_path / "custom_dup.json")
