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

"""Offline CPU contracts for tool evaluation base class and ``move_to`` evaluator."""

from __future__ import annotations

import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.evaluation import CaseResult, EvalCase, ToolEvaluator
from components.tools.move_to.eval import (
    MoveToEvaluator,
    default_move_to_cases,
    load_cases_json,
)
from rpent.robots import get_tool_specs


@dataclass(frozen=True)
class _DummyCase(EvalCase):
    value: float
    crash: bool = False


class _DummyEvaluator(ToolEvaluator[_DummyCase, float]):
    tool_name = "dummy"

    def __init__(self) -> None:
        self.teardowns: list[str] = []

    def teardown_case(self, case: _DummyCase) -> None:
        self.teardowns.append(case.case_id)

    def run_case(self, case: _DummyCase) -> float:
        if case.crash:
            raise RuntimeError("boom")
        return case.value

    def judge_case(self, case: _DummyCase, output: float) -> CaseResult:
        ok = output <= 0.1
        return CaseResult(
            case_id=case.case_id,
            success=ok,
            failure_reason=None if ok else "too_large",
            metrics={"error": output, "flag": True, "missing": None},
        )


def test_tool_evaluator_aggregates_metrics_tags_exceptions_and_saves(
    tmp_path: Path,
) -> None:
    evaluator = _DummyEvaluator()
    out = tmp_path / "reports" / "dummy.json"
    report = evaluator.evaluate(
        [
            _DummyCase("ok_1", 0.02, tags={"bucket": "a"}),
            _DummyCase("ok_2", 0.08, tags={"bucket": "a"}),
            _DummyCase("fail_1", 0.25, tags={"bucket": "b"}),
            _DummyCase("boom", 0.0, crash=True, tags={"bucket": "b"}),
        ],
        output_path=out,
    )

    assert report.total == 4
    assert report.succeeded == 2
    assert report.failed == 2
    assert report.success_rate == pytest.approx(0.5)
    assert report.failure_breakdown == {"exception:RuntimeError": 1, "too_large": 1}
    assert set(report.metrics_summary) == {"error"}
    assert report.metrics_summary["error"]["count"] == 3
    assert report.metrics_summary["error"]["max"] == pytest.approx(0.25)
    assert report.by_tag["bucket"]["a"]["success_rate"] == pytest.approx(1.0)
    assert report.by_tag["bucket"]["b"]["success_rate"] == pytest.approx(0.0)
    assert evaluator.teardowns == ["ok_1", "ok_2", "fail_1", "boom"]
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["tool_name"] == "dummy" and len(saved["cases"]) == 4


class _TtyStringIO(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_tool_evaluator_progress_renders_tty_and_non_tty_on_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [_DummyCase("ok_1", 0.02), _DummyCase("fail_1", 0.25)]

    log_buf = io.StringIO()
    monkeypatch.setattr(sys, "stderr", log_buf)
    _DummyEvaluator().evaluate(cases, progress=True)
    log_out = log_buf.getvalue()
    assert "[dummy] running 2 cases\n" in log_out
    assert "[dummy] [1/2] ok_1 PASS" in log_out
    assert "success=1/1" in log_out
    assert "[dummy] [2/2] fail_1 FAIL:too_large" in log_out
    assert "success=1/2" in log_out
    assert "\r" not in log_out

    tty_buf = _TtyStringIO()
    monkeypatch.setattr(sys, "stderr", tty_buf)
    _DummyEvaluator().evaluate(cases, progress=True)
    tty_out = tty_buf.getvalue()
    assert "\r[dummy] [" in tty_out
    assert "running: ok_1" in tty_out
    assert "FAIL fail_1 (too_large," in tty_out
    assert "success=1 fail=1" in tty_out
    assert "2/2 (100%)" in tty_out
    assert tty_out.endswith("\n")


class _FakeLiberoEnv:
    def __init__(self) -> None:
        self.resets = 0
        self.terminated = False
        self.truncated = False
        self.reset()

    def reset(self) -> None:
        self.resets += 1
        self.xyz = np.array([0.0, 0.0, 0.5], dtype=np.float64)
        self.yaw = 0.2
        self.last_obs = {"states": np.concatenate((self.xyz, np.zeros(5)))}

    def raw_obs(self) -> dict[str, np.ndarray]:
        rot = Rotation.from_euler("z", self.yaw) * Rotation.from_euler("x", np.pi)
        return {"robot0_eef_quat": rot.as_quat()}

    def step(self, action: np.ndarray):
        self.xyz += action[:3] * 0.05
        self.yaw += float(action[5]) * 0.1
        self.last_obs = {"states": np.concatenate((self.xyz, np.zeros(5)))}
        return self.last_obs, 0.0, False, False, {}


class _FakeRoboTwinEnv:
    def __init__(self, *, max_radius: float = 0.5) -> None:
        self.max_radius = max_radius
        self.resets = 0
        self.terminated = False
        self.truncated = False
        self._last_target: tuple[str, np.ndarray] | None = None
        self.reset()

    def reset(self) -> None:
        self.resets += 1
        # Gripper-down initial orientation (180 deg around X) to verify relative Z rotation.
        self.state = {
            "left_eef_pose": [0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0],
            "right_eef_pose": [0.1, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0],
            "qpos_target14": np.zeros(14, dtype=np.float64),
        }
        self.last_info = {
            "episode_status": {"take_action_cnt": 0, "step_lim": 200},
            "robot_state": self.state,
        }

    def plan_arm_path(self, arm: str, target: np.ndarray) -> dict[str, object]:
        arr = np.asarray(target, dtype=np.float64)
        self._last_target = (arm, arr)
        if float(np.linalg.norm(arr[:3] - np.array([0.0, 0.0, 0.5]))) > self.max_radius:
            return {"status": "Failed", "position": None, "reason": "unreachable"}
        return {"status": "Success", "position": np.zeros((5, 6), dtype=np.float64)}

    def step(self, action: np.ndarray, *, action_type: str):
        assert action_type == "qpos"
        self.state["qpos_target14"] = np.asarray(action, dtype=np.float64).copy()
        assert self._last_target is not None
        arm, target = self._last_target
        self.state[f"{arm}_eef_pose"] = target.tolist()
        return {}, 0.0, False, False, {**self.last_info, "executed_actions": 1}


def test_move_to_evaluator_on_libero_and_robotwin_specs(tmp_path: Path) -> None:
    libero_spec = get_tool_specs("libero")["move_to"]
    libero_env = _FakeLiberoEnv()
    libero_cases = default_move_to_cases(libero_spec, include_unreachable=True)
    libero_report = MoveToEvaluator(
        spec=libero_spec,
        adapter=libero_spec.bind_adapter(env=libero_env),
        reset_fn=libero_env.reset,
        robot_name="libero",
    ).evaluate(libero_cases)
    assert libero_report.total == len(libero_cases)
    assert libero_report.success_rate == pytest.approx(1.0)
    assert libero_env.resets == len(libero_cases) + 1
    assert libero_report.by_tag["kind"]["unreachable"]["success_rate"] == pytest.approx(
        1.0
    )

    robotwin_spec = get_tool_specs("robotwin")["move_to"]
    robotwin_env = _FakeRoboTwinEnv()
    rt_default_cases = [
        case
        for case in default_move_to_cases(robotwin_spec)
        if case.case_id == "left_yaw_pos"
    ]
    rt_pose_report = MoveToEvaluator(
        spec=robotwin_spec,
        adapter=robotwin_spec.bind_adapter(env=robotwin_env),
        reset_fn=robotwin_env.reset,
        robot_name="robotwin",
    ).evaluate(rt_default_cases)
    assert rt_pose_report.success_rate == pytest.approx(1.0)
    from components.tools.move_to.orientation import quat_angle_rad

    assert quat_angle_rad(
        [0.0, 1.0, 0.0, 0.0], robotwin_env.state["left_eef_pose"][3:]
    ) == pytest.approx(0.4, abs=1e-9)

    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps(
            [
                {
                    "case_id": "left_ok",
                    "xyz": [0.05, 0.0, 0.0],
                    "arm": "left",
                    "tags": {"kind": "reachable"},
                },
                {
                    "case_id": "right_fail_plan",
                    "xyz": [5.0, 5.0, 5.0],
                    "relative": False,
                    "arm": "right",
                    "expect_reached": True,
                    "tags": {"kind": "reachable"},
                },
                {
                    "case_id": "right_neg_reject",
                    "xyz": [5.0, 5.0, 5.0],
                    "relative": False,
                    "arm": "right",
                    "expect_reached": False,
                    "tags": {"kind": "unreachable"},
                },
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_cases_json(cases_file)
    rt_report = MoveToEvaluator(
        spec=robotwin_spec,
        adapter=robotwin_spec.bind_adapter(env=robotwin_env),
        reset_fn=robotwin_env.reset,
        robot_name="robotwin",
    ).evaluate(loaded, output_path=tmp_path / "rt_report.json")
    assert rt_report.total == 3 and rt_report.succeeded == 2
    assert rt_report.failure_breakdown == {"plan_failed": 1}
    assert rt_report.metadata["robot"] == "robotwin"
    assert (tmp_path / "rt_report.json").is_file()
