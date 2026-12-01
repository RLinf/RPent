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

import argparse
import io
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.evaluation import CaseResult, EvalCase, ToolEvaluator
from components.tools.move_to.eval import (
    MoveToEvaluator,
    _overlay_env_config,
    default_move_to_cases,
    load_cases_json,
    load_replay_bundle,
)
from components.tools.move_to.eval import (
    main as eval_main,
)
from robots.libero.tool_spec import replay_libero_actions
from robots.robotwin.tool_spec import replay_robotwin_actions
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


def test_replay_libero_actions_batches_stops_early_and_validates() -> None:
    class _ChunkLiberoEnv:
        def __init__(self, stop_after_chunks: int | None = None) -> None:
            self.terminated = False
            self.truncated = False
            self.stop_after_chunks = stop_after_chunks
            self.batches: list[tuple[tuple[int, ...], bool]] = []

        def chunk_step(self, actions: np.ndarray, *, return_all_frames: bool = False):
            self.batches.append((actions.shape, return_all_frames))
            if (
                self.stop_after_chunks is not None
                and len(self.batches) >= self.stop_after_chunks
            ):
                self.terminated = True

    env = _ChunkLiberoEnv()
    replay_libero_actions(env, [])
    assert env.batches == []

    actions = [{"format": "libero.action", "data": [0.0] * 7} for _ in range(70)]
    replay_libero_actions(env, actions)
    assert env.batches == [((64, 7), False), ((6, 7), False)]

    stopping_env = _ChunkLiberoEnv(stop_after_chunks=1)
    replay_libero_actions(stopping_env, actions)
    assert stopping_env.batches == [((64, 7), False)]

    with pytest.raises(ValueError, match="expected 'libero.action'"):
        replay_libero_actions(
            env, [{"format": "robotwin.action.ee", "data": [0.0] * 16}]
        )


def test_replay_robotwin_actions_groups_action_types_and_validates() -> None:
    class _ChunkRoboTwinEnv:
        def __init__(self, stop_after_chunks: int | None = None) -> None:
            self.terminated = False
            self.truncated = False
            self.stop_after_chunks = stop_after_chunks
            self.calls: list[tuple[str, tuple[int, ...], bool]] = []

        def chunk_step(
            self,
            actions: np.ndarray,
            *,
            action_type: str = "qpos",
            return_all_frames: bool = False,
        ):
            self.calls.append((action_type, actions.shape, return_all_frames))
            if (
                self.stop_after_chunks is not None
                and len(self.calls) >= self.stop_after_chunks
            ):
                self.truncated = True

    env = _ChunkRoboTwinEnv()
    replay_robotwin_actions(env, [])
    assert env.calls == []

    actions = [
        *[{"format": "robotwin.action.ee", "data": [0.0] * 16} for _ in range(66)],
        *[{"format": "robotwin.action.qpos", "data": [0.0] * 14} for _ in range(3)],
        {"format": "robotwin.action.ee", "data": [0.0] * 16},
    ]
    replay_robotwin_actions(env, actions)
    assert env.calls == [
        ("ee", (64, 16), False),
        ("ee", (2, 16), False),
        ("qpos", (3, 14), False),
        ("ee", (1, 16), False),
    ]

    stopping_env = _ChunkRoboTwinEnv(stop_after_chunks=2)
    replay_robotwin_actions(stopping_env, actions)
    assert len(stopping_env.calls) == 2

    with pytest.raises(ValueError, match="expected 'robotwin.action.\\*'"):
        replay_robotwin_actions(env, [{"format": "libero.action", "data": [0.0] * 7}])


def test_load_replay_bundle_and_evaluator_episode_switch_and_prefix_replay(
    tmp_path: Path,
) -> None:
    bundle_path = tmp_path / "libero_bundle.json"
    bundle_doc = {
        "schema_version": 1,
        "tool_name": "move_to",
        "robot": "libero",
        "episodes": {
            "ep_1": {
                "recipe_tag": "obj_t0_s0",
                "env_config": {
                    "suite": "libero_object_task",
                    "task": 0,
                    "seed": 0,
                    "env_cuda_device": 3,
                    "env_endpoint": "http://127.0.0.1:9999",
                    "robot_name": "libero",
                },
                "actions": [
                    {
                        "format": "libero.action",
                        "data": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
                    },
                    {
                        "format": "libero.action",
                        "data": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0],
                    },
                ],
            },
            "ep_2": {
                "recipe_tag": "obj_t1_s0",
                "env_config": {"suite": "libero_object_task", "task": 1, "seed": 0},
                "actions": [
                    {
                        "format": "libero.action",
                        "data": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
                    },
                ],
            },
        },
        "cases": [
            {
                "case_id": "ep1_c1",
                "episode_id": "ep_1",
                "prefix_start": 0,
                "prefix_len": 1,
                "tool_args": {
                    "xyz": [0.1, 0.0, 0.5],
                    "tol": 0.015,
                    "max_steps": 40,
                    "gripper": 1.0,
                },
                "expected_before_xyz": [0.05, 0.0, 0.5],
                "source": {"tool_call_id": "tc_1", "orig_status": "not_reached"},
                "tags": {"bucket": "bad_case", "orig_status": "not_reached"},
            },
            {
                "case_id": "ep1_c2_tight_budget",
                "episode_id": "ep_1",
                "prefix_start": 0,
                "prefix_len": 2,
                "tool_args": {"xyz": [0.5, 0.05, 0.5], "max_steps": 2},
                "expected_before_xyz": [0.05, 0.05, 0.5],
                "source": {"tool_call_id": "tc_2", "orig_status": "not_reached"},
                "tags": {"bucket": "bad_case", "orig_status": "not_reached"},
            },
            {
                "case_id": "ep2_c1_good",
                "episode_id": "ep_2",
                "prefix_start": 0,
                "prefix_len": 1,
                "tool_args": {"xyz": [0.0, 0.0, 0.6]},
                "expected_before_xyz": [0.0, 0.0, 0.55],
                "source": {"tool_call_id": "tc_3", "orig_status": "reached"},
                "tags": {"bucket": "regression_pass", "orig_status": "reached"},
            },
        ],
    }
    bundle_path.write_text(json.dumps(bundle_doc), encoding="utf-8")

    bundle = load_replay_bundle(bundle_path)
    assert bundle.robot == "libero"
    assert len(bundle.cases) == 3
    assert bundle.cases[0].pos_tol_m == pytest.approx(0.015)
    assert bundle.cases[0].max_steps == 40
    assert bundle.cases[0].gripper == pytest.approx(1.0)
    assert len(bundle.cases[0].prefix_actions) == 1
    assert len(bundle.cases[1].prefix_actions) == 2

    # Overlay keeps scene args while dropping host/hardware fields.
    base_ns = argparse.Namespace(
        suite=None,
        task=None,
        seed=99,
        env_cuda_device=1,
        env_endpoint=None,
        robot="libero",
    )
    overlaid = _overlay_env_config(base_ns, bundle.episodes["ep_1"]["env_config"])
    assert overlaid.suite == "libero_object_task"
    assert overlaid.task == 0 and overlaid.seed == 0
    assert overlaid.env_cuda_device == 1
    assert overlaid.env_endpoint is None
    assert not hasattr(overlaid, "robot_name")

    class _ReplayableLiberoEnv(_FakeLiberoEnv):
        def chunk_step(self, actions: np.ndarray, *, return_all_frames: bool = False):
            assert return_all_frames is False
            for row in actions:
                self.step(row)

    libero_spec = get_tool_specs("libero")["move_to"]
    switched: list[str] = []

    def _switch(ep_id: str):
        switched.append(ep_id)
        env = _ReplayableLiberoEnv()
        return (
            libero_spec.bind_adapter(env=env),
            env.reset,
            lambda actions: replay_libero_actions(env, actions),
        )

    report = MoveToEvaluator(
        spec=libero_spec,
        switch_episode_fn=_switch,
        robot_name="libero",
    ).evaluate(bundle.cases)

    assert switched == ["ep_1", "ep_2"]
    assert report.total == 3 and report.succeeded == 2 and report.failed == 1
    assert report.failure_breakdown == {"not_reached": 1}
    assert report.metrics_summary["replay_before_error_m"]["max"] == pytest.approx(
        0.0, abs=1e-6
    )
    assert report.by_tag["bucket"]["bad_case"]["succeeded"] == 1
    assert report.by_tag["bucket"]["bad_case"]["total"] == 2
    assert report.by_tag["bucket"]["regression_pass"]["success_rate"] == pytest.approx(
        1.0
    )
    assert report.cases[0].details["source"]["tool_call_id"] == "tc_1"
    assert report.cases[0].details["replay_before_error_m"] == pytest.approx(
        0.0, abs=1e-6
    )

    # Also verify planned-mode (RoboTwin) replay bundle maps arm, quat, and substeps.
    rt_bundle_path = tmp_path / "robotwin_bundle.json"
    rt_bundle_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "move_to",
                "robot": "robotwin",
                "episodes": {
                    "rt_ep": {
                        "recipe_tag": "rt_t0",
                        "env_config": {"task_name": "adjust_bottle", "seed": 100},
                        "actions": [
                            {"format": "robotwin.action.qpos", "data": [0.0] * 14}
                        ],
                    }
                },
                "cases": [
                    {
                        "case_id": "rt_c1",
                        "episode_id": "rt_ep",
                        "prefix_start": 0,
                        "prefix_len": 1,
                        "tool_args": {
                            "arm": "right",
                            "xyz": [0.15, 0.0, 0.5],
                            "quat": [0.0, 1.0, 0.0, 0.0],
                            "substeps": 10,
                        },
                        "expected_before_xyz": [0.1, 0.0, 0.5],
                        "tags": {"bucket": "bad_case", "arm": "right"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rt_bundle = load_replay_bundle(rt_bundle_path)
    assert rt_bundle.cases[0].arm == "right"
    assert rt_bundle.cases[0].quat_wxyz == (0.0, 1.0, 0.0, 0.0)
    assert rt_bundle.cases[0].substeps == 10

    class _ReplayableRoboTwinEnv(_FakeRoboTwinEnv):
        def chunk_step(
            self,
            actions: np.ndarray,
            *,
            action_type: str = "qpos",
            return_all_frames: bool = False,
        ):
            assert action_type == "qpos" and return_all_frames is False
            self.replayed = len(actions)

    rt_env = _ReplayableRoboTwinEnv()
    rt_spec = get_tool_specs("robotwin")["move_to"]
    rt_report = MoveToEvaluator(
        spec=rt_spec,
        adapter=rt_spec.bind_adapter(env=rt_env),
        reset_fn=rt_env.reset,
        replay_fn=lambda actions: replay_robotwin_actions(rt_env, actions),
        robot_name="robotwin",
    ).evaluate(rt_bundle.cases)
    assert rt_env.replayed == 1
    assert rt_report.total == 1 and rt_report.succeeded == 1
    assert rt_report.cases[0].metrics["replay_before_error_m"] == pytest.approx(
        0.0, abs=1e-9
    )


def test_load_replay_bundle_rejects_invalid_documents(tmp_path: Path) -> None:
    bad_tool = tmp_path / "bad_tool.json"
    bad_tool.write_text(
        json.dumps(
            {"tool_name": "other", "robot": "libero", "episodes": {}, "cases": []}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tool_name"):
        load_replay_bundle(bad_tool)

    bad_slice = tmp_path / "bad_slice.json"
    bad_slice.write_text(
        json.dumps(
            {
                "tool_name": "move_to",
                "robot": "libero",
                "episodes": {"ep_1": {"actions": []}},
                "cases": [
                    {
                        "case_id": "c1",
                        "episode_id": "ep_1",
                        "prefix_start": 0,
                        "prefix_len": 2,
                        "tool_args": {"xyz": [0.0, 0.0, 0.5]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out of bounds"):
        load_replay_bundle(bad_slice)


def test_eval_cli_replay_bundle_infers_robot_and_manages_daemons(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "move_to",
                "robot": "libero",
                "episodes": {
                    "ep_a": {
                        "recipe_tag": "task_a",
                        "env_config": {"suite": "libero_spatial", "task": 0, "seed": 0},
                        "actions": [],
                    },
                    "ep_b": {
                        "recipe_tag": "task_b",
                        "env_config": {"suite": "libero_spatial", "task": 1, "seed": 2},
                        "actions": [],
                    },
                },
                "cases": [
                    {
                        "case_id": "a1",
                        "episode_id": "ep_a",
                        "prefix_start": 0,
                        "prefix_len": 0,
                        "tool_args": {"xyz": [0.05, 0.0, 0.5]},
                        "tags": {"bucket": "bad_case"},
                    },
                    {
                        "case_id": "b1",
                        "episode_id": "ep_b",
                        "prefix_start": 0,
                        "prefix_len": 0,
                        "tool_args": {"xyz": [0.0, 0.05, 0.5]},
                        "tags": {"bucket": "regression_pass"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    events: list[str] = []

    class _FakeDaemon:
        def __init__(self, label: str) -> None:
            self.label = label

        def stop(self) -> None:
            events.append(f"stop:{self.label}")

    from rpent.robots import get_robot_spec

    real_spec = get_robot_spec("libero")

    def _fake_init_runtime(args, log_dir, sink, components):
        assert components == {"env"}
        label = f"{args.suite}:t{args.task}:s{args.seed}:gpu{args.env_cuda_device}"
        events.append(f"start:{label}")
        return [_FakeDaemon(label)], {"env": _FakeLiberoEnv()}

    fake_spec = replace(real_spec, init_runtime=_fake_init_runtime)
    monkeypatch.setattr("rpent.robots.get_robot_spec", lambda name: fake_spec)

    out_path = tmp_path / "report.json"
    exit_code = eval_main(
        [
            "--cases",
            str(bundle_path),
            "--env-cuda-device",
            "1",
            "--output",
            str(out_path),
            "--no-progress",
        ]
    )
    assert exit_code == 0
    assert events == [
        "start:libero_spatial:t0:s0:gpu1",
        "stop:libero_spatial:t0:s0:gpu1",
        "start:libero_spatial:t1:s2:gpu1",
        "stop:libero_spatial:t1:s2:gpu1",
    ]
    summary = json.loads(capsys.readouterr().out)
    assert summary["robot"] == "libero"
    assert summary["total"] == 2 and summary["succeeded"] == 2
    assert out_path.is_file()

    with pytest.raises(ValueError, match="does not match replay bundle robot"):
        eval_main(["--robot", "robotwin", "--cases", str(bundle_path)])
