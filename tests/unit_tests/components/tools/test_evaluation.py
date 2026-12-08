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

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.move_to import ExecutionFeedback, PlanResult, Pose
from components.tools.move_to.eval_spec import (
    MoveToEvalCase,
    MoveToEvaluator,
    get_eval_spec,
)
from components.tools.move_to.orientation import (
    rotate_quat_z_wxyz,
    yaw_from_quat_wxyz,
)
from robots.libero.robot_spec import replay_libero_actions
from rpent.evaluation.runner import ToolEvalRunner, load_replay_bundle
from rpent.evaluation.tool import (
    CaseResult,
    EpisodeRuntime,
    EvalCase,
    ToolEvalSpec,
    ToolEvaluator,
)
from rpent.robots import get_robot_spec


def _write_bundle(
    path: Path,
    *,
    robot: str = "libero",
    episodes: dict[str, dict[str, Any]],
    cases: list[dict[str, Any]],
) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "move_to",
                "robot": robot,
                "episodes": episodes,
                "cases": cases,
            }
        ),
        encoding="utf-8",
    )
    return path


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
    cases = [
        _DummyCase("ok_1", 0.02, tags={"bucket": "a"}),
        _DummyCase("fail_1", 0.25, tags={"bucket": "b"}),
        _DummyCase("boom", 0.0, crash=True, tags={"bucket": "b"}),
    ]
    report = evaluator.evaluate(cases, output_path=out)

    assert report.total == 3 and report.succeeded == 1 and report.failed == 2
    assert report.failure_breakdown == {"exception:RuntimeError": 1, "too_large": 1}
    assert set(report.metrics_summary) == {"error"}
    assert report.by_tag["bucket"]["a"]["success_rate"] == pytest.approx(1.0)
    assert report.by_tag["bucket"]["b"]["success_rate"] == pytest.approx(0.0)
    assert evaluator.teardowns == ["ok_1", "fail_1", "boom"]
    assert len(json.loads(out.read_text(encoding="utf-8"))["cases"]) == 3


class _FakeLiberoEnv:
    def __init__(self) -> None:
        self.terminated = False
        self.truncated = False
        self.reset()

    def reset(self) -> None:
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

    def chunk_step(self, actions: np.ndarray, *, return_all_frames: bool = False):
        assert return_all_frames is False
        for row in actions:
            self.step(row)


def test_move_to_evaluator_planned_mode_resolves_absolute_yaw() -> None:
    class _PlannedAdapter:
        def __init__(self, quat_wxyz: np.ndarray | None) -> None:
            self.pose = Pose(xyz=np.zeros(3), quat_wxyz=quat_wxyz)
            self.planned: list[np.ndarray] = []

        def get_pose(self, arm: str) -> Pose:
            del arm
            return self.pose

        def plan_path(self, arm: str, target_pose_wxyz: np.ndarray) -> PlanResult:
            del arm
            self.planned.append(target_pose_wxyz.copy())
            return PlanResult(status="Success", path=np.zeros((2, 6)))

        def execute_path(
            self, arm: str, waypoints: np.ndarray, *, gripper: float | str | None
        ) -> ExecutionFeedback:
            del arm, gripper
            target = self.planned[-1]
            self.pose = Pose(xyz=target[:3].copy(), quat_wxyz=target[3:].copy())
            return ExecutionFeedback(len(waypoints), len(waypoints))

        def check_cancelled(self) -> None:
            pass

    spec = get_robot_spec("robotwin").tool_specs["move_to"]
    adapter = _PlannedAdapter(rotate_quat_z_wxyz(np.array([1.0, 0.0, 0.0, 0.0]), 0.5))
    outcome = MoveToEvaluator(
        spec=spec, adapter=adapter, robot_name="robotwin"
    ).run_case(
        MoveToEvalCase(case_id="abs", xyz=(0.0, 0.0, 0.0), arm="left", target_yaw=0.3)
    )
    assert outcome.reached is True
    assert yaw_from_quat_wxyz(adapter.planned[0][3:]) == pytest.approx(0.3)

    with pytest.raises(ValueError, match="current orientation"):
        MoveToEvaluator(
            spec=spec, adapter=_PlannedAdapter(None), robot_name="robotwin"
        ).run_case(
            MoveToEvalCase(
                case_id="missing_quat", xyz=(0.0, 0.0, 0.0), arm="left", target_yaw=0.3
            )
        )

    # 90-deg pitch about Y makes local X vertical (degenerate yaw).
    singular = _PlannedAdapter(
        np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])
    )
    with pytest.raises(ValueError, match="vertical singularity"):
        MoveToEvaluator(spec=spec, adapter=singular, robot_name="robotwin").run_case(
            MoveToEvalCase(
                case_id="singular", xyz=(0.0, 0.0, 0.0), arm="left", target_yaw=0.3
            )
        )


def test_replay_bundle_prefix_replay_episode_switch_and_respawn(tmp_path: Path) -> None:
    bundle_path = _write_bundle(
        tmp_path / "libero_bundle.json",
        episodes={
            "ep_1": {
                "env_config": {"suite": "libero_object_task", "task": 0, "seed": 0},
                "actions": [
                    {"format": "libero.action", "data": [1, 0, 0, 0, 0, 0, -1]},
                    {"format": "libero.action", "data": [0, 1, 0, 0, 0, 0, -1]},
                ],
            },
            "ep_2": {
                "env_config": {"suite": "libero_object_task", "task": 1, "seed": 0},
                "actions": [
                    {"format": "libero.action", "data": [0, 0, 1, 0, 0, 0, -1]},
                ],
            },
        },
        cases=[
            {
                "case_id": "ep1_c1",
                "episode_id": "ep_1",
                "prefix_len": 1,
                "tool_args": {"xyz": [0.1, 0.0, 0.5], "tol": 0.015, "max_steps": 40},
                "expected_before_xyz": [0.05, 0.0, 0.5],
            },
            {
                "case_id": "ep1_c2_miss",
                "episode_id": "ep_1",
                "prefix_len": 2,
                "tool_args": {"xyz": [0.5, 0.05, 0.5], "max_steps": 2},
                "expected_before_xyz": [0.05, 0.05, 0.5],
            },
            {
                "case_id": "ep2_c1",
                "episode_id": "ep_2",
                "prefix_len": 1,
                "tool_args": {"xyz": [0.0, 0.0, 0.6]},
                "expected_before_xyz": [0.0, 0.0, 0.55],
            },
        ],
    )

    move_to_eval_spec = get_eval_spec()
    bundle = load_replay_bundle(bundle_path, move_to_eval_spec)
    libero_spec = get_robot_spec("libero").tool_specs["move_to"]
    switched: list[str] = []

    def _switch(ep_id: str) -> EpisodeRuntime:
        switched.append(ep_id)
        env = _FakeLiberoEnv()
        return EpisodeRuntime(
            env=env,
            reset_fn=env.reset,
            replay_fn=lambda actions: replay_libero_actions(env, actions),
        )

    report = MoveToEvaluator(
        spec=libero_spec, switch_episode_fn=_switch, robot_name="libero"
    ).evaluate(bundle.cases)
    assert switched == ["ep_1", "ep_2"]
    assert report.succeeded == 2 and report.failure_breakdown == {"not_reached": 1}
    assert report.metrics_summary["replay_before_error_m"]["max"] == pytest.approx(
        0.0, abs=1e-6
    )

    respawns: list[str] = []
    MoveToEvaluator(
        spec=libero_spec,
        switch_episode_fn=lambda ep_id: respawns.append(ep_id) or _switch(ep_id),
        respawn_env_per_case=True,
        robot_name="libero",
    ).evaluate(bundle.cases[:2])
    assert respawns == ["ep_1", "ep_1"]

    bad_slice = _write_bundle(
        tmp_path / "bad_slice.json",
        episodes={"ep_1": {"actions": []}},
        cases=[
            {
                "case_id": "c1",
                "episode_id": "ep_1",
                "prefix_len": 2,
                "tool_args": {"xyz": [0, 0, 0.5]},
            }
        ],
    )
    with pytest.raises(ValueError, match="out of bounds"):
        load_replay_bundle(bad_slice, move_to_eval_spec)

    for bad_version in (99, True, None):
        bad_schema = tmp_path / f"bad_schema_{bad_version}.json"
        payload: dict[str, Any] = {
            "tool_name": "move_to",
            "robot": "libero",
            "episodes": {},
            "cases": [],
        }
        if bad_version is not None:
            payload["schema_version"] = bad_version
        bad_schema.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="schema_version"):
            load_replay_bundle(bad_schema, move_to_eval_spec)


def test_eval_cli_manages_daemons_and_protects_borrowed_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_path = _write_bundle(
        tmp_path / "bundle.json",
        episodes={
            "ep_a": {
                "env_config": {
                    "suite": "libero_spatial",
                    "task": 0,
                    "seed": 0,
                    "env_cuda_device": 3,
                    "env_endpoint": "http://127.0.0.1:9999",
                    "robot_name": "libero",
                },
                "actions": [],
            },
            "ep_b": {
                "env_config": {"suite": "libero_spatial", "task": 1, "seed": 2},
                "actions": [],
            },
        },
        cases=[
            {
                "case_id": "a1",
                "episode_id": "ep_a",
                "tool_args": {"xyz": [0.05, 0, 0.5]},
            },
            {
                "case_id": "b1",
                "episode_id": "ep_b",
                "tool_args": {"xyz": [0, 0.05, 0.5]},
            },
        ],
    )

    events: list[str] = []

    class _FakeDaemon:
        def __init__(self, label: str) -> None:
            self.label = label

        def stop(self) -> None:
            events.append(f"stop:{self.label}")

    class _CloseableLiberoEnv(_FakeLiberoEnv):
        def __init__(self, label: str) -> None:
            super().__init__()
            self._label = label

        def close(self) -> None:
            events.append(f"close:{self._label}")

    real_spec = get_robot_spec("libero")

    def _fake_init_runtime(args, log_dir, sink, components):
        assert components == {"env"}
        # Host flags must not be overwritten by recorded episode env_config.
        assert args.env_cuda_device == 1 and args.env_endpoint is None
        assert not hasattr(args, "robot_name")
        label = f"t{args.task}:s{args.seed}"
        events.append(f"start:{label}")
        return [_FakeDaemon(label)], {"env": _CloseableLiberoEnv(label)}

    monkeypatch.setattr(
        "rpent.robots.get_robot_spec",
        lambda name: replace(real_spec, init_runtime=_fake_init_runtime),
    )

    runner = ToolEvalRunner(get_eval_spec())
    out_path = tmp_path / "report.json"
    rc = runner.run(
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
    assert rc == 0 and out_path.is_file()
    assert events == [
        "start:t0:s0",
        "close:t0:s0",
        "stop:t0:s0",
        "start:t1:s2",
        "close:t1:s2",
        "stop:t1:s2",
    ]
    summary = json.loads(capsys.readouterr().out)
    assert summary["robot"] == "libero" and summary["succeeded"] == 2

    # Borrowed external --env-endpoint (no owned daemons) must never call env.close().
    single_ep = _write_bundle(
        tmp_path / "single_ep.json",
        episodes={
            "ep_a": {
                "env_config": {"suite": "libero_spatial", "task": 0, "seed": 0},
                "actions": [],
            }
        },
        cases=[
            {
                "case_id": "a1",
                "episode_id": "ep_a",
                "tool_args": {"xyz": [0.05, 0, 0.5]},
            }
        ],
    )
    events.clear()
    monkeypatch.setattr(
        "rpent.robots.get_robot_spec",
        lambda name: replace(
            real_spec,
            init_runtime=lambda a, d, s, c: ([], {"env": _CloseableLiberoEnv("ext")}),
        ),
    )
    assert (
        runner.run(
            [
                "--cases",
                str(single_ep),
                "--env-endpoint",
                "http://127.0.0.1:9999",
                "--no-progress",
            ]
        )
        == 0
    )
    assert events == []

    monkeypatch.setattr("rpent.robots.get_robot_spec", get_robot_spec)
    with pytest.raises(ValueError, match="does not match replay bundle robot"):
        runner.run(["--robot", "robotwin", "--cases", str(bundle_path)])
    with pytest.raises(ValueError, match="multi-episode"):
        runner.run(
            ["--cases", str(bundle_path), "--env-endpoint", "http://127.0.0.1:9999"]
        )
    rc_bundle = _write_bundle(
        tmp_path / "rc_bundle.json",
        robot="robocasa",
        episodes={
            "ep_1": {
                "env_config": {"task_name": "OpenDrawer", "split": "target", "seed": 0},
                "actions": [],
            }
        },
        cases=[
            {
                "case_id": "rc1",
                "episode_id": "ep_1",
                "tool_args": {"xyz": [0.1, 0, 0.85]},
            }
        ],
    )
    with pytest.raises(ValueError, match="respawning a fresh environment"):
        runner.run(
            ["--cases", str(rc_bundle), "--env-endpoint", "http://127.0.0.1:9999"]
        )


def test_eval_cli_aborts_on_env_startup_failure_and_cleans_up_daemons(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    two_ep = _write_bundle(
        tmp_path / "two_ep.json",
        episodes={
            "ep_1": {
                "recipe_tag": "ep1",
                "env_config": {"suite": "libero_goal", "task": 0, "seed": 0},
                "actions": [],
            },
            "ep_2": {
                "recipe_tag": "ep2",
                "env_config": {"suite": "libero_goal", "task": 1, "seed": 0},
                "actions": [],
            },
        },
        cases=[
            {
                "case_id": "c1",
                "episode_id": "ep_1",
                "tool_args": {"xyz": [0.05, 0, 0.5]},
            },
            {
                "case_id": "c2",
                "episode_id": "ep_2",
                "tool_args": {"xyz": [0.05, 0, 0.5]},
            },
            {
                "case_id": "c3",
                "episode_id": "ep_2",
                "tool_args": {"xyz": [0, 0.05, 0.5]},
            },
        ],
    )
    events: list[str] = []
    attempts = 0

    class _Daemon:
        def stop(self) -> None:
            events.append("stop:ep1")

    class _Env(_FakeLiberoEnv):
        def close(self) -> None:
            events.append("close:ep1")

    def _fail_second(args, log_dir, sink, components):
        nonlocal attempts
        attempts += 1
        if args.task == 1:
            raise RuntimeError("gpu oom")
        return [_Daemon()], {"env": _Env()}

    real_spec = get_robot_spec("libero")
    monkeypatch.setattr(
        "rpent.robots.get_robot_spec",
        lambda name: replace(real_spec, init_runtime=_fail_second),
    )
    out_path = tmp_path / "aborted.json"
    rc = ToolEvalRunner(get_eval_spec()).run(
        ["--cases", str(two_ep), "--output", str(out_path), "--no-progress"]
    )
    captured = capsys.readouterr()
    assert rc == 1 and attempts == 2
    assert events == ["close:ep1", "stop:ep1"]
    assert "failed to start libero env (ep2): gpu oom" in captured.err
    assert captured.out == "" and not out_path.exists()


def test_tool_eval_runner_supports_custom_eval_spec_with_extra_cli_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_path = tmp_path / "custom_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "dummy_tool",
                "robot": "libero",
                "episodes": {
                    "ep_1": {
                        "env_config": {"suite": "libero_goal", "task": 0, "seed": 0},
                        "actions": [],
                    }
                },
                "cases": [
                    {
                        "case_id": "d1",
                        "episode_id": "ep_1",
                        "tool_args": {"gain": 2.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    @dataclass(frozen=True)
    class _CustomCase(EvalCase):
        episode_id: str
        gain: float

    class _CustomEvaluator(ToolEvaluator[_CustomCase, float]):
        tool_name = "dummy_tool"

        def __init__(self, switch_episode, *, scale: float) -> None:
            self._switch_episode = switch_episode
            self._scale = scale

        def run_case(self, case: _CustomCase) -> float:
            runtime = self._switch_episode(case.episode_id)
            runtime.reset_fn()
            return case.gain * self._scale

        def judge_case(self, case: _CustomCase, output: float) -> CaseResult:
            return CaseResult(
                case_id=case.case_id,
                success=output == pytest.approx(6.0),
                metrics={"score": output},
            )

    validated: list[str] = []
    spec = ToolEvalSpec(
        tool_name="dummy_tool",
        description="Evaluate dummy_tool.",
        parse_case=lambda record: _CustomCase(
            case_id=record.case_id,
            episode_id=record.episode_id,
            gain=float(record.tool_args["gain"]),
            tags=dict(record.tags),
        ),
        create_evaluator=lambda robot_spec, switch_episode, args: _CustomEvaluator(
            switch_episode, scale=args.scale
        ),
        validate_robot=lambda robot_spec: validated.append(robot_spec.name),
        add_cli_args=lambda parser: parser.add_argument(
            "--scale", type=float, default=1.0
        ),
    )

    real_spec = get_robot_spec("libero")
    monkeypatch.setattr(
        "rpent.robots.get_robot_spec",
        lambda name: replace(
            real_spec,
            init_runtime=lambda a, d, s, c: ([], {"env": _FakeLiberoEnv()}),
        ),
    )

    rc = ToolEvalRunner(spec).run(
        ["--cases", str(bundle_path), "--scale", "3.0", "--no-progress"]
    )
    assert rc == 0
    assert validated == ["libero"]
    summary = json.loads(capsys.readouterr().out)
    assert summary["tool"] == "dummy_tool" and summary["succeeded"] == 1
    assert summary["metrics_summary"]["score"]["mean"] == pytest.approx(6.0)
