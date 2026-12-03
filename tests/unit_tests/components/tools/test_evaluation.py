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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.evaluation import CaseResult, EvalCase, ToolEvaluator
from components.tools.move_to import ExecutionFeedback, PlanResult, Pose
from components.tools.move_to.eval import (
    MoveToEvalCase,
    MoveToEvaluator,
    load_replay_bundle,
)
from components.tools.move_to.eval import (
    main as eval_main,
)
from components.tools.move_to.orientation import rotate_quat_z_wxyz, yaw_from_quat_wxyz
from robots.libero.tool_spec import replay_libero_actions
from robots.robotwin.tool_spec import replay_robotwin_actions
from rpent.robots import get_robot_spec, get_tool_specs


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
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import io
    import sys

    evaluator = _DummyEvaluator()
    out = tmp_path / "reports" / "dummy.json"
    cases = [
        _DummyCase("ok_1", 0.02, tags={"bucket": "a"}),
        _DummyCase("fail_1", 0.25, tags={"bucket": "b"}),
        _DummyCase("boom", 0.0, crash=True, tags={"bucket": "b"}),
    ]
    report = evaluator.evaluate(cases, output_path=out, progress=True)

    assert report.total == 3 and report.succeeded == 1 and report.failed == 2
    assert report.failure_breakdown == {"exception:RuntimeError": 1, "too_large": 1}
    assert set(report.metrics_summary) == {"error"}
    assert report.by_tag["bucket"]["a"]["success_rate"] == pytest.approx(1.0)
    assert report.by_tag["bucket"]["b"]["success_rate"] == pytest.approx(0.0)
    assert evaluator.teardowns == ["ok_1", "fail_1", "boom"]
    assert len(json.loads(out.read_text(encoding="utf-8"))["cases"]) == 3
    err_log = capsys.readouterr().err
    assert "ok_1 PASS" in err_log and "fail_1 FAIL:too_large" in err_log
    assert "boom FAIL:exception:RuntimeError: boom" in err_log

    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty = _FakeTTY()
    monkeypatch.setattr(sys, "stderr", tty)
    evaluator.evaluate(cases[:2], progress=True)
    tty_text = tty.getvalue()
    assert (
        "FAIL fail_1" in tty_text
        and "2/2 (100%)" in tty_text
        and tty_text.endswith("\n")
    )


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

    def chunk_step(self, actions: np.ndarray, *, return_all_frames: bool = False):
        assert return_all_frames is False
        for row in actions:
            self.step(row)


def test_move_to_evaluator_planned_mode_resolves_absolute_yaw() -> None:
    class _PlannedAdapter:
        def __init__(self, quat_wxyz: np.ndarray) -> None:
            self.pose = Pose(xyz=np.zeros(3), quat_wxyz=quat_wxyz)
            self.planned: list[np.ndarray] = []

        def get_pose(self, arm: str) -> Pose:
            return self.pose

        def plan_path(self, arm: str, target_pose_wxyz: np.ndarray) -> PlanResult:
            self.planned.append(target_pose_wxyz.copy())
            return PlanResult(status="Success", path=np.zeros((2, 6)))

        def execute_path(
            self, arm: str, waypoints: np.ndarray, *, gripper: float | str | None
        ) -> ExecutionFeedback:
            target = self.planned[-1]
            self.pose = Pose(xyz=target[:3].copy(), quat_wxyz=target[3:].copy())
            return ExecutionFeedback(len(waypoints), len(waypoints))

        def check_cancelled(self) -> None:
            pass

    spec = get_tool_specs("robotwin")["move_to"]
    adapter = _PlannedAdapter(rotate_quat_z_wxyz(np.array([1.0, 0.0, 0.0, 0.0]), 0.5))
    outcome = MoveToEvaluator(
        spec=spec, adapter=adapter, robot_name="robotwin"
    ).run_case(
        MoveToEvalCase(case_id="abs", xyz=(0.0, 0.0, 0.0), arm="left", target_yaw=0.3)
    )
    assert outcome.reached is True
    assert yaw_from_quat_wxyz(adapter.planned[0][3:]) == pytest.approx(0.3)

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


def test_replay_robotwin_actions_groups_action_types_and_validates() -> None:
    class _ChunkRoboTwinEnv:
        def __init__(self) -> None:
            self.terminated = False
            self.truncated = False
            self.calls: list[tuple[str, tuple[int, ...]]] = []

        def chunk_step(
            self,
            actions: np.ndarray,
            *,
            action_type: str = "qpos",
            return_all_frames: bool = False,
        ):
            assert return_all_frames is False
            self.calls.append((action_type, actions.shape))

    env = _ChunkRoboTwinEnv()
    actions = [
        *[{"format": "robotwin.action.ee", "data": [0.0] * 16} for _ in range(66)],
        *[{"format": "robotwin.action.qpos", "data": [0.0] * 14} for _ in range(3)],
        {"format": "robotwin.action.ee", "data": [0.0] * 16},
    ]
    replay_robotwin_actions(env, actions)
    assert env.calls == [
        ("ee", (64, 16)),
        ("ee", (2, 16)),
        ("qpos", (3, 14)),
        ("ee", (1, 16)),
    ]
    with pytest.raises(ValueError, match="expected 'robotwin.action.\\*'"):
        replay_robotwin_actions(env, [{"format": "libero.action", "data": [0.0] * 7}])


def test_replay_bundle_prefix_replay_episode_switch_and_respawn(tmp_path: Path) -> None:
    bundle_path = tmp_path / "libero_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "move_to",
                "robot": "libero",
                "episodes": {
                    "ep_1": {
                        "env_config": {
                            "suite": "libero_object_task",
                            "task": 0,
                            "seed": 0,
                            "env_cuda_device": 3,
                            "env_endpoint": "http://127.0.0.1:9999",
                            "robot_name": "libero",
                        },
                        "actions": [
                            {"format": "libero.action", "data": [1, 0, 0, 0, 0, 0, -1]},
                            {"format": "libero.action", "data": [0, 1, 0, 0, 0, 0, -1]},
                        ],
                    },
                    "ep_2": {
                        "env_config": {
                            "suite": "libero_object_task",
                            "task": 1,
                            "seed": 0,
                        },
                        "actions": [
                            {"format": "libero.action", "data": [0, 0, 1, 0, 0, 0, -1]},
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
                        "source": {
                            "tool_call_id": "tc_1",
                            "orig_status": "not_reached",
                        },
                        "tags": {"bucket": "bad_case"},
                    },
                    {
                        "case_id": "ep1_c2_miss",
                        "episode_id": "ep_1",
                        "prefix_start": 0,
                        "prefix_len": 2,
                        "tool_args": {"xyz": [0.5, 0.05, 0.5], "max_steps": 2},
                        "expected_before_xyz": [0.05, 0.05, 0.5],
                        "tags": {"bucket": "bad_case"},
                    },
                    {
                        "case_id": "ep2_c1",
                        "episode_id": "ep_2",
                        "prefix_start": 0,
                        "prefix_len": 1,
                        "tool_args": {"xyz": [0.0, 0.0, 0.6]},
                        "expected_before_xyz": [0.0, 0.0, 0.55],
                        "tags": {"bucket": "regression_pass"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    bundle = load_replay_bundle(bundle_path)
    libero_spec = get_tool_specs("libero")["move_to"]
    switched: list[str] = []

    def _switch(ep_id: str):
        switched.append(ep_id)
        env = _FakeLiberoEnv()
        return (
            lambda: libero_spec.bind_adapter(env=env),
            env.reset,
            lambda actions: replay_libero_actions(env, actions),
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
        spec=replace(libero_spec, respawn_env_per_case=True),
        switch_episode_fn=lambda ep_id: respawns.append(ep_id) or _switch(ep_id),
        robot_name="libero",
    ).evaluate(bundle.cases[:2])
    assert respawns == ["ep_1", "ep_1"]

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
                        "prefix_len": 2,
                        "tool_args": {"xyz": [0, 0, 0.5]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out of bounds"):
        load_replay_bundle(bad_slice)

    array_file = tmp_path / "array.json"
    array_file.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_replay_bundle(array_file)

    for bad_field, bad_value in [
        ("max_steps", True),
        ("max_steps", 2.5),
        ("substeps", 1.5),
    ]:
        bad_int = tmp_path / f"bad_{bad_field}.json"
        bad_int.write_text(
            json.dumps(
                {
                    "tool_name": "move_to",
                    "robot": "libero",
                    "episodes": {"ep_1": {"actions": []}},
                    "cases": [
                        {
                            "case_id": "c1",
                            "episode_id": "ep_1",
                            "tool_args": {"xyz": [0, 0, 0.5], bad_field: bad_value},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=f"field '{bad_field}' must be an integer"):
            load_replay_bundle(bad_int)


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
                "cases": [
                    {
                        "case_id": "a1",
                        "episode_id": "ep_a",
                        "tool_args": {"xyz": [0.05, 0.0, 0.5]},
                    },
                    {
                        "case_id": "b1",
                        "episode_id": "ep_b",
                        "tool_args": {"xyz": [0.0, 0.05, 0.5]},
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

    class _CloseableLiberoEnv(_FakeLiberoEnv):
        def __init__(self, label: str) -> None:
            super().__init__()
            self._label = label

        def close(self) -> None:
            events.append(f"close:{self._label}")

    real_spec = get_robot_spec("libero")
    spawned_log_dirs: list[Path] = []

    def _fake_init_runtime(args, log_dir, sink, components):
        assert components == {"env"}
        # Host flags must not be overwritten by recorded episode env_config.
        assert args.env_cuda_device == 1 and args.env_endpoint is None
        assert not hasattr(args, "robot_name")
        label = f"t{args.task}:s{args.seed}:gpu{args.env_cuda_device}"
        spawned_log_dirs.append(log_dir)
        events.append(f"start:{label}")
        key = "env" if args.task == 0 else "env_client"
        return [_FakeDaemon(label)], {key: _CloseableLiberoEnv(label)}

    fake_spec = replace(real_spec, init_runtime=_fake_init_runtime)
    monkeypatch.setattr("rpent.robots.get_robot_spec", lambda name: fake_spec)

    out_path = tmp_path / "report.json"
    rc = eval_main(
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
        "start:t0:s0:gpu1",
        "close:t0:s0:gpu1",
        "stop:t0:s0:gpu1",
        "start:t1:s2:gpu1",
        "close:t1:s2:gpu1",
        "stop:t1:s2:gpu1",
    ]
    summary = json.loads(capsys.readouterr().out)
    assert summary["robot"] == "libero" and summary["succeeded"] == 2

    # Per-case respawn uses unique log subdirectories so earlier env_server.log is kept.
    same_ep_bundle = tmp_path / "same_ep.json"
    same_ep_bundle.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "move_to",
                "robot": "libero",
                "episodes": {
                    "ep_a": {
                        "env_config": {"suite": "libero_spatial", "task": 0, "seed": 0},
                        "actions": [],
                    }
                },
                "cases": [
                    {
                        "case_id": "a1",
                        "episode_id": "ep_a",
                        "tool_args": {"xyz": [0.05, 0.0, 0.5]},
                    },
                    {
                        "case_id": "a2",
                        "episode_id": "ep_a",
                        "tool_args": {"xyz": [0.0, 0.05, 0.5]},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    spawned_log_dirs.clear()
    real_libero_move_to = get_tool_specs("libero")["move_to"]
    monkeypatch.setattr(
        "rpent.robots.get_tool_specs",
        lambda name: {
            "move_to": replace(real_libero_move_to, respawn_env_per_case=True)
        },
    )
    rc_respawn = eval_main(
        [
            "--cases",
            str(same_ep_bundle),
            "--env-cuda-device",
            "1",
            "--output",
            str(tmp_path / "respawn_report.json"),
            "--no-progress",
        ]
    )
    assert rc_respawn == 0 and len(spawned_log_dirs) == 2
    assert spawned_log_dirs[0] != spawned_log_dirs[1]
    monkeypatch.setattr("rpent.robots.get_tool_specs", get_tool_specs)

    # Borrowed external --env-endpoint (no owned daemons) must never call env.close().
    events.clear()
    borrowed_spec = replace(
        real_spec,
        init_runtime=lambda a, d, s, c: ([], {"env": _CloseableLiberoEnv("borrowed")}),
    )
    monkeypatch.setattr("rpent.robots.get_robot_spec", lambda name: borrowed_spec)
    rc_borrowed = eval_main(
        [
            "--cases",
            str(same_ep_bundle),
            "--env-endpoint",
            "http://127.0.0.1:9999",
            "--no-progress",
        ]
    )
    assert rc_borrowed == 0 and events == []
    monkeypatch.setattr("rpent.robots.get_robot_spec", lambda name: fake_spec)

    with pytest.raises(ValueError, match="does not match replay bundle robot"):
        eval_main(["--robot", "robotwin", "--cases", str(bundle_path)])

    with pytest.raises(ValueError, match="multi-episode"):
        eval_main(
            [
                "--cases",
                str(bundle_path),
                "--env-endpoint",
                "http://127.0.0.1:9999",
            ]
        )

    rc_bundle = tmp_path / "rc_bundle.json"
    rc_bundle.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "move_to",
                "robot": "robocasa",
                "episodes": {
                    "ep_1": {
                        "env_config": {
                            "task_name": "OpenDrawer",
                            "split": "target",
                            "seed": 0,
                        },
                        "actions": [],
                    }
                },
                "cases": [
                    {
                        "case_id": "rc1",
                        "episode_id": "ep_1",
                        "tool_args": {"xyz": [0.1, 0.0, 0.85]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("rpent.robots.get_robot_spec", get_robot_spec)
    with pytest.raises(ValueError, match="respawning a fresh environment"):
        eval_main(
            [
                "--cases",
                str(rc_bundle),
                "--env-endpoint",
                "http://127.0.0.1:9999",
            ]
        )


def test_eval_cli_aborts_on_env_startup_failure_and_cleans_up_daemons(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    same_ep = tmp_path / "same_ep.json"
    same_ep.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "move_to",
                "robot": "libero",
                "episodes": {
                    "ep_1": {
                        "recipe_tag": "goal_t0",
                        "env_config": {"suite": "libero_goal", "task": 0, "seed": 0},
                        "actions": [],
                    }
                },
                "cases": [
                    {
                        "case_id": "c1",
                        "episode_id": "ep_1",
                        "tool_args": {"xyz": [0.05, 0.0, 0.5]},
                    },
                    {
                        "case_id": "c2",
                        "episode_id": "ep_1",
                        "tool_args": {"xyz": [0.0, 0.05, 0.5]},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    real_spec = get_robot_spec("libero")
    attempts = 0

    def _always_fail(args, log_dir, sink, components):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("missing simulator assets")

    monkeypatch.setattr(
        "rpent.robots.get_robot_spec",
        lambda name: replace(real_spec, init_runtime=_always_fail),
    )
    out_path = tmp_path / "aborted.json"
    rc = eval_main(["--cases", str(same_ep), "--output", str(out_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert attempts == 1
    assert (
        "failed to start libero env (goal_t0): missing simulator assets" in captured.err
    )
    assert captured.out == ""
    assert not out_path.exists()

    # Failure on episode 2 must still close/stop episode 1's owned resources.
    two_ep = tmp_path / "two_ep.json"
    two_ep.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "move_to",
                "robot": "libero",
                "episodes": {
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
                "cases": [
                    {
                        "case_id": "c1",
                        "episode_id": "ep_1",
                        "tool_args": {"xyz": [0.05, 0.0, 0.5]},
                    },
                    {
                        "case_id": "c2",
                        "episode_id": "ep_2",
                        "tool_args": {"xyz": [0.05, 0.0, 0.5]},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    events: list[str] = []

    class _Daemon:
        def stop(self) -> None:
            events.append("stop:ep1")

    class _Env(_FakeLiberoEnv):
        def close(self) -> None:
            events.append("close:ep1")

    def _fail_second(args, log_dir, sink, components):
        if args.task == 1:
            raise RuntimeError("gpu oom")
        return [_Daemon()], {"env": _Env()}

    monkeypatch.setattr(
        "rpent.robots.get_robot_spec",
        lambda name: replace(real_spec, init_runtime=_fail_second),
    )
    rc2 = eval_main(["--cases", str(two_ep), "--no-progress"])
    assert rc2 == 1
    assert events == ["close:ep1", "stop:ep1"]
    assert "failed to start libero env (ep2): gpu oom" in capsys.readouterr().err
