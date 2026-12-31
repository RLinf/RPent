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

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.dashboard.session import DashboardSessionController
from rpent.dashboard.state import ClaimedTask
from rpent.planner.base import PlannerResult
from rpent.robots import PromptBundle, RunConfig
from rpent.robots.runtime import RobotRuntime
from rpent.tools.human_in_the_loop import HumanInTheLoopInput
from rpent.tools.toolkit import Toolkit


class ScriptedState:
    def __init__(self, tasks: list[ClaimedTask] | None = None) -> None:
        self.tasks = list(tasks or [])
        self.ready_calls = 0
        self.failed_session: Exception | None = None
        self.completed: list[dict[str, Any]] = []
        self.task_replacement_requested = False
        self.task_finalization_cancelled = False

    def shared_services_ready(self) -> None:
        self.ready_calls += 1

    def fail_session(self, error: Exception) -> None:
        self.failed_session = error

    def wait_for_task(self) -> ClaimedTask | None:
        return self.tasks.pop(0) if self.tasks else None

    def complete_task(self, *, state: str, error: Any) -> None:
        self.completed.append({"state": state, "error": error})


class FakeDaemon:
    def __init__(
        self,
        name: str,
        stopped: list[str],
        *,
        stop_error: Exception | None = None,
    ) -> None:
        self.name = name
        self.stopped = stopped
        self.stop_error = stop_error

    def stop(self) -> None:
        self.stopped.append(self.name)
        if self.stop_error is not None:
            raise self.stop_error


def _claimed_task(tmp_path: Path) -> ClaimedTask:
    return ClaimedTask(
        number=1,
        request={"mode": "pick", "seed": 1},
        output_dir=tmp_path / "task",
    )


def test_dashboard_session_shared_start_failure_marks_session_fatal(
    tmp_path: Path,
) -> None:
    state = ScriptedState([_claimed_task(tmp_path)])
    run_calls = 0

    def start_shared():
        raise RuntimeError("shared runtime failed")

    def run_task(claimed: ClaimedTask, shared: dict[str, Any]):
        nonlocal run_calls
        del claimed, shared
        run_calls += 1

    controller = DashboardSessionController(
        state=state,  # type: ignore[arg-type]
        start_shared=start_shared,
        run_task=run_task,
    )

    controller.run()

    assert isinstance(state.failed_session, RuntimeError)
    assert str(state.failed_session) == "shared runtime failed"
    assert state.ready_calls == 0
    assert run_calls == 0
    assert state.completed == []


@pytest.mark.parametrize(
    ("outcome", "expected_state", "expected_error"),
    [
        ("success", "succeeded", None),
        ("returned-error", "failed", "task failed"),
        ("raised-error", "failed", RuntimeError),
        ("replacement", "cancelled", None),
        ("shutdown", "cancelled", None),
        ("shutdown-error", "failed", "cleanup failed"),
    ],
)
def test_dashboard_session_maps_task_outcomes(
    tmp_path: Path,
    outcome: str,
    expected_state: str,
    expected_error: Any,
) -> None:
    claimed = _claimed_task(tmp_path)
    state = ScriptedState([claimed])
    shared = {"model": object()}
    received: list[tuple[ClaimedTask, dict[str, Any]]] = []

    def run_task(task: ClaimedTask, shared_kwargs: dict[str, Any]):
        received.append((task, shared_kwargs))
        if outcome == "returned-error":
            return "task failed"
        if outcome == "raised-error":
            raise RuntimeError("task exploded")
        if outcome == "replacement":
            state.task_replacement_requested = True
        if outcome.startswith("shutdown"):
            state.task_finalization_cancelled = True
            if outcome == "shutdown-error":
                return "cleanup failed"
        return None

    controller = DashboardSessionController(
        state=state,  # type: ignore[arg-type]
        start_shared=lambda: RobotRuntime([], shared),
        run_task=run_task,
    )

    controller.run()

    assert state.ready_calls == 1
    assert received == [(claimed, shared)]
    assert state.completed[0]["state"] == expected_state
    if expected_error is RuntimeError:
        assert isinstance(state.completed[0]["error"], RuntimeError)
        assert str(state.completed[0]["error"]) == "task exploded"
    else:
        assert state.completed[0]["error"] == expected_error


def test_dashboard_session_stops_shared_daemons_in_reverse_after_cleanup_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stopped: list[str] = []
    daemons = [
        FakeDaemon("first", stopped),
        FakeDaemon("second", stopped, stop_error=RuntimeError("stop failed")),
        FakeDaemon("third", stopped),
    ]
    state = ScriptedState()
    controller = DashboardSessionController(
        state=state,  # type: ignore[arg-type]
        start_shared=lambda: RobotRuntime(daemons, {}),
        run_task=lambda claimed, shared: None,
    )

    controller.run()

    assert stopped == ["third", "second", "first"]
    assert "shared runtime cleanup failed:" in caplog.text
    assert "stop failed" in caplog.text


@pytest.mark.parametrize("collect_metrics", [False, True])
@pytest.mark.parametrize(
    ("sessions", "merge_fails", "record_trajectory", "planner_name"),
    [
        (1, False, True, "api"),
        (1, True, True, "api"),
        (2, False, True, "api"),
        (2, True, True, "api"),
        (2, False, False, "api"),
        (1, False, False, "claude_code"),
        (2, False, True, "claude_code"),
        (1, False, True, "codex"),
        (1, False, False, "codex"),
        (2, False, True, "codex"),
    ],
)
def test_dashboard_exploration_finalizes_memory_and_reports_merge_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    merge_fails: bool,
    sessions: int,
    record_trajectory: bool,
    planner_name: str,
    collect_metrics: bool,
) -> None:
    from rpent.cli import dashboard as dashboard_cli
    from rpent.cli.main import _build_argparser
    from rpent.session import EnvState
    from rpent.tools.common import CommonTools

    merge_calls: list[dict[str, Any]] = []
    stores = []
    planner_runs = []
    finalized = []

    class FakeMemoryManager:
        def merge_memory(self, **kwargs: Any) -> dict[str, int]:
            merge_calls.append(kwargs)
            if merge_fails:
                raise RuntimeError("merge exploded")
            return {"suite": 1}

    class FakeToolkit:
        memory = FakeMemoryManager()
        drained = False
        closed = False

        def __init__(self):
            self.state = EnvState(tmp_path / f"state-{len(stores)}")
            stores.append(self.state)
            self.tools = (
                CommonTools.finish.wrap(description=f"Finish session {len(stores)}"),
            )

        def list_tools(self):
            """Return the tools declared for the current dashboard test session."""
            assert record_trajectory
            return self.tools

        def cancel_active_and_wait(self) -> None:
            self.drained = True

        def evaluation_metrics(self, *, success):
            assert self.drained and not self.closed
            return {"score": 10 * len(planner_runs)}

        def solved(self) -> bool:
            return len(planner_runs) == sessions

        def write_recipe(self, recipe_tag: str) -> str:
            return str(tmp_path / f"{recipe_tag}_recipe.jsonl")

    class FakeSession:
        def __init__(self, tk: FakeToolkit) -> None:
            self.toolkit = tk
            self.errors: tuple[Any, ...] = ()

        def on_close(self, name: str, fn: Any) -> None:
            del name, fn

        def close(self) -> list[Any]:
            task = self.toolkit.state.get_task()
            if record_trajectory:
                assert task.status == "running"
            else:
                assert task is None
            self.toolkit.closed = True
            return []

    class FakeState:
        task_replacement_requested = False
        task_finalization_cancelled = False
        session_state = "running"
        operator_verdict = None

        def __init__(self) -> None:
            self.warnings: list[str] = []
            self.toolkit_lifecycle: list[str] = []

        def emit(self, event: Any) -> None:
            del event

        def begin_planner_session(self, **kwargs: Any) -> None:
            del kwargs

        def bind_toolkit(self, toolkit: Any) -> None:
            del toolkit
            self.toolkit_lifecycle.append("bound")

        def unbind_toolkit(self, toolkit: Any) -> None:
            toolkit.cancel_active_and_wait()
            self.toolkit_lifecycle.append("unbound")

        @contextmanager
        def bind_session(
            self,
            toolkit: Toolkit,
            *,
            operator: HumanInTheLoopInput | None = None,
        ) -> Iterator[HumanInTheLoopInput | None]:
            self.bind_toolkit(toolkit)
            try:
                yield operator
            finally:
                self.unbind_toolkit(toolkit)

        def report_task_warning(self, warning: str) -> None:
            self.warnings.append(warning)

        def request_shutdown(self) -> None:
            pass

    class FakePlanner:
        def effective_system_prompt(self, base_prompt: str, toolkit: Any = None) -> str:
            del toolkit
            return base_prompt

        def solve(self, **kwargs: Any) -> PlannerResult:
            task = kwargs["toolkit"].state.get_task()
            if record_trajectory:
                assert task.status == "running"
                assert task.config.data["system_prompt"] == kwargs["system_prompt"]
                assert task.instruction == kwargs["user_message"]
                assert task.config.data["tools"][0]["description"] == (
                    kwargs["toolkit"].tools[0].description
                )
            else:
                assert task is None
            planner_runs.append(True)
            return PlannerResult(
                finish_result={"status": "success"},
                messages=[],
                stats={},
            )

    output_dir = tmp_path / "task"
    run_config = RunConfig(
        recipe_tag="libero_s0",
        output_dir=output_dir,
        prompt_vars={},
        task_desc={"robot": "libero"},
    )
    robot_spec = SimpleNamespace(
        name="custom_exploration_env",
        finalize_run=finalized.append if collect_metrics else None,
        prepare_memory=None,
        prepare_prompt_vars=None,
        supports_exploration=True,
        supports_human_interactive_exploration=False,
        is_real_robot=False,
        parse_config=lambda args: run_config,
        init_runtime=lambda *args: ([], {}),
        prompts=PromptBundle(
            system=lambda variables: (
                f"System for session {variables['session_number']}"
            ),
            user=lambda variables: "user",
        ),
    )
    args = _build_argparser().parse_args(
        [
            "--dashboard",
            "--explore",
            *(["--record-trajectory"] if record_trajectory else []),
        ]
    )
    args.robot_name = "custom_exploration_env"
    args.auto_merge_memory = True
    args.explore_sessions = sessions
    args.explore_attempts_per_session = 2
    claimed = ClaimedTask(
        number=1, request={"planner": planner_name}, output_dir=output_dir
    )
    state = FakeState()
    from rpent.cli import main as main_cli

    monkeypatch.setattr(main_cli, "get_robot_spec", lambda name: robot_spec)
    monkeypatch.setattr(
        dashboard_cli,
        "open_robot_session",
        lambda *args, **kwargs: FakeSession(FakeToolkit()),
    )
    monkeypatch.setattr(
        dashboard_cli, "build_planner", lambda *args, **kwargs: FakePlanner()
    )

    error = dashboard_cli._run_dashboard_task(
        args=args,
        robot_spec=robot_spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path / "session",
    )

    if collect_metrics:
        assert len(finalized) == 1
        assert finalized[0].environment_metrics == {"score": 10 * sessions}
    assert error is None
    assert state.toolkit_lifecycle == ["bound", "unbound"] * sessions
    assert len(stores) == sessions
    if record_trajectory:
        saved_tasks = [
            json.loads(path.read_text())["task"]
            for path in tmp_path.glob("**/trajectories/*/task.json")
        ]
        assert {task["task_id"] for task in saved_tasks} == {
            store.get_task().task_id for store in stores
        }
        assert all(task["status"] == "completed" for task in saved_tasks)
        assert {task["config"]["data"]["system_prompt"] for task in saved_tasks} == {
            f"System for session {i}\n" for i in range(1, sessions + 1)
        }
        assert {
            task["config"]["data"]["tools"][0]["description"] for task in saved_tasks
        } == {f"Finish session {i}" for i in range(1, sessions + 1)}
        for task in saved_tasks:
            assert task["config"]["data"]["arguments"]["planner"] == planner_name
            assert task["config"]["data"]["arguments"]["record_trajectory"] is True
            assert task["config"]["data"]["run"]["output_dir"] == str(output_dir)
            assert task["config"]["data"]["tools"][0]["name"] == "finish"
            assert (
                task["config"]["data"]["tools"][0]["input_schema"]
                == CommonTools.finish.input_schema
            )
    else:
        assert all(store.get_task() is None for store in stores)
        assert not list(tmp_path.glob("**/trajectories"))
    assert merge_calls == [
        {
            "cell_tag": "libero_s0",
            "run_state_dir": output_dir,
            "solved": True,
        }
    ]
    if merge_fails:
        assert len(state.warnings) == 1
        assert (
            "memory finalization failed: RuntimeError: merge exploded"
            in state.warnings[0]
        )
    else:
        assert state.warnings == []


def test_dashboard_task_rejects_exploration_in_code_policy_mode(tmp_path: Path) -> None:
    from rpent.cli import dashboard as dashboard_cli

    def parse_config(args: Any) -> RunConfig:
        raise AssertionError("code exploration must be rejected before setup")

    robot_spec = SimpleNamespace(
        name="custom_exploration_env",
        supports_exploration=True,
        is_real_robot=False,
        parse_config=parse_config,
    )
    args = SimpleNamespace(policy_mode="code", explore=False)
    claimed = ClaimedTask(
        number=1, request={"explore": True}, output_dir=tmp_path / "task"
    )

    with pytest.raises(ValueError, match="cannot be used with --explore"):
        dashboard_cli._run_dashboard_task(
            args=args,
            robot_spec=robot_spec,
            state=SimpleNamespace(),
            claimed=claimed,
            shared_runtime_kwargs={},
            unique_components=set(),
            session_root=tmp_path / "session",
        )


def test_dashboard_task_executes_python_and_records_finish(tmp_path, monkeypatch):
    from rpent.cli import dashboard as dashboard_cli
    from rpent.cli.main import _build_argparser
    from rpent.dashboard.state import DashboardState
    from rpent.robots import RobotSpec
    from rpent.session import EnvState
    from rpent.tools import Toolkit, ToolResult, tool

    claimed = _claimed_task(tmp_path)
    state = DashboardState(
        output_dir=tmp_path,
        dashboard_spec={
            "task": {
                "command": "/rpent-test",
                "usage": "/rpent-test",
                "fields": (),
                "display": "Test task",
                "output_slug": "test",
            },
            "runtime_components": (),
            "primitives": (),
        },
    )

    class RobotToolkit(Toolkit):
        def solved(self) -> bool:
            return False

    robot = RobotToolkit(
        dashboard_events=state,
        state=EnvState(claimed.output_dir),
        memory=None,
    )

    @tool(readonly=True)
    def read_sensor() -> ToolResult:
        """Read the test sensor."""
        return ToolResult(data={"value": 42})

    robot.add_tool(read_sensor)
    config = RunConfig("code", claimed.output_dir, {}, {})
    spec = RobotSpec(
        name="testrobot",
        prompts=PromptBundle(system=lambda _: "System", user=lambda _: "Task"),
        add_cli_args=lambda *_: None,
        parse_config=lambda _: config,
        init_runtime=lambda *_: ([], {}),
        finalize_run=lambda _: None,
    )
    args = _build_argparser().parse_args(["--dashboard", "--policy-mode", "code"])
    args.robot_name = spec.name

    def solve(*, system_prompt, toolkit, **kwargs):
        assert "robo.read_sensor(" in system_prompt
        result = toolkit.execute_tool(
            "python", {"code": 'print(robo.read_sensor()["value"])'}
        )
        assert result.data["stdout"] == "42\n"
        finish = toolkit.execute_tool(
            "python", {"code": 'robo.finish(status="success", summary="done")'}
        )
        assert not finish.is_error
        return PlannerResult(finish_result=finish.data, messages=[], stats={})

    monkeypatch.setattr(
        dashboard_cli,
        "open_robot_session",
        lambda *a, **kw: SimpleNamespace(
            toolkit=robot, errors=(), on_close=lambda *_: None, close=lambda: []
        ),
    )
    monkeypatch.setattr(
        dashboard_cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=solve,
            effective_system_prompt=lambda base_prompt, toolkit=None: base_prompt,
        ),
    )

    assert (
        dashboard_cli._run_dashboard_task(
            args=args,
            robot_spec=spec,
            state=state,
            claimed=claimed,
            shared_runtime_kwargs={},
            unique_components=set(),
            session_root=tmp_path,
        )
        is None
    )
    transcript = json.loads((claimed.output_dir / "transcript_code.json").read_text())
    assert transcript["finish"]["status"] == "success"
    assert transcript["environment_success"] is False
    assert not state.operator_snapshot()["active"]
