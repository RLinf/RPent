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

"""Runner recovery and finalization preserve structured stop evidence."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from robots.libero.result import finalize_libero_result
from rpent.cli import dashboard
from rpent.cli import main as cli
from rpent.dashboard.session import DashboardSessionController
from rpent.dashboard.state import DashboardState
from rpent.planner.base import PlannerResult
from rpent.robots import PromptBundle, RobotSpec, RunConfig
from rpent.utils.mcp_servers import McpServerSpec

_SAFE_STOP = {
    "reason": "backend_pause",
    "category": "cancelled",
    "execution_certain": True,
    "result_delivery_complete": True,
    "cleanup_complete": True,
    "allow_new_session": True,
}


@pytest.mark.parametrize("entrypoint", ["cli", "dashboard"])
@pytest.mark.parametrize(
    "outcome,expected_sessions,fail_second,expected_state",
    [
        (PlannerResult(), 2, False, "succeeded"),
        (PlannerResult(stop_reason="completed"), 2, False, "succeeded"),
        (PlannerResult(stop_reason="timeout"), 2, False, "succeeded"),
        (PlannerResult(stop_reason="budget"), 2, False, "succeeded"),
        (
            PlannerResult(stop_reason="timeout", error="Planner timed out"),
            2,
            False,
            "failed",
        ),
        (PlannerResult(error="Planner timed out"), 2, False, "failed"),
        (
            PlannerResult(
                stop_reason="response_truncated",
                error="planner response truncated (length): no output",
            ),
            2,
            False,
            "failed",
        ),
        (PlannerResult(stop_reason="response_truncated"), 2, False, "succeeded"),
        (
            PlannerResult(
                stop_reason="response_truncated", stop_info={"cleanup_complete": False}
            ),
            1,
            False,
            "succeeded",
        ),
        (PlannerResult(stop_reason="cancelled"), 1, False, "cancelled"),
        (
            PlannerResult(stop_reason="cancelled", stats={"stop_reason": "budget"}),
            1,
            False,
            "cancelled",
        ),
        (PlannerResult(stop_reason="interrupted"), 1, False, "cancelled"),
        (PlannerResult(stop_reason="error"), 1, False, "failed"),
        (PlannerResult(stop_reason="planner_error"), 1, False, "failed"),
        (
            PlannerResult(stop_reason="error", error="provider timed out"),
            1,
            False,
            "failed",
        ),
        (PlannerResult(stats={"stop_reason": "cancelled"}), 1, False, "cancelled"),
        (
            PlannerResult(
                stop_reason="request_limit",
                stats={"stop_reason": "budget"},
                stop_info=_SAFE_STOP,
            ),
            2,
            False,
            "cancelled",
        ),
        (
            PlannerResult(
                stop_reason="completed",
                stats={"stop_info": {"category": "error", "reason": "provider_outage"}},
            ),
            1,
            False,
            "failed",
        ),
        (PlannerResult(stop_info={}), 1, False, "succeeded"),
        (
            PlannerResult(
                stop_reason="cancelled",
                stop_info={**_SAFE_STOP, "result_delivery_complete": None},
            ),
            1,
            False,
            "cancelled",
        ),
        (PlannerResult(stop_info={}, error="Planner timed out"), 1, False, "failed"),
        (
            PlannerResult(
                stop_reason="cancelled",
                stop_info={**_SAFE_STOP, "execution_certain": False},
                error="Planner timed out",
            ),
            1,
            False,
            "failed",
        ),
        (
            PlannerResult(stop_info={**_SAFE_STOP, "allow_new_session": False}),
            1,
            False,
            "cancelled",
        ),
        (
            PlannerResult(stop_reason="cancelled", stop_info=_SAFE_STOP),
            2,
            False,
            "cancelled",
        ),
        (
            PlannerResult(stop_info=_SAFE_STOP, error="Planner timed out"),
            2,
            False,
            "failed",
        ),
        (PlannerResult(stop_info=_SAFE_STOP), 2, True, "failed"),
    ],
)
def test_runners_require_stop_evidence_and_preserve_finalization_fields(
    tmp_path,
    monkeypatch,
    entrypoint,
    outcome,
    expected_sessions,
    fail_second,
    expected_state,
):
    _check_runner_stop(
        tmp_path,
        monkeypatch,
        entrypoint,
        outcome,
        expected_sessions,
        fail_second,
        expected_state,
        explore=True,
    )


@pytest.mark.parametrize("entrypoint", ["cli", "dashboard"])
@pytest.mark.parametrize("explore", [False, True])
def test_ordinary_provider_error_fails_only_the_current_task(
    tmp_path, monkeypatch, entrypoint, explore
):
    _check_runner_stop(
        tmp_path,
        monkeypatch,
        entrypoint,
        PlannerResult(
            stop_reason="planner_error",
            stop_info={
                "reason": "planner_error",
                "category": "error",
                "allow_new_session": False,
            },
            error="Provider returned HTTP 429",
        ),
        1,
        False,
        "failed",
        explore=explore,
    )


def _check_runner_stop(
    tmp_path,
    monkeypatch,
    entrypoint,
    outcome,
    expected_sessions,
    fail_second,
    expected_state,
    *,
    explore,
):
    stop_info = outcome.stop_info
    planner_error = outcome.error
    captured = []
    merges = []
    solve_calls = []
    returned_stats = []
    usage = {"tool_calls": 0, "total_input_tokens": 17}

    class Toolkit:
        memory = SimpleNamespace(merge_memory=lambda **kwargs: merges.append(kwargs))
        closed = False

        def cancel_active_and_wait(self):
            pass

        def solved(self):
            return False

        def evaluation_metrics(self, *, success):
            assert success is False
            return {}

        def close(self):
            self.closed = True

    toolkit = Toolkit()

    def solve(**kwargs):
        solve_calls.append(kwargs["user_message"])
        if fail_second and len(solve_calls) == 2:
            raise RuntimeError("second session failed")
        stats = {**usage, **outcome.stats}
        returned_stats.append(stats)
        return PlannerResult(
            stats=stats,
            error=planner_error,
            stop_info=stop_info,
            stop_reason=outcome.stop_reason,
        )

    def finalize(context):
        assert toolkit.closed
        captured.append(context)

    def add_cli_args(parser, use_dashboard):
        parser.add_argument("--explore-sessions", type=int, default=2)
        parser.add_argument("--auto-merge-memory", action="store_true", default=True)

    spec = RobotSpec(
        name="libero",
        prompts=PromptBundle(
            system=lambda variables: "system", user=lambda variables: "task"
        ),
        add_cli_args=add_cli_args,
        parse_config=lambda args: RunConfig(
            recipe_tag="task", output_dir=tmp_path / "run", prompt_vars={}, task_desc={}
        ),
        init_runtime=lambda *args: ([], {}),
        finalize_run=finalize,
        supports_exploration=True,
    )
    argv = [
        "--robot",
        "libero",
        "--planner",
        "api",
        "--model",
        "test",
        "--memory-profile",
        "local",
        "--memory-dir",
        str(tmp_path / "memory"),
        "--output-dir",
        str(tmp_path / "run"),
    ]
    if explore:
        argv.append("--explore")
    runner = cli if entrypoint == "cli" else dashboard
    monkeypatch.setattr(
        runner, "build_planner", lambda *a, **kw: SimpleNamespace(solve=solve)
    )
    monkeypatch.setattr(runner, "get_toolkit", lambda *a, **kw: toolkit)
    native = outcome.stop_reason or outcome.stats.get("stop_reason")
    reason = (stop_info or outcome.stats.get("stop_info") or {}).get("reason") or native
    expected_error = None
    if expected_state == "failed":
        expected_error = (
            "RuntimeError: second session failed"
            if fail_second
            else planner_error or f"Planner stopped: {reason}"
        )
    if entrypoint == "cli":
        monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
        monkeypatch.setattr(cli, "enumerate_robots", lambda: ("libero",))
        monkeypatch.setattr(sys, "argv", ["rpent", *argv])
        assert cli.main() == (0 if expected_state == "succeeded" else 1)
    else:
        args = cli._build_argparser().parse_args(argv)
        args.explore_sessions = 2
        args.auto_merge_memory = True
        state = DashboardState(
            output_dir=tmp_path,
            dashboard_spec={
                "task": {
                    "command": "/task",
                    "usage": "/task",
                    "fields": (),
                    "display": "task",
                    "output_slug": "task",
                },
                "runtime_components": (),
                "primitives": (),
            },
        )
        state.shared_services_ready()
        state.request_task({})
        claim = state.wait_for_task
        monkeypatch.setattr(
            state, "wait_for_task", lambda: None if captured else claim(timeout=0)
        )

        def run_task(claimed, shared):
            return dashboard._run_dashboard_task(
                args=args,
                robot_spec=spec,
                state=state,
                claimed=claimed,
                shared_runtime_kwargs=shared,
                unique_components=set(),
                session_root=tmp_path,
            )

        DashboardSessionController(
            state=state, start_shared=lambda: ([], {}), run_task=run_task
        ).run()
        snapshot = state.snapshot()
        boundary = (
            stop_info if stop_info is not None else outcome.stats.get("stop_info")
        )
        if boundary is not None and any(
            key in boundary and boundary[key] is not True
            for key in (
                "execution_certain",
                "result_delivery_complete",
                "cleanup_complete",
            )
        ):
            assert state.session_state == "fatal"
            expected_state = "failed"
            if planner_error:
                assert snapshot["error"] == planner_error
            elif boundary.get("cleanup_complete") is False:
                assert snapshot["error"] == "Session cleanup could not be confirmed."
            else:
                assert (
                    f"Planner stopped ({reason or 'unknown'}); unconfirmed:"
                    in snapshot["error"]
                )
        else:
            assert snapshot["error"] == expected_error
            assert state.session_state == "ready"
            state.request_task({})
            assert claim(timeout=0).number == 2
        assert snapshot["state"] == expected_state
    assert len(merges) == (1 if expected_state == "succeeded" else 0)
    assert len(solve_calls) == expected_sessions
    assert len(captured) == 1
    assert captured[0].stop_info == (
        {"category": "error"} if fail_second else stop_info
    )
    assert captured[0].stop_reason == (None if fail_second else outcome.stop_reason)
    assert all(stats == {**usage, **outcome.stats} for stats in returned_stats)
    result = json.loads(finalize_libero_result(captured[0]).read_text())
    if fail_second:
        assert captured[0].stats == usage
        assert result["termination_reason"] == "planner_error"
        assert result["termination_category"] == "error"
        assert result["stop_info"]["category"] == "error"
        assert result["stop_info"]["execution_certain"] is None
    else:
        assert captured[0].stats == returned_stats[-1]
        if native == "response_truncated" and stop_info is None:
            assert result["termination_category"] == "budget"
            assert result["planner_error"] is False
            assert result["valid"] is True
        if stop_info is None and native in (
            "cancelled",
            "interrupted",
            "error",
            "planner_error",
        ):
            assert result["termination_category"] == (
                "cancelled" if native in ("cancelled", "interrupted") else "error"
            )
            assert result["valid"] is False
        assert result["termination_reason"] == (
            (stop_info or {}).get("reason")
            or reason
            or ("planner_error" if planner_error else "stopped")
        )


@pytest.mark.parametrize(
    "entrypoint,event",
    [
        (entrypoint, event)
        for entrypoint in ("cli", "dashboard")
        for event in (
            "timeout",
            "drain",
            "metrics",
            "close",
            "legacy_close",
            "daemon",
            "planner_and_close",
            "planner_and_daemon",
            "success",
            "failure",
            "abort",
            "interrupt",
            "result_write",
            "result_write_after_cancel",
        )
    ]
    + [
        ("dashboard", event)
        for event in (
            "replace",
            "shutdown",
            "model_switch",
            "fatal",
            "operator_close",
            "operator_setup",
        )
    ],
)
def test_runner_finalization_and_capture_share_terminal_boundary(
    tmp_path, monkeypatch, entrypoint, event
):
    from rpent.session import EnvState

    captured = []
    original_stop = {
        **_SAFE_STOP,
        "reason": "timeout",
        "category": "timeout",
    }
    original_result = PlannerResult(
        error="planner timed out after 1s",
        stop_reason="timeout",
        stop_info=None if event == "legacy_close" else original_stop,
        stats={"stop_info": original_stop} if event == "legacy_close" else {},
    )
    state = DashboardState(
        output_dir=tmp_path,
        dashboard_spec={
            "task": {
                "command": "/task",
                "usage": "/task",
                "fields": (),
                "display": "task",
                "output_slug": "task",
            },
            "runtime_components": (),
            "primitives": (),
        },
    )
    state.shared_services_ready()
    if event != "model_switch":
        state.set_next_model("task-model")
    state.request_task({})

    class Toolkit:
        memory = None
        direct_verdict_requested = False
        closed = False
        drained = False

        def __init__(self):
            self.state = EnvState(tmp_path / "trajectory")

        def list_tools(self):
            return ()

        def cancel_active_and_wait(self):
            self.drained = True
            if event == "drain":
                raise RuntimeError("drain failed")

        def solved(self):
            return False

        def evaluation_metrics(self, *, success):
            if event == "metrics":
                raise RuntimeError("metrics failed")
            return {}

        def close(self):
            self.closed = True
            if event in ("close", "legacy_close", "planner_and_close"):
                raise RuntimeError("close failed")

        def request_direct_verdict(self, verdict):
            self.direct_verdict_requested = True
            return True

        def finalize_direct_verdict(self):
            return {
                "operator_finished": True,
                "operator_verdict": event,
                "operator_aborted": event == "abort",
            }

    toolkit = Toolkit()
    if event == "interrupt":
        toolkit.memory = SimpleNamespace(
            merge_memory=lambda **kwargs: pytest.fail(
                "interrupted run published memory"
            )
        )

    class Daemon:
        stopped = False

        def stop(self):
            self.stopped = True
            if event in ("daemon", "planner_and_daemon"):
                raise RuntimeError("daemon failed")

    daemon = Daemon()

    def solve(**kwargs):
        if event in ("planner_and_close", "planner_and_daemon"):
            raise ValueError("model failed")
        if event == "interrupt":
            raise KeyboardInterrupt
        if event == "result_write_after_cancel":
            return PlannerResult(stop_reason="cancelled")
        if event == "model_switch":
            return PlannerResult(stop_reason="model_output")
        if event == "replace":
            state.request_task({})
        elif event == "shutdown":
            state.request_shutdown()
        elif event == "fatal":
            state.fail_session("shared service failed")
        elif event in ("success", "failure", "abort"):
            if entrypoint == "dashboard":
                state.submit_input(
                    f"/{event}",
                    operator_context={"generation": 1, "request_id": None},
                )
            else:
                toolkit.request_direct_verdict(event)
            return PlannerResult(
                stop_reason="cancelled",
                stats={"interruption_diagnostics": ["interrupted model"]},
            )
        return original_result

    def finalize(context):
        assert daemon.stopped
        assert toolkit.closed is (event != "operator_setup")
        captured.append(context)
        if event in ("result_write", "result_write_after_cancel"):
            raise OSError("result write failed")
        return finalize_libero_result(context)

    spec = RobotSpec(
        name="libero",
        prompts=PromptBundle(
            system=lambda variables: "system", user=lambda variables: "task"
        ),
        add_cli_args=lambda parser, use_dashboard: parser.add_argument(
            "--auto-merge-memory", action="store_true"
        ),
        parse_config=lambda args: RunConfig(
            recipe_tag="task",
            output_dir=Path(args.output_dir)
            if event == "model_switch"
            else tmp_path / "run",
            prompt_vars={},
            task_desc={},
            mcp_servers=(
                McpServerSpec(
                    name="facility",
                    url="https://facility.example/mcp?key=test-query",
                    headers={"Authorization": "Bearer test-header"},
                ),
            ),
        ),
        init_runtime=lambda *args: ([daemon], {}),
        finalize_run=finalize,
        supports_exploration=True,
        is_real_robot=entrypoint == "dashboard",
        supports_human_interactive_exploration=entrypoint == "dashboard",
    )
    argv = [
        "--robot",
        "libero",
        "--planner",
        "api",
        "--model",
        "test",
        "--memory-profile",
        "local",
        "--memory-dir",
        str(tmp_path / "memory"),
        "--output-dir",
        str(tmp_path / "run"),
        "--record-trajectory",
    ]
    runner = cli if entrypoint == "cli" else dashboard
    built_models = []

    def build(*args, model, **kwargs):
        built_models.append(model)
        return SimpleNamespace(solve=solve)

    monkeypatch.setattr(runner, "build_planner", build)

    def get_toolkit(*args, **kwargs):
        if event in ("operator_close", "operator_setup"):

            def broken_close():
                raise RuntimeError("operator close failed")

            monkeypatch.setattr(kwargs["operator_input"], "close", broken_close)
            if event == "operator_setup":
                raise RuntimeError("toolkit setup failed")
        return toolkit

    monkeypatch.setattr(runner, "get_toolkit", get_toolkit)
    if entrypoint == "cli":
        monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
        monkeypatch.setattr(cli, "enumerate_robots", lambda: ("libero",))
        if event == "interrupt":
            argv += ["--explore", "--auto-merge-memory"]
        monkeypatch.setattr(sys, "argv", ["rpent", *argv])
        assert cli.main() == (0 if event in ("success", "failure", "abort") else 1)
    else:
        args = cli._build_argparser().parse_args([*argv, "--explore"])
        args.auto_merge_memory = event == "interrupt"

        def run_task(claimed, shared):
            return dashboard._run_dashboard_task(
                args=args,
                robot_spec=spec,
                state=state,
                claimed=claimed,
                shared_runtime_kwargs=shared,
                unique_components=set(),
                session_root=tmp_path,
            )

        # Drive the controller with finite input. A second claim owns a fresh toolkit.
        claim = state.wait_for_task

        def wait_for_task():
            nonlocal toolkit
            if not captured:
                return claim(timeout=0)
            if event == "model_switch" and len(captured) == 1:
                toolkit = Toolkit()
                state.set_next_model("task-model")
                state.request_task({})
                return claim(timeout=0)
            return None

        monkeypatch.setattr(state, "wait_for_task", wait_for_task)
        DashboardSessionController(
            state=state, start_shared=lambda: ([], {}), run_task=run_task
        ).run()
        snapshot = state.snapshot()
        error = snapshot["error"]
        if event in ("operator_close", "operator_setup"):
            assert state.session_state == "fatal"
            assert state.operator is None
            assert "operator close failed" in error
            assert toolkit.drained is (event == "operator_close")
            assert captured[0].stop_info["cleanup_complete"] is False
            if event == "operator_setup":
                assert "toolkit setup failed" in error
                return
        if event in ("shutdown", "interrupt", "abort", "success", "failure", "fatal"):
            assert snapshot["state"] == {
                "success": "succeeded",
                "failure": "failed",
                "fatal": "failed",
            }.get(event, "cancelled")
        if event == "fatal":
            assert state.session_state == "fatal"
        if event == "model_switch":
            assert built_models == ["test", "task-model"]
            for context, model in zip(captured, built_models, strict=True):
                transcript = json.loads(
                    (context.output_dir / "transcript_task.json").read_text()
                )
                result = json.loads((context.output_dir / "result.json").read_text())
                assert result["planner"]["model"] == transcript["model"] == model
            return
        assert captured[0].model == "task-model"
        transcript = json.loads((tmp_path / "run" / "transcript_task.json").read_text())
        assert transcript["model"] == captured[0].model

    if event in ("result_write", "result_write_after_cancel"):
        assert not (tmp_path / "run" / "result.json").exists()
        if entrypoint == "dashboard":
            assert snapshot["state"] == "failed"
            assert "result finalization failed: OSError: result write failed" in error
        return
    context = captured[0]
    record = json.loads((tmp_path / "run" / "result.json").read_text())
    task_record = json.loads((toolkit.state.trajectory_dir / "task.json").read_text())
    server = task_record["task"]["config"]["data"]["run"]["mcp_servers"][0]
    assert server["headers"] == {"Authorization": "<redacted>"}
    assert server["url"] == "https://facility.example/mcp?<redacted>"
    task = toolkit.state.get_task()
    assert task.stop_reason == record["termination_reason"]
    assert record["termination_category"] == (
        "timeout"
        if event == "timeout"
        else "finish"
        if event in ("success", "failure")
        else "cancelled"
        if event in ("interrupt", "replace", "shutdown", "abort")
        else "error"
    )
    assert task.status == (
        "completed"
        if record["termination_category"] in ("finish", "timeout")
        else "cancelled"
        if record["termination_category"] == "cancelled"
        else "failed"
    )
    assert record["valid"] is (event in ("timeout", "success", "failure"))
    assert context.cancelled_reason == (
        "task_replaced"
        if event == "replace"
        else "operator"
        if event in ("interrupt", "shutdown")
        or (event == "abort" and entrypoint == "dashboard")
        else None
    )
    if event in ("drain", "close", "legacy_close", "daemon", "planner_and_close"):
        assert context.stop_info["cleanup_complete"] is False
    if event == "metrics":
        assert context.stop_info["cleanup_complete"] is True
    if event in ("planner_and_close", "planner_and_daemon"):
        diagnostic = task.result.data["error"]
        assert diagnostic == context.agent_error
        assert diagnostic.count("ValueError: model failed") == 1
        assert (
            diagnostic.count(
                "RuntimeError: "
                + ("close failed" if event == "planner_and_close" else "daemon failed")
            )
            == 1
        )
        assert (
            task.result.data["stop_info"]["cleanup_complete"]
            is record["stop_info"]["cleanup_complete"]
            is False
        )
    if event in ("success", "failure", "abort"):
        assert task.result.data["stats"]["interruption_diagnostics"] == [
            "interrupted model"
        ]
    assert original_result.stop_info == (
        None if event == "legacy_close" else original_stop
    )
    if event == "legacy_close":
        assert context.stop_info["reason"] == "timeout"
        assert context.stop_info["execution_certain"] is True
        assert original_result.stats == {"stop_info": original_stop}
    assert original_stop["category"] == "timeout"
