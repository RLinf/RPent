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

"""Lifecycle, teardown ordering, and signal guard tests for the CLI."""

from __future__ import annotations

import builtins
import signal
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import rpent.cli.main as cli
import rpent.cli.policy as cli_policy
import rpent.cli.tui as tui
import rpent.code_policy.toolkit as cp_toolkit
import rpent.tools.human_in_the_loop as hitl_module
from rpent.evaluation import RunFinalizationContext
from rpent.planner.base import PlannerResult
from rpent.robots import PromptBundle, RobotSpec, RunConfig


def _make_fake_robot_spec(
    *,
    init_runtime: Any,
    finalize_run: Any = None,
    supports_exploration: bool = True,
    supports_human_interactive_exploration: bool = True,
) -> RobotSpec:
    def add_cli_args(parser: Any, use_dashboard: bool = False) -> None:
        del use_dashboard
        parser.add_argument("--task-name", default="TestTask")

    def parse_config(args: Any) -> RunConfig:
        return RunConfig(
            recipe_tag=args.task_name,
            output_dir=Path(args.output_dir),
            prompt_vars={"memory_dir": args.memory_dir},
            task_desc={"task_name": args.task_name},
        )

    return RobotSpec(
        name="testrobot",
        prompts=PromptBundle(
            system=lambda variables: "system",
            user=lambda variables: "task",
        ),
        add_cli_args=add_cli_args,
        parse_config=parse_config,
        init_runtime=init_runtime,
        finalize_run=finalize_run,
        supports_exploration=supports_exploration,
        supports_human_interactive_exploration=supports_human_interactive_exploration,
    )


def _setup_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))


# --- planner_policy lifecycle tests -----------------------------------------


def test_planner_policy_does_not_mask_primary_exception_on_close_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []

    class FakePolicyTools:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def robot_tools(self) -> tuple[Any, ...]:
            return ()

        def close(self) -> None:
            closed.append(True)
            raise RuntimeError("close failed")

    monkeypatch.setattr(cp_toolkit, "CodePolicyTools", FakePolicyTools)
    monkeypatch.setattr(cli_policy, "code_policy_api_reference", lambda *a, **kw: "api")
    args = Namespace(
        policy_mode="code",
        context_strategy="default",
        code_timeout_s=10.0,
        code_max_calls=5,
        no_images=False,
    )

    with pytest.raises(ValueError, match="primary planner failure"):
        with cli_policy.planner_policy(SimpleNamespace(), args, tmp_path, {"k": "v"}):
            raise ValueError("primary planner failure")

    assert closed == [True]


def test_planner_policy_raises_close_error_on_normal_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakePolicyTools:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def robot_tools(self) -> tuple[Any, ...]:
            return ()

        def close(self) -> None:
            raise RuntimeError("close failed on normal exit")

    monkeypatch.setattr(cp_toolkit, "CodePolicyTools", FakePolicyTools)
    monkeypatch.setattr(cli_policy, "code_policy_api_reference", lambda *a, **kw: "api")
    args = Namespace(
        policy_mode="code",
        context_strategy="default",
        code_timeout_s=10.0,
        code_max_calls=5,
        no_images=False,
    )

    with pytest.raises(RuntimeError, match="close failed on normal exit"):
        with cli_policy.planner_policy(SimpleNamespace(), args, tmp_path, {"k": "v"}):
            pass


def test_planner_policy_closes_tools_if_api_reference_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []

    class FakePolicyTools:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def robot_tools(self) -> tuple[Any, ...]:
            return ()

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(cp_toolkit, "CodePolicyTools", FakePolicyTools)

    def boom(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("api reference failed")

    monkeypatch.setattr(cli_policy, "code_policy_api_reference", boom)
    args = Namespace(
        policy_mode="code",
        context_strategy="default",
        code_timeout_s=10.0,
        code_max_calls=5,
        no_images=False,
    )

    with pytest.raises(RuntimeError, match="api reference failed"):
        with cli_policy.planner_policy(SimpleNamespace(), args, tmp_path, {"k": "v"}):
            pytest.fail("body must not run when api reference fails")

    assert closed == [True]


# --- CLI main lifecycle tests -----------------------------------------------


@pytest.mark.parametrize(
    "exc_cls, msg",
    [
        (RuntimeError, "init runtime boom"),
        (KeyboardInterrupt, "init ctrl-c"),
    ],
)
def test_operator_input_closed_when_init_runtime_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[BaseException],
    msg: str,
) -> None:
    _setup_tty(monkeypatch)
    events: list[str] = []

    class FakeOperatorInput:
        help_text = ""

        def __init__(self, *, interactive: bool = False) -> None:
            events.append("operator:init")

        def route_line(self, line: str) -> bool:
            return False

        def close(self) -> None:
            events.append("operator:close")

    def failing_init(*args: Any) -> tuple[list[Any], dict[str, Any]]:
        events.append("init_runtime")
        raise exc_cls(msg)

    spec = _make_fake_robot_spec(init_runtime=failing_init)
    monkeypatch.setattr(hitl_module, "HumanInTheLoopInput", FakeOperatorInput)
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "build_planner", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--explore",
            "--memory-profile",
            "local",
            "--output-dir",
            str(tmp_path),
        ],
    )

    with pytest.raises(exc_cls, match=msg):
        cli.main()

    assert events == ["operator:init", "init_runtime", "operator:close"]


def test_operator_input_close_error_does_not_skip_clients_or_daemons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_tty(monkeypatch)
    events: list[str] = []
    captured: list[RunFinalizationContext] = []

    class FakeOperatorInput:
        help_text = ""

        def __init__(self, *, interactive: bool = False) -> None:
            pass

        def route_line(self, line: str) -> bool:
            return False

        def bind_verdict(self, fn: Any) -> None:
            events.append("operator:unbind" if fn is None else "operator:bind")

        def close(self) -> None:
            events.append("operator:close")
            raise RuntimeError("operator close failed")

    class FakeClient:
        def close(self) -> None:
            events.append("client:close")

    class FakeDaemon:
        name = "sim_daemon"

        def stop(self) -> None:
            events.append("daemon:stop")

    class FakeToolkit:
        memory = None
        direct_verdict_requested = False

        def list_tools(self) -> tuple[Any, ...]:
            return ()

        def cancel_active_and_wait(self) -> None:
            events.append("toolkit:cancel")

        def solved(self) -> bool:
            return True

        def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
            return {"success": success}

        def close(self) -> None:
            events.append("toolkit:close")

    spec = _make_fake_robot_spec(
        init_runtime=lambda *a: ([FakeDaemon()], {"sim": FakeClient()}),
        finalize_run=lambda ctx: captured.append(ctx) or None,
    )
    monkeypatch.setattr(hitl_module, "HumanInTheLoopInput", FakeOperatorInput)
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "get_toolkit", lambda *a, **kw: FakeToolkit())
    monkeypatch.setattr(
        cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=lambda **s: PlannerResult(finish_result={"status": "success"}),
            effective_system_prompt=lambda p, **k: p,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--explore",
            "--memory-profile",
            "local",
            "--output-dir",
            str(tmp_path),
        ],
    )

    rc = cli.main()

    assert rc == 1
    assert "client:close" in events
    assert "daemon:stop" in events
    assert "operator:close" in events
    assert len(captured) == 1
    assert captured[0].stop_info is not None
    assert captured[0].stop_info["cleanup_complete"] is False
    assert "operator close failed" in (captured[0].agent_error or "")


def test_toolkit_closed_when_bind_verdict_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_tty(monkeypatch)
    events: list[str] = []

    class FakeOperatorInput:
        help_text = ""

        def __init__(self, *, interactive: bool = False) -> None:
            pass

        def route_line(self, line: str) -> bool:
            return False

        def bind_verdict(self, fn: Any) -> None:
            if fn is not None:
                events.append("operator:bind")
                raise RuntimeError("bind verdict failed")
            events.append("operator:unbind")

        def close(self) -> None:
            events.append("operator:close")

    class FakeToolkit:
        memory = None

        def close(self) -> None:
            events.append("toolkit:close")

    spec = _make_fake_robot_spec(init_runtime=lambda *a: ([], {}))
    monkeypatch.setattr(hitl_module, "HumanInTheLoopInput", FakeOperatorInput)
    monkeypatch.setattr(tui, "start_interactive_reader", lambda *a, **kw: None)
    monkeypatch.setattr(
        tui, "start_first_prompt_resolver", lambda *a, **kw: lambda: "do task"
    )
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "get_toolkit", lambda *a, **kw: FakeToolkit())
    monkeypatch.setattr(cli, "build_planner", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--planner",
            "claude_code",
            "--explore",
            "--tui",
            "--memory-profile",
            "local",
            "--output-dir",
            str(tmp_path),
        ],
    )

    rc = cli.main()

    assert rc == 1
    assert events == [
        "operator:bind",
        "operator:unbind",
        "toolkit:close",
        "operator:close",
    ]


def test_strict_teardown_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_tty(monkeypatch)
    order: list[str] = []

    class FakeOperatorInput:
        help_text = ""

        def __init__(self, *, interactive: bool = False) -> None:
            pass

        def route_line(self, line: str) -> bool:
            return False

        def bind_verdict(self, fn: Any) -> None:
            if fn is None:
                order.append("unbind_verdict")

        def close(self) -> None:
            order.append("operator_input.close")

    class FakeDaemon:
        def __init__(self, name: str) -> None:
            self.name = name

        def stop(self) -> None:
            order.append(f"daemon:{self.name}.stop")

    class FakeClient:
        def __init__(self, name: str) -> None:
            self.name = name

        def close(self) -> None:
            order.append(f"client:{self.name}.close")

    class FakeToolkit:
        memory = None
        direct_verdict_requested = False

        def list_tools(self) -> tuple[Any, ...]:
            return ()

        def cancel_active_and_wait(self) -> None:
            order.append("cancel_active_and_wait")

        def solved(self) -> bool:
            order.append("solved")
            return True

        def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
            order.append("evaluation_metrics")
            return {"success": success}

        def close(self) -> None:
            order.append("toolkit.close")

    spec = _make_fake_robot_spec(
        init_runtime=lambda *a: (
            [FakeDaemon("first"), FakeDaemon("second")],
            {"client_a": FakeClient("a"), "client_b": FakeClient("b")},
        ),
        finalize_run=lambda ctx: order.append("finalize_run") or None,
    )
    monkeypatch.setattr(hitl_module, "HumanInTheLoopInput", FakeOperatorInput)
    monkeypatch.setattr(tui, "start_interactive_reader", lambda *a, **kw: None)
    monkeypatch.setattr(
        tui, "start_first_prompt_resolver", lambda *a, **kw: lambda: "do task"
    )
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "get_toolkit", lambda *a, **kw: FakeToolkit())
    monkeypatch.setattr(
        cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=lambda **s: PlannerResult(finish_result={"status": "success"}),
            effective_system_prompt=lambda p, **k: p,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--planner",
            "claude_code",
            "--explore",
            "--tui",
            "--memory-profile",
            "local",
            "--output-dir",
            str(tmp_path),
        ],
    )

    rc = cli.main()

    assert rc == 0
    # During normal exploration run, solved() is called once in the try block
    # and once after cancel_active_and_wait(); verify the teardown subsequence.
    teardown_start = order.index("unbind_verdict")
    assert order[teardown_start:] == [
        "unbind_verdict",
        "cancel_active_and_wait",
        "solved",
        "evaluation_metrics",
        "toolkit.close",
        "client:b.close",
        "client:a.close",
        "daemon:second.stop",
        "daemon:first.stop",
        "operator_input.close",
        "finalize_run",
    ]


def test_transcript_write_failure_does_not_skip_finalize_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    finalized: list[RunFinalizationContext] = []

    class FakeToolkit:
        memory = None
        direct_verdict_requested = False

        def cancel_active_and_wait(self) -> None:
            pass

        def solved(self) -> bool:
            return True

        def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
            return {"success": success}

        def close(self) -> None:
            pass

    real_open = builtins.open

    def fail_transcript_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any):
        if Path(file).name.startswith("transcript_") and "a" in mode:
            raise OSError("disk full")
        return real_open(file, mode, *args, **kwargs)

    spec = _make_fake_robot_spec(
        init_runtime=lambda *a: ([], {}),
        finalize_run=lambda ctx: finalized.append(ctx) or None,
        supports_exploration=False,
        supports_human_interactive_exploration=False,
    )
    monkeypatch.setattr(builtins, "open", fail_transcript_open)
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "get_toolkit", lambda *a, **kw: FakeToolkit())
    monkeypatch.setattr(
        cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=lambda **s: PlannerResult(finish_result={"status": "success"}),
            effective_system_prompt=lambda p, **k: p,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--memory-profile",
            "local",
            "--output-dir",
            str(tmp_path),
        ],
    )

    rc = cli.main()

    assert rc == 0
    assert len(finalized) == 1
    assert finalized[0].environment_success is True


def test_sigterm_exits_143_tears_down_resources_and_restores_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_tty(monkeypatch)
    order: list[str] = []

    class FakeOperatorInput:
        help_text = ""

        def __init__(self, *, interactive: bool = False) -> None:
            pass

        def route_line(self, line: str) -> bool:
            return False

        def close(self) -> None:
            order.append("operator_input.close")

    class FakeDaemon:
        name = "sim_daemon"

        def stop(self) -> None:
            order.append("daemon.stop")

    class FakeClient:
        def close(self) -> None:
            order.append("client.close")

    class FakeToolkit:
        memory = None

        def cancel_active_and_wait(self) -> None:
            order.append("cancel_active_and_wait")

        def solved(self) -> bool:
            order.append("solved")
            return False

        def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
            order.append("evaluation_metrics")
            return {"success": success}

        def close(self) -> None:
            order.append("toolkit.close")

    def solve_with_sigterm(**kwargs: Any) -> PlannerResult:
        order.append("sigterm:send")
        signal.raise_signal(signal.SIGTERM)
        raise AssertionError("SIGTERM handler should have raised SystemExit")

    spec = _make_fake_robot_spec(
        init_runtime=lambda *a: ([FakeDaemon()], {"client": FakeClient()}),
        finalize_run=lambda ctx: None,
    )
    monkeypatch.setattr(hitl_module, "HumanInTheLoopInput", FakeOperatorInput)
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "get_toolkit", lambda *a, **kw: FakeToolkit())
    monkeypatch.setattr(
        cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=solve_with_sigterm,
            effective_system_prompt=lambda p, **k: p,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--explore",
            "--memory-profile",
            "local",
            "--output-dir",
            str(tmp_path),
        ],
    )

    previous_handler = signal.getsignal(signal.SIGTERM)
    sentinel_handler = lambda signum, frame: None  # noqa: E731
    signal.signal(signal.SIGTERM, sentinel_handler)
    try:
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        assert exc_info.value.code == 128 + signal.SIGTERM
        assert signal.getsignal(signal.SIGTERM) is sentinel_handler
    finally:
        signal.signal(signal.SIGTERM, previous_handler)

    assert order == [
        "sigterm:send",
        "toolkit.close",
        "client.close",
        "daemon.stop",
        "operator_input.close",
    ]


@pytest.mark.parametrize("with_primary_error", [False, True])
def test_main_records_planner_policy_close_error_without_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_primary_error: bool,
) -> None:
    captured: list[RunFinalizationContext] = []
    closed: list[bool] = []

    class FakePolicyTools:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def robot_tools(self) -> tuple[Any, ...]:
            return ()

        def list_tools(self) -> tuple[Any, ...]:
            return ()

        def close(self) -> None:
            closed.append(True)
            raise RuntimeError("policy close boom")

    class FakeToolkit:
        memory = None
        direct_verdict_requested = False

        def cancel_active_and_wait(self) -> None:
            pass

        def solved(self) -> bool:
            return True

        def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
            return {"success": success}

        def close(self) -> None:
            pass

    def fake_solve(**kwargs: Any) -> PlannerResult:
        if with_primary_error:
            raise ValueError("primary planner boom")
        return PlannerResult(finish_result={"status": "success"})

    spec = _make_fake_robot_spec(
        init_runtime=lambda *a: ([], {}),
        finalize_run=lambda ctx: captured.append(ctx) or None,
        supports_exploration=False,
        supports_human_interactive_exploration=False,
    )
    monkeypatch.setattr(cp_toolkit, "CodePolicyTools", FakePolicyTools)
    monkeypatch.setattr(cli_policy, "code_policy_api_reference", lambda *a, **kw: "api")
    monkeypatch.setattr(
        cli,
        "resolve_policy_options",
        lambda args, robot: cli_policy.ResolvedPolicyConfig(
            context_strategy="default",
            strategy=None,
            codex_sandbox=None,
        ),
    )
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "get_toolkit", lambda *a, **kw: FakeToolkit())
    monkeypatch.setattr(
        cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=fake_solve,
            effective_system_prompt=lambda p, **k: p,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--policy-mode",
            "code",
            "--model",
            "openai:gpt-5",
            "--output-dir",
            str(tmp_path),
        ],
    )

    rc = cli.main()

    assert rc == 1
    assert closed == [True]
    assert len(captured) == 1
    assert captured[0].stop_info is not None
    assert captured[0].stop_info["cleanup_complete"] is False
    error_text = captured[0].agent_error or ""
    assert "policy close boom" in error_text
    if with_primary_error:
        assert "primary planner boom" in error_text
        assert error_text.index("primary planner boom") < error_text.index(
            "policy close boom"
        )
