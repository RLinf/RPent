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

"""Dashboard startup memory requirements before shared robot services."""

import argparse
from types import SimpleNamespace

import pytest

from rpent.cli import dashboard
from rpent.cli.main import _build_argparser
from rpent.dashboard.server import DashboardServer
from rpent.dashboard.state import DashboardState
from rpent.memory import MemoryManager


@pytest.mark.parametrize(
    ("robot", "profile", "sync_before_shared", "explicit_repo"),
    [
        ("robocasa", "hf", True, False),
        ("robocasa", "hf", True, True),
        ("robotwin", "hf", True, False),
        ("robotwin", "hf", True, True),
        ("robocasa", "local", False, False),
        ("libero", "hf", False, False),
        ("libero", "local", False, False),
        ("dual_franka", "local", False, False),
    ],
)
@pytest.mark.parametrize("planner", ["api", "claude_code", "codex"])
def test_shared_runtime_gets_memory_before_startup(
    robot, profile, sync_before_shared, planner, tmp_path, monkeypatch, explicit_repo
):
    root = tmp_path / "memory" / robot
    events = []

    def sync(manager, *, remote_repo):
        assert manager.root == root
        assert remote_repo == "test/memory"
        global_file = root / "global" / "GLOBAL_MEMORY.md"
        global_file.parent.mkdir(parents=True)
        global_file.write_text("Live task observations take precedence.")
        events.append("sync")
        return root

    def init_runtime(args, output_dir, state, components):
        assert components == {"vla"}
        if sync_before_shared:
            assert (root / "global" / "GLOBAL_MEMORY.md").is_file()
        events.append("shared-runtime")
        return [], {}

    def start(server):
        # Exercise actual session orchestration, then exit after service startup.
        server._state.request_shutdown()
        return "http://127.0.0.1:12345"

    def fail_session(state, error):
        pytest.fail(f"Shared service startup failed: {error}")

    monkeypatch.setattr(dashboard, "get_memory_dir", lambda name: root)
    monkeypatch.setattr(MemoryManager, "sync", sync)
    if explicit_repo:
        from rpent.memory import source

        def prepare(source_url, name):
            assert name == robot and source_url == "team/memory@release"
            sync(MemoryManager(root), remote_repo="test/memory")
            return root

        monkeypatch.setattr(source, "prepare_explicit_source", prepare)
    monkeypatch.setattr(DashboardServer, "start", start)
    monkeypatch.setattr(DashboardState, "fail_session", fail_session)
    spec = SimpleNamespace(
        name=robot,
        is_real_robot=robot == "dual_franka",
        supports_human_interactive_exploration=robot == "dual_franka",
        memory_repo_id="test/memory",
        prepare_memory=(lambda args, config: None) if robot == "libero" else None,
        resolve_dashboard=lambda args: {
            "task": {
                "command": "/rpent-task",
                "usage": "/rpent-task <seed>",
                "fields": ({"name": "seed", "kind": "integer", "minimum": 0},),
                "display": "seed {seed}",
                "output_slug": "s{seed}",
            },
            "runtime_components": ({"name": "vla", "scope": "shared"},),
            "primitives": (),
        },
        init_runtime=init_runtime,
    )
    args = _build_argparser().parse_args(
        [
            "--robot",
            robot,
            "--dashboard",
            "--planner",
            planner,
            "--model",
            "test",
            "--memory-profile",
            profile,
            "--output-dir",
            str(tmp_path / "run"),
        ]
    )
    if explicit_repo:
        args.memory_repo = "team/memory@release"
    assert (
        dashboard.run_dashboard_session(args, spec, parser=argparse.ArgumentParser())
        == 0
    )
    assert events == (["sync"] if sync_before_shared else []) + ["shared-runtime"]
    if explicit_repo:
        assert args.memory_dir == str(root)


def test_dashboard_task_overrides_preserve_args_and_finalize_task_args(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import PlannerResult
    from rpent.robots.prompt_bundle import PromptBundle
    from rpent.robots.robot_spec import RunConfig
    from rpent.session import EnvState
    from rpent.tools import Toolkit

    monkeypatch.setattr(dashboard, "init_output_dir", lambda path, **kwargs: path)

    captured_build = []
    captured_solve = []
    captured_finalize = []
    captured_configs = []

    class _FakePlanner:
        def effective_system_prompt(self, base_prompt: str, toolkit=None) -> str:
            del toolkit
            return base_prompt

        def solve(self, **kwargs):
            captured_solve.append(dict(kwargs))
            return PlannerResult(
                finish_result={"status": "success", "summary": "done"},
                stop_reason="finish",
            )

    def _fake_build_planner(planner_type, **kwargs):
        captured_build.append({"planner_type": planner_type, **kwargs})
        return _FakePlanner()

    class _StubToolkit(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )

    monkeypatch.setattr(dashboard, "build_planner", _fake_build_planner)
    monkeypatch.setattr(
        dashboard,
        "get_toolkit",
        lambda *args, **kwargs: _StubToolkit(tmp_path / "env"),
    )

    def _parse_config(a):
        captured_configs.append(
            {
                "code_timeout_s": a.code_timeout_s,
                "code_max_calls": a.code_max_calls,
                "max_turns": a.max_turns,
            }
        )
        return RunConfig(
            recipe_tag="demo",
            output_dir=Path(a.output_dir),
            prompt_vars={},
            task_desc={},
            use_memory=False,
        )

    spec = SimpleNamespace(
        name="demo_robot",
        is_real_robot=False,
        supports_exploration=False,
        supports_human_interactive_exploration=False,
        supports_no_am=False,
        prompts=PromptBundle(
            system=lambda _: "sys",
            user=lambda _: "user",
            code_system=lambda _: "code_sys",
        ),
        prepare_prompt_vars=None,
        finalize_run=lambda ctx: captured_finalize.append(ctx),
        parse_config=_parse_config,
        init_runtime=lambda *args, **kwargs: ([], {}),
    )
    state = SimpleNamespace(
        task_replacement_requested=False,
        task_finalization_cancelled=False,
        session_state="running",
        operator_verdict=None,
        operator=None,
        emit=lambda event: None,
        bind_toolkit=lambda tk: None,
        unbind_toolkit=lambda tk: None,
    )

    # 1) Native session with task overrides keeps base args and passes task_args to RunFinalizationContext.
    standard_args = argparse.Namespace(
        robot_name="demo_robot",
        planner="api",
        policy_mode="tools",
        _explicit_policy_mode=None,
        explore=False,
        no_am=False,
        no_images=True,
        code_timeout_s=120.0,
        code_max_calls=100,
        max_turns=50,
        max_tokens=1024,
        context_window=None,
        planner_timeout_s=None,
        reasoning_effort="low",
        codex_sandbox=None,
        claude_code_max_budget_usd=None,
        base_url=None,
        model="openai:gpt-5.4",
        verbose=False,
        record_trajectory=False,
        shared_mcp_servers=(),
    )
    claimed_lento = SimpleNamespace(
        number=1,
        request={
            "planner": "codex_lento",
            "planner_timeout_s": 90,
        },
        output_dir=tmp_path / "to_codex_lento",
    )
    dashboard._run_dashboard_task(
        args=standard_args,
        robot_spec=spec,
        state=state,
        claimed=claimed_lento,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert captured_build[-1]["planner_type"] == "codex_lento"
    assert captured_build[-1]["reasoning_effort"] == "low"
    assert captured_solve[-1]["max_turns"] == 50
    assert captured_configs[-1]["code_timeout_s"] == 120.0
    assert captured_configs[-1]["code_max_calls"] == 100
    assert captured_finalize[-1].reasoning_effort == "low"
    assert captured_finalize[-1].max_turns == 50
    assert captured_finalize[-1].planner_timeout_s == 90
    assert standard_args.planner == "api"
    assert standard_args.policy_mode == "tools"
    assert standard_args.planner_timeout_s is None

    # 2) codex_lento session with per-task overrides applies them without mutating base args.
    lento_args = argparse.Namespace(**vars(standard_args))
    lento_args.planner = "codex_lento"
    lento_args.policy_mode = "code"
    lento_args.max_turns = 120
    lento_args.code_timeout_s = 600.0
    lento_args.code_max_calls = 32
    lento_args.reasoning_effort = "high"
    claimed_code = SimpleNamespace(
        number=2,
        request={"planner": "codex", "policy_mode": "code"},
        output_dir=tmp_path / "to_code",
    )
    dashboard._run_dashboard_task(
        args=lento_args,
        robot_spec=spec,
        state=state,
        claimed=claimed_code,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert captured_build[-1]["planner_type"] == "codex"
    assert captured_build[-1]["reasoning_effort"] == "high"
    assert captured_solve[-1]["max_turns"] == 120
    assert captured_configs[-1]["code_timeout_s"] == 600.0
    assert captured_configs[-1]["code_max_calls"] == 32
    assert captured_finalize[-1].reasoning_effort == "high"
    assert captured_finalize[-1].max_turns == 120
    assert lento_args.planner == "codex_lento"
    assert lento_args.policy_mode == "code"


def test_validate_policy_options_rejects_flash_code_and_invalid_context_window():
    from rpent.cli import policy as cli_policy

    robot = SimpleNamespace(
        name="demo",
        supports_no_am=True,
        supports_human_interactive_exploration=False,
    )

    with pytest.raises(ValueError, match="cannot be used with --planner flash"):
        cli_policy.resolve_policy_options(
            argparse.Namespace(planner="flash", policy_mode="code"),
            robot,
        )

    with pytest.raises(ValueError, match="--context-window must be positive"):
        cli_policy.resolve_policy_options(
            argparse.Namespace(planner="api", policy_mode="tools", context_window=0),
            robot,
        )

    with pytest.raises(ValueError, match="--context-window is only supported"):
        cli_policy.resolve_policy_options(
            argparse.Namespace(
                planner="codex", policy_mode="code", context_window=64000
            ),
            robot,
        )

    # Valid combinations pass without error.
    codex_lento_resolved = cli_policy.resolve_policy_options(
        argparse.Namespace(
            planner="codex_lento",
            policy_mode=None,
            context_window=64000,
        ),
        robot,
    )
    assert isinstance(codex_lento_resolved, cli_policy.ResolvedPolicyConfig)
    assert codex_lento_resolved.policy_mode == "code"
    assert codex_lento_resolved.codex_sandbox == "read-only"

    api_resolved = cli_policy.resolve_policy_options(
        argparse.Namespace(planner="api", policy_mode="tools", context_window=64000),
        robot,
    )
    assert isinstance(api_resolved, cli_policy.ResolvedPolicyConfig)
    assert api_resolved.policy_mode == "tools"
    assert api_resolved.codex_sandbox is None


def test_task_config_snapshot_excludes_private_underscore_keys(tmp_path):
    from pathlib import Path

    from rpent.robots.robot_spec import RunConfig
    from rpent.session.planner_capture import task_config_snapshot

    run_config = RunConfig(
        recipe_tag="demo",
        output_dir=Path(tmp_path),
        prompt_vars={},
        task_desc={},
        use_memory=False,
    )
    snapshot = task_config_snapshot(
        {
            "planner": "codex_lento",
            "policy_mode": "code",
            "_internal_flag": True,
        },
        run_config,
    )
    assert snapshot["arguments"] == {
        "planner": "codex_lento",
        "policy_mode": "code",
    }
    assert "_internal_flag" not in snapshot["arguments"]


def test_planner_policy_scopes_output_dir_for_subdirectory_runs(
    tmp_path, monkeypatch
) -> None:
    """Planner policy aligns output_dir with the task subdirectory and restores outer."""
    from rpent.cli import policy as cli_policy
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.tools import Toolkit, tool
    from rpent.utils import logging as rpent_logging

    outer_dir = tmp_path / "outer"
    sub_dir = outer_dir / "episode_01"
    outer_dir.mkdir()
    sub_dir.mkdir()

    class _SubdirToolkit(Toolkit):
        def _register_common_tools(self) -> None:
            self.add_tool(self.inspect_scene)

        @tool
        def inspect_scene(self) -> dict[str, str]:
            """Inspect scene and write artifacts under {{output_dir}}."""
            return {"ok": "true"}

    monkeypatch.setattr(rpent_logging, "_output_dir", outer_dir)
    args = argparse.Namespace(
        policy_mode="code",
        code_timeout_s=30.0,
        code_max_calls=10,
        no_images=True,
    )
    toolkit = _SubdirToolkit(
        dashboard_events=NullDashboardEventSink(),
        state=SimpleNamespace(),
        memory=None,
    )
    with cli_policy.planner_policy(toolkit, args, sub_dir, {}) as (
        _policy,
        prompt_vars,
    ):
        assert rpent_logging.get_output_dir() == sub_dir
        assert f"under {sub_dir}." in prompt_vars["code_policy_api"]
        assert f"under {outer_dir}." not in prompt_vars["code_policy_api"]
    assert rpent_logging.get_output_dir() == outer_dir


def test_dashboard_task_override_codex_lento_to_claude_code_preserves_raw_memory_and_model(
    tmp_path, monkeypatch
):
    import copy
    from pathlib import Path

    from rpent.cli import policy as cli_policy
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import PlannerResult
    from rpent.robots.prompt_bundle import PromptBundle
    from rpent.robots.robot_spec import RunConfig
    from rpent.session import EnvState
    from rpent.tools import Toolkit

    monkeypatch.setenv("CODEX_MODEL", "gpt-5-codex")
    monkeypatch.setattr(dashboard, "init_output_dir", lambda path, **kwargs: path)

    captured_build = []
    captured_finalize = []
    captured_task_args = []
    prepared_memory = []

    class _FakePlanner:
        def effective_system_prompt(self, base_prompt: str, toolkit=None) -> str:
            del toolkit
            return base_prompt

        def solve(self, **kwargs):
            del kwargs
            return PlannerResult(
                finish_result={"status": "success", "summary": "done"},
                stop_reason="finish",
            )

    class _StubToolkit(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )

    monkeypatch.setattr(
        dashboard,
        "build_planner",
        lambda planner_type, **kwargs: (
            captured_build.append({"planner_type": planner_type, **kwargs})
            or _FakePlanner()
        ),
    )
    monkeypatch.setattr(
        dashboard,
        "get_toolkit",
        lambda *args, **kwargs: _StubToolkit(tmp_path / "env"),
    )

    def _parse_config(a):
        captured_task_args.append(copy.deepcopy(a))
        return RunConfig(
            recipe_tag="demo",
            output_dir=Path(a.output_dir),
            prompt_vars={},
            task_desc={},
            use_memory=True,
        )

    def _prepare_memory(a, cfg):
        del cfg
        prepared_memory.append((a.memory_profile, a.model))

    spec = SimpleNamespace(
        name="libero",
        is_real_robot=False,
        supports_exploration=False,
        supports_human_interactive_exploration=False,
        supports_no_am=False,
        memory_repo_id="test/memory",
        prepare_memory=_prepare_memory,
        prompts=PromptBundle(
            system=lambda _: "sys",
            user=lambda _: "user",
            code_system=lambda _: "code_sys",
        ),
        prepare_prompt_vars=None,
        finalize_run=lambda ctx: captured_finalize.append(ctx),
        parse_config=_parse_config,
        init_runtime=lambda *args, **kwargs: ([], {}),
    )
    state = SimpleNamespace(
        task_replacement_requested=False,
        task_finalization_cancelled=False,
        session_state="running",
        operator_verdict=None,
        operator=None,
        emit=lambda event: None,
        bind_toolkit=lambda tk: None,
        unbind_toolkit=lambda tk: None,
    )

    # Simulate main.py setup for `--planner codex_lento --dashboard` with raw memory_profile=None, model=None.
    args = _build_argparser().parse_args(
        ["--robot", "libero", "--dashboard", "--planner", "codex_lento"]
    )
    args.robot_name = "libero"
    args._explicit_policy_mode = args.policy_mode
    args.policy_mode = cli_policy.resolve_policy_options(args, spec).policy_mode
    raw_base_args = copy.deepcopy(args)
    raw_base_args.memory_profile = raw_base_args.memory_profile or (
        "local" if raw_base_args.explore else "hf"
    )
    cli_policy.apply_code_policy_mode_args(args)
    args.shared_mcp_servers = ()
    raw_base_args.shared_mcp_servers = ()
    args._raw_base_args = raw_base_args

    assert args.policy_mode == "code"
    assert args.memory_profile == "local"
    assert args.model == "gpt-5-codex"

    claimed = SimpleNamespace(
        number=1,
        request={"planner": "claude_code"},
        output_dir=tmp_path / "to_claude_code",
    )
    dashboard._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )

    task_args = captured_task_args[-1]
    assert task_args.policy_mode == "tools"
    assert task_args.memory_profile == "hf"
    assert task_args.model is None
    assert prepared_memory == [("hf", None)]
    assert captured_build[-1]["planner_type"] == "claude_code"
    assert captured_build[-1]["model"] is None
    assert captured_finalize[-1].planner == "claude_code"
    assert captured_finalize[-1].model is None


def test_dashboard_task_override_codex_to_codex_lento_applies_code_mode_normalization(
    tmp_path, monkeypatch
):
    import copy
    from pathlib import Path

    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import PlannerResult
    from rpent.robots.prompt_bundle import PromptBundle
    from rpent.robots.robot_spec import RunConfig
    from rpent.session import EnvState
    from rpent.tools import Toolkit

    monkeypatch.setenv("CODEX_MODEL", "gpt-5-codex")
    monkeypatch.setattr(dashboard, "init_output_dir", lambda path, **kwargs: path)

    captured_build = []
    captured_finalize = []
    captured_task_args = []

    class _FakePlanner:
        def effective_system_prompt(self, base_prompt: str, toolkit=None) -> str:
            del toolkit
            return base_prompt

        def solve(self, **kwargs):
            del kwargs
            return PlannerResult(
                finish_result={"status": "success", "summary": "done"},
                stop_reason="finish",
            )

    class _StubToolkit(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )

    monkeypatch.setattr(
        dashboard,
        "build_planner",
        lambda planner_type, **kwargs: (
            captured_build.append({"planner_type": planner_type, **kwargs})
            or _FakePlanner()
        ),
    )
    monkeypatch.setattr(
        dashboard,
        "get_toolkit",
        lambda *args, **kwargs: _StubToolkit(tmp_path / "env"),
    )

    def _parse_config(a):
        captured_task_args.append(copy.deepcopy(a))
        return RunConfig(
            recipe_tag="demo",
            output_dir=Path(a.output_dir),
            prompt_vars={},
            task_desc={},
            use_memory=False,
        )

    spec = SimpleNamespace(
        name="libero",
        is_real_robot=False,
        supports_exploration=False,
        supports_human_interactive_exploration=False,
        supports_no_am=False,
        memory_repo_id="test/memory",
        prepare_memory=None,
        prompts=PromptBundle(
            system=lambda _: "sys",
            user=lambda _: "user",
            code_system=lambda _: "code_sys",
        ),
        prepare_prompt_vars=None,
        finalize_run=lambda ctx: captured_finalize.append(ctx),
        parse_config=_parse_config,
        init_runtime=lambda *args, **kwargs: ([], {}),
    )
    state = SimpleNamespace(
        task_replacement_requested=False,
        task_finalization_cancelled=False,
        session_state="running",
        operator_verdict=None,
        operator=None,
        emit=lambda event: None,
        bind_toolkit=lambda tk: None,
        unbind_toolkit=lambda tk: None,
    )

    # Simulate main.py setup for `--planner codex --dashboard` with raw memory_profile="hf", model=None.
    args = _build_argparser().parse_args(
        ["--robot", "libero", "--dashboard", "--planner", "codex"]
    )
    args.robot_name = "libero"
    args._explicit_policy_mode = None
    args.policy_mode = "tools"
    args.memory_profile = "hf"
    args.memory_dir = str(tmp_path / "prepared_mem")
    args.shared_mcp_servers = ()
    args._raw_base_args = copy.deepcopy(args)

    claimed = SimpleNamespace(
        number=1,
        request={"planner": "codex_lento"},
        output_dir=tmp_path / "to_codex_lento",
    )
    dashboard._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )

    task_args = captured_task_args[-1]
    assert task_args.policy_mode == "code"
    assert task_args.memory_profile == "local"
    assert task_args.memory_dir is None
    assert task_args.model == "gpt-5-codex"
    assert captured_build[-1]["planner_type"] == "codex_lento"
    assert captured_build[-1]["model"] == "gpt-5-codex"
    assert captured_finalize[-1].planner == "codex_lento"
    assert captured_finalize[-1].model == "gpt-5-codex"
    # Base session args remain unmutated.
    assert args.memory_profile == "hf"
    assert args.memory_dir == str(tmp_path / "prepared_mem")
    assert args.model is None
