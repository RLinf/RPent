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

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.planner.check import EXTERNALLY_CONFIGURED_PLANNERS
from rpent.robots import RunConfig
from rpent.utils.mcp_servers import McpServerSpec

REPO_ROOT = Path(__file__).resolve().parents[4]
ROBOT_HELP_CASES = [
    ("libero", ("--suite", "--task", "--libero-type")),
    ("robocasa", ("--task-name", "--split", "--hi-res")),
    ("robotwin", ("--task-name", "--task-config", "--robotwin-assets-path")),
]


class ConfigCaptured(Exception):
    """Stop the CLI immediately after argument validation in routing tests."""


@pytest.mark.parametrize("supported", [False, True])
@pytest.mark.parametrize("real_robot", [False, True])
def test_dashboard_uses_robot_owned_descriptor(
    monkeypatch, tmp_path, supported, real_robot
):
    from argparse import ArgumentParser
    from dataclasses import replace

    from robots.libero.robot_spec import get_robot_spec
    from rpent.cli import dashboard
    from rpent.dashboard import state

    spec = get_robot_spec()
    descriptor = {
        **spec.resolve_dashboard(SimpleNamespace()),
        "external_env": real_robot,
        "runtime_components": (
            {"name": "custom_policy", "label": "Policy", "scope": "shared"},
        ),
    }
    spec = replace(
        spec,
        resolve_dashboard=(lambda args: descriptor) if supported else None,
        is_real_robot=real_robot,
    )

    def capture_state(**kwargs):
        assert kwargs["dashboard_spec"] == descriptor
        raise ConfigCaptured

    monkeypatch.setattr(state, "DashboardState", capture_state)
    monkeypatch.setattr(dashboard, "init_output_dir", lambda path, **kw: path)
    args = SimpleNamespace(
        planner="api",
        model="test",
        output_dir=tmp_path,
        verbose=False,
        env_endpoint="http://localhost:8115" if real_robot else None,
    )
    with pytest.raises(ConfigCaptured if supported else SystemExit) as exc:
        dashboard.run_dashboard_session(args, spec, parser=ArgumentParser())
    if not supported:
        assert exc.value.code == 2


def _cli_module():
    from rpent.cli import main as cli

    return cli


def _run_cli_help(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    return subprocess.run(
        [sys.executable, "-m", "rpent.cli.main", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


# Packages that only the planner layer installs. Blocking them in a subprocess
# reproduces an environment that installed ``rpent`` without ``rpent[planner]``.
PLANNER_ONLY_PACKAGES = (
    "anthropic",
    "fastapi",
    "google",
    "huggingface_hub",
    "httpx",
    "mcp",
    "openai_codex",
    "prompt_toolkit",
    "pydantic_ai",
    "pydantic_ai_harness",
    "scipy",
    "uvicorn",
)


def _run_core_only_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    script = (
        "import sys\n"
        f"BLOCKED = {set(PLANNER_ONLY_PACKAGES)!r}\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ModuleNotFoundError(f'No module named {name!r}', name=name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "from rpent.cli.main import main\n"
        "sys.argv = ['rpent', *sys.argv[1:]]\n"
        "raise SystemExit(main())\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def _capture_validated_args(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> tuple[str, Any]:
    from rpent.cli import dashboard

    cli = _cli_module()
    captured: dict[str, Any] = {}

    def add_cli_args(parser, use_dashboard: bool) -> None:
        del use_dashboard
        parser.add_argument("--explore-sessions", type=int, default=1)

    def parse_config(args) -> None:
        captured["args"] = args
        raise ConfigCaptured

    def get_robot_spec(name: str):
        captured["robot_name"] = name
        return SimpleNamespace(
            name=name,
            add_cli_args=add_cli_args,
            parse_config=parse_config,
            supports_exploration=name == "libero",
            supports_human_interactive_exploration=False,
            is_real_robot=False,
            validate_args=None,
        )

    monkeypatch.setattr(
        cli, "enumerate_robots", lambda: ("libero", "robocasa", "robotwin")
    )
    monkeypatch.setattr(cli, "get_robot_spec", get_robot_spec)
    monkeypatch.setattr(
        dashboard,
        "run_dashboard_session",
        lambda args, robot_spec, *, parser: parse_config(args),
    )
    monkeypatch.setattr(sys, "argv", ["rpent", *argv])

    with pytest.raises(ConfigCaptured):
        cli.main()
    return captured["robot_name"], captured["args"]


def test_a_core_only_environment_reports_the_missing_planner_layer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _cli_module()
    monkeypatch.setattr(sys, "argv", ["rpent", "--robot", "libero"])
    monkeypatch.setattr(
        cli, "_missing_planner_module", lambda: cli._PLANNER_CORE_MODULE
    )

    assert cli.main() == 1

    message = capsys.readouterr().err
    assert "needs the planner layer" in message
    assert cli._PLANNER_CORE_MODULE in message
    assert 'pip install "rpent[planner]"' in message


def test_optional_planner_packages_do_not_block_a_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run without ``--tui`` or MCP needs only the planner core."""

    cli = _cli_module()

    def find_spec(name: str, *args: Any) -> object | None:
        return object() if name == cli._PLANNER_CORE_MODULE else None

    monkeypatch.setattr(cli, "find_spec", find_spec)

    assert cli._missing_planner_module() is None


def test_a_checkout_less_install_reports_the_missing_layer_before_argparse(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _cli_module()
    monkeypatch.setattr(sys, "argv", ["rpent", "--robot", "libero"])
    # A wheel install carries no ``robots`` package, so discovery finds none and
    # ``--robot`` names a value outside the choice list.
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ())
    monkeypatch.setattr(cli, "_missing_planner_module", lambda: "pydantic_ai")

    assert cli.main() == 1

    message = capsys.readouterr().err
    assert "needs the planner layer" in message
    assert "invalid choice" not in message


def test_a_planner_install_without_a_checkout_reports_the_missing_robots(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _cli_module()
    monkeypatch.setattr(sys, "argv", ["rpent", "--robot", "libero"])
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ())
    # With the planner layer installed the layer guard passes, so the missing
    # ``robots`` package is what ``--robot`` must explain.
    monkeypatch.setattr(cli, "_missing_planner_module", lambda: None)

    assert cli.main() == 1

    message = capsys.readouterr().err
    assert "found no robot components" in message
    # The remedy is the installer that builds a robot environment, not an
    # editable install of the core package.
    assert "rpent install --robot <name> --venv <venv>" in message
    assert "RPENT_REPO_ROOT" in message
    assert "invalid choice" not in message


@pytest.mark.parametrize(
    "argv",
    [
        ["rpent", "--robot", "libero", "--help"],
        ["rpent", "--robot=libero", "-h"],
    ],
)
def test_robot_help_without_a_checkout_reports_missing_robots_instead_of_invalid_choice(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    cli = _cli_module()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ())
    monkeypatch.setattr(cli, "_missing_planner_module", lambda: "pydantic_ai")

    assert cli.main() == 1

    message = capsys.readouterr().err
    assert "found no robot components" in message
    assert "rpent install --robot <name> --venv <venv>" in message
    assert "invalid choice" not in message


def test_help_names_the_robot_dependency_that_is_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _cli_module()
    monkeypatch.setattr(sys, "argv", ["rpent", "--robot", "robocasa", "--help"])

    def missing(_name):
        raise ModuleNotFoundError("No module named 'robosuite'", name="robosuite")

    monkeypatch.setattr(cli, "get_robot_spec", missing)

    assert cli.main() == 1

    message = capsys.readouterr().err
    assert "cannot load robot 'robocasa'" in message
    assert "robosuite" in message


def test_core_only_environment_keeps_help_working() -> None:
    result = _run_core_only_cli("--help")

    assert result.returncode == 0, result.stderr
    assert "RPent: Agentic Infrastructure for the Physical World" in result.stdout

    result = _run_core_only_cli("--robot", "libero")

    assert result.returncode == 1
    assert "needs the planner layer" in result.stderr
    assert 'pip install "rpent[planner]"' in result.stderr


def test_public_cli_help_runs_from_source_checkout_without_a_robot_runtime() -> None:
    result = _run_cli_help("--help")
    assert result.returncode == 0, result.stderr
    assert "RPent: Agentic Infrastructure for the Physical World" in result.stdout
    assert "with api, claude_code, or codex" in " ".join(result.stdout.split())
    for option in (
        "--robot",
        "--planner",
        "--output-dir",
        "--record-trajectory",
        "--dashboard",
        "--tui",
    ):
        assert option in result.stdout
    assert "--env" not in result.stdout


@pytest.mark.parametrize(
    ("robot_name", "robot_options"),
    ROBOT_HELP_CASES,
)
def test_public_robot_specific_help_exits_cleanly_and_includes_extension_options(
    robot_name: str,
    robot_options: tuple[str, ...],
) -> None:
    result = _run_cli_help("--robot", robot_name, "--help")

    assert result.returncode == 0, result.stderr
    assert all(option in result.stdout for option in robot_options)


def test_shared_cli_defaults_reach_robot_config_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.cli.policy import resolve_policy_options

    robot_name, args = _capture_validated_args(
        monkeypatch,
        ["--robot", "libero"],
    )

    assert robot_name == "libero"
    assert args.robot_name == "libero"
    assert args.planner == "api"

    assert args.model is None
    assert args.max_turns is None
    assert args.max_tokens == 8192
    assert args.reasoning_effort is None
    assert args.dashboard is False
    assert args.dashboard_host == "127.0.0.1"
    assert args.dashboard_port == 0
    assert args.dashboard_language == "en"
    assert args.memory_profile == "hf"
    assert args.record_trajectory is False

    resolved = resolve_policy_options(
        args, SimpleNamespace(name="libero", supports_no_am=True)
    )
    assert resolved.max_turns == 100
    assert resolved.reasoning_effort == "high"


@pytest.mark.parametrize(
    ("channel", "attribute"),
    [("--tui", "tui"), ("--interactive", "tui"), ("--dashboard", "dashboard")],
)
@pytest.mark.parametrize("planner", ["gemini_cli", "opencode"])
def test_acp_harness_interactive_modes_reach_robot_configuration(
    monkeypatch, channel, attribute, planner
):
    _, args = _capture_validated_args(
        monkeypatch, ["--robot", "libero", "--planner", planner, channel]
    )
    assert args.planner == planner
    assert getattr(args, attribute) is True


@pytest.mark.parametrize(
    ("planner", "default_effort"),
    [
        ("api", "high"),
        ("codex", "none"),
        ("claude_code", "none"),
        ("gemini_cli", "none"),
        ("opencode", "none"),
    ],
)
@pytest.mark.parametrize("explicit_effort", [None, "none", "low", "xhigh"])
def test_cli_reasoning_effort_defaults_and_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch,
    planner: str,
    default_effort: str,
    explicit_effort: str | None,
) -> None:
    from rpent.cli.policy import resolve_policy_options

    argv = ["--robot", "libero", "--planner", planner]
    if explicit_effort is not None:
        argv.extend(["--reasoning-effort", explicit_effort])
    _, args = _capture_validated_args(monkeypatch, argv)

    assert args.reasoning_effort == explicit_effort
    resolved = resolve_policy_options(
        args, SimpleNamespace(name="libero", supports_no_am=True)
    )
    expected = default_effort if explicit_effort is None else explicit_effort
    assert resolved.reasoning_effort == expected


def test_deprecated_env_alias_routes_to_the_same_robot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot_name, args = _capture_validated_args(
        monkeypatch,
        ["--env", "robocasa"],
    )

    assert robot_name == "robocasa"
    assert args.robot_name == "robocasa"
    assert args.env_name == "robocasa"


def test_tui_flag_reaches_args_and_interactive_alias_is_deprecated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, args = _capture_validated_args(monkeypatch, ["--robot", "libero", "--tui"])
    assert args.tui is True

    _, aliased = _capture_validated_args(
        monkeypatch, ["--robot", "libero", "--interactive"]
    )
    assert aliased.tui is True


def test_robot_and_env_aliases_are_mutually_exclusive(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = _cli_module()
    monkeypatch.setattr(
        cli, "enumerate_robots", lambda: ("libero", "robocasa", "robotwin")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["rpent", "--robot", "libero", "--env", "libero"],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
    assert "provide only one" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (
            ["--robot", "libero", "--dashboard", "--tui"],
            "cannot be used together",
        ),
        (
            ["--robot", "libero", "--dashboard", "--interactive"],
            "cannot be used together",
        ),
        (["--robot", "robocasa", "--explore"], "not supported for robot"),
        (
            ["--robot", "libero", "--policy-mode", "code", "--explore"],
            "cannot be used with --explore",
        ),
        (["--robot", "libero", "--no-am"], "--no-am requires --policy-mode code"),
        (
            ["--robot", "robocasa", "--policy-mode", "code", "--no-am"],
            "--no-am is not supported for robot",
        ),
        (
            ["--robot", "libero", "--policy-mode", "code", "--planner", "flash"],
            "cannot be used with --planner flash",
        ),
        (
            ["--robot", "libero", "--policy-mode", "code", "--code-timeout-s", "nan"],
            "--code-timeout-s must be finite and greater than 0",
        ),
        (
            ["--robot", "libero", "--policy-mode", "code", "--code-max-calls", "0"],
            "--code-max-calls must be greater than 0",
        ),
        (
            ["--robot", "libero", "--explore", "--memory-profile", "hf"],
            "cannot be used with --memory-profile hf",
        ),
        (
            ["--robot", "libero", "--explore", "--explore-sessions", "0"],
            "greater than 0",
        ),
        (
            [
                "--robot",
                "libero",
                "--memory-profile",
                "hf",
                "--memory-dir",
                "/offline/memory",
            ],
            "requires --memory-profile local or --explore",
        ),
    ],
)
def test_shared_cli_validation_stops_before_robot_runtime(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    message: str,
) -> None:
    cli = _cli_module()
    parse_called = False

    def add_cli_args(parser, use_dashboard: bool) -> None:
        del use_dashboard
        parser.add_argument("--explore-sessions", type=int, default=1)

    def parse_config(args) -> None:
        nonlocal parse_called
        del args
        parse_called = True

    monkeypatch.setattr(
        cli, "enumerate_robots", lambda: ("libero", "robocasa", "robotwin")
    )
    monkeypatch.setattr(
        cli,
        "get_robot_spec",
        lambda name: SimpleNamespace(
            name=name,
            add_cli_args=add_cli_args,
            parse_config=parse_config,
            supports_exploration=name == "libero",
            supports_no_am=name == "libero",
            supports_human_interactive_exploration=False,
            is_real_robot=False,
        ),
    )
    monkeypatch.setattr(sys, "argv", ["rpent", *argv])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err
    assert parse_called is False


@pytest.mark.parametrize(
    "planner",
    EXTERNALLY_CONFIGURED_PLANNERS,
)
def test_run_cli_rejects_base_url_for_the_backends_that_ignore_it(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    planner: str,
) -> None:
    """build_planner forwards base_url to the api planner alone.

    Accepting the flag for these other backends would drop it without a word,
    which is how a run ends up talking to an endpoint the user thought they had
    overridden.
    """
    cli = _cli_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--suite",
            "libero_object",
            "--task",
            "0",
            "--planner",
            planner,
            "--base-url",
            "https://gateway.example",
        ],
    )

    with pytest.raises(SystemExit):
        cli.main()

    assert "uses its existing backend configuration" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra_args", "expected_error"),
    [
        (["--planner", "api", "--context-window", "0"], "must be positive"),
        (
            ["--planner", "codex", "--context-window", "32768"],
            "is only supported for the 'api' planner or for 'codex' with --context-strategy reconstructed_history",
        ),
    ],
)
def test_run_cli_validates_context_window(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_error: str,
) -> None:
    cli = _cli_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--suite",
            "libero_object",
            "--task",
            "0",
            *extra_args,
        ],
    )

    with pytest.raises(SystemExit):
        cli.main()

    assert expected_error in capsys.readouterr().err


def test_cli_model_settings_accepts_json_and_file_for_api(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from rpent.planner.model_settings import ModelRequestOverrides

    _, args = _capture_validated_args(
        monkeypatch,
        [
            "--robot",
            "libero",
            "--planner",
            "api",
            "--model",
            "openai-chat:qwen3",
            "--model-settings",
            '{"temperature": 0.4, "parallel_tool_calls": false}',
        ],
    )
    assert args.model_overrides == ModelRequestOverrides(
        temperature=0.4, parallel_tool_calls=False
    )

    cfg = tmp_path / "settings.json"
    cfg.write_text('{"seed": 7, "omit_reasoning_effort": true}', encoding="utf-8")
    _, file_args = _capture_validated_args(
        monkeypatch,
        [
            "--robot",
            "libero",
            "--planner",
            "api",
            "--model",
            "openai-chat:qwen3",
            "--model-settings",
            f"@{cfg}",
        ],
    )
    assert file_args.model_overrides == ModelRequestOverrides(
        seed=7, omit_reasoning_effort=True
    )


def test_cli_model_settings_allows_extra_body_reasoning_effort_matching_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An omitted ``--reasoning-effort`` resolves to the api default ``high``."""
    from rpent.planner.model_settings import ModelRequestOverrides

    _, args = _capture_validated_args(
        monkeypatch,
        [
            "--robot",
            "libero",
            "--planner",
            "api",
            "--model",
            "anthropic:claude-sonnet-4-5",
            "--model-settings",
            '{"extra_body": {"reasoning_effort": "high"}}',
        ],
    )
    assert args.reasoning_effort is None
    assert args.model_overrides == ModelRequestOverrides(
        extra_body={"reasoning_effort": "high"}
    )


@pytest.mark.parametrize(
    ("extra_args", "expected_error"),
    [
        *[
            (
                [
                    "--planner",
                    planner,
                    "--model-settings",
                    '{"temperature": 0.2}',
                ],
                "applies to the 'api' planner only",
            )
            for planner in (
                "claude_code",
                "codex",
                "gemini_cli",
                "opencode",
                "flash",
            )
        ],
        (
            ["--planner", "api", "--model-settings", "{bad-json"],
            "must be valid JSON",
        ),
        (
            ["--planner", "api", "--model-settings", '{"unknown_param": 1}'],
            "unknown_param",
        ),
        (
            [
                "--planner",
                "api",
                "--model-settings",
                '{"extra_body": {"tool_choice": "none"}}',
            ],
            "extra_body must not set 'tool_choice'",
        ),
        (
            [
                "--planner",
                "api",
                "--reasoning-effort",
                "high",
                "--model-settings",
                '{"extra_body": {"reasoning_effort": "low"}}',
            ],
            "conflicts with --reasoning-effort",
        ),
        (
            [
                "--planner",
                "api",
                "--policy-mode",
                "code",
                "--context-strategy",
                "reconstructed_history",
                "--model-settings",
                '{"parallel_tool_calls": true}',
            ],
            "parallel_tool_calls=True is not supported by the stateless API planner",
        ),
    ],
)
def test_cli_model_settings_rejects_invalid_and_unsupported_inputs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_error: str,
) -> None:
    cli = _cli_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--suite",
            "libero_object",
            "--task",
            "0",
            *extra_args,
        ],
    )
    with pytest.raises(SystemExit):
        cli.main()
    assert expected_error in capsys.readouterr().err


def test_cli_reports_planner_build_rejections_as_usage_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """A backend that rejects a request combination must not traceback."""
    cli = _cli_module()

    def _reject(planner_type: str, **kwargs: Any) -> None:
        raise ValueError("parallel_tool_calls=True is not supported")

    monkeypatch.setattr(cli, "build_planner", _reject)
    # Keep the run off the HF memory corpus so it reaches the planner build.
    monkeypatch.setattr("rpent.memory.loading.prepare_run_memory", lambda *a, **k: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--suite",
            "libero_object",
            "--task",
            "0",
            "--output-dir",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit):
        cli.main()
    assert "parallel_tool_calls=True is not supported" in capsys.readouterr().err


def test_transcript_serialization_strips_nested_images_without_mutating_input() -> None:
    cli = _cli_module()
    messages = [
        {
            "role": "user",
            "metadata": {"turn": 1},
            "content": [
                {"type": "text", "text": "inspect"},
                {
                    "type": "image",
                    "source": {"type": "base64", "data": "sensitive-image"},
                },
                {
                    "nested": {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,sensitive"},
                    }
                },
            ],
        }
    ]
    before = copy.deepcopy(messages)

    serialized = cli._serialize_messages(messages)

    assert messages == before
    assert serialized[0]["metadata"] == {"turn": 1}
    assert serialized[0]["content"][0] == {"type": "text", "text": "inspect"}
    assert serialized[0]["content"][1] == {
        "type": "image",
        "source": {"_omitted_for_transcript": True},
    }
    assert serialized[0]["content"][2]["nested"] == {
        "type": "image_url",
        "image_url": {"_omitted_for_transcript": True},
    }
    assert "sensitive" not in repr(serialized)


@pytest.mark.parametrize("real_robot", [True, False])
def test_handoff_uses_robot_capability_not_name(tmp_path, monkeypatch, real_robot):
    cli = _cli_module()
    monkeypatch.setattr(
        cli, "get_robot_spec", lambda name: SimpleNamespace(is_real_robot=real_robot)
    )
    message = cli._handoff_message(tmp_path, 2, 3, robot_name="arbitrary_extension")
    assert ("operator-mediated" in message) is real_robot
    assert ("already restored a clean scene" in message) is not real_robot


@pytest.mark.parametrize(
    "options,tty", [(["--tui"], True), (["--dashboard"], True), ([], False)]
)
def test_real_robot_terminal_requirement_fails_before_runtime(
    monkeypatch, capsys, options, tty
):
    cli = _cli_module()
    spec = SimpleNamespace(
        is_real_robot=True,
        supports_human_interactive_exploration=False,
        resolve_dashboard=None,
        add_cli_args=lambda parser, use_dashboard: None,
    )
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("custom",))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: tty))
    monkeypatch.setattr(sys, "argv", ["rpent", "--robot", "custom", *options])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "operator confirmation" in capsys.readouterr().err


@pytest.mark.parametrize("explore", [False, True])
@pytest.mark.parametrize(
    "options,error,expected_effort",
    [
        ("--dashboard --planner codex", None, "none"),
        ("--dashboard --planner claude_code", None, "none"),
        ("--dashboard --planner api --model test", None, "high"),
        ("--dashboard --planner api --reasoning-effort none", None, "none"),
        ("--planner codex", "requires a TTY", "none"),
    ],
)
def test_human_operator_main_routes_dashboard_without_tty(
    monkeypatch, capsys, explore, options, error, expected_effort
):
    cli = _cli_module()
    from rpent.cli import dashboard as web
    from rpent.memory import loading

    spec = SimpleNamespace(
        name="custom",
        is_real_robot=True,
        supports_human_interactive_exploration=True,
        supports_exploration=True,
        resolve_dashboard=lambda args: {},
        add_cli_args=lambda parser, use_dashboard: None,
        validate_args=None,
    )
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("custom",))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(
        loading, "prepare_run_memory", lambda *a: pytest.fail("unexpected memory load")
    )
    argv = ["rpent", "--robot", "custom", *options.split()]
    monkeypatch.setattr(sys, "argv", argv + (["--explore"] if explore else []))
    if error is None:

        def run_dashboard_session(args, *a, **kw):
            from rpent.cli.policy import resolve_policy_options

            assert (
                resolve_policy_options(args, spec).reasoning_effort == expected_effort
            )
            return 73

        monkeypatch.setattr(web, "run_dashboard_session", run_dashboard_session)
        assert cli.main() == 73
    else:
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        assert error in capsys.readouterr().err


def test_handoff_message_lists_prior_attempts_deterministically(tmp_path: Path) -> None:
    cli = _cli_module()
    attempts = tmp_path / "attempts"
    attempts.mkdir()
    (attempts / "attempt_10_failed.json").write_text("{}")
    (attempts / "attempt_02_failed.json").write_text("{}")
    (attempts / "unrelated.json").write_text("{}")

    message = cli._handoff_message(
        tmp_path,
        session_number=2,
        session_max=4,
        robot_name="libero",
    )

    assert "agent 2 of up to 4" in message
    assert "2 attempt(s)" in message
    assert message.index("attempt_02_failed.json") < message.index(
        "attempt_10_failed.json"
    )
    assert "unrelated.json" not in message
    assert "memory inbox under wip/" in message


@pytest.mark.parametrize(
    ("interactive", "outcome", "record_trajectory"),
    [
        (False, "success", True),
        (True, "success", True),
        (False, "request_budget", False),
        (False, "request_budget", True),
        (True, "request_budget", True),
        (False, "response_truncated", True),
    ],
)
def test_full_cli_exploration_finalizes_memory_without_starting_gpu_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interactive: bool,
    outcome: str,
    record_trajectory: bool,
) -> None:
    cli = _cli_module()
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import PlannerResult
    from rpent.robots import PromptBundle, RobotSpec, RunConfig
    from rpent.session import EnvState
    from rpent.tools import Toolkit, common
    from rpent.tools.toolkit import ToolResult

    calls: dict[str, Any] = {}
    stores = []
    toolkits = []
    model_requests = 0

    class FakeMemoryManager:
        def merge_memory(self, **kwargs: Any) -> dict[str, int]:
            calls["merge_memory"] = kwargs
            return {"suite": 1}

    class FakeDaemon:
        stopped = False

        def stop(self) -> None:
            self.stopped = True

    class FakeToolkit(Toolkit):
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.closed = False
            super().__init__(
                dashboard_events=NullDashboardEventSink(), memory=FakeMemoryManager()
            )

        def _register_common_tools(self):
            self.add_tool(common.CommonTools.finish.with_handler(self.finish))

        def finish(self, **args: Any) -> ToolResult:
            self.calls.append(("finish", args))
            if outcome == "request_budget":
                return ToolResult(data={"error": "finish refused"})
            return ToolResult(
                data={
                    "_finish": True,
                    "status": args["status"],
                    "summary": args["summary"],
                },
            )

        def close(self) -> None:
            self.closed = True
            super().close()

        def solved(self) -> bool:
            return outcome != "request_budget" and any(
                name == "finish" for name, _ in self.calls
            )

        def write_recipe(self, recipe_tag: str) -> str:
            calls["write_recipe"] = recipe_tag
            return str(tmp_path / f"{recipe_tag}_recipe.jsonl")

    class ScriptedPlanner:
        def effective_system_prompt(self, base_prompt: str, toolkit: Any = None) -> str:
            del toolkit
            return base_prompt

        def solve(
            self,
            *,
            system_prompt: str,
            user_message: str,
            toolkit: FakeToolkit,
            max_turns: int,
            input_queue: Any = None,
            dashboard_interaction: Any = None,
        ) -> PlannerResult:
            calls["solve"] = {
                "system_prompt": system_prompt,
                "user_message": user_message,
                "max_turns": max_turns,
                "input_queue": input_queue,
                "dashboard_interaction": dashboard_interaction,
            }
            finish = toolkit.execute_tool(
                "finish",
                {"status": "success", "summary": "simulated task complete"},
            )
            return PlannerResult(
                finish_result=finish.data,
                messages=[{"role": "assistant", "content": "finished offline"}],
                stats={
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "tool_calls": 1,
                },
            )

    daemon = FakeDaemon()
    toolkit = FakeToolkit()
    planner = ScriptedPlanner()

    def add_cli_args(parser: Any, use_dashboard: bool) -> None:
        del use_dashboard
        parser.add_argument("--auto-merge-memory", action="store_true")
        parser.add_argument("--explore-sessions", type=int, default=1)
        parser.add_argument("--explore-attempts-per-session", type=int, default=2)

    def parse_config(args: Any) -> RunConfig:
        return RunConfig(
            recipe_tag="libero_s0",
            output_dir=Path(args.output_dir),
            prompt_vars={"memory_dir": args.memory_dir},
            task_desc={"robot": "libero"},
        )

    def init_runtime(*args: Any) -> tuple[list[FakeDaemon], dict[str, str]]:
        calls["init_runtime"] = args
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        return [daemon], {"runtime": "simulated"}

    robot_spec = RobotSpec(
        name="libero",
        prompts=PromptBundle(
            system=lambda variables: "simulated system prompt",
            user=lambda variables: "simulated user task",
        ),
        add_cli_args=add_cli_args,
        parse_config=parse_config,
        init_runtime=init_runtime,
        supports_exploration=True,
    )

    def build_planner(*args: Any, **kwargs: Any):
        calls["build_planner"] = (args, kwargs)
        calls["planner_count"] = calls.get("planner_count", 0) + 1
        if outcome != "success":
            from pydantic_ai.exceptions import UnexpectedModelBehavior
            from pydantic_ai.models.function import DeltaToolCall, FunctionModel

            from rpent.planner.api_loop import ApiAgentLoop

            async def stream(messages, info):
                nonlocal model_requests
                model_requests += 1
                if outcome == "response_truncated" and model_requests == 1:
                    raise UnexpectedModelBehavior(
                        "Model token limit (8192) exceeded before any response was "
                        "generated. Increase the `max_tokens` model setting, or "
                        "simplify the prompt to result in a shorter response that "
                        "will fit within the limit."
                    )
                yield {
                    0: DeltaToolCall(
                        name="finish",
                        json_args=json.dumps({"status": "success", "summary": "done"}),
                    )
                }

            return ApiAgentLoop(
                model=FunctionModel(stream_function=stream),
                dashboard_events=kwargs["dashboard_events"],
                interactive=interactive,
            )
        return planner

    def get_toolkit(*args: Any, **kwargs: Any) -> FakeToolkit:
        nonlocal toolkit
        calls["get_toolkit"] = (args, kwargs)
        toolkit = FakeToolkit()
        toolkits.append(toolkit)
        toolkit._state = EnvState(kwargs["state_output_dir"])
        stores.append(toolkit.state)
        return toolkit

    def reject_memory_sync(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"CPU-only smoke test tried to sync memory: {args!r}")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("libero",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: robot_spec)
    monkeypatch.setattr(cli, "build_planner", build_planner)
    monkeypatch.setattr(cli, "get_toolkit", get_toolkit)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(
        "rpent.cli.tui.start_interactive_reader",
        lambda *args, **kwargs: pytest.fail("API mode must use the native CLI"),
    )
    monkeypatch.setattr("rpent.memory.MemoryManager.sync", reject_memory_sync)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--explore",
            "--auto-merge-memory",
            "--memory-profile",
            "local",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--output-dir",
            str(tmp_path),
            "--codex-sandbox",
            "read-only",
            "--max-turns",
            "4",
            "--explore-sessions",
            "3" if outcome == "response_truncated" else "2",
            *(["--tui"] if interactive else []),
            *(["--record-trajectory"] if record_trajectory else []),
        ],
    )

    assert cli.main() == 0
    assert calls["build_planner"][1]["interactive"] is interactive
    assert calls["build_planner"][1]["codex_sandbox"] is None
    saved_tasks = {
        data["task_id"]: data
        for path in tmp_path.glob("**/trajectories/*/task.json")
        for data in [json.loads(path.read_text())["task"]]
    }
    if record_trajectory:
        assert len(saved_tasks) == len(stores)
        for store in stores:
            task = store.get_task()
            assert task.ended_at is not None
            assert saved_tasks[task.task_id]["status"] == task.status
        assert all(store.get_task().status == "completed" for store in stores)
        if outcome == "response_truncated":
            assert len(stores) == 2
            first_session = stores[0].get_task()
            assert first_session.stop_reason == "response_truncated"
            assert first_session.result.data["stop_info"]["category"] == "budget"
            assert first_session.result.data["error"].startswith(
                "planner response truncated"
            )
        if outcome == "request_budget":
            assert all(store.get_task().stop_reason == "tool_limit" for store in stores)
    else:
        assert all(store.get_task() is None for store in stores)
        assert all(store.planner_records() == [] for store in stores)
        assert not list(tmp_path.glob("**/trajectories"))
    assert toolkit.closed is True
    assert daemon.stopped is True
    assert calls["get_toolkit"][1]["runtime_kwargs"] == {"runtime": "simulated"}
    assert calls["get_toolkit"][1]["mode"] == "exploration"
    assert calls["get_toolkit"][1]["attempts_per_session"] == 2
    transcript = json.loads((tmp_path / "transcript_libero_s0.json").read_text())
    if outcome == "request_budget":
        assert calls["planner_count"] == 2
        assert [len(instance.calls) for instance in toolkits] == [4, 4]
        assert all(instance.closed for instance in toolkits)
        assert "write_recipe" not in calls
        assert calls["merge_memory"] == {
            "cell_tag": "libero_s0",
            "run_state_dir": tmp_path,
            "solved": False,
        }
        assert transcript["finish"] is None
        assert transcript["stats"]["turns_used"] == 4
        assert len([m for m in transcript["messages"] if m["role"] == "tool"]) == 8
        return

    assert calls["write_recipe"] == "libero_s0"
    assert calls["merge_memory"] == {
        "cell_tag": "libero_s0",
        "run_state_dir": tmp_path,
        "solved": True,
    }
    assert transcript["error"] is None
    if outcome == "response_truncated":
        assert calls["planner_count"] == 2
        assert model_requests == 2
        assert len([m for m in transcript["messages"] if m["role"] == "user"]) == 2
        return

    assert calls["solve"] == {
        "system_prompt": "simulated system prompt\n",
        "user_message": "simulated user task\n",
        "max_turns": 4,
        "input_queue": None,
        "dashboard_interaction": None,
    }
    assert toolkit.calls == [
        ("finish", {"status": "success", "summary": "simulated task complete"})
    ]
    assert transcript["robot"] == "libero"
    assert transcript["finish"] == {
        "_finish": True,
        "status": "success",
        "summary": "simulated task complete",
    }
    assert transcript["stats"]["tool_calls"] == 1
    assert transcript["messages"] == [
        {"role": "assistant", "content": "finished offline"}
    ]


@pytest.mark.parametrize(
    ("planner_name", "record_trajectory"),
    [
        ("api", False),
        ("api", True),
        ("claude_code", False),
        ("claude_code", True),
        ("codex", False),
        ("codex", True),
        ("flash", True),
    ],
)
@pytest.mark.parametrize(
    "planner_error", [None, "RuntimeError: Grasp not held; replay stopped"]
)
def test_full_cli_calls_robot_result_finalizer_without_robot_special_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planner_name: str,
    planner_error: str | None,
    record_trajectory: bool,
) -> None:
    cli = _cli_module()
    from rpent.evaluation import RunFinalizationContext, write_json_atomic
    from rpent.planner.base import PlannerResult
    from rpent.robots import PromptBundle, RobotSpec, RunConfig
    from rpent.session import EnvState
    from rpent.tools.common import CommonTools

    captured: list[RunFinalizationContext] = []
    capture_enabled = record_trajectory and planner_name != "flash"
    stop_info = {"reason": "backend_done", "category": "unknown"}

    class FakeDaemon:
        stopped = False

        def stop(self) -> None:
            self.stopped = True

    class FakeToolkit:
        memory = SimpleNamespace()
        closed = False
        state = EnvState(tmp_path / "state")
        drained = False

        def list_tools(self):
            """Return the finish tool for CLI trajectory capture."""
            assert capture_enabled
            return (CommonTools.finish,)

        def cancel_active_and_wait(self) -> None:
            self.drained = True

        def evaluation_metrics(self, *, success: bool | None) -> dict:
            assert self.drained and not self.closed and not daemon.stopped
            assert success is False
            return {"score": 40.0}

        def solved(self) -> bool:
            return False

        def close(self) -> None:
            self.closed = True

    class FakePlanner:
        def effective_system_prompt(self, base_prompt: str, toolkit: Any = None) -> str:
            del toolkit
            return base_prompt

        def solve(self, **kwargs: Any) -> PlannerResult:
            task = robot_toolkit.state.get_task()
            if capture_enabled:
                assert task.status == "running"
                assert task.config.data["system_prompt"] == kwargs["system_prompt"]
                assert task.instruction == kwargs["user_message"]
                assert task.config.data["tools"][0]["name"] == "finish"
            else:
                assert task is None
            return PlannerResult(
                finish_result={"status": "success", "summary": "planner claim"},
                messages=[],
                stats={"tool_calls": 0},
                error=planner_error,
                stop_info=stop_info,
                stop_reason="request_limit",
            )

    def add_cli_args(parser: Any, use_dashboard: bool) -> None:
        del use_dashboard
        parser.add_argument("--task-name", required=True)
        parser.add_argument("--seed", type=int, default=0)

    def parse_config(args: Any) -> RunConfig:
        return RunConfig(
            recipe_tag=f"{args.task_name}_s{args.seed}",
            output_dir=Path(args.output_dir),
            prompt_vars={"memory_dir": args.memory_dir},
            task_desc={"task_name": args.task_name, "seed": args.seed},
        )

    def finalize_run(context: RunFinalizationContext) -> Path:
        captured.append(context)
        assert robot_toolkit.closed is True
        if capture_enabled:
            task = robot_toolkit.state.get_task()
            assert task.status == ("failed" if planner_error else "completed")
            assert task.result.data["environment_success"] is False
            assert task.instruction == "task\n"
            assert task.config.data["arguments"]["planner"] == planner_name
            assert task.config.data["arguments"]["record_trajectory"] is True
            assert task.config.data["run"]["output_dir"] == str(tmp_path)
            saved_task = json.loads(
                (robot_toolkit.state.trajectory_dir / "task.json").read_text()
            )["task"]
            assert saved_task["task_id"] == task.task_id
            assert saved_task["status"] == task.status
            assert saved_task["config"]["data"]["system_prompt"] == "system\n"
            assert saved_task["config"]["data"]["tools"] == [
                {
                    "name": "finish",
                    "description": CommonTools.finish.description,
                    "input_schema": CommonTools.finish.input_schema,
                    "readonly": CommonTools.finish.readonly,
                }
            ]
        else:
            assert robot_toolkit.state.get_task() is None
            assert not (tmp_path / "state" / "trajectories").exists()
        return write_json_atomic(
            context.output_dir / "result.json",
            {
                "robot": context.robot_name,
                "task": dict(context.task_desc),
                "success": context.environment_success,
                "score": context.environment_metrics["score"],
                "planner_claim": context.finish_result,
            },
        )

    daemon = FakeDaemon()
    robot_toolkit = FakeToolkit()
    robot_spec = RobotSpec(
        name="testrobot",
        prompts=PromptBundle(
            system=lambda variables: "system",
            user=lambda variables: "task",
        ),
        add_cli_args=add_cli_args,
        parse_config=parse_config,
        init_runtime=lambda *args: ([daemon], {"runtime": "simulated"}),
        finalize_run=finalize_run,
        run_flash=lambda *args: {},
    )

    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: robot_spec)
    monkeypatch.setattr(cli, "build_planner", lambda *args, **kwargs: FakePlanner())
    monkeypatch.setattr(cli, "get_toolkit", lambda *args, **kwargs: robot_toolkit)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--task-name",
            "OpenDrawer",
            "--seed",
            "1",
            "--planner",
            planner_name,
            *(["--record-trajectory"] if record_trajectory else []),
            "--model",
            "gpt-5.5",
            "--reasoning-effort",
            "xhigh",
            "--planner-timeout-s",
            "1800",
            "--memory-profile",
            "local",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--output-dir",
            str(tmp_path),
        ],
    )

    assert cli.main() == (1 if planner_error else 0)
    transcript = json.loads((tmp_path / "transcript_OpenDrawer_s1.json").read_text())
    assert transcript["error"] == planner_error

    assert len(captured) == 1
    context = captured[0]
    assert context.robot_name == "testrobot"
    assert context.environment_success is False
    assert context.environment_metrics == {"score": 40.0}
    assert context.agent_error == planner_error
    assert context.planner == planner_name
    assert context.model == "gpt-5.5"
    assert context.reasoning_effort == "xhigh"
    assert context.max_turns == 100
    assert context.planner_timeout_s == 1800
    assert context.stats == {"tool_calls": 0}
    assert context.stop_info == stop_info
    assert context.stop_reason == "request_limit"
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8")) == {
        "robot": "testrobot",
        "task": {"task_name": "OpenDrawer", "seed": 1},
        "success": False,
        "score": 40.0,
        "planner_claim": {"status": "success", "summary": "planner claim"},
    }
    assert robot_toolkit.closed is True
    assert daemon.stopped is True


def test_full_cli_renders_code_prompt_with_the_robot_tool_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = _cli_module()
    from rpent.planner.base import PlannerResult
    from rpent.robots import PromptBundle, RobotSpec
    from rpent.session import EnvState
    from rpent.tools import Toolkit, ToolResult, tool

    @tool(readonly=True)
    def inspect_scene() -> ToolResult:
        """Inspect the scene."""
        return ToolResult(data={})

    def make_toolkit(name, *, dashboard_events, config, runtime_kwargs):
        assert not config.use_memory
        assert runtime_kwargs == {"scene": "drawer"}
        toolkit = Toolkit(
            dashboard_events=dashboard_events,
            state=EnvState(config.output_dir),
            memory=None,
        )
        toolkit.add_tool(inspect_scene)
        return toolkit

    def solve(*, system_prompt, toolkit, **kwargs):
        assert "Inspect the drawer." in system_prompt
        assert "robo.inspect_scene(" in system_prompt
        assert {item.name for item in toolkit.list_tools()} == {"python"}
        return PlannerResult(finish_result=None, messages=[], stats={}, error=None)

    spec = RobotSpec(
        name="testrobot",
        prompts=PromptBundle(
            system=lambda variables: "tools mode",
            user=lambda variables: "task",
            code_system=lambda variables: "Inspect the {{scene}}.",
        ),
        add_cli_args=lambda parser, use_dashboard: None,
        parse_config=lambda args: RunConfig("trial", tmp_path, {}, {}),
        init_runtime=lambda *args: ([], {"scene": "drawer"}),
        prepare_prompt_vars=lambda args, config, runtime: runtime,
    )
    monkeypatch.setattr(cli, "enumerate_robots", lambda: (spec.name,))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "get_toolkit", make_toolkit)
    monkeypatch.setattr(
        cli, "build_planner", lambda *a, **kw: SimpleNamespace(solve=solve)
    )
    monkeypatch.setattr(
        sys, "argv", ["rpent", "--robot", spec.name, "--policy-mode", "code"]
    )

    assert cli.main() == 0
    transcript = json.loads((tmp_path / "transcript_trial.json").read_text())
    assert transcript["policy_mode"] == "code"
    assert transcript["error"] is None


def test_prompt_hook_failure_stops_the_started_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hook runs after ``init_runtime`` and before the agent-loop cleanup."""
    cli = _cli_module()
    from rpent.robots import PromptBundle, RobotSpec, RunConfig

    class FakeDaemon:
        stopped = False

        def stop(self) -> None:
            self.stopped = True

    def add_cli_args(parser: Any, use_dashboard: bool) -> None:
        del use_dashboard
        parser.add_argument("--task-name", required=True)

    def parse_config(args: Any) -> RunConfig:
        return RunConfig(
            recipe_tag=args.task_name,
            output_dir=Path(args.output_dir),
            prompt_vars={"memory_dir": args.memory_dir},
            task_desc={"task_name": args.task_name},
        )

    def prepare_prompt_vars(*args: Any) -> dict[str, Any]:
        raise RuntimeError("capability probe failed")

    daemon = FakeDaemon()
    robot_spec = RobotSpec(
        name="testrobot",
        prompts=PromptBundle(
            system=lambda variables: "system",
            user=lambda variables: "task",
        ),
        add_cli_args=add_cli_args,
        parse_config=parse_config,
        init_runtime=lambda *args: ([daemon], {"runtime": "simulated"}),
        prepare_prompt_vars=prepare_prompt_vars,
    )

    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: robot_spec)
    monkeypatch.setattr(cli, "build_planner", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--task-name",
            "OpenDrawer",
            "--memory-profile",
            "local",
            "--output-dir",
            str(tmp_path),
        ],
    )

    with pytest.raises(RuntimeError, match="capability probe failed"):
        cli.main()

    assert daemon.stopped is True


def test_main_cleans_up_daemons_clients_and_operator_on_await_first_prompt_interrupt(
    tmp_path, monkeypatch
):
    """F6: Ctrl-C during await_first_prompt() must close runtime clients and stop daemons in reverse order."""
    import argparse

    import rpent.cli.main as cli
    from rpent.robots.prompt_bundle import PromptBundle
    from rpent.robots.robot_spec import RobotSpec

    order: list[str] = []

    class _OrderedDaemon:
        def __init__(self, name: str) -> None:
            self.name = name

        def stop(self) -> None:
            order.append(f"daemon:{self.name}")

    class _ClosableRuntimeClient:
        def close(self) -> None:
            order.append("client:wam")

    def add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool = False):
        del use_dashboard
        parser.add_argument("--task-name", required=True)

    def parse_config(args: Any) -> RunConfig:
        return RunConfig(
            recipe_tag=args.task_name,
            output_dir=Path(args.output_dir),
            prompt_vars={"memory_dir": args.memory_dir},
            task_desc={"task_name": args.task_name},
        )

    robot_spec = RobotSpec(
        name="testrobot",
        prompts=PromptBundle(
            system=lambda variables: "system",
            user=lambda variables: "task",
        ),
        add_cli_args=add_cli_args,
        parse_config=parse_config,
        init_runtime=lambda *args: (
            [_OrderedDaemon("first"), _OrderedDaemon("second")],
            {"wam_client": _ClosableRuntimeClient()},
        ),
    )

    import rpent.cli.tui as tui

    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: robot_spec)
    monkeypatch.setattr(cli, "build_planner", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(tui, "start_interactive_reader", lambda *a, **kw: None)
    monkeypatch.setattr(
        tui,
        "start_first_prompt_resolver",
        lambda *a, **kw: lambda: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c")),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "testrobot",
            "--task-name",
            "OpenDrawer",
            "--planner",
            "claude_code",
            "--memory-profile",
            "local",
            "--tui",
            "--output-dir",
            str(tmp_path),
        ],
    )

    with pytest.raises(KeyboardInterrupt, match="ctrl-c"):
        cli.main()

    assert order == ["client:wam", "daemon:second", "daemon:first"]


@pytest.mark.parametrize("dashboard", [False, True])
@pytest.mark.parametrize(
    "options, message",
    [
        (["--memory-repo", ""], "expected owner/repo"),
        (
            ["--memory-repo", "team/memory", "--memory-profile", "local"],
            "--memory-repo requires HF evaluation",
        ),
        (
            ["--memory-repo", "team/memory", "--explore"],
            "--memory-repo requires HF evaluation",
        ),
    ],
)
def test_invalid_memory_source_fails_before_startup(
    dashboard, options, message, monkeypatch, capsys
):
    from rpent.cli import dashboard as dashboard_cli
    from rpent.memory import loading

    cli = _cli_module()

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid memory options must fail before download or startup")

    monkeypatch.setattr(loading, "prepare_run_memory", unexpected)
    monkeypatch.setattr(dashboard_cli, "run_dashboard_session", unexpected)
    task = ["--dashboard"] if dashboard else ["--suite", "libero_object", "--task", "0"]
    monkeypatch.setattr(sys, "argv", ["rpent", "--robot", "libero", *task, *options])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_shared_mcp_servers_merge_into_run_config(tmp_path: Path) -> None:
    cli = _cli_module()

    run_config = RunConfig(
        recipe_tag="run",
        output_dir=tmp_path,
        prompt_vars={},
        task_desc={},
    )
    shared = (McpServerSpec(name="lights", url="https://lights.example/mcp"),)

    merged = cli._with_shared_mcp_servers(run_config, shared)

    assert merged.mcp_servers == shared
    assert run_config.mcp_servers == ()


def test_shared_mcp_servers_reject_collision_with_robot_config(tmp_path: Path) -> None:
    cli = _cli_module()

    run_config = RunConfig(
        recipe_tag="run",
        output_dir=tmp_path,
        prompt_vars={},
        task_desc={},
        mcp_servers=(McpServerSpec(name="web", url="https://robot.example/mcp"),),
    )
    shared = (McpServerSpec(name="web", url="https://shared.example/mcp"),)

    with pytest.raises(ValueError, match="duplicate MCP server name 'web'"):
        cli._with_shared_mcp_servers(run_config, shared)


def test_cli_loads_mcp_config_and_merges_with_robot_servers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cli = _cli_module()
    shared = tmp_path / "mcp.yaml"
    shared.write_text(
        "mcp_servers:\n"
        "  power:\n"
        "    url: http://127.0.0.1:8765/mcp\n"
        "    tools: [read_power_meter]\n"
    )
    captured_configs: list[RunConfig] = []

    def add_cli_args(parser, use_dashboard: bool) -> None:
        del use_dashboard
        parser.add_argument("--suite", default="s")

    def parse_config(args) -> RunConfig:
        del args
        return RunConfig(
            recipe_tag="run",
            output_dir=tmp_path / "out",
            prompt_vars={},
            task_desc={},
            mcp_servers=(McpServerSpec(name="dock", url="http://127.0.0.1:8766/mcp"),),
        )

    def fake_get_toolkit(name: str, **kwargs: Any) -> Any:
        del name
        captured_configs.append(kwargs["config"])
        raise RuntimeError("stop after toolkit capture")

    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("libero",))
    monkeypatch.setattr(cli, "get_toolkit", fake_get_toolkit)
    monkeypatch.setattr(
        cli,
        "get_robot_spec",
        lambda name: SimpleNamespace(
            name=name,
            add_cli_args=add_cli_args,
            parse_config=parse_config,
            init_runtime=lambda *args: ([], {}),
            prepare_memory=None,
            prepare_prompt_vars=None,
            prompts=SimpleNamespace(render=lambda *args, **kwargs: "prompt"),
            validate_args=None,
            resolve_dashboard=None,
            finalize_run=None,
            supports_exploration=False,
            supports_human_interactive_exploration=False,
            is_real_robot=False,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--planner",
            "gemini_cli",
            "--memory-profile",
            "local",
            "--mcp-config",
            str(shared),
        ],
    )

    assert cli.main() == 1
    assert len(captured_configs) == 1
    assert [spec.name for spec in captured_configs[0].mcp_servers] == ["dock", "power"]
    assert captured_configs[0].mcp_servers[1].tools == ("read_power_meter",)


def test_cli_rejects_mcp_config_with_flash_planner(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    cli = _cli_module()
    started = False

    def init_runtime(*args: Any) -> tuple[list[Any], dict[str, Any]]:
        nonlocal started
        started = True
        return [], {}

    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("libero",))
    monkeypatch.setattr(
        cli,
        "get_robot_spec",
        lambda name: SimpleNamespace(
            name=name,
            add_cli_args=lambda parser, use_dashboard: None,
            parse_config=lambda args: RunConfig(
                recipe_tag="run",
                output_dir=tmp_path / "out",
                prompt_vars={},
                task_desc={},
            ),
            init_runtime=init_runtime,
            run_flash=object(),
            validate_args=None,
            resolve_dashboard=None,
            supports_exploration=False,
            supports_human_interactive_exploration=False,
            is_real_robot=False,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--planner",
            "flash",
            "--mcp-config",
            str(tmp_path / "mcp.yaml"),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 2
    assert (
        "--mcp-config is not supported with --planner flash" in capsys.readouterr().err
    )
    assert started is False


def test_cli_rejects_a_missing_mcp_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    cli = _cli_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--suite",
            "libero_object",
            "--task",
            "0",
            "--seed",
            "0",
            "--mcp-config",
            str(tmp_path / "missing.yaml"),
        ],
    )

    with pytest.raises(SystemExit):
        cli.main()

    assert "MCP config not found" in capsys.readouterr().err


def test_main_applies_reconstructed_history_early_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.cli import policy as cli_policy

    _name, args = _capture_validated_args(
        monkeypatch,
        [
            "--robot",
            "libero",
            "--planner",
            "codex",
            "--policy-mode",
            "code",
            "--context-strategy",
            "reconstructed_history",
        ],
    )
    assert args.max_turns is None
    assert args.code_timeout_s is None
    assert args.code_max_calls is None
    assert args.reasoning_effort is None
    assert args.codex_sandbox is None

    resolved = cli_policy.resolve_policy_options(
        args,
        SimpleNamespace(
            name="libero",
            supports_no_am=True,
            supports_human_interactive_exploration=False,
        ),
    )
    assert resolved.max_turns == 120
    assert resolved.code_timeout_s == 600.0
    assert resolved.code_max_calls == 32
    assert resolved.reasoning_effort == "high"
    assert resolved.codex_sandbox == "read-only"


def test_main_forwards_resolved_policy_to_build_planner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from rpent.planner.model_settings import ModelRequestOverrides
    from rpent.robots.prompt_bundle import PromptBundle

    cli = _cli_module()
    captured_build: dict[str, Any] = {}

    def _add_cli_args(parser, use_dashboard: bool) -> None:
        del use_dashboard

    def _parse_config(args) -> RunConfig:
        return RunConfig(
            recipe_tag="demo",
            output_dir=tmp_path / "out",
            prompt_vars={},
            task_desc={},
            use_memory=False,
        )

    def _build_planner(planner_type: str, **kwargs: Any) -> Any:
        captured_build["planner_type"] = planner_type
        captured_build.update(kwargs)
        raise ConfigCaptured

    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("libero",))
    monkeypatch.setattr(
        cli,
        "get_robot_spec",
        lambda name: SimpleNamespace(
            name=name,
            add_cli_args=_add_cli_args,
            parse_config=_parse_config,
            supports_exploration=False,
            supports_human_interactive_exploration=False,
            supports_no_am=True,
            is_real_robot=False,
            validate_args=None,
            resolve_dashboard=None,
            prompts=PromptBundle(
                system=lambda _: "sys",
                user=lambda _: "user",
                code_system=lambda _: "code_sys",
            ),
            prepare_prompt_vars=None,
            prepare_memory=None,
            init_runtime=lambda *a, **kw: ([], {}),
            finalize_run=None,
        ),
    )
    monkeypatch.setattr(cli, "init_output_dir", lambda path, **kw: path)
    monkeypatch.setattr(cli, "build_planner", _build_planner)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--planner",
            "api",
            "--model",
            "openai:gpt-5.4",
            "--policy-mode",
            "code",
            "--context-strategy",
            "reconstructed_history",
            "--model-settings",
            '{"temperature": 0.4, "parallel_tool_calls": false}',
        ],
    )

    with pytest.raises(ConfigCaptured):
        cli.main()

    assert captured_build["planner_type"] == "api"
    assert captured_build["context_strategy"] == "reconstructed_history"
    assert captured_build["codex_sandbox"] is None
    assert captured_build["model_overrides"] == ModelRequestOverrides(
        temperature=0.4, parallel_tool_calls=False
    )


def test_exploration_handoff_forwards_model_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from rpent.planner.model_settings import ModelRequestOverrides

    cli = _cli_module()
    overrides = ModelRequestOverrides(temperature=0.2)
    captured: dict[str, Any] = {}

    def _build_planner(planner_type: str, **kwargs: Any) -> Any:
        captured["planner_type"] = planner_type
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(cli, "build_planner", _build_planner)
    output_dir = tmp_path / "session"
    output_dir.mkdir()
    args = SimpleNamespace(
        planner="api",
        robot_name="libero",
        policy_mode="tools",
        base_url=None,
        model="openai:gpt-5.4",
        max_tokens=1024,
        context_window=None,
        planner_timeout_s=None,
        claude_code_max_budget_usd=None,
        no_images=False,
        tui=False,
        model_overrides=overrides,
    )

    planner, message = cli._start_continuation_session(
        args,
        output_dir=output_dir,
        recipe_tag="demo",
        dashboard_events=None,
        prompt_vars={},
        session_number=2,
        session_max=3,
        reasoning_effort="high",
    )

    assert planner is not None
    assert message
    assert captured["planner_type"] == "api"
    assert captured["model_overrides"] == overrides


def test_main_records_adapted_system_prompt_and_normalized_policy_in_task_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from contextlib import contextmanager

    from rpent.planner.base import Planner, PlannerResult
    from rpent.planner.context import ReconstructedHistoryStrategy
    from rpent.planner.context.reconstructed_history import (
        RECONSTRUCTED_HISTORY_FORMAT_PROMPT,
    )
    from rpent.robots.prompt_bundle import PromptBundle

    cli = _cli_module()
    captured_task: dict[str, Any] = {}

    def _add_cli_args(parser, use_dashboard: bool) -> None:
        del use_dashboard

    def _parse_config(args) -> RunConfig:
        del args
        return RunConfig(
            recipe_tag="demo",
            output_dir=tmp_path / "out",
            prompt_vars={},
            task_desc={},
            use_memory=False,
        )

    @contextmanager
    def _planner_policy(
        toolkit, args, state_dir, prompt_vars, *, policy=None, **kwargs
    ):
        del toolkit, args, state_dir, policy, kwargs
        fake_tools = SimpleNamespace(list_tools=lambda: ())
        yield fake_tools, {**prompt_vars, "code_policy_api": ""}

    def _start_planner_task(state, **kwargs: Any) -> Any:
        del state
        captured_task.update(kwargs)
        return None

    def _init_output_dir(path: Path, **kw: Any) -> Path:
        del kw
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("libero",))
    monkeypatch.setattr(
        cli,
        "get_robot_spec",
        lambda name: SimpleNamespace(
            name=name,
            add_cli_args=_add_cli_args,
            parse_config=_parse_config,
            supports_exploration=False,
            supports_human_interactive_exploration=False,
            supports_no_am=True,
            is_real_robot=False,
            validate_args=None,
            resolve_dashboard=None,
            prompts=PromptBundle(
                system=lambda _: "sys",
                user=lambda _: "user",
                code_system=lambda _: "code_sys",
            ),
            prepare_prompt_vars=None,
            prepare_memory=None,
            init_runtime=lambda *a, **kw: ([], {}),
            finalize_run=None,
        ),
    )

    class _FakePlanner(Planner):
        def effective_system_prompt(self, system_prompt: str) -> str:
            return ReconstructedHistoryStrategy().adapt_system_prompt(system_prompt)

        def solve(self, **skw: Any) -> PlannerResult:
            del skw
            return PlannerResult(stats={}, error=None, finish_result={"summary": "ok"})

    monkeypatch.setattr(cli, "init_output_dir", _init_output_dir)
    monkeypatch.setattr(cli, "build_planner", lambda *a, **kw: _FakePlanner())
    monkeypatch.setattr(
        cli,
        "get_toolkit",
        lambda *a, **kw: SimpleNamespace(
            memory=None, state=object(), list_tools=lambda: (), close=lambda: None
        ),
    )
    monkeypatch.setattr(cli, "planner_policy", _planner_policy)
    monkeypatch.setattr(
        "rpent.session.planner_capture.start_planner_task", _start_planner_task
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--planner",
            "codex",
            "--policy-mode",
            "code",
            "--context-strategy",
            "reconstructed_history",
            "--codex-sandbox",
            "read-only",
            "--record-trajectory",
        ],
    )

    assert cli.main() == 0

    assert RECONSTRUCTED_HISTORY_FORMAT_PROMPT in captured_task["system_prompt"]
    assert (
        captured_task["config"]["arguments"]["context_strategy"]
        == "reconstructed_history"
    )
    assert captured_task["config"]["arguments"]["codex_sandbox"] == "read-only"


def test_negative_explore_attempts_per_session_rejected_outside_explore_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from rpent.robots.prompt_bundle import PromptBundle
    from rpent.robots.robot_spec import RobotSpec

    cli = _cli_module()

    def _add_cli_args(parser: Any, use_dashboard: bool) -> None:
        del use_dashboard
        parser.add_argument("--explore-attempts-per-session", type=int, default=2)

    def _parse_config(args: Any) -> RunConfig:
        return RunConfig(
            recipe_tag="libero_s0",
            output_dir=tmp_path / "run",
            prompt_vars={},
            task_desc={"robot": "libero"},
        )

    robot_spec = RobotSpec(
        name="libero",
        prompts=PromptBundle(system=lambda _: "sys", user=lambda _: "user"),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=lambda *a, **kw: pytest.fail("init_runtime should not run"),
        supports_exploration=True,
    )
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: robot_spec)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--explore-attempts-per-session",
            "-1",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 2
    assert (
        "--explore-attempts-per-session must be nonnegative" in capsys.readouterr().err
    )
