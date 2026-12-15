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

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.planner.check import EXTERNALLY_CONFIGURED_PLANNERS

REPO_ROOT = Path(__file__).resolve().parents[4]
ROBOT_HELP_CASES = [
    ("libero", ("--suite", "--task", "--libero-type")),
    ("robocasa", ("--task-name", "--split", "--hi-res")),
    ("robotwin", ("--task-name", "--task-config", "--robotwin-assets-path")),
]


class ConfigCaptured(Exception):
    """Stop the CLI immediately after argument validation in routing tests."""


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
    "jsonschema",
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
            supports_no_am=name == "libero",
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
    assert "rpent-install.sh" in message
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
    assert "rpent-install.sh" in message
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
        "--env",
        "--planner",
        "--output-dir",
        "--record-trajectory",
        "--dashboard",
        "--tui",
    ):
        assert option in result.stdout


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
    robot_name, args = _capture_validated_args(
        monkeypatch,
        ["--robot", "libero"],
    )

    assert robot_name == "libero"
    assert args.robot_name == "libero"
    assert args.planner == "api"

    assert args.model is None
    assert args.max_turns == 100
    assert args.max_tokens == 8192
    assert args.reasoning_effort == "high"
    assert args.dashboard is False
    assert args.dashboard_host == "127.0.0.1"
    assert args.dashboard_port == 0
    assert args.dashboard_language == "en"
    assert args.memory_profile == "hf"
    assert args.record_trajectory is False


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
    argv = ["--robot", "libero", "--planner", planner]
    if explicit_effort is not None:
        argv.extend(["--reasoning-effort", explicit_effort])
    _, args = _capture_validated_args(monkeypatch, argv)

    expected = default_effort if explicit_effort is None else explicit_effort
    assert args.reasoning_effort == expected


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
            ["--robot", "libero", "--policy-mode", "code"],
            "requires nono",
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
    from rpent.cli import policy
    from rpent.code_policy import sandbox

    cli = _cli_module()
    parse_called = False
    if message == "requires nono":
        monkeypatch.setattr(sandbox.shutil, "which", lambda _: None)
    else:
        monkeypatch.setattr(policy, "nono", lambda: "/usr/bin/nono")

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
    """build_planner forwards base_url to the api model alone.

    Accepting the flag for these backends would drop it without a word, which is
    how a run ends up talking to an endpoint the user thought they had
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
            "applies to the 'api' planner only",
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
