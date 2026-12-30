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

"""Unified zero-dependency CLI dispatcher for ``rpent``.

Routes ``rpent <subcommand>`` across environment management (``install``,
``list``, ``check``, ``doctor``), task execution (``run``), and utilities
(``check-llm``, ``memory``, ``flywheel``), while keeping legacy
``rpent --robot <name> ...`` invocations backward compatible.

This module imports only the Python standard library at top level so it can be
invoked directly by the zero-dependency ``rpent-cli`` launcher before any
virtual environment exists.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from rpent.cli.checkout import CheckoutNotFoundError, exec_process, resolve_checkout

INSTALL_SUBCOMMANDS = frozenset({"install", "list", "check", "doctor"})
RUNTIME_SUBCOMMANDS = frozenset({"run", "check-llm", "memory", "flywheel"})
ALL_SUBCOMMANDS = INSTALL_SUBCOMMANDS | RUNTIME_SUBCOMMANDS

_REEXEC_ENV = "RPENT_CLI_REEXEC"
# Mirrors rpent.install.installer.default_venv without importing installer deps.
_DEFAULT_VENV_DIR = Path(".rpent") / "venvs"


def _package_version() -> str:
    for dist in ("rpent", "rpent-cli"):
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "0.1.0"


def _print_help() -> None:
    sys.stdout.write(
        "usage: rpent <command> [--venv DIR] [options]\n"
        "       rpent --robot <name> [options]  (deprecated; use `rpent run --robot ...`)\n"
        "\n"
        "Unified CLI for RPent environment management, task execution, and tools.\n"
        "\n"
        "Environment commands:\n"
        "  install     Install robot, simulator, model, tool, or infra components\n"
        "  list        List available components and requirements\n"
        "  check       Validate component manifests and resolutions\n"
        "  doctor      Diagnose an installed virtual environment\n"
        "\n"
        "Task & tool commands:\n"
        "  run         Run an RPent robot task or Dashboard\n"
        "  check-llm   Verify planner LLM connectivity and credentials\n"
        "  memory      Validate, merge, or reindex local task memory\n"
        "  flywheel    Export recorded trajectories for VLA or VLM training\n"
        "\n"
        "Options:\n"
        "  --venv DIR     Target virtual environment (re-execs runtime commands in DIR;\n"
        "                 `rpent run --robot <name>` auto-detects its default env)\n"
        "  -V, --version  Show RPent version and exit\n"
        "  -h, --help     Show this help message and exit\n"
        "\n"
        "Run `rpent <command> --help` for command-specific options.\n"
    )
    sys.stdout.flush()


def _venv_python(venv: Path) -> Path:
    unix = venv / "bin" / "python"
    if unix.exists():
        return unix
    return venv / "Scripts" / "python.exe"


def _extract_robot_name(args: Sequence[str]) -> str | None:
    """Return the robot name passed via ``--robot`` or ``--env`` before ``--``."""
    robot: str | None = None
    idx = 0
    items = list(args)
    while idx < len(items):
        token = items[idx]
        if token == "--":
            break
        if token in ("--robot", "--env"):
            if idx + 1 < len(items):
                robot = items[idx + 1]
                idx += 2
                continue
            break
        if token.startswith("--robot="):
            robot = token.split("=", 1)[1]
        elif token.startswith("--env="):
            robot = token.split("=", 1)[1]
        idx += 1
    if not robot or robot.startswith("-"):
        return None
    if robot in {".", ".."} or "/" in robot or "\\" in robot:
        return None
    return robot


def _default_robot_venv(robot_name: str | None, repo_root: Path | None) -> Path | None:
    """Return the checkout's default ``robot-<name>`` virtualenv if installed."""
    if robot_name is None or repo_root is None:
        return None
    target = robot_name if robot_name.startswith("robot-") else f"robot-{robot_name}"
    candidate = repo_root / _DEFAULT_VENV_DIR / target
    return candidate if _venv_python(candidate).exists() else None


def _venv_site_packages(venv: Path) -> list[Path]:
    """Return existing site-packages directories inside ``venv``."""
    dirs: list[Path] = []
    lib_dir = venv / "lib"
    if lib_dir.is_dir():
        dirs.extend(
            p for p in sorted(lib_dir.glob("python*/site-packages")) if p.is_dir()
        )
    win_site = venv / "Lib" / "site-packages"
    if win_site.is_dir():
        dirs.append(win_site)
    return dirs


def _venv_has_package(venv: Path, package: str) -> bool:
    """Return whether ``venv`` installs top-level module or package ``package``."""
    for site in _venv_site_packages(venv):
        if (site / package).is_dir() or (site / f"{package}.py").is_file():
            return True
    return False


def _venv_has_component(venv: Path, component: str) -> bool:
    """Return whether ``venv``'s installation fingerprint records ``component``."""
    fingerprint = venv / "rpent-install.json"
    if not fingerprint.is_file():
        return False
    try:
        data = json.loads(fingerprint.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    targets = data.get("targets")
    components = data.get("components")
    return (isinstance(targets, list) and component in targets) or (
        isinstance(components, dict) and component in components
    )


def _installed_default_venvs(repo_root: Path) -> list[Path]:
    """Return installed default checkout virtualenvs, prioritizing ``robot-*``."""
    venvs_root = repo_root / _DEFAULT_VENV_DIR
    if not venvs_root.is_dir():
        return []
    candidates = [
        entry
        for entry in venvs_root.iterdir()
        if entry.is_dir() and _venv_python(entry).exists()
    ]
    candidates.sort(key=lambda p: (0 if p.name.startswith("robot-") else 1, p.name))
    return candidates


def _first_core_default_venv(repo_root: Path) -> Path | None:
    """Return the first installed default checkout virtualenv with core deps."""
    for candidate in _installed_default_venvs(repo_root):
        if (candidate / "rpent-install.json").is_file() or _venv_has_package(
            candidate, "yaml"
        ):
            return candidate
    return None


def _default_runtime_venv(
    command: str,
    robot_name: str | None,
    repo_root: Path | None,
    rest: Sequence[str] = (),
) -> Path | None:
    """Return the checkout's default virtualenv for ``command`` if installed."""
    if repo_root is None:
        return None
    is_help = _has_option(rest, "-h") or _has_option(rest, "--help")
    if command in {"run", "direct"}:
        if robot_name is not None:
            return _default_robot_venv(robot_name, repo_root)
        return _first_core_default_venv(repo_root) if is_help else None
    if command == "flywheel":
        direct = repo_root / _DEFAULT_VENV_DIR / "tool-flywheel"
        if _venv_python(direct).exists():
            return direct
        for candidate in _installed_default_venvs(repo_root):
            if _venv_has_component(candidate, "tool-flywheel"):
                return candidate
        if _has_option(rest, "--vlm") or is_help:
            return _first_core_default_venv(repo_root)
        return None
    if command == "check-llm":
        for candidate in _installed_default_venvs(repo_root):
            if _venv_has_package(candidate, "pydantic_ai"):
                return candidate
        return None
    if command == "memory":
        return _first_core_default_venv(repo_root)
    return None


def _has_option(args: Sequence[str], flag: str) -> bool:
    """Return whether ``flag`` appears in ``args`` before any ``--`` terminator."""
    prefix = f"{flag}="
    for token in args:
        if token == "--":
            return False
        if token == flag or token.startswith(prefix):
            return True
    return False


def _peel_leading_options(
    args: Sequence[str],
) -> tuple[list[str], Path | None, list[str]]:
    """Peel optional leading ``--root`` and ``--venv`` flags before the command."""
    root_args: list[str] = []
    venv_path: Path | None = None
    idx = 0
    items = list(args)
    while idx < len(items):
        token = items[idx]
        if token == "--root":
            if idx + 1 >= len(items):
                raise ValueError("--root requires a directory argument")
            root_args = ["--root", items[idx + 1]]
            idx += 2
        elif token.startswith("--root="):
            raw_root = token.split("=", 1)[1]
            if not raw_root:
                raise ValueError("--root requires a directory argument")
            root_args = [token]
            idx += 1
        elif token == "--venv":
            if idx + 1 >= len(items):
                raise ValueError("--venv requires a directory argument")
            if venv_path is not None:
                raise ValueError("--venv specified more than once")
            venv_path = Path(items[idx + 1])
            idx += 2
        elif token.startswith("--venv="):
            raw_venv = token.split("=", 1)[1]
            if not raw_venv:
                raise ValueError("--venv requires a directory argument")
            if venv_path is not None:
                raise ValueError("--venv specified more than once")
            venv_path = Path(raw_venv)
            idx += 1
        else:
            break
    return root_args, venv_path, items[idx:]


def _can_run_install_in_process() -> bool:
    if importlib.util.find_spec("packaging") is None:
        return False
    return (
        importlib.util.find_spec("tomllib") is not None
        or importlib.util.find_spec("tomli") is not None
    )


def _find_checkout_root(repo_root: Path | None) -> Path | None:
    try:
        candidate = resolve_checkout(repo_root, package_file=Path(__file__))
    except CheckoutNotFoundError:
        return None
    if candidate is not None and (candidate / "rpent-install.sh").is_file():
        return candidate
    return None


def _dispatch_install(
    command: str,
    rest: list[str],
    *,
    root_args: list[str],
    venv_path: Path | None,
    repo_root: Path | None,
) -> int:
    forwarded_root = list(root_args)
    if not forwarded_root and repo_root is not None:
        forwarded_root = ["--root", str(repo_root)]
    forwarded_rest = list(rest)
    if venv_path is not None:
        if command not in {"install", "doctor"}:
            sys.stderr.write(f"rpent: --venv is not supported by {command!r}\n")
            return 2
        if _has_option(rest, "--venv"):
            sys.stderr.write("rpent: --venv specified more than once\n")
            return 2
        forwarded_rest = ["--venv", str(venv_path), *forwarded_rest]
    cli_args = [*forwarded_root, command, *forwarded_rest]

    if _can_run_install_in_process():
        from rpent.cli.install import main as install_main

        return install_main(cli_args)

    checkout = _find_checkout_root(repo_root)
    if checkout is None:
        sys.stderr.write(
            "rpent install commands need either `packaging` installed in this "
            "Python environment or an RPent source checkout.\n"
        )
        return 1
    script = checkout / "rpent-install.sh"
    return exec_process(["bash", str(script), *cli_args])


def _reexec_in_venv(venv: Path, args: Sequence[str], *, repo_root: Path | None) -> int:
    resolved_venv = venv.expanduser().resolve()
    python = _venv_python(resolved_venv)
    if not python.exists():
        sys.stderr.write(
            f"virtualenv not found or missing Python interpreter: {resolved_venv}\n"
            "create it first with `rpent install --robot <name> --venv <dir>`.\n"
        )
        return 2
    env = dict(os.environ)
    env["VIRTUAL_ENV"] = str(resolved_venv)
    env[_REEXEC_ENV] = str(resolved_venv)
    venv_bin = str(python.parent)
    existing_path = env.get("PATH", "")
    env["PATH"] = (
        f"{venv_bin}{os.pathsep}{existing_path}" if existing_path else venv_bin
    )
    effective_root = repo_root
    if effective_root is None:
        try:
            effective_root = resolve_checkout(package_file=Path(__file__))
        except CheckoutNotFoundError:
            effective_root = None
    if effective_root is not None:
        resolved_root = effective_root.expanduser().resolve()
        # Strip CWD so a decoy `rpent/` cannot shadow the target virtualenv, and
        # append the checkout only when the target has no `rpent` of its own
        # (PEP 660 editable installs resolve after sys.path).
        bootstrap = (
            "import importlib.util, sys; "
            "sys.path[:1] == [''] and sys.path.pop(0); "
            f"root = {str(resolved_root)!r}; "
            "importlib.util.find_spec('rpent') is None and sys.path.append(root); "
            "from rpent.cli.entry import main; "
            "raise SystemExit(main(sys.argv[1:]))"
        )
    else:
        bootstrap = (
            "import sys; "
            "sys.path[:1] == [''] and sys.path.pop(0); "
            "from rpent.cli.entry import main; "
            "raise SystemExit(main(sys.argv[1:]))"
        )
    return exec_process([str(python), "-c", bootstrap, *args], env=env)


def _target_runtime_venv(explicit_venv: Path | None) -> Path | None:
    candidate = explicit_venv
    if candidate is None:
        env_venv = os.environ.get("VIRTUAL_ENV")
        if env_venv:
            candidate = Path(env_venv)
    if candidate is None:
        return None
    resolved = candidate.expanduser().resolve()
    if os.environ.get(_REEXEC_ENV) == str(resolved):
        return None
    current_prefix = Path(sys.prefix).resolve()
    if resolved == current_prefix:
        return None
    if explicit_venv is None and not _venv_python(resolved).exists():
        return None
    return resolved


def _invoke_with_argv(prog: str, args: Sequence[str], fn: Callable[[], int]) -> int:
    saved = sys.argv
    sys.argv = [prog, *args]
    try:
        result = fn()
        return 0 if result is None else int(result)
    finally:
        sys.argv = saved


def _dispatch_runtime(
    command: str,
    rest: list[str],
    *,
    explicit_venv: Path | None,
    repo_root: Path | None,
) -> int:
    if command in RUNTIME_SUBCOMMANDS:
        sub_root, sub_venv, sub_rest = _peel_leading_options(rest)
        if sub_root:
            raise ValueError("--root applies only to install, list, check, and doctor")
        if sub_venv is not None:
            if explicit_venv is not None:
                raise ValueError("--venv specified more than once")
            explicit_venv = sub_venv
            rest = sub_rest

    robot_name = _extract_robot_name(rest) if command in {"run", "direct"} else None

    # Only the global launcher passes repo_root; a venv's own `rpent` stays put.
    target_venv = (
        _target_runtime_venv(explicit_venv)
        if explicit_venv is not None or repo_root is not None
        else None
    )
    if (
        target_venv is None
        and explicit_venv is None
        and repo_root is not None
        and not os.environ.get("VIRTUAL_ENV")
        and not os.environ.get(_REEXEC_ENV)
    ):
        auto_venv = _default_runtime_venv(command, robot_name, repo_root, rest)
        if auto_venv is not None:
            target_venv = _target_runtime_venv(auto_venv)
    if target_venv is not None:
        reexec_args = [command, *rest] if command in RUNTIME_SUBCOMMANDS else list(rest)
        return _reexec_in_venv(target_venv, reexec_args, repo_root=repo_root)

    module_map = {
        "run": ("rpent.cli.main", "rpent run"),
        "direct": ("rpent.cli.main", "rpent"),
        "check-llm": ("rpent.cli.check_llm", "rpent check-llm"),
        "memory": ("rpent.cli.memory", "rpent memory"),
        "flywheel": ("rpent.cli.flywheel", "rpent flywheel"),
    }
    module_name, prog = module_map[command]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if command == "flywheel":
            install_hint = "rpent install --tool flywheel"
        elif robot_name:
            install_hint = f"rpent install --robot {robot_name}"
        else:
            install_hint = "rpent install --robot <name>"
        sys.stderr.write(
            f"cannot run `rpent {command if command != 'direct' else 'run'}` in this "
            f"Python environment (missing {exc.name!r}); install it with "
            f"`{install_hint}`, activate a virtualenv, or pass `--venv <dir>`.\n"
        )
        return 1
    os.environ.pop(_REEXEC_ENV, None)
    return _invoke_with_argv(prog, rest, module.main)


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path | None = None,
) -> int:
    """Entry point for the unified ``rpent`` command."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw in (["-h"], ["--help"]):
        _print_help()
        return 0
    if raw in (["-V"], ["--version"]):
        sys.stdout.write(f"rpent {_package_version()}\n")
        sys.stdout.flush()
        return 0

    try:
        root_args, venv_path, remaining = _peel_leading_options(raw)
    except ValueError as exc:
        sys.stderr.write(f"rpent: {exc}\n")
        return 2
    if not remaining or remaining in (["-h"], ["--help"]):
        _print_help()
        return 0
    if remaining in (["-V"], ["--version"]):
        if root_args:
            sys.stderr.write(
                "rpent: --root applies only to install, list, check, and doctor\n"
            )
            return 2
        target_venv = (
            _target_runtime_venv(venv_path)
            if venv_path is not None or repo_root is not None
            else None
        )
        if target_venv is not None:
            return _reexec_in_venv(target_venv, remaining, repo_root=repo_root)
        os.environ.pop(_REEXEC_ENV, None)
        sys.stdout.write(f"rpent {_package_version()}\n")
        sys.stdout.flush()
        return 0

    first = remaining[0]
    if first in INSTALL_SUBCOMMANDS:
        return _dispatch_install(
            first,
            remaining[1:],
            root_args=root_args,
            venv_path=venv_path,
            repo_root=repo_root,
        )
    if root_args:
        sys.stderr.write(
            "rpent: --root applies only to install, list, check, and doctor\n"
        )
        return 2
    if first in RUNTIME_SUBCOMMANDS:
        try:
            return _dispatch_runtime(
                first,
                remaining[1:],
                explicit_venv=venv_path,
                repo_root=repo_root,
            )
        except ValueError as exc:
            sys.stderr.write(f"rpent: {exc}\n")
            return 2
    if first.startswith("-"):
        if venv_path is not None:
            sys.stderr.write(
                "rpent: --venv cannot precede --robot; "
                "use `rpent run --venv <dir> --robot <name> ...`\n"
            )
            return 2
        return _dispatch_runtime(
            "direct",
            remaining,
            explicit_venv=None,
            repo_root=repo_root,
        )

    valid = ", ".join(sorted(ALL_SUBCOMMANDS))
    sys.stderr.write(
        f"rpent: unknown command {first!r}; expected one of: {valid}\n"
        "Run `rpent --help` for usage.\n"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
