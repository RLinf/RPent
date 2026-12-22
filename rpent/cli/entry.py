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

Grammar: ``rpent <command> [options]``

Environment commands: ``install``, ``list``, ``check``, ``doctor``
Runtime & tool commands: ``run``, ``check-llm``, ``memory``, ``flywheel``

This module imports only the Python standard library at top level so the
offline ``rpent-cli`` launcher can invoke it before any virtual environment
exists.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from rpent.cli.checkout import (
    INSTALL_SUBCOMMANDS,
    VENV_ALLOWED_SUBCOMMANDS,
    CheckoutNotFoundError,
    exec_process,
    extract_flag_value,
    resolve_checkout,
)

RUNTIME_SUBCOMMANDS = frozenset({"run", "check-llm", "memory", "flywheel"})
ALL_SUBCOMMANDS = INSTALL_SUBCOMMANDS | RUNTIME_SUBCOMMANDS

_REEXEC_ENV = "RPENT_CLI_REEXEC"


def _package_version() -> str:
    try:
        return importlib.metadata.version("rpent")
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        from rpent import __version__

        return str(__version__)
    except (ImportError, AttributeError):
        return "unknown"


def _print_help() -> None:
    sys.stdout.write(
        "usage: rpent <command> [options]\n"
        "\n"
        "Unified CLI for RPent environment management, task execution, and tools.\n"
        "\n"
        "Environment commands:\n"
        "  install     Install components into a virtualenv (--robot/--sim/--model/--tool/--infra)\n"
        "  list        List available components and requirements\n"
        "  check       Validate component manifests and dependency resolutions\n"
        "  doctor      Diagnose an installed virtual environment\n"
        "\n"
        "Runtime & tool commands:\n"
        "  run         Run an RPent robot task or Dashboard\n"
        "  check-llm   Verify planner LLM connectivity and credentials\n"
        "  memory      Validate, merge, or reindex local task memory\n"
        "  flywheel    Export recorded trajectories for VLA or VLM training\n"
        "\n"
        "Options:\n"
        "  -V, --version  Show RPent version and exit\n"
        "  -h, --help     Show this help message and exit\n"
        "\n"
        "All command options (including --venv and --root) go after <command>.\n"
        "Run `rpent <command> --help` for command-specific options.\n"
    )
    sys.stdout.flush()


def _venv_python(venv: Path) -> Path:
    unix = venv / "bin" / "python"
    if unix.exists():
        return unix
    return venv / "Scripts" / "python.exe"


def _is_executable(path: Path) -> bool:
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def _is_venv_dir(path: Path) -> bool:
    return (path / "pyvenv.cfg").is_file() or (path / "conda-meta").is_dir()


def _is_in_venv() -> bool:
    return _is_venv_dir(Path(sys.prefix)) or sys.prefix != sys.base_prefix


def _target_runtime_venv(explicit_venv: Path | None) -> Path | None:
    """Return the venv to re-exec into, or ``None`` to run in-process."""
    candidate = explicit_venv
    if candidate is None:
        env_venv = os.environ.get("VIRTUAL_ENV", "").strip()
        if env_venv:
            candidate = Path(env_venv)
    if candidate is None:
        return None
    resolved = candidate.expanduser().resolve()
    python = _venv_python(resolved)
    if explicit_venv is not None:
        if not _is_venv_dir(resolved):
            raise ValueError(
                f"{resolved} is not a virtual environment (missing pyvenv.cfg)"
            )
        if not python.exists():
            raise ValueError(f"{resolved} has no Python interpreter at {python}")
        if not _is_executable(python):
            raise ValueError(
                f"{resolved} Python interpreter is not executable: {python}"
            )
    else:
        if not _is_venv_dir(resolved) or not _is_executable(python):
            return None
    if os.environ.get(_REEXEC_ENV) == str(resolved):
        return None
    if resolved == Path(sys.prefix).resolve():
        return None
    return resolved


def _reexec_in_venv(
    venv: Path,
    argv: Sequence[str],
    *,
    repo_root: Path | None = None,
) -> int:
    """Re-exec ``rpent`` inside ``venv``'s Python interpreter."""
    resolved_venv = venv.expanduser().resolve()
    python = _venv_python(resolved_venv)
    if not _is_executable(python):
        sys.stderr.write(
            f"rpent: {resolved_venv} has no executable Python interpreter at {python}\n"
        )
        return 1

    try:
        resolved_root = resolve_checkout(repo_root, package_file=Path(__file__))
    except CheckoutNotFoundError:
        resolved_root = None

    env = dict(os.environ)
    env["VIRTUAL_ENV"] = str(resolved_venv)
    env[_REEXEC_ENV] = str(resolved_venv)
    venv_bin = str(python.parent)
    existing_path = env.get("PATH", "")
    env["PATH"] = (
        f"{venv_bin}{os.pathsep}{existing_path}" if existing_path else venv_bin
    )
    if resolved_root is not None:
        env["RPENT_REPO_ROOT"] = str(resolved_root)
    else:
        env.pop("RPENT_REPO_ROOT", None)

    # Strip CWD from sys.path so a shadow `rpent/` directory in CWD cannot
    # hijack imports intended to come from the target virtualenv.
    if resolved_root is not None:
        root_str = str(resolved_root)
        bootstrap = (
            "import sys; "
            "sys.path[:1] == [''] and sys.path.pop(0); "
            f"root = {root_str!r}; "
            "root not in sys.path and sys.path.append(root); "
            "from rpent.cli.entry import main; "
            "raise SystemExit(main(sys.argv[1:]))"
        )
    else:
        venv_str = str(resolved_venv)
        bootstrap = (
            "import sys; "
            "sys.path[:1] == [''] and sys.path.pop(0)\n"
            "try:\n"
            "    from rpent.cli.entry import main\n"
            "except ModuleNotFoundError as exc:\n"
            "    sys.stderr.write("
            f"'rpent: target virtual environment (' + {venv_str!r} "
            "+ f') does not have rpent installed (missing {{exc.name!r}}).\\n')\n"
            "    raise SystemExit(1)\n"
            "raise SystemExit(main(sys.argv[1:]))"
        )
    return exec_process([str(python), "-c", bootstrap, *argv], env=env)


def _invoke_with_argv(
    prog: str,
    args: Sequence[str],
    func: Callable[[], int | None],
) -> int:
    saved = sys.argv
    sys.argv = [prog, *args]
    try:
        result = func()
    finally:
        sys.argv = saved
    return 0 if result is None else int(result)


def _dispatch_runtime(
    command: str,
    rest: Sequence[str],
    *,
    repo_root: Path | None = None,
) -> int:
    raw_root, _ = extract_flag_value(rest, "--root")
    if raw_root is not None:
        raise ValueError("--root applies only to install, list, check, and doctor")
    raw_venv, cleaned_rest = extract_flag_value(rest, "--venv")
    explicit_venv = Path(raw_venv) if raw_venv is not None else None
    target_venv = _target_runtime_venv(explicit_venv)
    if target_venv is not None:
        return _reexec_in_venv(
            target_venv,
            [command, *cleaned_rest],
            repo_root=repo_root,
        )

    module_map = {
        "run": ("rpent.cli.main", "rpent run"),
        "check-llm": ("rpent.cli.check_llm", "rpent check-llm"),
        "memory": ("rpent.cli.memory", "rpent memory"),
        "flywheel": ("rpent.cli.flywheel", "rpent flywheel"),
    }
    module_name, prog = module_map[command]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if _is_in_venv():
            sys.stderr.write(
                f"rpent: current virtual environment ({sys.prefix}) cannot run "
                f"`rpent {command}` (missing {exc.name!r}).\n"
                "Install the required component into this environment with "
                "`rpent install --robot <name>` (or pass `--venv <dir>` to use "
                "another RPent environment).\n"
            )
        else:
            sys.stderr.write(
                f"rpent: cannot run `rpent {command}` outside an RPent virtual "
                f"environment (missing {exc.name!r}).\n"
                "Activate an RPent virtualenv or pass `--venv <dir>` "
                "(create one with `rpent install --robot <name> --venv <dir>`).\n"
            )
        return 1
    return _invoke_with_argv(prog, cleaned_rest, module.main)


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

    first = raw[0]
    rest = raw[1:]

    if first in INSTALL_SUBCOMMANDS:
        try:
            extract_flag_value(rest, "--root")
            raw_venv, _ = extract_flag_value(rest, "--venv")
            if raw_venv is not None and first not in VENV_ALLOWED_SUBCOMMANDS:
                raise ValueError(f"--venv is not supported by `{first}`")
        except ValueError as exc:
            sys.stderr.write(f"rpent: {exc}\n")
            return 2
        from rpent.cli.bootstrap import run_install_command

        return run_install_command([first, *rest], checkout=repo_root)

    if first in RUNTIME_SUBCOMMANDS:
        try:
            return _dispatch_runtime(first, rest, repo_root=repo_root)
        except ValueError as exc:
            sys.stderr.write(f"rpent: {exc}\n")
            return 2

    if first.startswith("-"):
        flag_name = first.split("=", 1)[0]
        if flag_name in {"--venv", "--root"}:
            sys.stderr.write(
                f"rpent: {flag_name} must be placed after the subcommand "
                "(e.g. `rpent run --venv <dir> ...` or `rpent list --root <dir>`).\n"
            )
            return 2
        sys.stderr.write(
            f"rpent: unknown option or missing command {first!r}; "
            f"use `rpent run {first} ...` to run a task, or `rpent --help` for commands.\n"
        )
        return 2

    valid = ", ".join(sorted(ALL_SUBCOMMANDS))
    sys.stderr.write(
        f"rpent: unknown command {first!r}; expected one of: {valid}\n"
        "Run `rpent --help` for usage.\n"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
