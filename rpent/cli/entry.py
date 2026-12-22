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
``rpent --robot <name> ...`` and pre-command ``--venv`` / ``--root``
invocations backward compatible.

This module imports only the Python standard library at top level so it can be
invoked directly by the zero-dependency ``rpent-cli`` launcher before any
virtual environment exists.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from rpent.cli.checkout import (
    CheckoutNotFoundError,
    exec_process,
    extract_flag_value,
    resolve_checkout,
)

INSTALL_SUBCOMMANDS = frozenset({"install", "list", "check", "doctor"})
RUNTIME_SUBCOMMANDS = frozenset({"run", "check-llm", "memory", "flywheel"})
ALL_SUBCOMMANDS = INSTALL_SUBCOMMANDS | RUNTIME_SUBCOMMANDS

_REEXEC_ENV = "RPENT_CLI_REEXEC"


def _package_version() -> str:
    for dist in ("rpent", "rpent-cli"):
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "0.1.0"


def _print_help() -> None:
    sys.stdout.write(
        "usage: rpent <command> [options]\n"
        "       rpent --robot <name> [options]\n"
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
        "  run         Run an RPent robot task or Dashboard (alias for `rpent --robot ...`)\n"
        "  check-llm   Verify planner LLM connectivity and credentials\n"
        "  memory      Validate, merge, or reindex local task memory\n"
        "  flywheel    Export recorded trajectories for VLA or VLM training\n"
        "\n"
        "Options:\n"
        "  --venv DIR     Target virtual environment (recommended after <command>)\n"
        "  --root DIR     RPent checkout directory (install/list/check/doctor only)\n"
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
            if root_args:
                raise ValueError("--root specified more than once")
            root_args = ["--root", items[idx + 1]]
            idx += 2
        elif token.startswith("--root="):
            raw_root = token.split("=", 1)[1]
            if not raw_root:
                raise ValueError("--root requires a directory argument")
            if root_args:
                raise ValueError("--root specified more than once")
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


def _raw_root_value(root_args: Sequence[str]) -> str | None:
    if not root_args:
        return None
    if len(root_args) == 2 and root_args[0] == "--root":
        return root_args[1]
    if len(root_args) == 1 and root_args[0].startswith("--root="):
        return root_args[0].split("=", 1)[1]
    return None


def _can_run_install_in_process() -> bool:
    if sys.version_info < (3, 10):
        return False
    if importlib.util.find_spec("packaging") is None:
        return False
    return (
        importlib.util.find_spec("tomllib") is not None
        or importlib.util.find_spec("tomli") is not None
    )


def _dispatch_install(
    command: str,
    rest: list[str],
    *,
    root_args: list[str],
    venv_path: Path | None,
    repo_root: Path | None,
) -> int:
    try:
        post_root, clean_rest = extract_flag_value(rest, "--root")
    except ValueError as exc:
        sys.stderr.write(f"rpent: {exc}\n")
        return 2

    pre_root = _raw_root_value(root_args)
    if pre_root is not None and post_root is not None:
        sys.stderr.write("rpent: --root specified more than once\n")
        return 2

    effective_root = post_root if post_root is not None else pre_root
    forwarded_root: list[str] = []
    if effective_root is not None:
        forwarded_root = ["--root", effective_root]
    elif repo_root is not None:
        forwarded_root = ["--root", str(repo_root)]

    forwarded_rest = list(clean_rest)
    if venv_path is not None:
        if command not in {"install", "doctor"}:
            sys.stderr.write(f"rpent: --venv is not supported by {command!r}\n")
            return 2
        if _has_option(clean_rest, "--venv"):
            sys.stderr.write("rpent: --venv specified more than once\n")
            return 2
        forwarded_rest.extend(["--venv", str(venv_path)])
    cli_args = [*forwarded_root, command, *forwarded_rest]

    if _can_run_install_in_process():
        from rpent.cli.install import main as install_main

        return install_main(cli_args)

    from rpent.install.bootstrap import run_install_command

    return run_install_command(cli_args, checkout=repo_root)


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
        env["RPENT_REPO_ROOT"] = str(resolved_root)
        # Strip CWD from sys.path so a decoy `rpent/` directory in CWD cannot
        # shadow the target virtualenv, while still falling back to the checkout.
        bootstrap = (
            "import sys; "
            "sys.path[:1] == [''] and sys.path.pop(0); "
            f"root = {str(resolved_root)!r}; "
            "root not in sys.path and sys.path.append(root); "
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


def _in_virtualenv() -> bool:
    return Path(sys.prefix).resolve() != Path(sys.base_prefix).resolve()


def _dispatch_runtime(
    command: str,
    rest: list[str],
    *,
    explicit_venv: Path | None,
    repo_root: Path | None,
) -> int:
    post_root, _ = extract_flag_value(rest, "--root")
    if post_root is not None:
        raise ValueError("--root applies only to install, list, check, and doctor")

    post_venv, clean_rest = extract_flag_value(rest, "--venv")
    if post_venv is not None:
        if explicit_venv is not None:
            raise ValueError("--venv specified more than once")
        explicit_venv = Path(post_venv)
        rest = clean_rest

    target_venv = _target_runtime_venv(explicit_venv)
    if target_venv is not None:
        reexec_args = [command, *rest] if command in RUNTIME_SUBCOMMANDS else list(rest)
        return _reexec_in_venv(target_venv, reexec_args, repo_root=repo_root)

    module_map = {
        "run": ("rpent.cli.main", "rpent"),
        "direct": ("rpent.cli.main", "rpent"),
        "check-llm": ("rpent.cli.check_llm", "rpent check-llm"),
        "memory": ("rpent.cli.memory", "rpent memory"),
        "flywheel": ("rpent.cli.flywheel", "rpent flywheel"),
    }
    module_name, prog = module_map[command]
    display_cmd = command if command != "direct" else "run"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if _in_virtualenv() or os.environ.get(_REEXEC_ENV) == str(
            Path(sys.prefix).resolve()
        ):
            sys.stderr.write(
                f"cannot run `rpent {display_cmd}` in virtualenv {sys.prefix} "
                f"(missing {exc.name!r}); install or recreate the component "
                f"environment with `rpent install --robot <name> --venv {sys.prefix}`.\n"
            )
        else:
            sys.stderr.write(
                f"cannot run `rpent {display_cmd}` in this Python environment "
                f"(missing {exc.name!r}); activate an RPent virtualenv or pass "
                "`--venv <dir>` (install one with `rpent install --robot <name>`).\n"
            )
        return 1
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
        try:
            return _dispatch_runtime(
                "direct",
                remaining,
                explicit_venv=venv_path,
                repo_root=repo_root,
            )
        except ValueError as exc:
            sys.stderr.write(f"rpent: {exc}\n")
            return 2

    valid = ", ".join(sorted(ALL_SUBCOMMANDS))
    sys.stderr.write(
        f"rpent: unknown command {first!r}; expected one of: {valid}\n"
        "Run `rpent --help` for usage.\n"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
