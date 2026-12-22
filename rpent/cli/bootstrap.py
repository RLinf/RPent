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

"""Pure-Python bootstrap for ``rpent install`` / ``list`` / ``check`` / ``doctor``.

When the current interpreter lacks ``rpent.cli.install`` dependencies (or is
outside Python 3.10–3.12), validates and applies mirror settings in Python using
:mod:`rpent.install.mirrors` and execs ``uv run`` with the minimal bootstrap
dependencies.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from rpent.cli.checkout import (
    INSTALL_SUBCOMMANDS,
    CheckoutNotFoundError,
    exec_process,
    extract_flag_value,
    resolve_checkout,
)
from rpent.install.errors import InstallConfigError
from rpent.install.mirrors import apply_mirror_env

BOOTSTRAP_ENV_FLAG = "RPENT_INSTALL_BOOTSTRAP"
CALLER_VENV_ENV_KEY = "RPENT_CALLER_VENV"


def can_run_in_process() -> bool:
    """Return whether ``rpent.cli.install`` can run directly in this Python."""
    if not ((3, 10) <= sys.version_info < (3, 13)):
        return False
    if importlib.util.find_spec("packaging") is None:
        return False
    if sys.version_info < (3, 11) and importlib.util.find_spec("tomli") is None:
        return False
    return True


def _extract_bootstrap_options(argv: Sequence[str]) -> tuple[bool, str | None]:
    """Scan ``argv`` before ``--`` for ``--use-mirror`` and ``--index-url``."""
    use_mirror = False
    index_url: str | None = None
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token == "--":
            break
        if token == "--use-mirror":
            use_mirror = True
            idx += 1
            continue
        if token == "--index-url":
            if idx + 1 >= len(argv):
                raise ValueError("--index-url requires a URL argument")
            value = argv[idx + 1]
            if not value or value.startswith("-"):
                raise ValueError("--index-url requires a URL argument")
            index_url = value
            idx += 2
            continue
        if token.startswith("--index-url="):
            raw = token.split("=", 1)[1]
            if not raw or raw.startswith("-"):
                raise ValueError("--index-url requires a URL argument")
            index_url = raw
            idx += 1
            continue
        idx += 1
    return use_mirror, index_url


def _has_flag_before_separator(args: Sequence[str], flags: Sequence[str]) -> bool:
    flag_set = set(flags)
    for token in args:
        if token == "--":
            return False
        if token in flag_set:
            return True
    return False


def _insert_root_arg(args: Sequence[str], checkout: Path) -> list[str]:
    """Insert ``--root <checkout>`` after the subcommand and before any ``--``."""
    items = list(args)
    if not items or items[0] not in INSTALL_SUBCOMMANDS:
        return items
    raw_root, _ = extract_flag_value(items[1:], "--root")
    if raw_root is not None:
        return items
    if _has_flag_before_separator(items, ("-h", "--help")):
        return items
    return [items[0], "--root", str(checkout), *items[1:]]


def _find_uv() -> str | None:
    override = os.environ.get("RPENT_UV")
    if override:
        return override
    return shutil.which("uv")


def _offline_requested() -> bool:
    return os.environ.get("UV_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


def _caller_venv_env() -> str:
    env_venv = os.environ.get("VIRTUAL_ENV", "").strip()
    if env_venv:
        return env_venv
    prefix = Path(sys.prefix)
    if (prefix / "pyvenv.cfg").is_file():
        return str(prefix)
    return ""


def run_install_command(
    argv: Sequence[str],
    *,
    checkout: Path | None = None,
) -> int:
    """Execute ``install``, ``list``, ``check``, or ``doctor``."""
    args = list(argv)
    if can_run_in_process():
        from rpent.cli.install import main as install_main

        if checkout is not None:
            try:
                args = _insert_root_arg(args, checkout)
            except ValueError as exc:
                sys.stderr.write(f"rpent: {exc}\n")
                return 2
        return install_main(args)

    try:
        raw_root, _ = extract_flag_value(args, "--root")
    except ValueError as exc:
        sys.stderr.write(f"rpent: {exc}\n")
        return 2

    explicit_root = Path(raw_root) if raw_root is not None else checkout
    try:
        repo_root = resolve_checkout(explicit_root, package_file=Path(__file__))
    except CheckoutNotFoundError as exc:
        if explicit_root is not None:
            sys.stderr.write(f"rpent: {exc}\n")
            return 2
        repo_root = None

    if repo_root is None:
        sys.stderr.write(
            "rpent: install commands require an RPent source checkout when "
            "bootstrapping via uv.\n"
            "Run inside an RPent checkout, pass --root <dir>, or set "
            "RPENT_REPO_ROOT.\n"
        )
        return 2

    uv = _find_uv()
    if uv is None:
        sys.stderr.write(
            "rpent: uv is required to run rpent environment commands "
            "(install/list/check/doctor): "
            "https://docs.astral.sh/uv/getting-started/installation/\n"
        )
        return 1

    try:
        use_mirror, index_url = _extract_bootstrap_options(args)
        env = apply_mirror_env(
            os.environ,
            use_mirror=use_mirror,
            index_url=index_url,
        )
    except InstallConfigError as exc:
        sys.stderr.write(f"rpent: {exc}\n")
        return 1
    except ValueError as exc:
        sys.stderr.write(f"rpent: {exc}\n")
        return 2

    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(repo_root)
    )
    env[BOOTSTRAP_ENV_FLAG] = "1"
    env[CALLER_VENV_ENV_KEY] = _caller_venv_env()

    # Strip CWD from sys.path in Python 3.10+ without requiring Python 3.11's -P flag.
    bootstrap_py = (
        "import runpy, sys; "
        "sys.path[:1] == [''] and sys.path.pop(0); "
        "runpy.run_module('rpent.cli.install', run_name='__main__', alter_sys=True)"
    )
    cmd = [
        uv,
        "run",
        "--no-project",
        "--python",
        ">=3.10,<3.13",
        "--with",
        "packaging",
        "--with",
        "tomli>=2; python_version < '3.11'",
    ]
    if _offline_requested():
        cmd.append("--offline")
    if index_url:
        cmd.extend(["--default-index", index_url])
    cmd.extend(["--", "python", "-c", bootstrap_py, *args])
    return exec_process(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(run_install_command(sys.argv[1:]))
