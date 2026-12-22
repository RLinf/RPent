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

"""Stdlib-only checkout discovery and process exec helpers for the ``rpent`` CLI.

Kept strictly free of third-party imports so ``rpent.cli.entry`` can run under
the zero-dependency ``rpent-cli`` launcher on Python 3.10–3.12 before any
virtual environment exists.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path


class CheckoutNotFoundError(ValueError):
    """An explicit ``--root`` or ``RPENT_REPO_ROOT`` is not an RPent checkout."""


INSTALL_SUBCOMMANDS = frozenset({"install", "list", "check", "doctor"})
VENV_ALLOWED_SUBCOMMANDS = frozenset({"install", "doctor"})


def is_checkout(path: Path) -> bool:
    """Return whether ``path`` is the root of an RPent repository checkout."""
    return (path / "pyproject.toml").is_file() and (
        (path / "components").is_dir() or (path / "robots").is_dir()
    )


def find_checkout_upward(start: Path) -> Path | None:
    """Return the nearest RPent checkout at or above ``start``, if any."""
    resolved = start.expanduser().resolve()
    for candidate in (resolved, *resolved.parents):
        if is_checkout(candidate):
            return candidate
    return None


def resolve_checkout(
    explicit_root: Path | None = None,
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    package_file: Path | None = None,
) -> Path | None:
    """Resolve the active RPent checkout root with deterministic precedence.

    Precedence:
    1. Explicit ``--root`` argument (must be a valid checkout).
    2. Current working directory walking upward.
    3. ``RPENT_REPO_ROOT`` environment variable (must be a valid checkout if set).
    4. Parent tree of ``package_file`` (covers editable installs run outside cwd).
    """
    if explicit_root is not None:
        resolved = explicit_root.expanduser().resolve()
        if not is_checkout(resolved):
            raise CheckoutNotFoundError(
                f"{resolved} is not an RPent checkout; run from a checkout "
                "or pass --root <dir>."
            )
        return resolved

    found = find_checkout_upward(cwd if cwd is not None else Path.cwd())
    if found is not None:
        return found

    environ = os.environ if env is None else env
    raw_env = environ.get("RPENT_REPO_ROOT", "").strip()
    if raw_env:
        candidate = Path(raw_env).expanduser().resolve()
        if not is_checkout(candidate):
            raise CheckoutNotFoundError(
                f"RPENT_REPO_ROOT={raw_env!r} is not a valid RPent checkout."
            )
        return candidate

    if package_file is not None:
        resolved_pkg = package_file.resolve()
        if len(resolved_pkg.parents) >= 3:
            candidate = resolved_pkg.parents[2]
            if is_checkout(candidate):
                return candidate

    return None


def extract_flag_value(args: Sequence[str], flag: str) -> tuple[str | None, list[str]]:
    """Extract a single-valued ``flag`` from ``args`` before any ``--`` terminator.

    Accepts both ``--flag value`` and ``--flag=value``. Stops scanning at ``--``
    so passthrough flags after ``--`` remain untouched. Rejects missing values,
    ``--`` used as a flag value, and duplicate occurrences with :class:`ValueError`.
    """
    prefix = f"{flag}="
    found: str | None = None
    rest: list[str] = []
    idx = 0
    items = list(args)
    while idx < len(items):
        token = items[idx]
        if token == "--":
            rest.extend(items[idx:])
            break
        if token == flag:
            if (
                idx + 1 >= len(items)
                or items[idx + 1] == "--"
                or not items[idx + 1].strip()
            ):
                raise ValueError(f"{flag} requires a directory argument")
            if found is not None:
                raise ValueError(f"{flag} specified more than once")
            found = items[idx + 1]
            idx += 2
            continue
        if token.startswith(prefix):
            raw = token[len(prefix) :]
            if not raw.strip():
                raise ValueError(f"{flag} requires a directory argument")
            if found is not None:
                raise ValueError(f"{flag} specified more than once")
            found = raw
            idx += 1
            continue
        rest.append(token)
        idx += 1
    return found, rest


def exec_process(cmd: Sequence[str], *, env: dict[str, str] | None = None) -> int:
    """Replace the current process on POSIX, or wait for the child cleanly."""
    argv = list(cmd)
    if os.name == "posix":
        try:
            if env is None:
                os.execvp(argv[0], argv)
            os.execvpe(argv[0], argv, env)
        except OSError as exc:
            sys.stderr.write(f"rpent: cannot execute {argv[0]}: {exc}\n")
            return 1
    try:
        proc = subprocess.Popen(argv, env=env)
    except OSError as exc:
        sys.stderr.write(f"rpent: cannot execute {argv[0]}: {exc}\n")
        return 1

    interrupts = 0
    while True:
        try:
            return int(proc.wait())
        except KeyboardInterrupt:
            interrupts += 1
            if interrupts == 1:
                # Allow the foreground child one interrupt to finish teardown.
                continue
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return 130
