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

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Mirrors rpent.install.installer.{STATE_DIR,FINGERPRINT_NAME} without importing installer deps.
DEFAULT_VENV_DIR = Path(".rpent") / "venvs"
FINGERPRINT_NAME = "rpent-install.json"


class CheckoutNotFoundError(ValueError):
    """An explicit ``--root`` or ``RPENT_REPO_ROOT`` is not an RPent checkout."""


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
    4. ``RPENT_DEFAULT_ROOT`` fallback exported by ``rpent-install.sh``.
    5. Parent tree of ``package_file`` (covers editable installs run outside cwd).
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

    raw_default = environ.get("RPENT_DEFAULT_ROOT", "").strip()
    if raw_default:
        candidate = Path(raw_default).expanduser().resolve()
        if is_checkout(candidate):
            return candidate

    if package_file is not None:
        resolved_pkg = package_file.resolve()
        if len(resolved_pkg.parents) >= 3:
            candidate = resolved_pkg.parents[2]
            if is_checkout(candidate):
                return candidate

    return None


def extract_flag_value(
    args: Sequence[str],
    flag: str,
    *,
    value_label: str = "a directory argument",
) -> tuple[str | None, list[str]]:
    """Extract at most one ``--flag VALUE`` or ``--flag=VALUE`` before ``--``.

    Tokens at and after ``--`` are preserved verbatim.
    """
    found: str | None = None
    remaining: list[str] = []
    prefix = f"{flag}="
    idx = 0
    items = list(args)
    while idx < len(items):
        token = items[idx]
        if token == "--":
            remaining.extend(items[idx:])
            break
        if token == flag:
            if idx + 1 >= len(items) or not items[idx + 1] or items[idx + 1] == "--":
                raise ValueError(f"{flag} requires {value_label}")
            if found is not None:
                raise ValueError(f"{flag} specified more than once")
            found = items[idx + 1]
            idx += 2
            continue
        if token.startswith(prefix):
            value = token.split("=", 1)[1]
            if not value:
                raise ValueError(f"{flag} requires {value_label}")
            if found is not None:
                raise ValueError(f"{flag} specified more than once")
            found = value
            idx += 1
            continue
        remaining.append(token)
        idx += 1
    return found, remaining


def exec_process(cmd: Sequence[str], *, env: dict[str, str] | None = None) -> int:
    """Replace the current process on POSIX, or wait for the child cleanly."""
    argv = list(cmd)
    if os.name == "posix":
        if env is None:
            os.execvp(argv[0], argv)
        os.execvpe(argv[0], argv, env)
    proc = subprocess.Popen(argv, env=env)
    while True:
        try:
            return int(proc.wait())
        except KeyboardInterrupt:
            # Wait for the foreground child to finish its own teardown on Ctrl+C.
            continue


def venv_python(venv: Path) -> Path:
    """Return the Python executable inside ``venv``."""
    unix = venv / "bin" / "python"
    if unix.exists():
        return unix
    return venv / "Scripts" / "python.exe"


def read_venv_fingerprint(venv: Path) -> dict[str, Any] | None:
    """Return ``venv``'s ``rpent-install.json`` dict, or ``None`` if unreadable."""
    fingerprint = venv / FINGERPRINT_NAME
    if not fingerprint.is_file():
        return None
    try:
        data = json.loads(fingerprint.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def fingerprint_has_component(fingerprint: Mapping[str, Any], component: str) -> bool:
    """Return whether ``fingerprint`` records ``component`` as a target or closure member."""
    targets = fingerprint.get("targets")
    components = fingerprint.get("components")
    return (isinstance(targets, list) and component in targets) or (
        isinstance(components, dict) and component in components
    )


def installed_default_venvs(repo_root: Path) -> list[Path]:
    """Return installed default checkout virtualenvs, prioritizing ``robot-*``."""
    venvs_root = repo_root / DEFAULT_VENV_DIR
    if not venvs_root.is_dir():
        return []
    candidates = [
        entry
        for entry in venvs_root.iterdir()
        if entry.is_dir() and venv_python(entry).exists()
    ]
    candidates.sort(key=lambda p: (0 if p.name.startswith("robot-") else 1, p.name))
    return candidates


def find_default_component_venvs(repo_root: Path, component: str) -> list[Path]:
    """Return matching default checkout virtualenvs for ``component``.

    Prefers the exact ``.rpent/venvs/<component>`` directory when installed;
    otherwise returns every composed default virtualenv whose installation
    fingerprint records ``component``.
    """
    direct = repo_root / DEFAULT_VENV_DIR / component
    if venv_python(direct).exists():
        return [direct]
    matches: list[Path] = []
    for candidate in installed_default_venvs(repo_root):
        fp = read_venv_fingerprint(candidate)
        if fp is not None and fingerprint_has_component(fp, component):
            matches.append(candidate)
    return matches
