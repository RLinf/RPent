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

"""Shared stdlib helpers for discovering existing local/main-worktree virtualenvs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def venv_python(venv_dir: Path) -> Path:
    """Return the Python executable path inside ``venv_dir``."""
    return venv_dir / "bin" / "python"


def git_common_dir(root: Path) -> Path | None:
    """Return the resolved git common dir for ``root`` (works in linked worktrees)."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if res.returncode != 0:
        return None
    common = res.stdout.strip()
    if not common:
        return None
    common_path = Path(common)
    if not common_path.is_absolute():
        common_path = (root / common_path).resolve()
    return common_path


def find_venv_python(
    venv_names: tuple[str, ...],
    *,
    modules: tuple[str, ...] = (),
    root: Path,
    explicit_env: str | None = None,
    allow_current: bool = True,
) -> Path | None:
    """Find an existing Python (explicit, active, local, or main-worktree venv) importing ``modules``.

    Never creates a virtualenv or invokes ``uv``.
    """
    candidates: list[Path] = []
    if explicit_env:
        explicit = os.environ.get(explicit_env)
        if explicit:
            explicit_path = Path(explicit)
            candidates.append(
                explicit_path if explicit_path.is_file() else venv_python(explicit_path)
            )
    active_venv = os.environ.get("VIRTUAL_ENV")
    if active_venv:
        candidates.append(venv_python(Path(active_venv)))
    for name in venv_names:
        candidates.append(venv_python(root / name))
    common_path = git_common_dir(root)
    if common_path is not None:
        shared_root = common_path.parent
        for name in venv_names:
            candidates.append(venv_python(shared_root / name))
    if allow_current:
        candidates.append(Path(sys.executable))

    current_exe = Path(sys.executable).resolve()
    seen: set[Path] = set()
    probe_code = f"import {', '.join(modules)}" if modules else None
    for py in candidates:
        if not py.is_file():
            continue
        resolved = py.resolve()
        if not allow_current and resolved == current_exe:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if probe_code is None:
            return py
        probe = subprocess.run(
            [str(py), "-c", probe_code],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return py
    return None
