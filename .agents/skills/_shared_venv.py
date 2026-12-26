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
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True


def venv_python(venv_dir: Path) -> Path:
    """Return the Python executable path inside ``venv_dir``."""
    return venv_dir / "bin" / "python"


def _canonical_python_key(path: Path) -> Path:
    """Canonicalize parent directories without dereferencing the Python symlink.

    Virtualenv interpreters are symlinks to a shared base Python, and Python
    locates ``../pyvenv.cfg`` from the unresolved ``argv[0]`` path. Resolving
    ``path`` itself would collapse distinct venvs into the same base binary.
    """
    return path.parent.resolve() / path.name


def git_common_dir(root: Path, *, run: Callable[..., Any] | None = None) -> Path | None:
    """Return the resolved git common dir for ``root`` (works in linked worktrees)."""
    runner = run or subprocess.run
    try:
        res = runner(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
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


def has_modules(
    python: Path,
    modules: tuple[str, ...],
    *,
    run: Callable[..., Any] | None = None,
) -> bool:
    """Return whether ``python`` exists and can import every module in ``modules``."""
    if not python.is_file():
        return False
    if not modules:
        return True
    runner = run or subprocess.run
    probe = runner(
        [str(python), "-c", "; ".join(f"import {mod}" for mod in modules)],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.returncode == 0


def venv_dir_candidates(
    venv_names: tuple[str, ...],
    *,
    root: Path,
    run: Callable[..., Any] | None = None,
) -> tuple[Path, ...]:
    """Return local then main-worktree virtualenv directories for ``venv_names``."""
    roots = [root]
    common_path = git_common_dir(root, run=run)
    if common_path is not None and common_path.parent != root.resolve():
        roots.append(common_path.parent)
    dirs: list[Path] = []
    for base in roots:
        for name in venv_names:
            candidate = base / name
            if candidate not in dirs:
                dirs.append(candidate)
    return tuple(dirs)


def find_venv_python(
    venv_names: tuple[str, ...],
    *,
    modules: tuple[str, ...] = (),
    root: Path,
    explicit_env: str | None = None,
    allow_current: bool = True,
    run: Callable[..., Any] | None = None,
) -> Path | None:
    """Find an existing Python (explicit, active, local, or main-worktree venv) importing ``modules``.

    When ``explicit_env`` is set in the environment, only that explicit Python
    or virtualenv path is probed (failing closed instead of silently falling
    back to another environment). Never creates a virtualenv or invokes ``uv``.
    """
    candidates: list[Path] = []
    explicit = os.environ.get(explicit_env) if explicit_env else None
    if explicit:
        explicit_path = Path(explicit)
        candidates.append(
            explicit_path if explicit_path.is_file() else venv_python(explicit_path)
        )
    else:
        active_venv = os.environ.get("VIRTUAL_ENV")
        if active_venv:
            candidates.append(venv_python(Path(active_venv)))
        for venv_dir in venv_dir_candidates(venv_names, root=root, run=run):
            candidates.append(venv_python(venv_dir))
        if allow_current:
            candidates.append(Path(sys.executable))

    current_key = _canonical_python_key(Path(sys.executable))
    seen: set[Path] = set()
    for py in candidates:
        if not py.is_file():
            continue
        key = _canonical_python_key(py)
        if not explicit and not allow_current and key == current_key:
            continue
        if key in seen:
            continue
        seen.add(key)
        if has_modules(py, modules, run=run):
            return py
    return None
