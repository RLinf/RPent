# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the nono capability manifest and Python worker environment."""

import importlib.util
import json
import os
import shutil
import sys
import sysconfig
from pathlib import Path

_ALLOWED_WORKER_PACKAGES: tuple[str, ...] = ("numpy", "scipy")
_SHARED_PARENT_NAMES: frozenset[str] = frozenset(
    {"site-packages", "dist-packages", "lib", "lib64", "local"}
)


def _dedicated_package_root(
    name: str, package_resolved: Path, target: Path, rel: Path
) -> Path | None:
    """Return an external package-exclusive directory root for ``target``, or None.

    Only returns a directory when ``target`` mirrors ``rel`` inside an external
    directory explicitly named ``name`` with an ``__init__.py`` and not an
    ancestor of ``package_resolved`` (preventing grants on shared parent dirs).
    """
    rel_parts = rel.parts
    if not rel_parts or len(target.parts) <= len(rel_parts):
        return None
    if target.parts[-len(rel_parts) :] != rel_parts:
        return None
    candidate = Path(*target.parts[: -len(rel_parts)])
    if candidate.name != name or candidate.name in _SHARED_PARENT_NAMES:
        return None
    if candidate == package_resolved or package_resolved.is_relative_to(candidate):
        return None
    if not candidate.is_dir() or not (candidate / "__init__.py").is_file():
        return None
    return candidate


_PACKAGE_SYMLINK_CACHE: dict[tuple[str, Path, int], frozenset[Path]] = {}


def _grant_package_symlink_targets(name: str, package: Path, read: set[Path]) -> None:
    """Grant read access for symlinked files under ``package`` without widening to shared parents."""
    package_resolved = package.resolve(strict=True)
    cache_key = (name, package_resolved, package_resolved.stat().st_mtime_ns)
    cached = _PACKAGE_SYMLINK_CACHE.get(cache_key)
    if cached is not None:
        read.update(cached)
        return

    discovered: set[Path] = set()
    granted_roots: set[Path] = {package_resolved}
    granted_prefixes: tuple[str, ...] = (f"{package_resolved}{os.sep}",)

    stack: list[Path] = [package]
    while stack:
        current = stack.pop()
        with os.scandir(current) as entries:
            for dirent in entries:
                if dirent.is_symlink():
                    raw_link = os.readlink(dirent.path)
                    if (
                        os.path.isabs(raw_link)
                        and ".." not in raw_link.split(os.sep)
                        and raw_link.startswith(granted_prefixes)
                    ):
                        continue
                    entry = Path(dirent.path)
                    target = entry.resolve(strict=True)
                    if any(
                        target == root or target.is_relative_to(root)
                        for root in granted_roots
                    ):
                        continue
                    rel = entry.relative_to(package)
                    dedicated_root = _dedicated_package_root(
                        name, package_resolved, target, rel
                    )
                    if dedicated_root is not None:
                        discovered.add(dedicated_root)
                        granted_roots.add(dedicated_root)
                        granted_prefixes = tuple(
                            f"{root}{os.sep}" for root in granted_roots
                        )
                    elif target.is_file():
                        discovered.add(target)
                elif dirent.is_dir(follow_symlinks=False):
                    if dirent.name != "__pycache__":
                        stack.append(Path(dirent.path))
    _PACKAGE_SYMLINK_CACHE[cache_key] = frozenset(discovered)
    read.update(discovered)


def nono() -> str:
    """Return the nono launcher for code policy on Linux."""
    executable = shutil.which("nono") if sys.platform == "linux" else None
    if not executable:
        raise ValueError("--policy-mode code requires nono on Linux")
    return str(Path(executable).resolve())


def worker_command(scratch: Path) -> tuple[list[str], dict[str, str]]:
    """Prepare a worker with read-only Python libraries and writable scratch."""
    launcher = nono()
    workspace = scratch.parent
    python = Path(sys.executable).resolve()
    worker = Path(__file__).with_name("worker.py").resolve()
    python_home = workspace / "python"
    packages = workspace / "packages"
    packages.mkdir(exist_ok=True)
    read = {python, worker, python_home, packages}

    def expose(source: Path, destination: Path) -> None:
        source = source.resolve(strict=True)
        try:
            destination.symlink_to(source, target_is_directory=source.is_dir())
        except FileExistsError:
            if not destination.is_symlink() or destination.resolve() != source:
                raise ValueError(
                    f"Unexpected Python worker library path: {destination}"
                )
        read.add(source)

    # Project the standard library without granting the installed site-packages.
    roots = (
        (Path(sysconfig.get_path("stdlib")), "lib"),
        (
            Path(
                sysconfig.get_path(
                    "platstdlib", vars={"platbase": sys.base_exec_prefix}
                )
            ),
            sys.platlibdir,
        ),
    )
    for source, libdir in roots:
        target = (
            python_home
            / libdir
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
        )
        target.mkdir(parents=True, exist_ok=True)
        for entry in source.iterdir():
            if entry.exists() and entry.name not in {"site-packages", "dist-packages"}:
                expose(entry, target / entry.name)

    for name in _ALLOWED_WORKER_PACKAGES:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            continue
        origin = Path(spec.origin)
        package = origin.parent
        if origin.name != "__init__.py" or package.name != name:
            # Never expose a shared parent directory for a single-file module.
            expose(origin, packages / origin.name)
            continue
        expose(package, packages / name)
        # In symlink-mode virtualenvs (e.g., uv cache links), files inside a
        # real package directory resolve to package-exclusive archive roots or
        # individual files; never grant a shared parent directory.
        _grant_package_symlink_targets(name, package, read)
        libraries = package.parent / f"{name}.libs"
        if libraries.is_dir():
            expose(libraries, packages / f"{name}.libs")
            for entry in libraries.iterdir():
                if entry.is_symlink():
                    target = entry.resolve(strict=True)
                    if target.is_file():
                        read.add(target)

    multiarch = sysconfig.get_config_var("MULTIARCH")
    for root in map(Path, ("/lib", "/lib64", "/usr/lib", "/usr/lib64")):
        read.update(path.resolve() for path in root.glob("*.so*") if path.is_file())
        if multiarch and (root / multiarch).is_dir():
            read.add((root / multiarch).resolve())
    loader_cache = Path("/etc/ld.so.cache")
    if loader_cache.is_file():
        read.add(loader_cache)
    soname = sysconfig.get_config_var("INSTSONAME")
    python_lib = Path(sys.base_prefix).resolve() / "lib"
    if soname and (python_lib / soname).is_file():
        read.add((python_lib / soname).resolve())

    manifest = workspace / "nono.json"
    grants = [
        {
            "path": str(path),
            "type": "directory" if path.is_dir() else "file",
            "access": "read",
        }
        for path in sorted(read)
    ]
    grants.extend(
        [
            {"path": str(scratch), "access": "readwrite"},
            {"path": "/dev/null", "type": "file", "access": "readwrite"},
            # CPython builds without getrandom() seed hash randomization here.
            {"path": "/dev/urandom", "type": "file", "access": "read"},
        ]
    )
    manifest.write_text(
        json.dumps(
            {
                "version": "0.1.0",
                "filesystem": {"grants": grants},
                "network": {"mode": "blocked"},
                "process": {"exec_strategy": "direct"},
            }
        ),
        encoding="utf-8",
    )
    command = [
        launcher,
        "wrap",
        "--silent",
        "--config",
        str(manifest),
        "--",
        str(python),
        "-s",
        "-S",
        "-u",
        str(worker),
        str(os.getpid()),
        str(packages),
    ]
    return command, {
        "HOME": str(workspace),
        "TMPDIR": str(scratch),
        "PYTHONHOME": str(python_home),
        "LD_LIBRARY_PATH": str(python_lib),
    }
