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

    numpy = importlib.util.find_spec("numpy")
    if numpy is not None and numpy.origin is not None:
        package = Path(numpy.origin).parent
        expose(package, packages / "numpy")
        libraries = package.parent / "numpy.libs"
        if libraries.is_dir():
            expose(libraries, packages / "numpy.libs")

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
