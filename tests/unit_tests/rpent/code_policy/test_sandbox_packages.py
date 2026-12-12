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

"""Verify SciPy and NumPy read-only nono grants in the isolated Python worker."""

from __future__ import annotations

import importlib.util
import json
import socket
from pathlib import Path

import pytest

from rpent.code_policy import sandbox
from rpent.code_policy.runtime import CodeSession


def test_worker_command_exposes_scipy_when_installed_and_skips_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "nono", lambda: "/usr/local/bin/nono")

    scratch_with = tmp_path / "with_scipy" / "scratch"
    scratch_with.mkdir(parents=True)
    scipy_spec = importlib.util.find_spec("scipy")
    if scipy_spec is not None and scipy_spec.origin is not None:
        cmd, _ = sandbox.worker_command(scratch_with)
        manifest = json.loads(
            (scratch_with.parent / "nono.json").read_text(encoding="utf-8")
        )
        grant_paths = {
            grant["path"]: grant["access"] for grant in manifest["filesystem"]["grants"]
        }
        assert (scratch_with.parent / "packages" / "numpy").is_symlink()
        assert (scratch_with.parent / "packages" / "scipy").is_symlink()
        scipy_origin = Path(scipy_spec.origin)
        assert grant_paths[str(scipy_origin.parent.resolve())] == "read"
        resolved_scipy_root = scipy_origin.resolve().parent
        if resolved_scipy_root.name == "scipy":
            assert grant_paths[str(resolved_scipy_root)] == "read"
        scipy_libs = scipy_origin.parent.parent / "scipy.libs"
        if scipy_libs.is_dir():
            assert (scratch_with.parent / "packages" / "scipy.libs").is_symlink()
            assert grant_paths[str(scipy_libs.resolve())] == "read"
            for entry in scipy_libs.iterdir():
                if entry.is_symlink():
                    target = entry.resolve(strict=True)
                    assert grant_paths[str(target)] == "read"
                    if target.parent != scipy_libs.resolve():
                        assert str(target.parent) not in grant_paths
        assert "-s" in cmd
        assert "-S" in cmd
        assert grant_paths["/dev/urandom"] == "read"
        assert "/dev" not in grant_paths
        assert manifest["network"]["mode"] == "blocked"

    real_find_spec = importlib.util.find_spec

    def _without_scipy(name: str, package: str | None = None):
        if name == "scipy":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(sandbox.importlib.util, "find_spec", _without_scipy)
    scratch_without = tmp_path / "without_scipy" / "scratch"
    scratch_without.mkdir(parents=True)
    sandbox.worker_command(scratch_without)
    assert (scratch_without.parent / "packages" / "numpy").is_symlink()
    assert not (scratch_without.parent / "packages" / "scipy").exists()


def test_worker_imports_scipy_rotation_under_nono_while_blocking_host_and_network(
    tmp_path: Path,
) -> None:
    if importlib.util.find_spec("scipy") is None:
        pytest.skip("scipy not installed in this test environment")

    host_secret = tmp_path / "host-secret.txt"
    host_secret.write_text("top-secret-token", encoding="utf-8")
    workspace = tmp_path / "worker_ws"
    workspace.mkdir()

    session = CodeSession(
        tools=[],
        dispatch=lambda name, args: {},
        workspace=workspace,
    )
    try:
        res = session.execute(
            "import numpy as np\n"
            "from scipy.spatial.transform import Rotation\n"
            "rot = Rotation.from_quat([0.0, 0.0, 0.0, 1.0])\n"
            "mat = rot.as_matrix()\n"
            "print(mat.shape, round(float(np.trace(mat)), 6))\n",
            timeout_s=15.0,
        )
        assert res["exception"] is None, res
        assert res["stdout"].strip() == "(3, 3) 3.0"

        # Repo imports remain blocked under -s -S.
        blocked_import = session.execute("import rpent\n", timeout_s=10.0)
        assert blocked_import["exception"] is not None
        assert blocked_import["exception"]["type"] == "ModuleNotFoundError"

        # Host files outside nono grants are denied by Landlock.
        blocked_read = session.execute(
            f"open({str(host_secret)!r}, encoding='utf-8').read()\n",
            timeout_s=10.0,
        )
        assert blocked_read["exception"] is not None
        assert blocked_read["exception"]["type"] == "PermissionError"

        # Network sockets are denied by nono + seccomp.
        with socket.create_server(("127.0.0.1", 0)) as listener:
            addr = listener.getsockname()
            blocked_net = session.execute(
                "import socket\n"
                f"socket.create_connection({addr!r}, timeout=1).close()\n",
                timeout_s=10.0,
            )
        assert blocked_net["exception"] is not None
        assert blocked_net["exception"]["type"] in ("PermissionError", "OSError")
    finally:
        session.close()


def test_worker_command_does_not_grant_shared_parent_directories_for_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(sandbox, "nono", lambda: "/usr/local/bin/nono")

    # Simulate a shared parent directory containing unrelated secrets alongside
    # symlinked package/library files, plus a second archive for a submodule.
    shared_dir = tmp_path / "shared_parent"
    shared_dir.mkdir()
    (shared_dir / "secret.txt").write_text("do-not-expose", encoding="utf-8")
    shared_init = shared_dir / "__init__.py"
    shared_init.write_text("# flat init\n", encoding="utf-8")
    shared_so = shared_dir / "libscipy_openblas.so"
    shared_so.write_bytes(b"\x7fELF")

    archive_b = tmp_path / "archive_b" / "scipy"
    (archive_b / "sub").mkdir(parents=True)
    (archive_b / "__init__.py").write_text("", encoding="utf-8")
    sub_mod = archive_b / "sub" / "mod.py"
    sub_mod.write_text("X = 1\n", encoding="utf-8")

    site = tmp_path / "fake_site"
    pkg_dir = site / "scipy"
    (pkg_dir / "sub").mkdir(parents=True)
    (pkg_dir / "__init__.py").symlink_to(shared_init)
    (pkg_dir / "sub" / "mod.py").symlink_to(sub_mod)

    libs_dir = site / "scipy.libs"
    libs_dir.mkdir()
    (libs_dir / "libscipy_openblas.so").symlink_to(shared_so)

    real_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str, package: str | None = None):
        if name == "scipy":
            return SimpleNamespace(origin=str(pkg_dir / "__init__.py"))
        return real_find_spec(name, package)

    monkeypatch.setattr(sandbox.importlib.util, "find_spec", _fake_find_spec)
    scratch = tmp_path / "ws" / "scratch"
    scratch.mkdir(parents=True)
    sandbox.worker_command(scratch)

    manifest = json.loads((scratch.parent / "nono.json").read_text(encoding="utf-8"))
    grants = {g["path"]: g for g in manifest["filesystem"]["grants"]}

    assert grants["/dev/urandom"] == {
        "path": "/dev/urandom",
        "type": "file",
        "access": "read",
    }
    # Shared parent directory must NEVER be granted.
    assert str(shared_dir.resolve()) not in grants
    assert str(site.resolve()) not in grants
    # Exact symlinked files in the shared directory get file-only read grants.
    assert grants[str(shared_init.resolve())]["type"] == "file"
    assert grants[str(shared_init.resolve())]["access"] == "read"
    assert grants[str(shared_so.resolve())]["type"] == "file"
    assert grants[str(shared_so.resolve())]["access"] == "read"
    # Cross-archive package-exclusive root IS granted as a directory.
    assert grants[str(archive_b.resolve())]["type"] == "directory"
    assert grants[str(archive_b.resolve())]["access"] == "read"
    # Package-exclusive venv directories are granted.
    assert grants[str(pkg_dir.resolve())]["type"] == "directory"
    assert grants[str(libs_dir.resolve())]["type"] == "directory"
