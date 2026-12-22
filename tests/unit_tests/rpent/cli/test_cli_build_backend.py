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

"""Unit tests for the zero-dependency in-tree PEP 517/660 backend in ``cli/``."""

from __future__ import annotations

import builtins
import importlib.util
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_backend():
    path = REPO_ROOT / "cli" / "_build_backend.py"
    spec = importlib.util.spec_from_file_location("rpent_cli_build_backend", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_pyproject_fallback_quote_aware_comments_and_dynamic_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _load_backend()
    sample = """
[build-system]
requires = []
build-backend = "_build_backend"

[project]
name = "sample-cli" # trailing comment
version = "1.2.3"
description = "Launcher with # hash and \\"quoted\\" text" # real comment
requires-python = ">=3.10"
license = { text = "Apache-2.0" } # inline table comment
classifiers = [
    "Development Status :: 3 - Alpha", # item comment
    "Topic :: Software Development :: #NotAComment",
]

[project.urls]
Homepage = "https://example.com/app#anchor" # url comment
"Bug Report" = 'https://example.com/issues#top'

[project.scripts]
sample-tool = "sample_pkg:main" # script comment
"sample-alt" = "sample_pkg:alt"
"""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tomllib":
            raise ModuleNotFoundError("No module named 'tomllib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    meta = backend._parse_pyproject_fallback(sample)
    assert meta["name"] == "sample-cli"
    assert meta["version"] == "1.2.3"
    assert meta["description"] == 'Launcher with # hash and "quoted" text'
    assert meta["requires-python"] == ">=3.10"
    assert meta["license"] == "Apache-2.0"
    assert meta["classifiers"] == [
        "Development Status :: 3 - Alpha",
        "Topic :: Software Development :: #NotAComment",
    ]
    assert meta["urls"] == {
        "Homepage": "https://example.com/app#anchor",
        "Bug Report": "https://example.com/issues#top",
    }
    assert meta["scripts"] == {
        "sample-tool": "sample_pkg:main",
        "sample-alt": "sample_pkg:alt",
    }

    ep_text = backend._entry_points_bytes(meta).decode("utf-8")
    assert "[console_scripts]" in ep_text
    assert "sample-tool = sample_pkg:main" in ep_text
    assert "sample-alt = sample_pkg:alt" in ep_text
    assert "rpent = rpent_cli:main" not in ep_text

    md_text = backend._metadata_bytes(meta).decode("utf-8")
    assert "Classifier: Development Status :: 3 - Alpha" in md_text
    assert "Project-URL: Homepage, https://example.com/app#anchor" in md_text
    assert "Project-URL: Bug Report, https://example.com/issues#top" in md_text


def test_build_wheel_editable_and_sdist_zero_requires(tmp_path: Path) -> None:
    backend = _load_backend()
    assert backend.get_requires_for_build_wheel() == []
    assert backend.get_requires_for_build_editable() == []
    assert backend.get_requires_for_build_sdist() == []

    wheel_name = backend.build_wheel(str(tmp_path))
    wheel_path = tmp_path / wheel_name
    assert wheel_path.is_file()
    with zipfile.ZipFile(wheel_path) as zf:
        names = set(zf.namelist())
        assert "rpent_cli/__init__.py" in names
        dist_info = next(n.split("/")[0] for n in names if ".dist-info/" in n)
        ep = zf.read(f"{dist_info}/entry_points.txt").decode("utf-8")
        assert "rpent = rpent_cli:main" in ep
        md = zf.read(f"{dist_info}/METADATA").decode("utf-8")
        assert "Project-URL: Homepage," in md
        assert "Classifier: Programming Language :: Python :: 3" in md

    editable_dir = tmp_path / "editable"
    editable_dir.mkdir()
    editable_name = backend.build_editable(str(editable_dir))
    with zipfile.ZipFile(editable_dir / editable_name) as zf:
        assert "rpent_cli.pth" in zf.namelist()
        assert Path(zf.read("rpent_cli.pth").decode("utf-8").strip()) == (
            REPO_ROOT / "cli"
        )

    sdist_dir = tmp_path / "sdist"
    sdist_dir.mkdir()
    sdist_name = backend.build_sdist(str(sdist_dir))
    with tarfile.open(sdist_dir / sdist_name, "r:gz") as tf:
        members = set(tf.getnames())
        assert any(m.endswith("/pyproject.toml") for m in members)
        assert any(m.endswith("/_build_backend.py") for m in members)
        assert any(m.endswith("/rpent_cli/__init__.py") for m in members)
        assert any(m.endswith("/PKG-INFO") for m in members)


def test_build_backend_respects_metadata_directory_and_fallback_edges(
    tmp_path: Path,
):
    backend = _load_backend()

    # Fallback parser must handle ']' inside array string literals, escaped
    # quotes in inline license tables, authors, and keywords.
    sample_toml = (
        "[project]\n"
        'name = "demo-cli"\n'
        'version = "1.2.3"\n'
        'description = "Demo # not a comment"\n'
        'requires-python = ">=3.10"\n'
        'license = { text = "Apache \\"2.0\\"" }\n'
        'authors = [{ name = "RPent Team" }]\n'
        'keywords = ["cli", "rpent"]\n'
        "classifiers = [\n"
        '  "Topic :: Software Development [Beta]",\n'
        '  "Programming Language :: Python :: 3",\n'
        "]\n"
        "[project.scripts]\n"
        'demo = "demo_pkg:main"\n'
    )
    parsed = backend._parse_pyproject_fallback(sample_toml)
    assert parsed["license"] == 'Apache "2.0"'
    assert parsed["authors"] == ["RPent Team"]
    assert parsed["keywords"] == ["cli", "rpent"]
    assert parsed["classifiers"] == [
        "Topic :: Software Development [Beta]",
        "Programming Language :: Python :: 3",
    ]
    assert parsed["scripts"] == {"demo": "demo_pkg:main"}

    # build_wheel must reuse caller-supplied metadata_directory instead of regenerating.
    meta_dir = tmp_path / "prepared_meta"
    meta_dir.mkdir()
    dist_info_name = backend.prepare_metadata_for_build_wheel(str(meta_dir))
    metadata_file = meta_dir / dist_info_name / "METADATA"
    metadata_file.write_text(
        metadata_file.read_text(encoding="utf-8") + "\nX-Sentinel: reused\n",
        encoding="utf-8",
    )
    wheel_dir = tmp_path / "wheel_with_meta"
    wheel_dir.mkdir()
    wheel_name = backend.build_wheel(str(wheel_dir), metadata_directory=str(meta_dir))
    with zipfile.ZipFile(wheel_dir / wheel_name) as zf:
        md = zf.read(f"{dist_info_name}/METADATA").decode("utf-8")
        assert "X-Sentinel: reused" in md
