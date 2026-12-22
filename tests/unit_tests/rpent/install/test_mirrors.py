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

"""Unit tests for RLinf-aligned mirror environment presets."""

from __future__ import annotations

import pytest

from rpent.install.errors import InstallConfigError
from rpent.install.mirrors import (
    DEFAULT_GITHUB_PREFIX,
    DEFAULT_PYPI_MIRROR,
    PYTHON_BUILD_STANDALONE_RELEASES,
    apply_mirror_env,
    normalize_github_prefix,
)


def test_apply_mirror_env_noop_when_disabled() -> None:
    base = {"PATH": "/usr/bin"}
    result = apply_mirror_env(base, use_mirror=False)
    assert result == base
    assert result is not base


def test_apply_mirror_env_sets_rlinf_defaults_and_scoped_git_rewrite() -> None:
    result = apply_mirror_env(
        {"PATH": "/usr/bin", "UV_PYTHON_INSTALL_MIRROR": ""}, use_mirror=True
    )
    assert result["GITHUB_PREFIX"] == DEFAULT_GITHUB_PREFIX
    assert (
        result["UV_PYTHON_INSTALL_MIRROR"]
        == f"{DEFAULT_GITHUB_PREFIX}{PYTHON_BUILD_STANDALONE_RELEASES}"
    )
    assert result["UV_DEFAULT_INDEX"] == DEFAULT_PYPI_MIRROR
    assert result["GIT_CONFIG_COUNT"] == "1"
    assert (
        result["GIT_CONFIG_KEY_0"]
        == f"url.{DEFAULT_GITHUB_PREFIX}https://github.com/.insteadOf"
    )
    assert result["GIT_CONFIG_VALUE_0"] == "https://github.com/"


def test_apply_mirror_env_respects_overrides_and_existing_git_config() -> None:
    base = {
        "GITHUB_PREFIX": "https://mirror.example.org/gh///",
        "UV_PYTHON_INSTALL_MIRROR": "https://custom-python.example.org",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.sslVerify",
        "GIT_CONFIG_VALUE_0": "true",
    }
    with_index = apply_mirror_env(
        base, use_mirror=True, index_url="https://pypi.custom.org/simple"
    )
    assert with_index["GITHUB_PREFIX"] == "https://mirror.example.org/gh/"
    assert "UV_DEFAULT_INDEX" not in with_index
    assert with_index["UV_PYTHON_INSTALL_MIRROR"] == "https://custom-python.example.org"
    assert with_index["GIT_CONFIG_COUNT"] == "2"
    assert (
        with_index["GIT_CONFIG_KEY_1"]
        == "url.https://mirror.example.org/gh/https://github.com/.insteadOf"
    )

    # Re-applying is idempotent and does not duplicate the Git rewrite.
    reapplied = apply_mirror_env(
        with_index, use_mirror=True, index_url="https://pypi.custom.org/simple"
    )
    assert reapplied["GIT_CONFIG_COUNT"] == "2"


@pytest.mark.parametrize(
    "bad_prefix",
    [
        "   ",
        "///",
        "gh-proxy.com",
        "https://gh proxy.com/",
        "https://gh-proxy.com/\nfoo",
    ],
)
def test_mirror_validation_rejects_bad_prefix_and_git_count(bad_prefix: str) -> None:
    with pytest.raises(InstallConfigError, match="GITHUB_PREFIX"):
        normalize_github_prefix(bad_prefix)
    with pytest.raises(InstallConfigError, match="GIT_CONFIG_COUNT"):
        apply_mirror_env({"GIT_CONFIG_COUNT": "abc"}, use_mirror=True)
    with pytest.raises(InstallConfigError, match="GIT_CONFIG_COUNT"):
        apply_mirror_env({"GIT_CONFIG_COUNT": "-1"}, use_mirror=True)
