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

"""Mirror environment presets for ``rpent install`` and ``rpent check --resolve``."""

from __future__ import annotations

from collections.abc import Mapping

from rpent.install.errors import InstallConfigError

DEFAULT_PYPI_MIRROR = "https://mirrors.aliyun.com/pypi/simple"
DEFAULT_GITHUB_PREFIX = "https://gh-proxy.com/"
PYTHON_BUILD_STANDALONE_RELEASES = (
    "https://github.com/astral-sh/python-build-standalone/releases/download"
)
_GITHUB_ORIGIN = "https://github.com/"

__all__ = [
    "DEFAULT_GITHUB_PREFIX",
    "DEFAULT_PYPI_MIRROR",
    "PYTHON_BUILD_STANDALONE_RELEASES",
    "apply_mirror_env",
    "normalize_github_prefix",
]


def normalize_github_prefix(prefix: str) -> str:
    """Normalize a GitHub mirror prefix so it always ends with a single ``/``."""
    cleaned = prefix.strip().rstrip("/")
    if not cleaned or not cleaned.startswith(("http://", "https://")):
        raise InstallConfigError(
            "GITHUB_PREFIX must be an http:// or https:// URL prefix"
        )
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise InstallConfigError(
            "GITHUB_PREFIX must not contain whitespace or control characters"
        )
    return f"{cleaned}/"


def _append_git_instead_of(env: dict[str, str], *, key: str, value: str) -> None:
    """Append a process-scoped Git ``insteadOf`` rewrite without mutating ~/.gitconfig."""
    raw_count = env.get("GIT_CONFIG_COUNT", "0").strip() or "0"
    try:
        count = int(raw_count)
    except ValueError as exc:
        raise InstallConfigError(
            f"GIT_CONFIG_COUNT must be a non-negative integer, got {raw_count!r}"
        ) from exc
    if count < 0:
        raise InstallConfigError(
            f"GIT_CONFIG_COUNT must be a non-negative integer, got {raw_count!r}"
        )
    for idx in range(count):
        if (
            env.get(f"GIT_CONFIG_KEY_{idx}") == key
            and env.get(f"GIT_CONFIG_VALUE_{idx}") == value
        ):
            return
    env[f"GIT_CONFIG_KEY_{count}"] = key
    env[f"GIT_CONFIG_VALUE_{count}"] = value
    env["GIT_CONFIG_COUNT"] = str(count + 1)


def apply_mirror_env(
    env: Mapping[str, str],
    *,
    use_mirror: bool,
    index_url: str | None = None,
) -> dict[str, str]:
    """Return a subprocess environment with RLinf-aligned mirrors enabled when requested."""
    updated = dict(env)
    if not use_mirror:
        return updated

    raw_prefix = updated.get("GITHUB_PREFIX", "").strip()
    github_prefix = normalize_github_prefix(raw_prefix or DEFAULT_GITHUB_PREFIX)
    updated["GITHUB_PREFIX"] = github_prefix
    if not updated.get("UV_PYTHON_INSTALL_MIRROR"):
        updated["UV_PYTHON_INSTALL_MIRROR"] = (
            f"{github_prefix}{PYTHON_BUILD_STANDALONE_RELEASES}"
        )
    if (
        index_url is None
        and not updated.get("UV_DEFAULT_INDEX")
        and not updated.get("UV_INDEX_URL")
    ):
        updated["UV_DEFAULT_INDEX"] = DEFAULT_PYPI_MIRROR

    _append_git_instead_of(
        updated,
        key=f"url.{github_prefix}{_GITHUB_ORIGIN}.insteadOf",
        value=_GITHUB_ORIGIN,
    )
    return updated
