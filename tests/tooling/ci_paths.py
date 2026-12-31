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

"""Pure stdlib single source of truth for CI install and runtime path triggers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

INSTALL_GLOBAL_PREFIXES: tuple[str, ...] = ("rpent/install/", "cli/")
INSTALL_GLOBAL_FILES: frozenset[str] = frozenset(
    {
        "rpent/cli/checkout.py",
        "rpent/cli/entry.py",
        "rpent/cli/install.py",
        "requirements/install.sh",
        "rpent-install.sh",
        "pyproject.toml",
        "setup.py",
        "MANIFEST.in",
        "tests/e2e_tests/run_gpu_suite.sh",
        ".github/workflows/embodied-gpu-e2e.yml",
    }
)
RUNTIME_GLOBAL_FILES: frozenset[str] = frozenset(
    {
        "tests/tooling/ci_paths.py",
        "tests/tooling/ci_targets.py",
        "tests/tooling/gpu_slots.py",
        ".github/workflows/optin-gpu-e2e.yml",
    }
)


def component_manifests(root: Path) -> Iterator[Path]:
    """Find component and tool variant manifests without importing checkout code."""
    for pattern in ("robots/*/component.toml", "components/*/*/component.toml"):
        for path in sorted(root.glob(pattern)):
            if path.parent.name.startswith((".", "_")):
                continue
            yield path
            if path.parent.parent == root / "components/tools":
                for variant in sorted(path.parent.glob("*/component.toml")):
                    if not variant.parent.name.startswith((".", "_")):
                        yield variant


def is_component_install_file(rel_path: str) -> bool:
    """Return whether a file inside a component directory affects its installation."""
    path = Path(rel_path)
    if path.name == "component.toml":
        return True
    if "requirements" in path.parts:
        return True
    return path.name.endswith(("requirements.txt", "override.txt", "constraints.txt"))
