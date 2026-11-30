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

"""Robot registry: maps robot name to its ``get_robot_spec`` / ``get_toolkit`` factories.

Robot implementations live in the top-level ``robots/`` directory (a sibling of
the ``rpent`` package); a robot is resolved by importing ``robots.<name>``. The
``RobotSpec`` / ``PromptBundle`` / ``RunConfig`` contract types themselves live in
:mod:`rpent.robots` so planners and robots share the same contract types without
crossing module layers. ``RobotSpec`` also carries the runner hooks that keep
CLI orchestration independent of concrete robot implementations.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from typing import TYPE_CHECKING, Any

from rpent.robots.robot_spec import RobotSpec
from rpent.utils.config import get_repo_root
from rpent.utils.logging import get_logger

logger = get_logger("robots")

if TYPE_CHECKING:
    # The toolkit lives in the planner layer, so discovery must import it only
    # for type checking: a core-only environment still enumerates robots.
    from rpent.tools.toolkit import Toolkit

# Robot packages live under ``<repo>/robots/``, which is not part of the installed
# ``rpent`` distribution. Ensure the repo root is importable so ``robots.<name>``
# resolves regardless of the process's current working directory.
_REPO_ROOT = str(get_repo_root())
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _resolve_robot(name: str) -> Any:
    """Import ``robots.<name>`` lazily and return the module."""
    if not name:
        raise ValueError("robot name must be non-empty")
    robot_name = name.lower()
    try:
        return importlib.import_module(f"robots.{robot_name}")
    except ModuleNotFoundError as e:
        # Only a missing robot package is an unknown name. A robot whose own
        # dependency is missing keeps that error, which names the package to
        # install instead of blaming the robot name.
        if e.name == f"robots.{robot_name}":
            raise ValueError(f"unknown robot: {robot_name!r}") from e
        raise


def enumerate_robots() -> tuple[str, ...]:
    """Return the names of importable robot packages under ``robots``.

    A core-only wheel ships no ``robots`` package, so discovery finds nothing;
    the CLI then explains that robot packages come from a checkout.
    """
    try:
        import robots
    except ModuleNotFoundError as exc:
        if exc.name == "robots":
            return ()
        # The package is present but a dependency it imports is not; keep that
        # error, which names what to install.
        raise

    return tuple(
        sorted(
            module.name
            for module in pkgutil.iter_modules(robots.__path__)
            if module.ispkg and not module.name.startswith("_")
        )
    )


def get_robot_spec(name: str) -> RobotSpec:
    return _resolve_robot(name).get_robot_spec()


def get_tool_specs(name: str) -> dict[str, Any]:
    """Return tool-specific specs declared by ``robots.<name>``, or ``{}``."""
    module = _resolve_robot(name)
    factory = getattr(module, "get_tool_specs", None)
    if factory is None:
        return {}
    return dict(factory())


def get_toolkit(name: str, **kwargs) -> Toolkit:
    """Build the robot toolkit and attach configured external MCP servers."""
    toolkit = _resolve_robot(name).get_toolkit(**kwargs)
    config = kwargs.get("config")
    if config is not None and config.mcp_servers:
        try:
            toolkit.add_mcp_servers(config.mcp_servers)
        except BaseException:
            try:
                toolkit.close()
            except Exception:
                logger.warning(
                    "Failed to close toolkit after MCP registration error",
                    exc_info=True,
                )
            raise
    return toolkit
