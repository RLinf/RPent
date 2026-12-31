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

"""Static robot-extension descriptor.

Lives in :mod:`rpent.robots` alongside
:class:`~rpent.robots.prompt_bundle.PromptBundle` so robots
and planners can both import it without pulling in
:mod:`rpent.tools` or the RPC transport layer. Tool schemas,
handlers, server lifecycle, and the MCP allowlist live on
:class:`rpent.tools.toolkit.Toolkit` and its robot subclasses —
``RobotSpec`` carries the robot identity, the prompt bundle, and runner hooks
that keep CLI orchestration independent of concrete robot implementations.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import RunFinalizer
from rpent.robots.prompt_bundle import PromptBundle

if TYPE_CHECKING:
    from rpent.robots.runtime import RobotRuntime
    from rpent.tools.toolkit import Toolkit
    from rpent.utils.daemon import ProcessDaemon
    from rpent.utils.mcp_servers import McpServerSpec


def _open_episode(package: str, *args: Any, **kwargs: Any) -> Any:
    return import_module(".rollout", package).open_episode(*args, **kwargs)


def episode_provider(package: str) -> Callable[..., AbstractContextManager["Toolkit"]]:
    """Defer importing ``<package>.rollout:open_episode`` until an episode opens."""
    return partial(_open_episode, package)


@dataclass(frozen=True)
class RunConfig:
    """Derived per-run identifiers produced by :attr:`RobotSpec.parse_config`."""

    recipe_tag: str
    output_dir: Path
    prompt_vars: dict[str, Any]
    task_desc: dict[str, Any]
    enable_direct_action: bool = False
    #: External MCP servers available to this run. The robot contributes the
    #: ``mcp_servers`` section of its own config; the CLI merges in servers from
    #: ``--mcp-config``, and ``open_robot_session`` registers them on the robot's
    #: :class:`~rpent.tools.toolkit.Toolkit`. Empty when no server is declared.
    mcp_servers: tuple["McpServerSpec", ...] = ()
    #: False builds toolkits without a memory corpus or file tools.
    use_memory: bool = True


@dataclass(frozen=True)
class RobotSpec:
    """Robot-level (non-tool) extension points for RPent."""

    name: str
    prompts: PromptBundle
    add_cli_args: Callable[[argparse.ArgumentParser, bool], None]
    parse_config: Callable[[argparse.Namespace], RunConfig]
    init_runtime: (
        Callable[
            [argparse.Namespace, Path, DashboardEventSink, set[str] | None],
            tuple[list["ProcessDaemon"], dict[str, Any]],
        ]
        | None
    ) = None
    #: Declarative context-managed runtime opener returning a :class:`RobotRuntime`.
    #: Hosts call :func:`open_robot_runtime`, which wraps ``init_runtime`` when
    #: this field is unset.
    open_runtime: (
        Callable[
            [argparse.Namespace, Path, DashboardEventSink, set[str] | None],
            "RobotRuntime",
        ]
        | None
    ) = None
    #: Refine prompt variables after runtime startup when the prompt depends on
    #: the connected runtime, such as the tools the task actually registers.
    #: The returned values are merged over ``RunConfig.prompt_vars`` for both
    #: the user- and system-prompt renders; the interactive CLI keeps its
    #: earlier user render as the editable default of the first prompt. A robot
    #: that also reads one of these values in ``open_session`` must derive it
    #: from the same connected-runtime facts.
    prepare_prompt_vars: (
        Callable[[argparse.Namespace, RunConfig, dict[str, Any]], dict[str, Any]] | None
    ) = None
    #: Resolve Dashboard configuration from session options; None disables it.
    resolve_dashboard: Callable[[argparse.Namespace], DashboardSpec] | None = None
    #: Physical scene restoration requires operator involvement, not simulator reset.
    #: Operator input requires an exclusive terminal unless an external ENV owns it.
    is_real_robot: bool = False
    #: Whether the robot implements the exploration-time toolkit contract.
    #: The CLI uses this instead of hard-coding robot names so real-robot
    #: extensions can opt into exploration with their own reset semantics.
    supports_exploration: bool = False
    #: Supports human-interactive exploration via the shared HIL input broker.
    #: Requires supports_exploration, open_session(operator_input=...), and toolkit
    #: request_direct_verdict/finalize_direct_verdict/direct_verdict_requested.
    #: Operator success gates automatic memory publication for this capability.
    supports_human_interactive_exploration: bool = False
    memory_repo_id: str = "RLinf/RPent-memory"
    #: Validate robot arguments without I/O before CLI or Dashboard services start.
    validate_args: Callable[[argparse.Namespace], None] | None = None
    #: Prepare per-task memory before prompts, planner, toolkit or task services.
    #: The hook owns synchronization and sets prompt_vars['memory_dir']; robots
    #: without a hook use the shared HF sync. Dashboard defers hooked sync until
    #: the task's model and configuration are known.
    prepare_memory: Callable[[argparse.Namespace, RunConfig], None] | None = None
    finalize_run: RunFinalizer | None = None
    #: Replay this robot's recorded plan for one cell, in place of a planner.
    #: Takes the toolkit, the cell tag, and a note sink; returns at least
    #: ``{"done": bool}``. Left unset by robots without Flash Mode.
    run_flash: Callable[[Any, str, Callable[[str], None]], dict[str, Any]] | None = None
    #: Native trajectory layouts and training export settings; None if unsupported.
    #: layouts maps each action format to its paired state and action field layouts.
    #: Fields are ordered, with key paths relative to payload data. raw_dtype applies
    #: to native values; dtype_from selects an earlier field's dtype by index.
    flywheel: dict[str, Any] | None = None
    #: This backend can provide robot tools without an action model.
    supports_no_am: bool = False
    #: Optional tool-driven simulator episode yielding a standard ``Toolkit``.
    open_episode: Callable[..., AbstractContextManager["Toolkit"]] | None = None

    def __post_init__(self) -> None:
        if self.open_runtime is None and self.init_runtime is None:
            raise ValueError(
                f"RobotSpec {self.name!r} must define open_runtime or init_runtime"
            )
