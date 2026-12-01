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

"""Shared CLI/Dashboard memory preparation, before a task starts."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from rpent.memory import MemoryManager
from rpent.memory.source import prepare_explicit_source
from rpent.memory.workspace import prepare_workspace, resolve_memory_workspace
from rpent.planner.base import resolve_model
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.utils.config import get_memory_dir


def memory_source_root(args: Namespace, spec: RobotSpec, config: RunConfig) -> Path:
    """Return the configured source directory before a working copy is created."""
    return Path(
        config.prompt_vars.get("memory_dir")
        or args.memory_dir
        or get_memory_dir(spec.name)
    )


def prepare_run_memory(
    args: Namespace, spec: RobotSpec, config: RunConfig, *, requires_copy: bool = False
) -> None:
    """Select the corpus and bind prompts, tools and merges to the active root."""
    mode = resolve_memory_workspace(
        getattr(args, "memory_workspace", "auto"),
        explore=getattr(args, "explore", False),
        requires_copy=requires_copy,
    )
    args.model = resolve_model(args.planner, args.model)
    verified = None
    if spec.prepare_memory is not None:
        verified = spec.prepare_memory(args, config)
    else:
        profile = getattr(args, "memory_profile", None) or (
            "local" if getattr(args, "explore", False) else "hf"
        )
        if profile != "local":
            if args.memory_repo is not None:
                root = prepare_explicit_source(args.memory_repo, spec.name)
                config.prompt_vars["memory_dir"] = str(root)
                args.memory_dir = str(root)
            else:
                MemoryManager(get_memory_dir(spec.name)).sync(
                    remote_repo=spec.memory_repo_id
                )

    if mode == "copy" or verified is not None:
        source = memory_source_root(args, spec, config)
        active = prepare_workspace(
            source, Path(config.output_dir), copy=mode == "copy", verified=verified
        )
        if mode == "copy":
            config.prompt_vars.update(
                memory_dir=str(active),
                memory_inbox=str(active / "_internal" / "inbox" / config.recipe_tag),
            )
    else:
        (Path(config.output_dir) / "memory-source.json").unlink(missing_ok=True)
