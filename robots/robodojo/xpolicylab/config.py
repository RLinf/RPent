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

"""Resolve the evaluation profile, machine settings and loaded input identities."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from rpent.memory.source import prepare_explicit_source
from rpent.planner.base import REASONING_EFFORTS, resolve_model
from rpent.planner.check import CHECK_PLANNERS
from rpent.utils.config import get_repo_root


def _memory_identity(memory: Path) -> dict[str, str] | None:
    marker = memory / ".rpent-source.json"
    if marker.is_file():
        source = json.loads(marker.read_text())
        return {name: source[name] for name in ("repository", "revision")}
    checkout = memory.parent
    if not (checkout / ".git").exists():
        return None
    remote = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    prefix = "https://huggingface.co/datasets/"
    if not remote.startswith(prefix):
        return None
    changes = subprocess.check_output(
        ["git", "--no-optional-locks", "status", "--porcelain", "--", memory.name],
        cwd=checkout,
    )
    if changes:
        raise ValueError(f"Memory differs from its recorded checkout: {memory}")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
    ).strip()
    return {
        "repository": remote[len(prefix) :].removesuffix(".git"),
        "revision": revision,
    }


def deployment_config(overrides: dict[str, Any]) -> dict[str, Any]:
    """Resolve the pinned local evaluation profile and per-run overrides."""
    config = yaml.safe_load(files(__package__).joinpath("deploy.yml").read_text())
    planner = overrides.get("planner", config["planner"])
    if planner not in CHECK_PLANNERS:
        raise ValueError(
            f"Unsupported planner {planner!r}; choose from {', '.join(CHECK_PLANNERS)}"
        )
    if planner != config["planner"]:
        config["model"] = None
        if "reasoning_effort" not in overrides:
            config["reasoning_effort"] = "high" if planner == "api" else "none"
    config.update(overrides)
    if config["env_cfg_type"] != "arx_x5" or config["eval_batch"]:
        raise ValueError("RPent requires single-environment dual ARX X5 evaluation")
    if config["reasoning_effort"] not in REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning_effort {config['reasoning_effort']!r}; "
            f"choose from {', '.join(REASONING_EFFORTS)}"
        )
    for field in ("max_turns", "timeout"):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    revision = config["memory_revision"]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            f"memory_revision must be a 40-character lowercase hex commit SHA, got {revision!r}"
        )
    config["model"] = resolve_model(config["planner"], config["model"])
    if config["planner"] == "api" and not config["model"]:
        raise ValueError("--model is required when --planner api is selected")
    return config


def memory_input(config: dict[str, Any]) -> dict[str, Any]:
    """Record the memory directory and check a known snapshot against the run pin."""
    memory = Path(config["memory_dir"]).resolve()
    if not memory.is_dir():
        raise ValueError(f"Memory directory not found: {memory}")
    expected = {
        "repository": config["memory_repository"],
        "revision": config["memory_revision"],
    }
    source = config.get("memory_source") or _memory_identity(memory)
    if source is not None and source != expected:
        raise ValueError(f"Memory at {memory} uses {source}; expected {expected}")
    return {"path": str(memory), "source": source, "expected_source": expected}


def evaluation_profile(args: argparse.Namespace) -> dict:
    """Resolve the same planner and memory settings for a task and its batch."""
    fields = {
        name: getattr(args, name)
        for name in (
            "planner",
            "model",
            "reasoning_effort",
            "max_turns",
            "timeout",
            "memory_revision",
        )
        if getattr(args, name) is not None
    }
    config = deployment_config(
        {
            **fields,
            "am_endpoint": args.am_endpoint,
            "sam3_endpoint": args.sam3_endpoint,
            "record_trajectory": args.record_trajectory,
        }
    )

    if args.memory_dir is None:
        repo, revision = config["memory_repository"], config["memory_revision"]
        memory = prepare_explicit_source(f"{repo}@{revision}", "robodojo")
        config["memory_source"] = {"repository": repo, "revision": memory.parent.name}
    else:
        memory = args.memory_dir.resolve()
    config["memory_dir"] = str(memory)
    return config


def run_inputs(root: Path, config: dict) -> tuple[dict, dict[str, bytes]]:
    """Record the Git revisions and file contents used by single runs and batches."""
    repo = get_repo_root()
    memory = memory_input(config)
    revisions = {}
    patches = {}
    for name, checkout in (
        ("rpent", repo),
        ("robodojo", root),
        ("xpolicylab", root / "XPolicyLab"),
    ):
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
        ).strip()
        diff = subprocess.check_output(
            ["git", "diff", "--binary", "--ignore-submodules=dirty", "HEAD"],
            cwd=checkout,
        )
        if name == "rpent":
            # git diff HEAD excludes untracked adapter files.
            untracked = subprocess.check_output(
                [
                    "git",
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                    "-z",
                    "--",
                    "robots/robodojo/xpolicylab",
                ],
                cwd=checkout,
            )
            for path in untracked.split(b"\0")[:-1]:
                addition = subprocess.run(
                    ["git", "diff", "--no-index", "--binary", "--", "/dev/null", path],
                    cwd=checkout,
                    stdout=subprocess.PIPE,
                )
                if addition.returncode != 1:
                    addition.check_returncode()
                diff += addition.stdout
        patches[name] = diff
        revisions[name] = {
            "sha": revision,
            "diff_sha256": hashlib.sha256(diff).hexdigest() if diff else None,
        }
    sources = (
        repo / "robots/robodojo/prompts",
        repo / "robots/robodojo/guides",
        Path(memory["path"]),
    )
    hashes = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for source in sources
        for path in sorted(source.rglob("*"))
        if path.is_file()
        and not {".git", "__pycache__"}.intersection(path.relative_to(source).parts)
    }
    return {
        "runtime_root": str(root),
        "revisions": revisions,
        "sha256": hashes,
        "memory": memory,
        "planner": {
            name: config[name]
            for name in ("planner", "model", "reasoning_effort", "max_turns", "timeout")
        },
        "services": {name: config[name] for name in ("am_endpoint", "sam3_endpoint")},
    }, patches
