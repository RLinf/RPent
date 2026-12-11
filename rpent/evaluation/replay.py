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

"""Export and load schema-v1 tool replay bundles from schema-v5 trajectories."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rpent.evaluation.result import write_json_atomic
from rpent.evaluation.tool import EvalCase
from rpent.session.trajectory_reader import (
    decode_recorded_value,
    iter_trajectories,
    read_tool_calls,
)

if TYPE_CHECKING:
    from rpent.robots import RobotSpec

REPLAY_BUNDLE_SCHEMA_VERSION = 1

_RESET_TOOL_NAMES = frozenset({"reset", "reset_episode"})

CaseBucket = Literal["bad_case", "good_case", "ignored"]
CallClassifier = Callable[[dict[str, Any]], tuple[CaseBucket, str]]


@dataclass(frozen=True)
class ReplayBundle:
    """Validated schema-v1 tool evaluation bundle."""

    tool_name: str
    robot: str
    episodes: dict[str, dict[str, Any]]
    cases: tuple[EvalCase, ...]


@dataclass(frozen=True)
class ReplayCaseContext:
    """Read-only trajectory context passed to a tool's export extras hook."""

    trajectory_root: Path
    robot_spec: RobotSpec
    call: dict[str, Any]
    tool_args: dict[str, Any]
    actions: list[dict[str, Any]]
    prefix_start: int
    prefix_len: int
    bucket: Literal["bad_case", "good_case"]
    reason: str


@dataclass(frozen=True)
class ReplayCaseExtras:
    """Optional tool-specific expectations, tags, and provenance for one exported case."""

    expected: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)


ReplayExtrasExtractor = Callable[[ReplayCaseContext], ReplayCaseExtras]


def add_replay_export_args(parser: argparse.ArgumentParser) -> None:
    """Register standard CLI flags for trajectory bad-case export."""
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        required=True,
        type=Path,
        help="Trajectory directory or root containing trajectory runs (repeatable).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the exported replay bundle JSON.",
    )
    parser.add_argument(
        "--robot",
        default=None,
        help="Filter trajectories to a single robot name when inputs contain several.",
    )
    parser.add_argument(
        "--pattern",
        default="*",
        help="Glob for child directories under each --input root (default: *).",
    )
    parser.add_argument(
        "--good-sample",
        type=int,
        default=0,
        help="Number of passing calls to sample alongside bad cases for regression checks.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic --good-sample selection (default: 0).",
    )


def parse_case_int(value: Any, field_name: str, *, case_id: Any) -> int:
    """Require a non-bool integer for replay bundle or tool-case fields."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"case {case_id!r} field {field_name!r} must be an integer, got {value!r}"
        )
    return value


def extract_env_config(
    task: dict[str, Any],
    scene_arg_keys: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract whitelisted scene arguments and ``task_desc`` from a task record."""
    config_data = (task.get("config") or {}).get("data") or {}
    arguments = config_data.get("arguments") or {}
    run_cfg = config_data.get("run") or {}
    task_desc = dict(run_cfg.get("task_desc") or {})
    env_config = {
        key: arguments[key]
        for key in scene_arg_keys
        if key in arguments and arguments[key] is not None
    }
    return env_config, task_desc


def slice_prefix_actions(
    ordered_calls: Sequence[dict[str, Any]],
    call_order: dict[str, int],
    actions: Sequence[dict[str, Any]],
    target_call_id: str,
) -> tuple[int, int]:
    """Return ``(prefix_start, prefix_len)`` since the last completed reset."""
    target_pos = call_order[target_call_id]
    last_reset_pos = -1
    for idx in range(target_pos):
        prev = ordered_calls[idx]
        if prev.get("name") in _RESET_TOOL_NAMES and prev.get("status") == "completed":
            last_reset_pos = idx

    prefix_start: int | None = None
    prefix_len = 0
    for action_index, action in enumerate(actions):
        pos = call_order.get(action.get("tool_call_id", ""), -1)
        if last_reset_pos < pos < target_pos:
            if prefix_start is None:
                prefix_start = action_index
            prefix_len += 1
        elif pos >= target_pos:
            break
    return (0 if prefix_start is None else prefix_start), prefix_len


def _parse_tool_args(call: dict[str, Any]) -> dict[str, Any]:
    raw_args = (call.get("arguments") or {}).get("data")
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return {"_raw": raw_args}
        return dict(parsed) if isinstance(parsed, dict) else {"_raw": parsed}
    return {}


def _discover_trajectories(
    input_roots: Path | str | Sequence[Path | str],
    pattern: str,
) -> list[dict[str, Any]]:
    roots = [input_roots] if isinstance(input_roots, (Path, str)) else list(input_roots)
    if not roots:
        raise ValueError("at least one input_root is required")
    seen: set[Path] = set()
    trajectories: list[dict[str, Any]] = []
    for root in roots:
        for trajectory in iter_trajectories(root, pattern=pattern):
            resolved = Path(trajectory["root"]).resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            trajectories.append(trajectory)
    return trajectories


def export_replay_cases(
    input_roots: Path | str | Sequence[Path | str],
    output_path: Path | str,
    *,
    tool_name: str,
    classify_call: CallClassifier,
    extract_extras: ReplayExtrasExtractor | None = None,
    pattern: str = "*",
    robot: str | None = None,
    good_sample: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Scan trajectories, filter bad cases for ``tool_name``, and write a replay bundle."""
    if (
        isinstance(good_sample, bool)
        or not isinstance(good_sample, int)
        or good_sample < 0
    ):
        raise ValueError(
            f"good_sample must be a non-negative integer, got {good_sample!r}"
        )

    from rpent.robots import get_robot_spec

    trajectories = _discover_trajectories(input_roots, pattern)
    detected_robot: str | None = robot
    scene_arg_keys: tuple[str, ...] = ()
    robot_spec = None

    bad_cases: list[dict[str, Any]] = []
    good_cases: list[dict[str, Any]] = []
    bad_breakdown: Counter[str] = Counter()
    ignored_breakdown: Counter[str] = Counter()
    seen_case_ids: set[str] = set()
    matched_trajectories = 0
    total_calls = 0

    raw_episodes: dict[str, dict[str, Any]] = {}
    episode_actions_raw: dict[str, tuple[Path, list[dict[str, Any]]]] = {}

    for trajectory in trajectories:
        traj_root = Path(trajectory["root"]).resolve()
        task = trajectory["task"]
        task_id = str(task["task_id"])
        arguments = ((task.get("config") or {}).get("data") or {}).get(
            "arguments"
        ) or {}
        traj_robot = arguments.get("robot_name")
        if not isinstance(traj_robot, str) or not traj_robot:
            raise ValueError(f"{traj_root}: task config missing robot_name")
        if robot is not None and traj_robot != robot:
            continue
        if detected_robot is None:
            detected_robot = traj_robot
        elif traj_robot != detected_robot:
            raise ValueError(
                f"Mixed robots found ({detected_robot!r} and {traj_robot!r}); "
                "export each robot separately or pass --robot to filter"
            )
        if robot_spec is None:
            robot_spec = get_robot_spec(detected_robot)
            if robot_spec.replay is not None:
                scene_arg_keys = tuple(robot_spec.replay.scene_arg_keys)

        matched_trajectories += 1
        ordered_calls = read_tool_calls(traj_root)
        call_order = {
            str(call["tool_call_id"]): idx
            for idx, call in enumerate(ordered_calls)
            if call.get("tool_call_id") is not None
        }
        actions = trajectory["actions"]
        env_config, task_desc = extract_env_config(task, scene_arg_keys)
        run_cfg = ((task.get("config") or {}).get("data") or {}).get("run") or {}
        recipe_tag = str(run_cfg.get("recipe_tag") or task_id[:12])
        task_label = str(
            env_config.get("task_name")
            or env_config.get("suite")
            or env_config.get("task")
            or ""
        )

        if task_id in raw_episodes:
            raise ValueError(
                f"Duplicate task_id {task_id!r} found in "
                f"{raw_episodes[task_id]['source_dir']!r} and {str(traj_root)!r}"
            )
        raw_episodes[task_id] = {
            "source_dir": str(traj_root),
            "recipe_tag": recipe_tag,
            "env_config": env_config,
            "task_desc": task_desc,
        }
        episode_actions_raw[task_id] = (traj_root, actions)

        for call in ordered_calls:
            if call.get("name") != tool_name:
                continue
            total_calls += 1
            bucket, reason = classify_call(call)
            if bucket == "ignored":
                ignored_breakdown[reason] += 1
                continue

            raw_call_id = call.get("tool_call_id")
            if raw_call_id is None:
                ignored_breakdown["missing_tool_call_id"] += 1
                continue
            tool_call_id = str(raw_call_id)
            tool_args = _parse_tool_args(call)
            prefix_start, prefix_len = slice_prefix_actions(
                ordered_calls, call_order, actions, tool_call_id
            )

            case_id = f"{recipe_tag}__{tool_call_id}"
            if case_id in seen_case_ids:
                base_case_id = f"{recipe_tag}_{task_id[:8]}__{tool_call_id}"
                case_id = base_case_id
                suffix = 2
                while case_id in seen_case_ids:
                    case_id = f"{base_case_id}_{suffix}"
                    suffix += 1
            seen_case_ids.add(case_id)

            tags: dict[str, str] = {
                "bucket": "bad_case" if bucket == "bad_case" else "regression_pass",
                "orig_status": reason,
            }
            if task_label:
                tags["task"] = task_label
            source: dict[str, Any] = {
                "tool_call_id": tool_call_id,
                "call_status": call.get("status"),
                "orig_status": reason,
            }
            expected: dict[str, Any] = {}
            if extract_extras is not None:
                extras = extract_extras(
                    ReplayCaseContext(
                        trajectory_root=traj_root,
                        robot_spec=robot_spec,
                        call=call,
                        tool_args=tool_args,
                        actions=actions,
                        prefix_start=prefix_start,
                        prefix_len=prefix_len,
                        bucket=bucket,
                        reason=reason,
                    )
                )
                expected.update(extras.expected)
                tags.update(extras.tags)
                source.update(extras.source)

            case_entry = {
                "case_id": case_id,
                "episode_id": task_id,
                "prefix_start": prefix_start,
                "prefix_len": prefix_len,
                "tool_args": tool_args,
                "expected": expected,
                "source": source,
                "tags": tags,
            }
            if bucket == "bad_case":
                bad_breakdown[reason] += 1
                bad_cases.append(case_entry)
            else:
                good_cases.append(case_entry)

    sampled_good: list[dict[str, Any]] = []
    if good_sample > 0 and good_cases:
        sample_count = min(good_sample, len(good_cases))
        chosen = set(random.Random(seed).sample(range(len(good_cases)), sample_count))
        sampled_good = [case for idx, case in enumerate(good_cases) if idx in chosen]

    exported_cases = sorted(
        [*bad_cases, *sampled_good],
        key=lambda item: (
            item["episode_id"],
            item["prefix_start"],
            item["prefix_len"],
            item["source"]["tool_call_id"],
        ),
    )

    max_needed_end: dict[str, int] = {}
    for case in exported_cases:
        ep_id = case["episode_id"]
        needed = int(case["prefix_start"]) + int(case["prefix_len"])
        max_needed_end[ep_id] = max(max_needed_end.get(ep_id, 0), needed)

    episodes: dict[str, dict[str, Any]] = {}
    for ep_id in sorted(max_needed_end):
        traj_root, actions = episode_actions_raw[ep_id]
        needed_actions = actions[: max_needed_end[ep_id]]
        decoded_actions = [
            {
                "format": (action.get("action") or {}).get("format"),
                "data": decode_recorded_value(
                    traj_root, (action.get("action") or {}).get("data")
                ),
            }
            for action in needed_actions
        ]
        episodes[ep_id] = {
            **raw_episodes[ep_id],
            "actions": decoded_actions,
        }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "tool_name": tool_name,
        "robot": detected_robot,
        "trajectories": matched_trajectories,
        "total_calls": total_calls,
        "bad_cases": len(bad_cases),
        "good_cases_total": len(good_cases),
        "good_cases_sampled": len(sampled_good),
        "exported_cases": len(exported_cases),
        "episodes": len(episodes),
        "bad_breakdown": dict(sorted(bad_breakdown.items())),
        "ignored_breakdown": dict(sorted(ignored_breakdown.items())),
    }
    document = {
        "schema_version": REPLAY_BUNDLE_SCHEMA_VERSION,
        "tool_name": tool_name,
        "robot": detected_robot,
        "summary": summary,
        "episodes": episodes,
        "cases": exported_cases,
    }
    written = write_json_atomic(destination, document)
    return {**summary, "output_path": str(written)}


def load_replay_bundle(
    path: Path | str,
    *,
    expected_tool: str | None = None,
) -> ReplayBundle:
    """Load and validate a schema-v1 tool replay bundle JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(
            f"replay bundle file must contain a JSON object, got {type(raw).__name__}"
        )
    schema_version = raw.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or schema_version != REPLAY_BUNDLE_SCHEMA_VERSION
    ):
        raise ValueError(
            f"replay bundle schema_version must be {REPLAY_BUNDLE_SCHEMA_VERSION}, "
            f"got {schema_version!r}"
        )
    tool_name = raw.get("tool_name")
    if not isinstance(tool_name, str) or not tool_name:
        raise ValueError(f"replay bundle missing valid tool_name, got {tool_name!r}")
    if expected_tool is not None and tool_name != expected_tool:
        raise ValueError(
            f"replay bundle tool_name must be {expected_tool!r}, got {tool_name!r}"
        )
    robot = raw.get("robot")
    if not isinstance(robot, str) or not robot:
        raise ValueError(f"replay bundle missing valid robot name, got {robot!r}")
    episodes = raw.get("episodes")
    if not isinstance(episodes, dict):
        raise ValueError("replay bundle 'episodes' must be a JSON object")
    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("replay bundle 'cases' must be a JSON array")

    cases: list[EvalCase] = []
    for item in raw_cases:
        if not isinstance(item, dict):
            raise ValueError(
                f"replay bundle case must be a JSON object, got {type(item).__name__}"
            )
        raw_case_id = item.get("case_id")
        if not isinstance(raw_case_id, str) or not raw_case_id:
            raise ValueError(f"replay bundle case missing valid case_id: {item!r}")
        raw_tool_args = item.get("tool_args")
        if raw_tool_args is None:
            tool_args: dict[str, Any] = {}
        elif isinstance(raw_tool_args, dict):
            tool_args = dict(raw_tool_args)
        else:
            raise ValueError(
                f"case {raw_case_id!r} field 'tool_args' must be a JSON object, "
                f"got {type(raw_tool_args).__name__}"
            )

        raw_episode_id = item.get("episode_id")
        prefix_start = parse_case_int(
            item.get("prefix_start", 0), "prefix_start", case_id=raw_case_id
        )
        prefix_len = parse_case_int(
            item.get("prefix_len", 0), "prefix_len", case_id=raw_case_id
        )
        if prefix_start < 0 or prefix_len < 0:
            raise ValueError(
                f"case {raw_case_id!r} prefix_start and prefix_len must be non-negative"
            )

        if raw_episode_id is None:
            if prefix_len > 0:
                raise ValueError(
                    f"case {raw_case_id!r} has prefix_len={prefix_len} without an episode_id"
                )
            episode_id: str | None = None
            prefix_actions: tuple[dict[str, Any], ...] = ()
        else:
            episode_id = str(raw_episode_id)
            episode = episodes.get(episode_id)
            if not isinstance(episode, dict):
                raise ValueError(
                    f"case {raw_case_id!r} references missing episode {episode_id!r}"
                )
            ep_actions = episode.get("actions") or []
            if prefix_start + prefix_len > len(ep_actions):
                raise ValueError(
                    f"case {raw_case_id!r} prefix slice "
                    f"[{prefix_start}:{prefix_start + prefix_len}] out of bounds for "
                    f"episode {episode_id!r} ({len(ep_actions)} actions)"
                )
            prefix_actions = tuple(ep_actions[prefix_start : prefix_start + prefix_len])

        raw_expected = item.get("expected")
        if raw_expected is not None and not isinstance(raw_expected, dict):
            raise ValueError(
                f"case {raw_case_id!r} field 'expected' must be a JSON object"
            )
        raw_source = item.get("source")
        if raw_source is not None and not isinstance(raw_source, dict):
            raise ValueError(
                f"case {raw_case_id!r} field 'source' must be a JSON object"
            )
        raw_tags = item.get("tags")
        if raw_tags is not None and not isinstance(raw_tags, dict):
            raise ValueError(f"case {raw_case_id!r} field 'tags' must be a JSON object")

        cases.append(
            EvalCase(
                case_id=raw_case_id,
                tool_args=tool_args,
                episode_id=episode_id,
                prefix_actions=prefix_actions,
                expected=dict(raw_expected) if raw_expected is not None else {},
                source=dict(raw_source) if raw_source is not None else {},
                tags={str(k): str(v) for k, v in (raw_tags or {}).items()},
            )
        )

    return ReplayBundle(
        tool_name=tool_name,
        robot=robot,
        episodes=episodes,
        cases=tuple(cases),
    )
