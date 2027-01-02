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
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rpent.evaluation.result import write_json_atomic
from rpent.evaluation.tool import EvalCase
from rpent.session.trajectory_reader import (
    decode_recorded_value,
    iter_jsonl,
    iter_tasks,
    read_tool_calls,
)

if TYPE_CHECKING:
    from rpent.evaluation.tool import ToolEvalSpec
    from rpent.robots import ReplaySpec, RobotSpec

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


def _parse_case_int(value: Any, field_name: str, *, case_id: Any) -> int:
    """Require a non-bool integer for replay bundle or tool-case fields."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"case {case_id!r} field {field_name!r} must be an integer, got {value!r}"
        )
    return value


def _extract_env_config(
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


def _call_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _precedes(left: dict[str, Any], right: dict[str, Any]) -> bool | str:
    """Compare exclusive calls, or return why their order is indeterminate."""
    left_start = _call_time(left.get("started_at"))
    left_end = _call_time(left.get("ended_at"))
    right_start = _call_time(right.get("started_at"))
    right_end = _call_time(right.get("ended_at"))
    if right_start and right_end and right_start > right_end:
        return "unknown_target_boundary"
    if left_start and left_end and left_start > left_end:
        return "unknown_action_boundary"
    if left_end and right_start and left_end <= right_start:
        return True
    if right_end and left_start and right_end <= left_start:
        return False
    if not right_start or not right_end:
        return "unknown_target_boundary"
    if not left_start or not left_end:
        return "unknown_action_boundary"
    return "ambiguous_prefix_order"


class _ActionLog:
    """Index confirmed actions in execution order, independently of call registration."""

    def __init__(
        self,
        calls: Sequence[dict[str, Any]],
        call_order: dict[str, int],
        actions: list[dict[str, Any]],
    ) -> None:
        self.calls = calls
        self.actions = actions
        self.first: dict[int, int] = {}
        self.markers: list[tuple[int | None, int]] = []
        self.resets: list[int] = []
        self.unconfirmed: set[int] = set()
        for pos, call in enumerate(calls):
            if (
                call.get("name") in _RESET_TOOL_NAMES
                and call.get("status") == "completed"
            ):
                self.resets.append(pos)
            missing = call.get("missing", {})
            if any(
                missing.get(key, {}).get("reason") == "capture_failed"
                for key in ("before_observation_id", "after_observation_id")
            ):
                self.unconfirmed.add(pos)

        for index, action in enumerate(actions):
            owner = call_order.get(action.get("tool_call_id", ""))
            if owner is None or owner not in self.first:
                # Unlinked actions can fall on opposite sides of a reset.
                self.markers.append((owner, index))
                if owner is not None:
                    self.first[owner] = index
                continue
            # A successful retry can restore the final observation but leave a gap.
            previous = actions[index - 1].get("after_observation_id")
            before = action.get("before_observation_id")
            if previous and before and previous != before:
                self.unconfirmed.add(owner)

    def _boundary(self, pos: int) -> int | str:
        """Locate a markerless call between the last earlier and first later actions."""
        unknown = None
        for owner, index in self.markers:
            if owner is None:
                unknown = "unknown_prefix_action"
                continue
            if owner == pos:
                continue
            before = _precedes(self.calls[owner], self.calls[pos])
            if before is False:
                return unknown or index
            # A confirmed earlier action also places every action preceding it.
            unknown = None if before is True else before
        return unknown or len(self.actions)

    def prefix(
        self,
        target: int,
        is_terminal_action: Callable[[dict[str, Any]], bool] | None,
    ) -> tuple[int, int] | str:
        """Return a replayable slice or the reason this case must be skipped."""
        if not self.actions and not self.unconfirmed:
            return 0, 0

        end = self.first.get(target)
        if end is None:
            end = self._boundary(target)
            if isinstance(end, str):
                return end

        start = 0
        last_reset = None
        for reset in self.resets:
            before_target = _precedes(self.calls[reset], self.calls[target])
            if isinstance(before_target, str):
                return before_target
            if not before_target:
                continue
            if last_reset is None:
                last_reset = reset
                continue
            after_last = _precedes(self.calls[last_reset], self.calls[reset])
            if isinstance(after_last, str):
                return after_last
            if after_last:
                last_reset = reset
        if last_reset is not None:
            start = self._boundary(last_reset)
            if isinstance(start, str):
                return start

        for pos in self.unconfirmed:
            if pos == target:
                continue
            if pos in self.first:
                affected = start <= self.first[pos] < end
            else:
                # An unconfirmed execution can leave no action in the log at all.
                if (
                    last_reset is not None
                    and _precedes(self.calls[pos], self.calls[last_reset]) is True
                ):
                    continue
                affected = _precedes(self.calls[pos], self.calls[target]) is not False
            if affected:
                return "unconfirmed_execution"

        if any(owner is None and start <= i < end for owner, i in self.markers):
            return "unknown_prefix_action"
        if start > end:
            return "ambiguous_prefix_order"
        if start == end:
            return 0, 0
        if is_terminal_action is not None and any(
            is_terminal_action(self.actions[i]) for i in range(start, end)
        ):
            return "episode_ended"
        return start, end - start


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


def _iter_unique_tasks(
    input_roots: Path | str | Sequence[Path | str],
    pattern: str,
) -> Iterator[tuple[Path, dict[str, Any]]]:
    roots = [input_roots] if isinstance(input_roots, (Path, str)) else list(input_roots)
    if not roots:
        raise ValueError("at least one input_root is required")
    seen: set[Path] = set()
    for root in roots:
        for traj_root, task in iter_tasks(root, pattern):
            if traj_root in seen:
                continue
            seen.add(traj_root)
            yield traj_root, task


def _prepare_replay_episode(
    traj_root: Path,
    task: dict[str, Any],
    replay: ReplaySpec | None,
) -> tuple[dict[str, Any], str | None]:
    """Return episode metadata and the scene flag that prevents replay, if any."""
    env_config, task_desc = _extract_env_config(
        task, replay.scene_arg_keys if replay else ()
    )
    run_cfg = ((task.get("config") or {}).get("data") or {}).get("run") or {}
    episode = {
        "source_dir": str(traj_root),
        "recipe_tag": str(run_cfg.get("recipe_tag") or str(task["task_id"])[:12]),
        "env_config": env_config,
        "task_desc": task_desc,
    }
    return episode, replay.unsupported_scene_flag(env_config) if replay else None


def _collect_episode_actions(
    raw_episodes: dict[str, dict[str, Any]],
    exported_cases: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Load each selected episode's actions up to the last required prefix."""
    max_needed_end: dict[str, int] = {}
    for case in exported_cases:
        ep_id = case["episode_id"]
        needed = int(case["prefix_start"]) + int(case["prefix_len"])
        max_needed_end[ep_id] = max(max_needed_end.get(ep_id, 0), needed)

    episodes: dict[str, dict[str, Any]] = {}
    for ep_id, end in sorted(max_needed_end.items()):
        episode = raw_episodes[ep_id]
        traj_root = Path(episode["source_dir"])
        # Re-read only selected prefixes so the scan can release each episode's observations.
        needed_actions = (
            islice(iter_jsonl(traj_root / "actions.jsonl"), end) if end else ()
        )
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
            **episode,
            "actions": decoded_actions,
        }
    return episodes


def export_replay_cases(
    input_roots: Path | str | Sequence[Path | str],
    output_path: Path | str,
    *,
    spec: ToolEvalSpec,
    pattern: str = "*",
    robot: str | None = None,
    good_sample: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Export bad cases and sampled successes using the tool's classification hooks."""
    if spec.classify_call is None:
        raise ValueError(f"tool {spec.tool_name!r} does not define a case exporter")
    if (
        isinstance(good_sample, bool)
        or not isinstance(good_sample, int)
        or good_sample < 0
    ):
        raise ValueError(
            f"good_sample must be a non-negative integer, got {good_sample!r}"
        )

    from rpent.robots import get_robot_spec

    robot_spec = get_robot_spec(robot) if robot is not None else None

    bad_cases: list[dict[str, Any]] = []
    good_cases: list[dict[str, Any]] = []
    bad_breakdown: Counter[str] = Counter()
    ignored_breakdown: Counter[str] = Counter()
    skipped_trajectories: Counter[str] = Counter()
    case_call_order: dict[str, int] = {}
    matched_trajectories = 0
    total_calls = 0

    raw_episodes: dict[str, dict[str, Any]] = {}

    for traj_root, task in _iter_unique_tasks(input_roots, pattern):
        task_id = str(task["task_id"])
        arguments = ((task.get("config") or {}).get("data") or {}).get(
            "arguments"
        ) or {}
        traj_robot = arguments.get("robot_name")
        if not isinstance(traj_robot, str) or not traj_robot:
            raise ValueError(f"{traj_root}: task config missing robot_name")
        if robot_spec is None:
            robot_spec = get_robot_spec(traj_robot)
        elif traj_robot.lower() != robot_spec.name:
            if robot is not None:
                continue
            raise ValueError(
                f"Mixed robots found ({robot_spec.name!r} and {traj_robot!r}); "
                "export each robot separately or pass --robot to filter"
            )

        matched_trajectories += 1
        if arguments.get("explore") is True:
            skipped_trajectories["explore"] += 1
            continue

        replay = robot_spec.replay
        episode, skip_flag = _prepare_replay_episode(traj_root, task, replay)
        if skip_flag and (
            spec.include_action_prefix or "env" in spec.runtime_components
        ):
            skipped_trajectories[skip_flag] += 1
            continue

        if task_id in raw_episodes:
            raise ValueError(
                f"Duplicate task_id {task_id!r} found in "
                f"{raw_episodes[task_id]['source_dir']!r} and {str(traj_root)!r}"
            )
        raw_episodes[task_id] = episode
        recipe_tag = episode["recipe_tag"]
        env_config = episode["env_config"]
        task_label = str(
            env_config.get("task_name")
            or env_config.get("suite")
            or env_config.get("task")
            or ""
        )

        ordered_calls = read_tool_calls(traj_root)
        call_order = {
            str(call["tool_call_id"]): idx
            for idx, call in enumerate(ordered_calls)
            if call.get("tool_call_id") is not None
        }
        history: _ActionLog | None = None
        actions: list[dict[str, Any]] = []
        for call in ordered_calls:
            if call.get("name") != spec.tool_name:
                continue
            total_calls += 1
            bucket, reason = spec.classify_call(call)
            if bucket == "ignored":
                ignored_breakdown[reason] += 1
                continue

            raw_call_id = call.get("tool_call_id")
            if raw_call_id is None:
                ignored_breakdown["missing_tool_call_id"] += 1
                continue
            tool_call_id = str(raw_call_id)
            tool_args = _parse_tool_args(call)
            prefix_start = prefix_len = 0
            if spec.include_action_prefix:
                if history is None:
                    actions = list(iter_jsonl(traj_root / "actions.jsonl"))
                    history = _ActionLog(ordered_calls, call_order, actions)
                prefix = history.prefix(
                    call_order[tool_call_id],
                    replay.is_terminal_action if replay else None,
                )
                if isinstance(prefix, str):
                    ignored_breakdown[prefix] += 1
                    continue
                prefix_start, prefix_len = prefix

            case_id = f"{recipe_tag}__{tool_call_id}"
            if case_id in case_call_order:
                base_case_id = f"{recipe_tag}_{task_id[:8]}__{tool_call_id}"
                case_id = base_case_id
                suffix = 2
                while case_id in case_call_order:
                    case_id = f"{base_case_id}_{suffix}"
                    suffix += 1
            case_call_order[case_id] = call_order[tool_call_id]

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
            if spec.extract_extras is not None:
                extras = spec.extract_extras(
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
            case_call_order[item["case_id"]],
        ),
    )

    episodes = _collect_episode_actions(raw_episodes, exported_cases)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    detected_robot = robot_spec.name if robot_spec is not None else None
    summary = {
        "tool_name": spec.tool_name,
        "robot": detected_robot,
        "trajectories": matched_trajectories,
        "skipped_trajectories": dict(sorted(skipped_trajectories.items())),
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
        "tool_name": spec.tool_name,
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
        prefix_start = _parse_case_int(
            item.get("prefix_start", 0), "prefix_start", case_id=raw_case_id
        )
        prefix_len = _parse_case_int(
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
