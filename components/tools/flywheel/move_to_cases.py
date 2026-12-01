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

"""Filter and export ``move_to`` bad cases and regression cases from trajectories.

Consumes schema-v5 trajectory directories produced by ``--record-trajectory``
and writes a self-contained replay JSON file with shared per-episode action
prefixes and per-case ``move_to`` arguments.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from components.tools.flywheel.reader import (
    iter_trajectories,
    read_array,
    read_tool_calls,
)
from rpent.evaluation import write_json_atomic

CASE_SCHEMA_VERSION = 1

_IGNORED_CALL_STATUSES = frozenset(
    {"cancelled", "not_executed", "requested", "running"}
)
_BAD_MOVE_STATUSES = frozenset({"not_reached", "plan_failed", "degenerate_orientation"})
_RESET_TOOL_NAMES = frozenset({"reset", "reset_episode"})
_SCENE_ARG_KEYS = frozenset(
    {
        "robot_name",
        "suite",
        "task",
        "seed",
        "libero_type",
        "task_name",
        "task_config",
        "split",
        "layout",
        "mode",
        "env_cfg_type",
        "random",
        "max_episode_steps",
    }
)


def classify_move_to_call(
    call: dict[str, Any],
) -> tuple[Literal["bad_case", "good_case", "ignored"], str]:
    """Classify one ``move_to`` tool call record using its unified outcome fields.

    Returns:
        ``(bucket, reason)`` where ``bucket`` is ``"bad_case"``, ``"good_case"``,
        or ``"ignored"``.
    """
    call_status = call.get("status")
    if call_status in _IGNORED_CALL_STATUSES:
        return "ignored", f"call_{call_status}"

    raw = ((call.get("raw_result") or {}).get("data") or {}).get("data")
    if not isinstance(raw, dict):
        if call_status == "failed":
            return "bad_case", "call_failed"
        return "ignored", "missing_raw_result"

    move_status = raw.get("move_status")
    if raw.get("interrupted") is True or raw.get("stop_reason") == "cancelled":
        return "ignored", "call_cancelled"
    if move_status == "episode_ended":
        return "ignored", "episode_ended"
    if call_status == "failed" or raw.get("error") is not None:
        reason = (
            move_status
            if isinstance(move_status, str) and move_status
            else "call_failed"
        )
        return "bad_case", reason
    if move_status in _BAD_MOVE_STATUSES:
        return "bad_case", str(move_status)
    if move_status == "reached" and raw.get("reached") is True:
        return "good_case", "reached"
    if move_status is None:
        return "ignored", "missing_move_status"
    return "ignored", f"unexpected_move_status:{move_status}"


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


def _decode_value(root: Path, value: Any) -> Any:
    if isinstance(value, dict):
        kind = value.get("$type")
        if kind == "ndarray" or (
            kind == "artifact_ref" and value.get("kind") == "ndarray"
        ):
            return read_array(root, value).tolist()
        if kind == "float":
            return float(value["value"])
        if kind == "dict":
            return _decode_value(root, value["value"])
        return {key: _decode_value(root, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_value(root, item) for item in value]
    return value


def _inline_xyz(root: Path, value: Any) -> list[float] | None:
    if isinstance(value, dict) and value.get("$type") == "ndarray":
        arr = read_array(root, value).reshape(-1)
        return [float(arr[i]) for i in range(3)] if len(arr) >= 3 else None
    if isinstance(value, list) and len(value) >= 3:
        return [float(value[i]) for i in range(3)]
    return None


def _extract_before_xyz(
    root: Path,
    actions: list[dict[str, Any]],
    *,
    prefix_start: int,
    prefix_len: int,
    tool_call_id: str,
    arm: str | None,
) -> list[float] | None:
    """Extract inline EEF ``[x, y, z]`` right before ``tool_call_id`` when available."""
    observation: dict[str, Any] | None = None
    if prefix_len > 0:
        observation = actions[prefix_start + prefix_len - 1].get("after_observation")
    else:
        for action in actions[prefix_start:]:
            if action.get("tool_call_id") == tool_call_id:
                observation = action.get("before_observation")
                break
    payload = (observation or {}).get("payload") or {}
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    if "states" in data:
        return _inline_xyz(root, data["states"])
    robot_state = data.get("robot_state")
    if isinstance(robot_state, dict):
        key = f"{arm}_eef_pose" if arm else "left_eef_pose"
        if key in robot_state:
            return _inline_xyz(root, robot_state[key])
    state = data.get("state")
    if isinstance(state, dict):
        key = f"{arm}_ee_pose" if arm else "left_ee_pose"
        if key in state:
            return _inline_xyz(root, state[key])
    for key in ("robot0_eef_pos", "robot0_base_to_eef_pos"):
        if key in data:
            return _inline_xyz(root, data[key])
    return None


def _extract_env_config(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    config_data = (task.get("config") or {}).get("data") or {}
    arguments = config_data.get("arguments") or {}
    run_cfg = config_data.get("run") or {}
    task_desc = dict(run_cfg.get("task_desc") or {})
    allowed = _SCENE_ARG_KEYS | set(task_desc)
    env_config = {
        key: arguments[key]
        for key in sorted(allowed)
        if key in arguments
        and arguments[key] is not None
        and not key.endswith(("_cuda_device", "_endpoint"))
    }
    return env_config, task_desc


def _prefix_slice(
    ordered_calls: list[dict[str, Any]],
    call_order: dict[str, int],
    actions: list[dict[str, Any]],
    target_call_id: str,
) -> tuple[int, int]:
    """Return ``(prefix_start, prefix_len)`` of actions before ``target_call_id``."""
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
    if prefix_start is None:
        prefix_start = 0
    return prefix_start, prefix_len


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


def export_move_to_cases(
    input_roots: Path | str | Sequence[Path | str],
    output_path: Path | str,
    *,
    pattern: str = "*",
    robot: str | None = None,
    good_sample: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Scan trajectories recursively, filter ``move_to`` bad cases, and save JSON.

    Args:
        input_roots: One or more trajectory directories or ancestor directories
            to scan recursively for schema-v5 ``task.json`` records.
        output_path: Destination JSON file written atomically.
        pattern: Glob applied to immediate children of each non-leaf
            ``input_root`` before descending recursively (default ``"*"``).
        robot: Optional robot name filter (e.g. ``"libero"``, ``"robotwin"``).
            When omitted, all matched trajectories must share one robot name.
        good_sample: Number of ``reached`` calls to deterministically sample as
            ``regression_pass`` cases alongside all ``bad_case`` calls.
        seed: Random seed used for deterministic ``good_sample`` selection.

    Returns:
        The exported JSON document dictionary (also written to ``output_path``).
    """
    if (
        isinstance(good_sample, bool)
        or not isinstance(good_sample, int)
        or good_sample < 0
    ):
        raise ValueError(
            f"good_sample must be a non-negative integer, got {good_sample!r}"
        )

    trajectories = _discover_trajectories(input_roots, pattern)
    detected_robot: str | None = robot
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

        matched_trajectories += 1
        ordered_calls = read_tool_calls(traj_root)
        call_order = {
            str(call["tool_call_id"]): idx
            for idx, call in enumerate(ordered_calls)
            if call.get("tool_call_id") is not None
        }
        actions = trajectory["actions"]
        env_config, task_desc = _extract_env_config(task)
        run_cfg = ((task.get("config") or {}).get("data") or {}).get("run") or {}
        recipe_tag = str(run_cfg.get("recipe_tag") or task_id[:12])
        task_label = str(
            env_config.get("task_name")
            or env_config.get("suite")
            or env_config.get("task")
            or ""
        )

        raw_episodes[task_id] = {
            "source_dir": str(traj_root),
            "recipe_tag": recipe_tag,
            "env_config": env_config,
            "task_desc": task_desc,
        }
        episode_actions_raw[task_id] = (traj_root, actions)

        for call in ordered_calls:
            if call.get("name") != "move_to":
                continue
            total_calls += 1
            bucket, reason = classify_move_to_call(call)
            if bucket == "ignored":
                ignored_breakdown[reason] += 1
                continue

            tool_call_id = str(call["tool_call_id"])
            tool_args = _parse_tool_args(call)
            prefix_start, prefix_len = _prefix_slice(
                ordered_calls, call_order, actions, tool_call_id
            )
            arm = (
                tool_args.get("arm") if isinstance(tool_args.get("arm"), str) else None
            )
            before_xyz = _extract_before_xyz(
                traj_root,
                actions,
                prefix_start=prefix_start,
                prefix_len=prefix_len,
                tool_call_id=tool_call_id,
                arm=arm,
            )
            raw = ((call.get("raw_result") or {}).get("data") or {}).get("data")
            raw_dict = raw if isinstance(raw, dict) else {}

            case_id = f"{recipe_tag}__{tool_call_id}"
            if case_id in seen_case_ids:
                case_id = f"{recipe_tag}_{task_id[:8]}__{tool_call_id}"
            seen_case_ids.add(case_id)

            tags: dict[str, str] = {
                "bucket": "bad_case" if bucket == "bad_case" else "regression_pass",
                "orig_status": reason,
            }
            if arm is not None:
                tags["arm"] = arm
            if task_label:
                tags["task"] = task_label

            case_entry: dict[str, Any] = {
                "case_id": case_id,
                "episode_id": task_id,
                "prefix_start": prefix_start,
                "prefix_len": prefix_len,
                "tool_args": tool_args,
                "expected_before_xyz": before_xyz,
                "source": {
                    "tool_call_id": tool_call_id,
                    "call_status": call.get("status"),
                    "orig_status": reason,
                    "orig_reached": raw_dict.get("reached"),
                    "orig_final_dist_m": (
                        raw_dict["final_dist_m"]
                        if "final_dist_m" in raw_dict
                        else raw_dict.get("final_dist")
                    ),
                    "orig_error": raw_dict.get("error"),
                },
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
        chosen_indices = set(
            random.Random(seed).sample(range(len(good_cases)), sample_count)
        )
        sampled_good = [
            case for idx, case in enumerate(good_cases) if idx in chosen_indices
        ]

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
        traj_root, raw_actions = episode_actions_raw[ep_id]
        trimmed = raw_actions[: max_needed_end[ep_id]]
        decoded_actions = [
            {
                "format": (action.get("action") or {}).get("format"),
                "data": _decode_value(
                    traj_root, (action.get("action") or {}).get("data")
                ),
            }
            for action in trimmed
        ]
        episodes[ep_id] = {
            **raw_episodes[ep_id],
            "actions": decoded_actions,
        }

    document: dict[str, Any] = {
        "schema_version": CASE_SCHEMA_VERSION,
        "tool_name": "move_to",
        "robot": detected_robot,
        "summary": {
            "trajectories": matched_trajectories,
            "exported_episodes": len(episodes),
            "total_calls": total_calls,
            "bad_cases": len(bad_cases),
            "good_cases_available": len(good_cases),
            "regression_pass": len(sampled_good),
            "ignored": sum(ignored_breakdown.values()),
            "bad_breakdown": dict(sorted(bad_breakdown.items())),
            "ignored_breakdown": dict(sorted(ignored_breakdown.items())),
        },
        "episodes": episodes,
        "cases": exported_cases,
    }

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(destination, document)
    return document


def _build_parser(
    prog: str = "rpent-flywheel tool-cases move_to",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Recursively scan recorded trajectories and export move_to bad cases "
            "(plus optional regression samples) for replay evaluation."
        ),
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        action="append",
        required=True,
        help="Trajectory directory or ancestor directory (repeatable).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON path for exported move_to replay cases.",
    )
    parser.add_argument(
        "--pattern",
        default="*",
        help="Glob for child directories under each input root before descending recursively (default: *).",
    )
    parser.add_argument(
        "--robot",
        default=None,
        help="Filter trajectories to one robot name (e.g. libero, robotwin).",
    )
    parser.add_argument(
        "--good-sample",
        type=int,
        default=0,
        help="Number of reached calls to sample as regression_pass cases (default: 0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic --good-sample selection (default: 0).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    prog: str = "rpent-flywheel tool-cases move_to",
) -> int:
    """Export ``move_to`` cases from trajectories and print the summary."""
    args = _build_parser(prog=prog).parse_args(argv)
    document = export_move_to_cases(
        args.input_root,
        args.output,
        pattern=args.pattern,
        robot=args.robot,
        good_sample=args.good_sample,
        seed=args.seed,
    )
    output_summary = {
        "output": str(args.output.expanduser().resolve()),
        "robot": document["robot"],
        "summary": document["summary"],
    }
    print(json.dumps(output_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
