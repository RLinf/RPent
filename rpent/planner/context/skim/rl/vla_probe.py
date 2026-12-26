# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.
"""Causal VLA execution features from already received tool snapshots.

A local pick verdict is a tool heuristic, never a task-success label. No future
response, final episode reward, free-form stage text or image pixels are used.
"""

import json
import math
from dataclasses import replace

from .observation import FEATURE_VERSION, Observation

FEATURE_SUFFIX = "-vla-execution12-v1"
FEATURE_NAMES = tuple(
    "vla." + name
    for name in (
        "snapshot_available",
        "last_action_pick",
        "last_action_move",
        "last_action_release",
        "last_action_other",
        "pick_result_available",
        "pick_failed",
        "pick_budget_available",
        "pick_budget_fraction",
        "pick_failure_streak_log",
        "steps_since_pick_log",
        "released_since_pick",
    )
)


def execution_features(records: list[dict]) -> tuple[float, ...]:
    """Summarize unique physical actions in chronological observation order."""
    if not records:
        return (0.0,) * len(FEATURE_NAMES)
    seen, actions = set(), []
    for snapshot in records:
        command = snapshot["log"].get("command") or {}
        if not command.get("action"):
            continue
        identity = (snapshot["step"], json.dumps(command, sort_keys=True))
        if identity not in seen:
            seen.add(identity)
            actions.append(snapshot)
    last = actions[-1]["log"]["command"]["action"] if actions else None
    picks = [
        (i, s)
        for i, s in enumerate(actions)
        if s["log"]["command"]["action"] == "pi0_pick"
    ]
    result, pick_step, pick_index = {}, None, None
    if picks:
        pick_index, snapshot = picks[-1]
        pick_step = snapshot["step"]
        result = snapshot["log"].get("result") or {}
    success = result.get("success")
    known = type(success) is bool
    used, limit = result.get("chunks_used"), result.get("max_chunks")
    budget_known = (
        type(used) in (int, float)
        and type(limit) in (int, float)
        and math.isfinite(used)
        and math.isfinite(limit)
        and 0 <= used <= limit
        and limit > 0
    )
    streak = 0
    for _, snapshot in reversed(picks):
        if (snapshot["log"].get("result") or {}).get("success") is not False:
            break
        streak += 1
    latest_step = max(r["step"] for r in records)
    released = pick_index is not None and any(
        s["log"]["command"]["action"] == "release" for s in actions[pick_index + 1 :]
    )
    return tuple(
        float(v)
        for v in (
            1,
            last == "pi0_pick",
            last in {"move_to", "move_pose", "rotate_wrist"},
            last == "release",
            last is not None
            and last
            not in {"pi0_pick", "move_to", "move_pose", "rotate_wrist", "release"},
            known,
            known and not success,
            budget_known,
            used / limit if budget_known else 0,
            math.log1p(streak),
            math.log1p(max(0, latest_step - pick_step)) if pick_step is not None else 0,
            released,
        )
    )


def extend_observation(observation: Observation, records: list[dict]) -> Observation:
    """Append execution features to the unchanged base observation schema."""
    if observation.version != FEATURE_VERSION:
        raise ValueError("VLA execution features require the base observation version")
    return replace(
        observation,
        names=observation.names + FEATURE_NAMES,
        values=observation.values + execution_features(records),
        version=FEATURE_VERSION + FEATURE_SUFFIX,
    )


COST_SUFFIX = "-cost2-v1"
COST_NAMES = ("cost.input_tokens_before", "cost.elapsed_s_before")
