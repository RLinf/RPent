# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared transition tensors and audited trajectory conversion."""

import math
from dataclasses import asdict, dataclass

import torch

from .observation import SCORING_VERSION
from .policy import feature_schema
from .returns import CostRewardConfig, rewards_and_returns


@dataclass(frozen=True)
class Transitions:
    """Offline tensors; actions are four rho values, not robot commands."""

    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    done: torch.Tensor


def load_transitions(
    dataset: dict,
    *,
    vla_execution: bool = False,
    vla_costs: bool = False,
    allow_full_retention: bool = False,
) -> Transitions:
    """Validate schemas, rewards and episode boundaries before tensor conversion."""
    version, names = feature_schema(vla_execution, vla_costs)
    if (
        dataset.get("schema_version") != 1
        or dataset.get("feature_version") != version
        or dataset.get("scoring_version") != SCORING_VERSION
        or dataset.get("feature_names") != list(names)
    ):
        raise ValueError("offline feature/scoring schema mismatch")
    reward = dataset["reward"]
    if reward.get("gamma") != 1.0 or reward.get("boundary") != "complete_agent_session":
        raise ValueError("unsupported reward/terminal boundary")
    config = CostRewardConfig(
        reward["token_scale"],
        reward["beta"],
        latency_beta=reward.get("latency_beta", 0.0),
        latency_scale=reward.get("latency_scale", 1200.0),
    )
    rows, seen = [], set()
    for episode in dataset["episodes"]:
        if not episode.get("episode_id") or episode["episode_id"] in seen:
            raise ValueError("missing or duplicate episode")
        seen.add(episode["episode_id"])
        transitions = episode["transitions"]
        expected, _ = rewards_and_returns(
            [t["input_tokens"] for t in transitions],
            episode["environment_success"],
            config,
            episode.get("task_duration_s"),
        )
        for i, t in enumerate(transitions):
            terminal = i == len(transitions) - 1
            if type(t["done"]) is not bool or t["done"] != terminal:
                raise ValueError("invalid terminal boundary")
            if not math.isclose(t["reward"], expected[i], abs_tol=1e-9, rel_tol=1e-9):
                raise ValueError("reward disagrees with actual token cost and outcome")
            if terminal:
                if t["next_state"] != [0.0] * len(names):
                    raise ValueError(
                        "terminal next_state must be the absorbing zero vector"
                    )
            elif t["next_state"] != transitions[i + 1]["state"]:
                raise ValueError("next_state crosses or skips a decision boundary")
            rows.append(t)
    if not rows:
        raise ValueError("empty offline dataset")
    tensors = [
        torch.tensor([r[k] for r in rows], dtype=torch.float32)
        for k in ("state", "action", "reward", "next_state", "done")
    ]
    n, size = len(rows), len(names)
    if [tuple(t.shape) for t in tensors] != [(n, size), (n, 4), (n,), (n, size), (n,)]:
        raise ValueError("invalid offline tensor shapes")
    if any(not torch.isfinite(t).all() for t in tensors):
        raise ValueError("offline data must be finite")
    upper = tensors[1] <= 1 if allow_full_retention else tensors[1] < 1
    if not ((tensors[1] > 0) & upper).all():
        raise ValueError("rho actions outside the supported retention range")
    return Transitions(*tensors)


def dataset_from_trajectories(
    trajectories: list[dict],
    config: CostRewardConfig,
    *,
    vla_execution: bool = False,
    vla_costs: bool = False,
    allow_full_retention: bool = False,
) -> dict:
    """Convert complete modern audits, including genuine environment failures."""
    dataset, _ = validated_trajectories(
        trajectories,
        config,
        vla_execution=vla_execution,
        vla_costs=vla_costs,
        allow_full_retention=allow_full_retention,
    )
    return dataset


def validated_trajectories(
    trajectories: list[dict],
    config: CostRewardConfig,
    *,
    vla_execution: bool,
    vla_costs: bool,
    allow_full_retention: bool,
) -> tuple[dict, Transitions]:
    """Return both the audited dataset and the tensors created during validation."""
    version, names = feature_schema(vla_execution, vla_costs)
    episodes, response_ids = [], set()
    for trajectory in trajectories:
        if (
            trajectory.get("schema_version") != 1
            or trajectory.get("audit_complete") is not True
            or trajectory.get("issues")
        ):
            raise ValueError("incomplete trajectory audit")
        outcome = trajectory.get("outcome") or {}
        success = outcome.get("environment_success")
        if type(success) is not bool or outcome.get("agent_error"):
            raise ValueError("missing environment verdict or agent error")
        transitions, decision_ids = [], set()
        for row in trajectory["decisions"]:
            decision = row["decision"]
            observation = decision["observation"]
            if (
                decision["id"] in decision_ids
                or decision.get("scoring_version") != SCORING_VERSION
                or observation.get("version") != version
                or observation.get("names") != list(names)
            ):
                raise ValueError("duplicate decision or feature/scoring mismatch")
            decision_ids.add(decision["id"])
            attempts = row["attempts"]
            if not attempts:
                raise ValueError("decision has no HTTP attempts")
            cost = 0
            for attempt in attempts:
                timing = attempt.get("timing") or {}
                count = (attempt.get("usage") or {}).get("input_tokens")
                response_id = attempt.get("response_id")
                if (
                    timing.get("status") != 200
                    or timing.get("transport_error")
                    or type(count) is not int
                    or count < 0
                    or not response_id
                    or response_id in response_ids
                ):
                    raise ValueError("invalid HTTP cost or duplicate response")
                response_ids.add(response_id)
                cost += count
            transitions.append(
                {
                    "state": observation["values"],
                    "action": [
                        decision["thresholds"][m]
                        for m in ("image", "text", "action", "memory")
                    ],
                    "input_tokens": cost,
                }
            )
        duration = (outcome.get("timing") or {}).get("task_duration_s")
        rewards, _ = rewards_and_returns(
            [r["input_tokens"] for r in transitions], success, config, duration
        )
        for i, row in enumerate(transitions):
            terminal = i == len(transitions) - 1
            row.update(
                reward=rewards[i],
                done=terminal,
                next_state=[0.0] * len(names)
                if terminal
                else transitions[i + 1]["state"],
            )
        episodes.append(
            {
                "episode_id": trajectory["episode_id"],
                "environment_success": success,
                "task_duration_s": duration,
                "transitions": transitions,
            }
        )
    dataset = {
        "schema_version": 1,
        "feature_version": version,
        "scoring_version": SCORING_VERSION,
        "feature_names": list(names),
        "reward": {
            **asdict(config),
            "gamma": 1.0,
            "boundary": "complete_agent_session",
        },
        "episodes": episodes,
    }
    tensors = load_transitions(
        dataset,
        vla_execution=vla_execution,
        vla_costs=vla_costs,
        allow_full_retention=allow_full_retention,
    )
    return dataset, tensors
