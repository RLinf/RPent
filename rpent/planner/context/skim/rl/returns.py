# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared token/time reward calculation, independent of the training algorithm."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CostRewardConfig:
    """Fixed references and weights for the existing token/time return."""

    token_scale: float
    beta: float = 0.1
    latency_beta: float = 0.0
    latency_scale: float = 1200.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if value < 0 or (name.endswith("scale") and value == 0):
                raise ValueError(f"invalid {name}: {value}")


def rewards_and_returns(
    costs: list[int],
    success: bool,
    config: CostRewardConfig,
    task_duration_s: float | None = None,
) -> tuple[list[float], list[float]]:
    """Charge every attempt once, add terminal success once, use gamma=1."""
    if not costs or type(success) is not bool:
        raise ValueError("a completed episode with an environment verdict is required")
    if any(type(c) is not int or c < 0 for c in costs):
        raise ValueError("input token counts must be nonnegative integers")
    rewards = [-config.beta * c / config.token_scale for c in costs]
    if config.latency_beta:
        if (
            isinstance(task_duration_s, bool)
            or not isinstance(task_duration_s, (int, float))
            or not math.isfinite(task_duration_s)
            or task_duration_s < 0
        ):
            raise ValueError("valid task_duration_s required for latency reward")
        rewards[-1] -= config.latency_beta * task_duration_s / config.latency_scale
    rewards[-1] += int(success)
    returns = [0.0] * len(rewards)
    total = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        total += rewards[i]
        returns[i] = total
    return rewards, returns
