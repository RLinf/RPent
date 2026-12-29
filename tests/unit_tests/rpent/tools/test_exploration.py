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

"""Offline unit tests for exploration attempt-budget helpers."""

from __future__ import annotations

import pytest

from rpent.tools.exploration import (
    AttemptBudget,
    exploration_finish_refusal,
    exploration_reset_refusal,
)


@pytest.mark.parametrize("bad_value", [-1, True, False, 1.5, "2"])
def test_attempt_budget_rejects_invalid_limits_and_initial_counts(bad_value) -> None:
    with pytest.raises(ValueError, match="limit must be a nonnegative integer"):
        AttemptBudget(bad_value)
    with pytest.raises(
        ValueError, match="initial_attempt must be a nonnegative integer"
    ):
        AttemptBudget(1, initial_attempt=bad_value)
    with pytest.raises(
        ValueError, match="initial_session_attempt must be a nonnegative integer"
    ):
        AttemptBudget(1, initial_session_attempt=bad_value)


def test_attempt_budget_enforces_finish_and_reset_bounds() -> None:
    budget = AttemptBudget(2)

    assert budget.attempt == 1
    assert budget.session_attempt == 1
    assert budget.remaining == 1
    assert not budget.exhausted
    assert budget.has_remaining

    finish_refusal = exploration_finish_refusal(budget, solved=lambda: False)
    assert finish_refusal is not None
    assert finish_refusal.data["error"] == "finish refused"
    assert "1 of its 2 attempts left" in finish_refusal.data["reason"]
    assert exploration_finish_refusal(budget, solved=lambda: True) is None

    solved_reset_refusal = exploration_reset_refusal(budget, solved=lambda: True)
    assert solved_reset_refusal is not None
    assert solved_reset_refusal.data["error"] == "reset refused"
    assert exploration_reset_refusal(budget, solved=lambda: False) is None

    assert budget.advance() == 2
    assert budget.attempt == 2
    assert budget.session_attempt == 2
    assert budget.remaining == 0
    assert budget.exhausted
    assert not budget.has_remaining
    assert exploration_finish_refusal(budget, solved=lambda: False) is None

    spent_reset_refusal = exploration_reset_refusal(budget, solved=lambda: False)
    assert spent_reset_refusal is not None
    assert spent_reset_refusal.data["error"] == "reset refused"
    assert "2 attempts" in spent_reset_refusal.data["reason"]


def test_exploration_finish_refusal_skips_solved_when_unlimited_or_exhausted() -> None:
    def offline_solved() -> bool:
        raise RuntimeError("environment RPC offline")

    unlimited = AttemptBudget(0)
    assert exploration_finish_refusal(unlimited, solved=offline_solved) is None

    exhausted = AttemptBudget(1)
    assert exhausted.exhausted
    assert exploration_finish_refusal(exhausted, solved=offline_solved) is None


def test_attempt_budget_unlimited_allows_unsolved_reset_only() -> None:
    budget = AttemptBudget(0)

    assert budget.remaining == 0
    assert not budget.exhausted
    assert not budget.has_remaining
    assert exploration_reset_refusal(budget, solved=lambda: False) is None

    solved_refusal = exploration_reset_refusal(budget, solved=lambda: True)
    assert solved_refusal is not None
    assert solved_refusal.data["error"] == "reset refused"

    assert budget.advance() == 2
    assert not budget.exhausted


def test_attempt_budget_supports_deferred_initial_attempt_counters() -> None:
    # Real-robot sessions starting at attempt=0 before the first scene reset.
    zero_based = AttemptBudget(2, initial_attempt=0)
    assert zero_based.attempt == 0
    assert zero_based.session_attempt == 0
    assert zero_based.advance() == 1
    assert (zero_based.attempt, zero_based.session_attempt) == (1, 1)
    assert not zero_based.exhausted
    assert zero_based.advance() == 2
    assert (zero_based.attempt, zero_based.session_attempt) == (2, 2)
    assert zero_based.exhausted

    # Operator-gated sessions whose initial reset opens attempt 1 without bumping it.
    deferred = AttemptBudget(2, initial_attempt=1, initial_session_attempt=0)
    assert deferred.advance() == 1
    assert (deferred.attempt, deferred.session_attempt) == (1, 1)
    assert deferred.has_remaining
    assert deferred.advance() == 2
    assert (deferred.attempt, deferred.session_attempt) == (2, 2)
    assert deferred.exhausted
