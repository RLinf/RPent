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

"""Typed conditional action plans and explicit result-field predicates."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from operator import ge, gt, le, lt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ResultPredicate(BaseModel):
    """Compare a dot-delimited path in a tool result with a JSON value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str = Field(min_length=1)
    operator: Literal["eq", "ne", "lt", "lte", "gt", "gte"]
    value: bool | int | float | str | None


class PlannedAction(BaseModel):
    """A tool invocation and its optional continuation condition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    proceed_if: ResultPredicate | None = None


class ConditionalActionPlan(BaseModel):
    """Run subsequent actions only when the success condition matches."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    predicate: ResultPredicate
    on_success: tuple[PlannedAction, ...] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def validate_continuation(self) -> ConditionalActionPlan:
        """Require a test on each step that can lead to another action."""
        if any(action.proceed_if is None for action in self.on_success[:-1]):
            raise ValueError("Every nonfinal success action needs proceed_if.")
        return self


class PredicateOutcome(str, Enum):
    """Three-valued result of evaluating a result predicate."""

    MATCH = "match"
    NO_MATCH = "no_match"
    UNKNOWN = "unknown"


class ActionSelection(BaseModel):
    """Predicate outcome and the corresponding ordered actions, if known."""

    model_config = ConfigDict(frozen=True)

    outcome: PredicateOutcome
    actions: tuple[PlannedAction, ...]


def evaluate_result_predicate(
    predicate: ResultPredicate, result: Mapping[str, object] | object
) -> PredicateOutcome:
    """Evaluate a result path, leaving missing fields and invalid comparisons unknown."""
    actual = result
    for component in predicate.field.split("."):
        if not isinstance(actual, Mapping) or component not in actual:
            return PredicateOutcome.UNKNOWN
        actual = actual[component]
    value = predicate.value
    if predicate.operator in {"eq", "ne"}:
        equal = type(actual) is type(value) and actual == value
        matched = equal if predicate.operator == "eq" else not equal
    else:
        if type(actual) not in (int, float) or type(value) not in (int, float):
            return PredicateOutcome.UNKNOWN
        matched = {"lt": lt, "lte": le, "gt": gt, "gte": ge}[predicate.operator](
            actual, value
        )
    return PredicateOutcome.MATCH if matched else PredicateOutcome.NO_MATCH


def actions_for_result(
    plan: ConditionalActionPlan, result: Mapping[str, object] | object
) -> ActionSelection:
    """Select plan actions from a result, preserving unknown as no selection."""
    outcome = evaluate_result_predicate(plan.predicate, result)
    actions = plan.on_success if outcome is PredicateOutcome.MATCH else ()
    return ActionSelection(outcome=outcome, actions=actions)
