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

"""Contracts for typed conditional action plans."""

import pytest
from pydantic import ValidationError

from rpent.tools.action_plan import (
    ConditionalActionPlan,
    PlannedAction,
    PredicateOutcome,
    ResultPredicate,
    actions_for_result,
    evaluate_result_predicate,
)


def test_success_selects_ordered_action_sequence() -> None:
    first = PlannedAction(
        tool="grasp",
        arguments={"object": "cup"},
        proceed_if=ResultPredicate(field="grasped", operator="eq", value=True),
    )
    second = PlannedAction(tool="place", arguments={"target": "plate"})
    plan = ConditionalActionPlan(
        predicate=ResultPredicate(field="success", operator="eq", value=True),
        on_success=(first, second),
    )

    selection = actions_for_result(plan, {"success": True})

    assert selection.outcome is PredicateOutcome.MATCH
    assert selection.actions == (first, second)


def test_nonmatching_result_selects_no_actions() -> None:
    plan = ConditionalActionPlan(
        predicate=ResultPredicate(field="status", operator="eq", value="done"),
        on_success=(PlannedAction(tool="place"),),
    )

    selection = actions_for_result(plan, {"status": "failed"})

    assert selection.outcome is PredicateOutcome.NO_MATCH
    assert selection.actions == ()


@pytest.mark.parametrize("result", [{}, None, "success"])
def test_missing_or_non_mapping_result_is_unknown(result: object) -> None:
    predicate = ResultPredicate(field="success", operator="eq", value=True)

    assert evaluate_result_predicate(predicate, result) is PredicateOutcome.UNKNOWN


def test_unknown_result_selects_no_actions() -> None:
    plan = ConditionalActionPlan(
        predicate=ResultPredicate(field="success", operator="eq", value=True),
        on_success=(PlannedAction(tool="place"),),
    )

    selection = actions_for_result(plan, {"status": "completed"})

    assert selection.outcome is PredicateOutcome.UNKNOWN
    assert selection.actions == ()


def test_predicate_is_type_sensitive_for_json_values() -> None:
    predicate = ResultPredicate(field="success", operator="eq", value=True)

    assert (
        evaluate_result_predicate(predicate, {"success": 1})
        is PredicateOutcome.NO_MATCH
    )


def test_plan_schema_rejects_untyped_expression_fields() -> None:
    with pytest.raises(ValidationError):
        ResultPredicate.model_validate(
            {"field": "success", "operator": "eval", "value": "True"}
        )


def test_nested_numeric_condition_requires_valid_feedback() -> None:
    predicate = ResultPredicate(
        field="log.result.final_dist_m", operator="lte", value=0.01
    )
    assert (
        evaluate_result_predicate(
            predicate, {"log": {"result": {"final_dist_m": 0.005}}}
        )
        is PredicateOutcome.MATCH
    )
    assert (
        evaluate_result_predicate(
            predicate, {"log": {"result": {"final_dist_m": 0.05}}}
        )
        is PredicateOutcome.NO_MATCH
    )
    assert (
        evaluate_result_predicate(
            predicate, {"log": {"result": {"final_dist_m": None}}}
        )
        is PredicateOutcome.UNKNOWN
    )


def test_multiple_steps_require_a_continuation_condition() -> None:
    with pytest.raises(ValidationError, match="proceed_if"):
        ConditionalActionPlan(
            predicate=ResultPredicate(field="success", operator="eq", value=True),
            on_success=(PlannedAction(tool="move"), PlannedAction(tool="place")),
        )


def test_plan_rejects_a_failure_branch() -> None:
    with pytest.raises(ValidationError, match="on_failure"):
        ConditionalActionPlan.model_validate(
            {
                "predicate": {"field": "success", "operator": "eq", "value": True},
                "on_success": [{"tool": "place"}],
                "on_failure": {"tool": "retreat"},
            }
        )
