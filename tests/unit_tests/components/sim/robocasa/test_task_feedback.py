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

"""Unit tests for RoboCasa native task feedback registry and formatting."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import logging
import re
from types import SimpleNamespace

import numpy as np
import pytest

from components.sim.robocasa import task_feedback
from components.sim.robocasa.task_feedback import (
    inspect_task,
    progress_values,
    registry,
    render_feedback,
    render_rules,
    require_reviewed_predicate,
)
from robots.robocasa.eval.result import TARGET50_MANIFEST


def test_registry_integrity_all_tasks_valid_ast_and_unique_ids() -> None:
    reg = registry()
    splits = json.loads(TARGET50_MANIFEST.read_text(encoding="utf-8"))["splits"]
    assert set(reg) == {task for split in splits.values() for task in split["tasks"]}
    for task_name, spec in reg.items():
        assert re.fullmatch(r"[0-9a-f]{64}", spec["predicate_sha256"])
        setup_src = spec.get("setup_source", "")
        ast.parse(setup_src, mode="exec")
        assert "_check_success" not in setup_src
        seen_ids: set[str] = set()
        for key in ("conditions", "diagnostic_conditions", "counters"):
            for item in spec.get(key, []):
                assert item["id"] not in seen_ids, f"duplicate id in {task_name}"
                seen_ids.add(item["id"])
                ast.parse(item["expr"], mode="eval")
                assert "_check_success" not in item["expr"]
        rules = render_rules(task_name)
        assert "# Manually reviewed native success requirements" in rules


def test_changed_native_predicate_is_rejected(monkeypatch) -> None:
    class Env:
        def _check_success(self):
            return True

    source = inspect.getsource(Env._check_success).rstrip("\n")
    spec = {"predicate_sha256": hashlib.sha256(source.encode()).hexdigest()}
    monkeypatch.setattr(task_feedback, "_REGISTRY", {"Task": spec})
    require_reviewed_predicate("Task", Env())
    spec["predicate_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="reviewed against _check_success"):
        require_reviewed_predicate("Task", Env())


def test_inspect_task_logging_type_filtering_and_render_feedback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ValueError, match="No reviewed task conditions"):
        inspect_task("NonExistentTaskXYZ", SimpleNamespace(), namespace={})

    # Setup/probe failure logs warnings and returns None (unknown) rather than crashing.
    with caplog.at_level(logging.WARNING, logger="rpent.robocasa_task_feedback"):
        snap_err = inspect_task(
            "ScrubCuttingBoard", SimpleNamespace(), namespace={"np": np}
        )
    assert all(c["satisfied"] is None for c in snap_err["conditions"])
    assert snap_err["all_required_conditions_met"] is None

    # render_feedback sanitizes non-bool/non-finite inputs, tracks transitions,
    # and preserves all_required_conditions_met.
    first_raw = {
        "task": "ScrubCuttingBoard",
        "conditions": [
            {"id": "enough_distinct_contacts", "satisfied": True},
            {"id": "enough_scrubbing_coverage", "satisfied": False},
            {"id": "gripper_clear_of_sponge", "satisfied": "not_a_bool"},
        ],
        "counters": [
            {"id": "distinct_contact_locations", "value": float("nan")},
        ],
    }
    r1 = render_feedback(first_raw, native_success=False, previous=None)
    assert r1["all_required_conditions_met"] is None
    assert len(r1["satisfied"]) == 1
    assert len(r1["not_satisfied"]) == 1
    assert len(r1["unknown"]) == 1
    assert progress_values(r1)["distinct_contact_locations"] is None

    second_raw = {
        "task": "ScrubCuttingBoard",
        "conditions": [
            {"id": "enough_distinct_contacts", "satisfied": False},
            {"id": "enough_scrubbing_coverage", "satisfied": True},
            {"id": "gripper_clear_of_sponge", "satisfied": True},
        ],
        "counters": [
            {"id": "distinct_contact_locations", "value": 5},
        ],
    }
    r2 = render_feedback(second_raw, native_success=False, previous=r1)
    assert r2["all_required_conditions_met"] is False
    assert len(r2["regressed"]) == 1
    assert len(r2["newly_satisfied"]) == 1
    assert progress_values(r2)["distinct_contact_locations"] == 5
