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

import argparse
import ast
import functools
import hashlib
import inspect
import json
import logging
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from components.sim.robocasa import task_feedback
from components.sim.robocasa.env_server import RoboCasaEnvFacade
from components.sim.robocasa.task_feedback import (
    inspect_task,
    progress_values,
    registry,
    render_feedback,
    render_rules,
)
from robots.robocasa import robot_spec
from robots.robocasa.env_client import RoboCasaEnvClient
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


def _fake_robosuite(monkeypatch, env) -> list[dict]:
    made = []

    def make(**kwargs):
        made.append(kwargs)
        return env

    monkeypatch.setitem(sys.modules, "robocasa", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "robosuite", SimpleNamespace(make=make))
    monkeypatch.setitem(
        sys.modules,
        "robosuite.controllers",
        SimpleNamespace(load_composite_controller_config=lambda **_: {}),
    )
    return made


class _InstalledTask:
    def _check_success(self):
        return True


@pytest.mark.parametrize(
    "installed", ["reviewed", "changed", "no_file", "not_a_function"]
)
def test_only_the_reviewed_task_source_enables_feedback(
    tmp_path, monkeypatch, caplog, installed
) -> None:
    task = "ScrubCuttingBoard"
    source = inspect.getsource(_InstalledTask._check_success).rstrip("\n")
    env = _InstalledTask()
    if installed == "reviewed":
        digest = hashlib.sha256(source.encode()).hexdigest()
        monkeypatch.setitem(registry()[task], "predicate_sha256", digest)
    elif installed == "not_a_function":
        env = type("Task", (), {"_check_success": functools.partial(bool, 1)})()
    elif installed == "no_file":
        namespace: dict = {}
        exec("class Task:\n    def _check_success(self): return True", namespace)
        env = namespace["Task"]()
    _fake_robosuite(monkeypatch, env)

    with caplog.at_level(logging.ERROR, logger="rpent.robocasa_task_feedback"):
        facade = RoboCasaEnvFacade(task)
        replies = {
            "env.get_env_meta": facade.get_env_meta,
            "env.reset": dict,
            "env.get_task_language": lambda: "Scrub the board",
        }
        client = RoboCasaEnvClient(
            SimpleNamespace(call=lambda method, **_: replies[method]()),
            expected_meta={
                "task_name": task,
                "split": "target",
                "seed": 0,
                "camera_h": 256,
                "camera_w": 256,
            },
        )
        prompt_vars = robot_spec._prepare_prompt_vars(
            argparse.Namespace(code_api="lento", task_name=task),
            SimpleNamespace(task_desc={}),
            {"env_client": client},
        )
    if installed == "reviewed":
        assert prompt_vars["success_criteria"] == render_rules(task)
        assert client.task_feedback_available is True and not caplog.records
    else:
        assert prompt_vars == {"task_language": "Scrub the board"}
        assert client.task_feedback_available is False
        assert len(caplog.records) == 1
        assert task in caplog.text and "component.toml" in caplog.text
        assert registry()[task]["predicate_sha256"] in caplog.text


def test_inspect_task_evaluates_a_registered_task() -> None:
    env = SimpleNamespace(
        board_contact_timer=np.int64(5),
        board_contact_positions=[np.array([0.0, 0.0]), np.array([0.05, 0.0])],
    )
    far = SimpleNamespace(gripper_obj_far=lambda env, name, th: name == "sponge")
    snapshot = inspect_task("ScrubCuttingBoard", env, namespace={"np": np, "OU": far})
    assert progress_values(snapshot) == {
        "enough_distinct_contacts": True,
        "enough_scrubbing_coverage": False,
        "gripper_clear_of_sponge": True,
        "distinct_contact_locations": 5,
    }
    assert snapshot["all_required_conditions_met"] is False
    env.board_contact_positions.append(np.array([0.2, 0.0]))
    snapshot = inspect_task("ScrubCuttingBoard", env, namespace={"np": np, "OU": far})
    assert snapshot["all_required_conditions_met"] is True


@pytest.mark.parametrize(
    ("kind", "value", "expected", "warning"),
    [
        ("conditions", True, True, None),
        ("conditions", np.bool_(False), False, None),
        ("conditions", 1, None, "returned non-bool int"),
        ("conditions", np.array([True]), None, "returned non-bool ndarray"),
        ("conditions", KeyError("gone"), None, "failed: 'gone'"),
        ("counters", 3, 3, None),
        ("counters", np.int64(3), 3, None),
        ("counters", 0.5, 0.5, None),
        ("counters", np.float32(0.5), 0.5, None),
        ("counters", True, None, "returned non-numeric bool"),
        ("counters", np.bool_(True), None, "returned non-numeric bool"),
        ("counters", float("nan"), None, None),
        ("counters", np.float64("inf"), None, None),
        ("counters", KeyError("gone"), None, "failed: 'gone'"),
    ],
)
def test_inspect_task_filters_probe_values(
    monkeypatch, caplog, kind, value, expected, warning
) -> None:
    def read():
        if isinstance(value, Exception):
            raise value
        return value

    spec = {"conditions": [], "counters": []}
    spec[kind] = [{"id": "probe", "text": "Probe.", "expr": "env.read()"}]
    monkeypatch.setattr(task_feedback, "_REGISTRY", {"Task": spec})
    with caplog.at_level(logging.WARNING, logger="rpent.robocasa_task_feedback"):
        snapshot = inspect_task("Task", SimpleNamespace(read=read), namespace={})
    found = progress_values(snapshot)["probe"]
    assert found == expected and type(found) is type(expected)
    if warning is None:
        assert not caplog.records
    else:
        assert "Task.probe" in caplog.text
        assert warning in caplog.text


def test_env_server_validates_and_applies_horizon(monkeypatch) -> None:
    made = _fake_robosuite(monkeypatch, _InstalledTask())
    for horizon in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="horizon must be an integer >= 1"):
            RoboCasaEnvFacade("OpenDrawer", horizon=horizon)
    assert not made
    limited = RoboCasaEnvFacade("OpenDrawer", horizon=300)
    default = RoboCasaEnvFacade("OpenDrawer")
    assert made[0] == {**made[1], "horizon": 300} and "horizon" not in made[1]
    assert limited._meta == {**default._meta, "max_episode_steps": 300}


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
    assert "setup failed for ScrubCuttingBoard" in caplog.text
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
