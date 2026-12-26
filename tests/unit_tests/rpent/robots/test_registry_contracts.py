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

from __future__ import annotations

import importlib
import sys
from argparse import ArgumentParser
from dataclasses import FrozenInstanceError
from pathlib import Path
from string import Formatter

import pytest

from components.models.lingbot.contracts import MODEL_SPEC, vla_runtime_contract
from components.sim.robotwin.contracts import (
    ROBOTWIN_CAMERA_NAMES,
    env_runtime_contract,
)
from rpent.robots import enumerate_robots, get_robot_spec
from rpent.robots.robot_spec import RobotSpec, RunConfig

EXPECTED_ROBOTS = (
    "dual_franka",
    "efe",
    "franka",
    "libero",
    "metaworld",
    "r2",
    "robocasa",
    "robodojo",
    "robolab",
    "robotwin",
    "yam",
)

# EFE drives one external episode and offers no task switch or reset.
ROBOTS_WITHOUT_DASHBOARD = ("efe",)

PROMPT_VARIABLES = {
    "metaworld": {
        "instruction": "Reach the visible goal",
        "seed": 0,
        "max_episode_steps": 500,
        "memory_dir": "/memory",
    },
    "r2": {
        "task": "solve_held",
        "instruction": "Restore all six faces of the held 3x3 Rubik's Cube.",
        "recipe_tag": "r2_solve_held_k4_s42",
        "seed": 42,
        "scramble_steps": 4,
        "pose_source": "foundationpose",
        "mode": "eval",
        "memory_profile": "local",
        "memory_dir": "/memory",
        "memory_inbox": "/memory/_internal/inbox/r2_solve_held_k4_s42",
        "session_number": 1,
        "session_max": 1,
        "output_dir": Path("/output"),
    },
    "yam": {
        "task_id": 1,
        "seed": 0,
        "recipe_tag": "yam_t1_s0",
        "instruction": "Move the object to the target",
        "mode": "eval",
        "memory_dir": "/memory",
    },
    "libero": {
        "suite": "libero_object_task",
        "task": 2,
        "seed": 3,
        "recipe_tag": "object_task_t2_s3",
        "mode": "eval",
        "memory_profile": "hf",
        "memory_dir": "/memory",
        "reference_tag": "object_task_t2_s0",
        "memory_inbox": "/memory/_internal/inbox/object_task_t2_s3",
        "session_number": 1,
        "session_max": 1,
        "output_dir": Path("/output"),
    },
    "robocasa": {
        "task_name": "OpenDrawer",
        "split": "target",
        "seed": 3,
        "recipe_tag": "OpenDrawer_target_s3",
        "mode": "eval",
        "memory_profile": "hf",
        "reference_tag": "OpenDrawer_s0",
        "memory_dir": "/memory",
        "output_dir": Path("/output"),
    },
    "robodojo": {
        "task": "put_bottles_into_dustbin",
        "seed": 0,
        "layout": 0,
        "env_cfg_type": "arx_x5",
        "action_type": "joint",
        "recipe_tag": "put_bottles_into_dustbin_l0",
        "reference_tag": "put_bottles_into_dustbin_s0_l0",
        "task_summary": {"task": "put_bottles_into_dustbin", "rigid": ["bottle"]},
        "memory_dir": "/memory",
        "output_dir": Path("/output"),
    },
    "robolab": {
        "task": "BananaInBowlTask",
        "seed": 0,
        "policy_backend": "pi05",
    },
    "robotwin": {
        "task_name": "block_hammer_beat",
        "seed": 3,
        "task_config": "demo_randomized",
        "instruction": "pick up the hammer",
        "memory_dir": "/memory",
        "mode": "eval",
        "memory_profile": "hf",
        "reference_tag": "block_hammer_beat_s0",
        "output_dir": Path("/output"),
    },
    "franka": {
        "task_id": 1,
        "task_name": "vla_grasp",
        "instruction": "Use bounded analytic motion",
        "success_criteria": "object follows the gripper",
        "constraints": "1. Keep translation at or below 0.02 m",
        "output_dir": Path("/output"),
    },
    "dual_franka": {
        "task_id": 1,
        "task_name": "vla_grasp",
        "instruction": "Use bounded analytic motion",
        "setup": "",
        "success_criteria": "object follows the chosen gripper",
        "constraints": "1. Move exactly one arm per call",
        "output_dir": Path("/output"),
    },
    "efe": {
        "recipe_tag": "autobio-pickup-i00-standard_00000000",
        "mode": "eval",
        "task_name": "autobio-pickup-i00-standard",
        "instruction": "Pick up the tube.",
        "workdir": "/app",
        "memory_dir": "/memory",
        "skills": True,
        "output_dir": Path("/output"),
    },
}


class _BlockImport:
    """A meta-path finder that fails one top-level import with a given name."""

    def __init__(self, module: str, missing: str) -> None:
        self._module = module
        self._missing = missing

    def find_spec(self, name, path=None, target=None):
        if name == self._module:
            raise ModuleNotFoundError(
                f"No module named {self._missing!r}", name=self._missing
            )
        return None


def test_robot_discovery_survives_a_core_only_wheel(monkeypatch) -> None:
    # A core-only wheel ships no ``robots`` package; discovery finds nothing so
    # the CLI can explain it instead of failing on the import.
    monkeypatch.delitem(sys.modules, "robots", raising=False)
    monkeypatch.setattr(
        sys, "meta_path", [_BlockImport("robots", "robots"), *sys.meta_path]
    )

    assert enumerate_robots() == ()


def test_robot_discovery_keeps_an_internal_import_error(monkeypatch) -> None:
    # A robot package that cannot import its own dependency must not look like
    # "no robots"; the error names the package to install.
    monkeypatch.delitem(sys.modules, "robots", raising=False)
    monkeypatch.setattr(
        sys, "meta_path", [_BlockImport("robots", "torch"), *sys.meta_path]
    )

    with pytest.raises(ModuleNotFoundError, match="torch"):
        enumerate_robots()


def _format_fields(template: str) -> set[str]:
    return {
        field_name
        for _, field_name, _, _ in Formatter().parse(template)
        if field_name is not None
    }


def test_registry_discovers_exactly_the_source_checkout_robots() -> None:
    assert enumerate_robots() == EXPECTED_ROBOTS
    for name in EXPECTED_ROBOTS:
        spec = get_robot_spec(name)
        assert isinstance(spec, RobotSpec)
        assert spec.name == name
        assert callable(spec.add_cli_args)
        assert callable(spec.parse_config)
        assert callable(spec.init_runtime)
        assert (spec.flywheel is not None) == (
            name in {"libero", "robocasa", "robodojo", "robotwin"}
        )


def test_a_robot_missing_its_own_dependency_keeps_that_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import_module = importlib.import_module

    def import_module(name: str):
        if name == "robots.robocasa":
            raise ModuleNotFoundError("No module named 'robosuite'", name="robosuite")
        return real_import_module(name)

    monkeypatch.setattr(importlib, "import_module", import_module)

    with pytest.raises(ModuleNotFoundError) as excinfo:
        get_robot_spec("robocasa")
    assert excinfo.value.name == "robosuite"


def test_an_unimportable_robot_package_is_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown robot: 'no_such_robot'"):
        get_robot_spec("no_such_robot")


@pytest.mark.parametrize("robot_name", EXPECTED_ROBOTS)
def test_robot_prompts_render_from_public_spec(robot_name: str, tmp_path) -> None:
    spec = get_robot_spec(robot_name)

    variables = dict(PROMPT_VARIABLES[robot_name])
    if robot_name == "robocasa":
        memory_dir = tmp_path / "robocasa"
        (memory_dir / "global").mkdir(parents=True)
        (memory_dir / "global/GLOBAL_MEMORY.md").write_text("# Global memory\n")
        variables["memory_dir"] = str(memory_dir)
    system = spec.prompts.render("system", variables=variables)
    user = spec.prompts.render("user", variables=PROMPT_VARIABLES[robot_name])

    assert system.strip()
    assert user.strip()
    assert "{{" not in system
    assert "{{" not in user


@pytest.mark.parametrize("robot_name", EXPECTED_ROBOTS)
def test_robot_code_policy_prompts_render_without_memory(robot_name: str) -> None:
    spec = get_robot_spec(robot_name)
    variables = dict(PROMPT_VARIABLES[robot_name])
    variables.pop("memory_dir", None)
    variables.pop("memory_inbox", None)
    variables.update(
        {
            "policy_mode": "code",
            "no_am": False,
            "code_policy_api": "- `robo.finish(...)` — finish.",
        }
    )

    assert spec.prompts.code_system is not None
    system = spec.prompts.render("system", variables=variables)
    user = spec.prompts.render("user", variables=variables)

    assert system.strip()
    assert user.strip()
    assert "{{" not in system
    assert "{{" not in user


@pytest.mark.parametrize(
    ("mode", "memory_profile"),
    [("eval", "hf"), ("eval", "local"), ("explore", "local")],
)
def test_libero_prompts_observe_task_before_reading_memory(
    mode: str, memory_profile: str
) -> None:
    variables = {
        **PROMPT_VARIABLES["libero"],
        "mode": mode,
        "memory_profile": memory_profile,
    }
    prompts = get_robot_spec("libero").prompts
    system = prompts.render("system", variables=variables)
    user = prompts.render("user", variables=variables)
    init = system.split("\nINITIALIZATION AND MEMORY\n", 1)[1].split(
        "\nPERCEPTION AND LOCALIZATION\n", 1
    )[0]
    assert (
        init.index("view_env_state")
        < init.index("task_language")
        < init.index("MEMORY.md")
    )
    assert "READ MEMORY FIRST" not in system
    begin = user.split("\nBEGIN\n", 1)[1]
    assert (
        begin.index("view_env_state")
        < begin.index("task_language")
        < begin.index("memory")
    )


@pytest.mark.parametrize("robot_name", EXPECTED_ROBOTS)
def test_dashboard_metadata_has_consistent_fields_and_runtime_components(
    robot_name: str,
) -> None:
    spec = get_robot_spec(robot_name)
    parser = ArgumentParser()
    spec.add_cli_args(parser, use_dashboard=True)
    if robot_name in ROBOTS_WITHOUT_DASHBOARD:
        assert spec.resolve_dashboard is None
        return
    dashboard = spec.resolve_dashboard(parser.parse_args([]))
    assert dashboard is not None

    task = dashboard["task"]
    fields = tuple(field["name"] for field in task["fields"])
    assert task["command"] == "/rpent-task"
    assert len(fields) == len(set(fields))
    assert _format_fields(task["display"]) <= set(fields)
    assert _format_fields(task["output_slug"]) <= set(fields)

    components = dashboard["runtime_components"]
    component_names = tuple(component["name"] for component in components)
    assert len(component_names) == len(set(component_names))
    assert {component["scope"] for component in components} <= {
        "unique",
        "shared",
    }


def test_run_config_and_robot_spec_are_frozen_contract_values() -> None:
    config = RunConfig(
        recipe_tag="recipe",
        output_dir=Path("output"),
        prompt_vars={"seed": 1},
        task_desc={"task": "demo"},
    )
    with pytest.raises(FrozenInstanceError):
        config.recipe_tag = "changed"  # type: ignore[misc]

    spec = get_robot_spec("libero")
    with pytest.raises(FrozenInstanceError):
        spec.name = "changed"  # type: ignore[misc]


def test_robotwin_runtime_contracts_contain_execution_critical_metadata() -> None:
    env_contract = env_runtime_contract(
        task_name="block_hammer_beat",
        task_config="demo_clean",
        seed=7,
        max_episode_steps=123,
    )
    assert env_contract["runtime"] == "rlinf_robotwin_env"
    assert env_contract["seed"] == 7
    assert env_contract["seed_mode"] == "exact"
    assert env_contract["action_layouts"] == ["qpos14", MODEL_SPEC.action_layout]
    assert env_contract["execution"]["step_limit"] == 123
    assert env_contract["extensions"]["render_camera"]["camera_names"] == list(
        ROBOTWIN_CAMERA_NAMES
    )

    vla_contract = vla_runtime_contract()
    assert vla_contract == {
        "runtime": "lingbotvla",
        "policy_name": MODEL_SPEC.policy_name,
        "camera_order": list(MODEL_SPEC.camera_order),
        "state_layout": MODEL_SPEC.state_layout,
        "action_layout": MODEL_SPEC.action_layout,
        "use_length": MODEL_SPEC.use_length,
    }

    env_contract["action_layouts"].append("mutated")
    vla_contract["camera_order"].append("mutated")
    assert (
        "mutated"
        not in env_runtime_contract(
            task_name="block_hammer_beat",
            task_config="demo_clean",
            seed=7,
        )["action_layouts"]
    )
    assert "mutated" not in vla_runtime_contract()["camera_order"]
