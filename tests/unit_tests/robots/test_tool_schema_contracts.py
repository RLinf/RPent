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

import json
from pathlib import Path

import pytest

from robots.dual_franka.toolkit import DualFrankaToolkit
from robots.franka import perception as franka_perception
from robots.franka import tools as franka_tools
from robots.libero import tools as libero_tools
from robots.libero.toolkit import LiberoToolkit
from robots.robocasa import tools as robocasa_tools
from robots.robocasa.primitives import RoboCasaPrimitives
from robots.robodojo import tools as robodojo_tools
from robots.robodojo.primitives import RoboDojoPrimitives
from robots.robodojo.toolkit import RoboDojoToolkit
from robots.robotwin import tools as robotwin_tools
from robots.robotwin.primitives import RoboTwinPrimitives
from robots.robotwin.toolkit import RoboTwinToolkit
from robots.yam import tools as yam_tools
from robots.yam.toolkit import YamToolkit
from rpent.tools import iter_tools
from rpent.tools.common import CommonTools
from rpent.tools.robot.action_model import ActionModelProvider

TOOL_DECLARATIONS = {
    "common": list(iter_tools(CommonTools)),
    "franka": list(
        iter_tools(franka_tools.FrankaPrimitives, franka_tools, franka_perception)
    )
    + list(
        ActionModelProvider(
            "franka.vla",
            franka_tools.FrankaPrimitives.vla_grasp,
            model=object(),
            preserve_result=False,
        ).tools()
    ),
    "dual_franka": DualFrankaToolkit.declared_tools(),
    "yam": list(iter_tools(YamToolkit, yam_tools))
    + list(
        ActionModelProvider(
            "yam.pi05",
            YamToolkit.pi05_act,
            model=object(),
            preserve_result=False,
        ).tools()
    ),
    "libero": list(
        iter_tools(libero_tools, libero_tools.LiberoPrimitives, LiberoToolkit)
    )
    + list(
        ActionModelProvider(
            "libero.am",
            libero_tools.LiberoPrimitives.wam_act,
            libero_tools.LiberoPrimitives.pi0_doubled,
            libero_tools.LiberoPrimitives.pi0_pick,
            model=object(),
            preserve_result=False,
        ).tools()
    ),
    "robocasa": list(iter_tools(robocasa_tools, RoboCasaPrimitives))
    + list(
        ActionModelProvider(
            "robocasa.rldx",
            RoboCasaPrimitives.rldx_skill,
            RoboCasaPrimitives.rldx_arm,
            model=object(),
            exclude=("use_prompt",),
        ).tools()
    ),
    "robodojo": list(iter_tools(robodojo_tools, RoboDojoPrimitives, RoboDojoToolkit))
    + list(
        ActionModelProvider(
            "robodojo.vla",
            RoboDojoPrimitives.vpp2_act,
            RoboDojoPrimitives.awomo05_act,
            model=object(),
            preserve_result=False,
        ).tools()
    ),
    "robotwin": list(iter_tools(robotwin_tools, RoboTwinPrimitives, RoboTwinToolkit))
    + list(
        ActionModelProvider(
            "robotwin.am",
            RoboTwinPrimitives.wam_act,
            RoboTwinPrimitives.lingbot_act,
            model=object(),
            preserve_result=False,
        ).tools()
    ),
}


@pytest.mark.parametrize("group", sorted(TOOL_DECLARATIONS))
def test_tool_declarations_match_pre_refactor_contracts(group: str) -> None:
    """Compare against fixed main TOOLS_SPEC data, including registration notes."""
    baseline = json.loads(
        (Path(__file__).parent / "fixtures" / "tool_schemas.json").read_text()
    )
    path = "rpent/tools/common.py" if group == "common" else f"robots/{group}/tools.py"
    expected = {item["name"]: item for item in baseline["tools"][path]}
    if group == "robodojo":
        # Full-pose motion and saved-frame queries intentionally replace the
        # older tool API; keep a separate fixed snapshot of the new contract.
        expected = json.loads(
            (
                Path(__file__).parent / "fixtures" / "robodojo_tool_schemas.json"
            ).read_text()
        )
    if group == "franka":
        # The single-arm tool now accepts either a boolean or a named action.
        del expected["open_gripper"], expected["close_gripper"]
        expected["set_gripper"] = {
            "name": "set_gripper",
            "description": (
                "Open or close the gripper and wait for feedback.\n\n"
                "Supply open=True/False or mode='open'/'close'. Both must agree if given."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "open": {"type": ["boolean", "null"]},
                    "mode": {
                        "anyOf": [
                            {"type": "string", "enum": ["open", "close"]},
                            {"type": "null"},
                        ]
                    },
                },
            },
        }
        expected["back_project"]["description"] = (
            "Estimate a base-frame point near a recorded wrist or external RGB pixel.\n\n"
            "Depth uses a local foreground median, including when the center is valid.\n"
            "Check the selected surface in the image before using its coordinates."
        )
    if group == "dual_franka":
        # Fresh observation is an additive tool; existing contracts stay fixed.
        expected["observe"] = {
            "name": "observe",
            "description": (
                "Capture fresh cameras and arm state without moving or resetting "
                "the robot.\n\n"
                "The normal tool execution path records and publishes the "
                "observation.\n"
                "Observing does not confirm scene readiness or an operator verdict."
            ),
            "input_schema": {"properties": {}, "type": "object"},
        }
    if group == "libero":
        # Motion tools have a separate fixed contract; other tools keep the
        # shared baseline.
        expected.update(
            json.loads(
                (
                    Path(__file__).parent
                    / "fixtures"
                    / "libero_motion_tool_schemas.json"
                ).read_text()
            )
        )
    if group == "robocasa":
        # Live base_quat framing removes arm Jacobian calibration; only base
        # forward calibration remains invalidated on reset.
        expected["reset"]["description"] = expected["reset"]["description"].replace(
            "Arm and base calibration are invalidated on reset.",
            "Base calibration is invalidated on reset.",
        )
    declarations = TOOL_DECLARATIONS[group]
    actual = {
        item.name: {
            "name": item.name,
            "description": item.description,
            "input_schema": item.input_schema,
        }
        for item in declarations
    }
    assert len(actual) == len(declarations)
    added = {"wam_act"} if group in {"libero", "robotwin"} else set()
    assert actual.keys() == expected.keys() | added
    for name in expected:
        assert actual[name] == expected[name], f"{group}/{name}"


@pytest.mark.parametrize("robot_name", sorted(TOOL_DECLARATIONS))
def test_robot_tool_schemas_have_valid_object_inputs(robot_name: str) -> None:
    for spec in TOOL_DECLARATIONS[robot_name]:
        assert isinstance(spec.description, str) and spec.description.strip()

        input_schema = spec.input_schema
        assert input_schema["type"] == "object"
        properties = input_schema.get("properties", {})
        required = input_schema.get("required", [])
        assert isinstance(properties, dict)
        assert len(required) == len(set(required))
        assert set(required) <= set(properties)


def test_robot_action_schemas_keep_bounded_vector_shapes() -> None:
    for robot in ("libero", "robodojo", "robotwin"):
        spec = next(item for item in TOOL_DECLARATIONS[robot] if item.name == "move_to")
        xyz = spec.input_schema["properties"]["xyz"]
        assert xyz["type"] == "array"
        assert xyz["minItems"] == xyz["maxItems"] == 3


def test_robotwin_perception_schemas_use_the_same_view_coordinate_space() -> None:
    by_name = {spec.name: spec for spec in TOOL_DECLARATIONS["robotwin"]}

    for tool_name, coordinate_name in (
        ("sample_world_xyz", "pixels"),
        ("query_world_map", "bbox"),
    ):
        schema = by_name[tool_name].input_schema
        assert schema["required"] == ["view", coordinate_name]
        assert schema["properties"]["view"]["type"] == "string"


def test_assembled_metaworld_toolkit_matches_schema_snapshot(tmp_path: Path) -> None:
    """Pin model-facing tool names, descriptions, and schemas for assembled MetaWorld."""
    from unittest.mock import Mock

    import numpy as np

    from robots.metaworld.adapter import build_metaworld_toolkit
    from rpent.dashboard.events import NullDashboardEventSink

    obs = {
        "rgb": np.zeros((4, 4, 3), np.uint8),
        "depth": np.ones((4, 4), np.float32),
        "eef_position": [0.0, 0.0, 0.1],
        "gripper_opening": 1.0,
        "instruction": "reach",
        "steps": 0,
        "terminated": False,
        "truncated": False,
        "camera": {
            "name": "corner2",
            "width": 4,
            "height": 4,
            "fovy": 45.0,
            "intrinsics": np.eye(3).tolist(),
            "position_world": [0.0, 0.0, 1.0],
            "rotation_world_from_camera": np.eye(3).tolist(),
            "clip_range": [0.05, 50.0],
        },
    }
    env = Mock()
    env.last_obs = obs
    env.get_obs.return_value = obs
    env.is_success.return_value = False

    tk = build_metaworld_toolkit(
        runtime_kwargs={"env_client": env},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
        in_memory=True,
    )
    try:
        actual = {
            item.name: {
                "name": item.name,
                "description": item.description,
                "input_schema": item.input_schema,
            }
            for item in tk.list_tools()
        }
    finally:
        tk.close()

    expected = json.loads(
        (Path(__file__).parent / "fixtures" / "metaworld_tool_schemas.json").read_text()
    )
    assert actual.keys() == expected.keys()
    for name in expected:
        assert actual[name] == expected[name], f"metaworld/{name}"
