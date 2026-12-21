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

TOOL_DECLARATIONS = {
    "common": list(iter_tools(CommonTools)),
    "franka": list(
        iter_tools(franka_tools.FrankaPrimitives, franka_tools, franka_perception)
    ),
    "dual_franka": DualFrankaToolkit.declared_tools(),
    "yam": list(iter_tools(YamToolkit, yam_tools)),
    "libero": list(
        iter_tools(libero_tools, libero_tools.LiberoPrimitives, LiberoToolkit)
    ),
    "robocasa": list(iter_tools(robocasa_tools, RoboCasaPrimitives)),
    "robodojo": list(iter_tools(robodojo_tools, RoboDojoPrimitives, RoboDojoToolkit)),
    "robotwin": list(iter_tools(robotwin_tools, RoboTwinPrimitives, RoboTwinToolkit)),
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
        # The yaw fix deliberately extends the native declaration while all
        # other pre-refactor contracts remain unchanged.
        move = expected["move_to"]
        move["description"] = move["description"].replace(
            "Holds orientation (use rotate_wrist / rotate_pitch / move_pose to reorient).",
            "Holds orientation unless target_yaw is supplied; then both position and yaw must converge. Use rotate_pitch or move_pose for pitch changes.",
        )
        move["input_schema"]["properties"]["yaw_tol"] = {
            "type": "number",
            "description": "Positive finite yaw tolerance, rad (default 0.02)",
        }
    if group == "robocasa":
        move_to = expected["move_to"]
        move_to["description"] = move_to["description"].replace(
            "Holds pitch/yaw orientation (use rotate_pitch to reorient).",
            "Use move_delta with rotation_vector_world to reorient.",
        )
        move = expected["move_delta"]
        move["description"] = (
            "Translate or rotate the end effector relative to its starting pose. "
            "Supply dxyz, rotation_vector_world or both. For small moves set "
            "tolerances below the requested displacement or angle."
        )
        del move["input_schema"]["required"]
        props = move["input_schema"]["properties"]
        props["dxyz"].update(
            type=["array", "null"],
            description="World displacement [dx, dy, dz] in meters. Omit to rotate in place.",
        )
        props["rotation_vector_world"] = {
            **props["dxyz"],
            "description": "World-axis rotation vector in radians. Use [0, 0, 0] to hold the starting orientation.",
        }
        props["ori_tol"] = {
            "type": ["number", "null"],
            "exclusiveMinimum": 0,
            "description": "Angular tolerance in radians with rotation_vector_world (default 0.05)",
        }
        props["tol"] = {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": "Position tolerance in meters (default 0.012)",
        }
        expected["set_gripper"]["description"] = (
            "Drive the gripper while holding the end effector in place. Completion "
            "means all requested steps ran. Check contact or finger positions to "
            "assess the grasp."
        )
        for name in ("set_gripper", "release"):
            expected[name]["input_schema"]["properties"]["steps"]["minimum"] = 1
        base = expected["move_base"]
        base["description"] = (
            "Drive the base with local velocity commands clamped to [-1, 1]. "
            "Positive forward moves ahead, positive lateral moves left (+Y), "
            "and positive turn rotates counterclockwise. Use move_base for fine "
            "adjustments and navigate_to for longer trips. The gripper holds its "
            "starting width by default."
        )
        base["input_schema"]["properties"]["lateral"]["description"] = (
            "Lateral velocity in [-1, 1] (default 0). Positive moves left (+Y), negative moves right."
        )
        nav = expected["navigate_to"]
        nav["description"] = (
            "Drive toward a world-frame XY target. The base stops within tol of the "
            "target. 'hold' maintains the starting finger width during calibration "
            "and driving. control_steps includes both phases."
        )
        props = nav["input_schema"]["properties"]
        props["xy"]["description"] = "World-frame target [x, y] in meters"
        props["tol"]["exclusiveMinimum"] = 0
        props["max_steps"].update(
            minimum=0,
            description="Navigation budget excluding up to 6 calibration steps (default 300)",
        )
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
    if group == "robocasa":
        added = {"move_pose", "move_base_relative", "move_torso"}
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


def test_robocasa_motion_schemas_match_dashboard_controls() -> None:
    from robots.robocasa.robot_spec import ROBOCASA_DASHBOARD_SPEC

    schemas = {item.name: item.input_schema for item in TOOL_DECLARATIONS["robocasa"]}
    delta = schemas["move_base_relative"]["properties"]["relative_delta"]
    assert "positive lateral moves left (+Y)" in delta["description"]
    for name, required, fields in (
        (
            "move_pose",
            ["quaternion_xyzw"],
            {
                "quaternion_xyzw",
                "xyz",
                "gripper",
                "max_steps",
                "tol",
                "ori_tol",
                "step_clip",
            },
        ),
        (
            "move_base_relative",
            ["relative_delta"],
            {"relative_delta", "steps", "gripper"},
        ),
        ("move_torso", [], {"position_m", "delta_m", "tol", "max_steps"}),
    ):
        assert name in ROBOCASA_DASHBOARD_SPEC["primitives"]
        schema = schemas[name]
        assert schema.get("required", []) == required
        props = schema["properties"]
        assert props.keys() == fields
        for key in fields & {"steps", "max_steps"}:
            assert props[key]["minimum"] == 1 and props[key]["type"] == "integer"
        for key in fields & {"tol", "ori_tol", "step_clip"}:
            assert props[key]["exclusiveMinimum"] == 0
        for key in fields & {"position_m", "delta_m"}:
            assert props[key]["type"] == ["number", "null"]
        for key in fields & {"relative_delta", "quaternion_xyzw", "xyz"}:
            field = props[key]
            assert field["items"] == {"type": "number"}
            assert (
                field["minItems"]
                == field["maxItems"]
                == (4 if key == "quaternion_xyzw" else 3)
            )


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
