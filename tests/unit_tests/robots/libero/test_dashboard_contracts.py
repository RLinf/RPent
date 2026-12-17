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

import argparse
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from jsonschema import validate

from robots.libero.env_client import LiberoEnvClient
from robots.libero.robot_spec import get_robot_spec
from robots.libero.toolkit import LiberoToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.dashboard.state import DashboardState, PrimitiveArgumentError
from rpent.utils.logging import init_output_dir

CONTROLS = (
    Path(__file__).resolve().parents[4] / "rpent/dashboard/static/primitive_controls.js"
)


@pytest.fixture(params=["vla", "wam", None])
def dashboard(request, tmp_path):
    init_output_dir(tmp_path)
    policy_kind = request.param
    args = argparse.Namespace(
        am_backend="cosmos-policy" if policy_kind == "wam" else "pi05",
        no_am=policy_kind is None,
    )
    state = DashboardState(
        output_dir=tmp_path,
        dashboard_spec=get_robot_spec().resolve_dashboard(args),
    )
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    depth = np.ones((8, 8), dtype=np.float32)
    env = Mock(spec=LiberoEnvClient, terminated=False, truncated=False)
    env.reset.return_value = ({"states": np.zeros(8), "main_images": rgb}, {})
    env.raw_obs.return_value = {
        "robot0_eef_pos": [0, 0, 0],
        "robot0_eef_quat": [0, 0, 0, 1],
        "robot0_gripper_qpos": [0, 0],
        "agentview_image": rgb,
        "agentview_depth": depth,
        "robot0_eye_in_hand_image": rgb,
        "robot0_eye_in_hand_depth": depth,
    }
    env.get_task_language.return_value = "move the gripper"
    env.get_camera_meta.return_value = {
        "intrinsic_K": np.eye(3).tolist(),
        "extrinsic_cam2world": np.eye(4).tolist(),
    }
    env.render_camera.return_value = (rgb, depth)
    toolkit = LiberoToolkit(
        runtime_kwargs={"env": env, "model": Mock(), "sam3_client": Mock()},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path / "state",
        policy_kind=policy_kind,
    )
    try:
        state.bind_toolkit(toolkit)
        state.set_planner_activity("idle", accepting_input=True)
        yield state, toolkit
    finally:
        state.unbind_toolkit(toolkit)
        toolkit.close()


def test_dashboard_primitives_support_motion_gripper_inputs(dashboard):
    state, toolkit = dashboard
    specs = state.primitive_specs()
    registered = {tool.name for tool in toolkit.list_tools()}
    assert [spec["name"] for spec in specs] == [
        name for name in state.dashboard_spec["primitives"] if name in registered
    ]
    motion_names = {"move_to", "move_pose", "move_delta"}
    assert motion_names <= {spec["name"] for spec in specs}

    result = subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            """
import fs from "node:fs";
const source = fs.readFileSync(process.argv[1], "utf8");
const { analyzePrimitiveSchema, readPrimitiveArguments } = await import(
  "data:text/javascript;base64," + Buffer.from(source).toString("base64")
);
const specs = JSON.parse(fs.readFileSync(0, "utf8"));
const results = specs.map(spec => {
  const analysis = analyzePrimitiveSchema(spec);
  if (!analysis.supported) return { name: spec.name, ...analysis };
  const field = analysis.fields.find(field => field.name === "gripper");
  const inputs = field?.type === "number-or-string"
    ? ["-1", "0", "0.25", "1", "hold", "", "open"].map(value => {
        const input = { value, focus() {} };
        const wrapper = {
          dataset: { field: "gripper" },
          classList: { remove() {}, add() {} },
          querySelectorAll: () => [input],
        };
        const form = { querySelectorAll: () => [wrapper] };
        return readPrimitiveArguments(form, [field], {
          fieldRequired: name => `${name} is required`,
          invalidField: name => `${name} is invalid`,
        });
      })
    : [];
  return { name: spec.name, ...analysis, inputs };
});
console.log(JSON.stringify(results));
""",
            str(CONTROLS),
        ],
        input=json.dumps(specs),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    analyses = {item["name"]: item for item in json.loads(result.stdout)}
    assert {
        name: item["reason"] for name, item in analyses.items() if not item["supported"]
    } == {}

    for spec in specs:
        name = spec["name"]
        if name not in motion_names:
            continue
        inputs = analyses[name]["inputs"]
        assert inputs == [
            {"gripper": -1},
            {"gripper": 0},
            {"gripper": 0.25},
            {"gripper": 1},
            {"gripper": "hold"},
            {},
            {"gripper": "open"},
        ]
        arguments = {"xyz": [0, 0, 0]} if name == "move_to" else {}
        for value in inputs[:-1]:
            validate({**arguments, **value}, spec["input_schema"])
        with pytest.raises(PrimitiveArgumentError, match="gripper"):
            state.execute_primitive(name, {**arguments, **inputs[-1]})
