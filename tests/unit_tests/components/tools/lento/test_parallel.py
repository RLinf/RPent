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

"""Dual-arm planning, progress and public schema contracts."""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from components.tools.lento import (
    ParallelAdapter,
    PreparedMotion,
    inject_parallel_composition_schema,
    populate_cancelled_parallel_children,
    populate_parallel_children,
    run_parallel_group,
)
from rpent.tools.toolkit import ToolCancelled

GRIP = {"arm": "right", "primitive": "set_gripper", "gripper": 1}
MOVE = {"arm": "left", "primitive": "move_pose", "target": {"offset_xyz": [0, 0, 1]}}


def test_import_lento_without_planner_scipy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['scipy'] = None; import components.tools.lento.runtime",
        ],
        check=True,
    )


class Backend:
    def __init__(self):
        self.starts = []
        self.plans = []
        self.streams = []
        self.found = True
        self.path = [1, 2, 3]
        self.interrupt = None

    def snapshot(self):
        model = {"n": len(self.starts)}
        self.starts.append(model)
        return model

    def gripper(self, act, model):
        self.plans.append(model)
        return [1]

    def motion(self, act, xyz, model, arm):
        self.plans.append(model)
        np.testing.assert_array_equal(xyz, [0, 0, 0])
        return PreparedMotion(
            np.eye(4), {"tol": 0.01, "ori_tol": 0.05}, {"status": "planned"}, self.path
        )

    def apply(self, paths, progress):
        self.streams.append(paths)
        progress.update(
            requested_actions=3,
            executed_actions=1,
            attempted_actions=1,
            pending_step=None,
            episode_status={},
        )
        if self.interrupt:
            if self.interrupt != "clean":
                progress.update(pending_step=1, attempted_actions=2)
            raise (
                self.interrupt
                if isinstance(self.interrupt, Exception)
                else ToolCancelled("stop")
            )
        progress.update(executed_actions=3, attempted_actions=3)

    def run(self, actions):
        def parse(raw):
            if "target" in raw:
                raw["target"] = SimpleNamespace(**raw["target"])
            return SimpleNamespace(**raw)

        adapter = ParallelAdapter(
            parse,
            self.snapshot,
            lambda t: {"found": self.found, "world_xyz": [0, 0, -1]},
            self.gripper,
            self.motion,
            self.apply,
            lambda req, done, status: {
                "stop_reason": "completed",
                "executed_steps": done,
            },
            lambda: None,
        )
        return run_parallel_group(actions, adapter, source_observation_id="start")


@pytest.mark.parametrize(
    "actions",
    [
        [GRIP],
        [GRIP, GRIP],
        [GRIP, {"primitive": "move_delta"}],
        [GRIP, {"arm": "left", "primitive": "parallel"}],
        [GRIP, MOVE, GRIP],
    ],
)
def test_reject_before_snapshot(actions):
    backend = Backend()
    result = backend.run(actions)
    assert result.argument_error
    assert not result.motion_attempted and not backend.starts


def test_preparation_failure_never_steps():
    backend = Backend()
    backend.path = []
    for found, status in [(False, "localization_failed"), (True, "planning_failed")]:
        backend.found = found
        result = backend.run([GRIP, MOVE]).group_result
        assert result["stop_reason"] == "preparation_failed"
        assert result["observation_id"] == "start"
        assert [c["status"] for c in result["children"]] == ["not_executed", status]
        assert not backend.streams


@pytest.mark.parametrize("distance,success", [(0, True), (0.02, False)])
def test_shared_start_hold_and_pose_check(distance, success):
    backend = Backend()
    out = backend.run([GRIP, MOVE])
    assert backend.plans[0] is backend.plans[1] is backend.starts[0]
    assert len(backend.starts) == len(backend.streams) == 1
    assert (
        out.motion_attempted and out.group_result["execution"]["executed_actions"] == 3
    )
    result = out.group_result
    left = {
        "eef_position_world_m": [distance, 0, 0],
        "eef_quaternion_xyzw": [0, 0, 0, 1],
    }
    result.update(observation_id="after", robot={"arms": {"left": left, "right": {}}})
    populate_parallel_children(out.context, result)
    grip, move = result["children"]
    assert [grip["act"], move["act"]] == [GRIP, MOVE]
    assert grip["held_steps"] == 2 and grip["executed_steps"] == 1
    assert move["observation_id"] == "after" and move["reached"] is success
    assert (result["status"] == "completed") is success


@pytest.mark.parametrize("interrupt", ["clean", "pending", ValueError("bad reply")])
def test_cancellation_and_unknown_step_override(interrupt):
    backend = Backend()
    backend.interrupt = interrupt
    out = backend.run([GRIP, MOVE])
    result = out.group_result
    pending = interrupt != "clean"
    assert out.has_pending_step is pending
    assert out.group_result["execution"]["executed_actions"] == 1
    if out.cancelled_exc:
        populate_cancelled_parallel_children(
            out.context,
            result,
            cancel_obs_id="obs",
            robot_arms={},
            has_pending_step=pending,
        )
    else:
        assert isinstance(interrupt, ValueError)
    assert result["stop_reason"] == (
        "execution_state_unknown" if pending else "cancelled"
    )
    assert [c["status"] for c in result["children"]] == (
        ["infrastructure_error"] * 2 if pending else ["completed", "interrupted"]
    )


def test_schema_retains_optional_arm_for_single_moves():
    method = {"properties": {"arm": {"default": None}}, "required": []}
    methods = dict.fromkeys(["set_gripper", "move_pose", "move_delta"], method)
    contract = json.loads(
        inject_parallel_composition_schema(
            json.dumps({"methods": methods, "returns": {}})
        )
    )
    assert contract["methods"] == methods
    actions = contract["composition"]["parallel"]["properties"]["actions"]
    assert actions["minItems"] == actions["maxItems"] == 2
    choices = actions["items"]["oneOf"]
    assert choices[1]["properties"]["primitive"]["enum"] == ["move_pose"]
    assert all(c["required"] == ["primitive", "arm"] for c in choices)
    assert "TWO ACT" in contract["returns"]["parallel"]
