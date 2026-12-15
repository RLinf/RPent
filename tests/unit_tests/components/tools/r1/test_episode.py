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

"""Tool contract and episode invariants independent of any simulator backend."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from components.tools.r1.geometry import Coordinates
from components.tools.r1.perception import CameraCapture, RecordedPerception
from components.tools.r1.toolkit import R1Toolkit, openai_tool_schemas
from rpent.tools import ToolResult


class Arm(RecordedPerception):
    cameras = ("agentview", "wrist")
    defer_unrecorded_capture = True

    def __init__(self, **kwargs):
        self._init_perception(**kwargs)
        self.coordinates = Coordinates(
            origin=np.zeros(3), rotation=np.eye(3), table_height_m=0.0
        )
        self.xyz = [0.1, 0.0, 0.2]
        self.calls = []
        self.captures = []
        self.success = False
        self.gripper_status = "blocked"

    def native_success(self):
        return self.success

    def robot_state(self):
        return {
            "pose": {"xyz": self.xyz, "orientation_rpy": [3.14, 0.0, 0.0]},
            "opening": 0.4,
            "env_steps": self.env_steps,
        }

    def capture(self, camera):
        self.captures.append((camera, self.env_steps))
        rgb = np.full((16, 16, 3), self.env_steps, dtype=np.uint8)
        world = np.full((16, 16, 3), self.env_steps + 1.0)
        return rgb, world, {"height": 16, "width": 16}

    def set_gripper(self, opening):
        self.calls.append(("set_gripper", opening))
        self.env_steps += 1
        return ToolResult(
            data={"status": "partial", "reason": self.gripper_status, "env_steps": 1}
        )

    def move_to(self, xyz=None, orientation_rpy=None):
        self.calls.append(("move_to", xyz))
        self.env_steps += 1
        if xyz:
            self.xyz = xyz
        return ToolResult(
            data={"status": "reached", "position_error_m": 0.003, "env_steps": 1}
        )


MOVE = {"action": "move_to", "xyz": [20, 0, 30]}
GRIP = {"action": "set_gripper", "opening": 0.2}


@pytest.fixture
def kit():
    episode = R1Toolkit(
        primitives=Arm,
        instructions="Measured grasp TCP.",
        runtime_kwargs={
            "env": SimpleNamespace(get_task_language=lambda: "lift"),
            "sam3_client": Mock(),
            "max_episode_steps": 3,
        },
        image_size=16,
        max_actions_per_call=2,
    )
    try:
        yield episode
    finally:
        episode.close()


def test_tools_and_images_match_advertised_units(kit, monkeypatch):
    def unexpected():
        pytest.fail("in-memory episodes do not use output directories")

    monkeypatch.setattr("rpent.utils.templates.get_output_dir", unexpected)
    tools = openai_tool_schemas(kit.list_tools())
    assert [t["function"]["name"] for t in tools] == [
        "view_env",
        "segment",
        "back_project",
        "execute_actions",
    ]
    for declaration in tools:
        Draft202012Validator.check_schema(declaration["function"]["parameters"])
    actions = tools[-1]["function"]["parameters"]["properties"]
    assert actions["actions"]["maxItems"] == 2
    assert actions["observe"]["enum"] == ["none", "all", "agentview", "wrist"]
    assert "1 to 2 ordered" in kit.render_prompts()[0]
    opening = kit.initial_observation()
    assert opening.data["position_unit"] == "cm"
    assert opening.data["state"]["pose"]["xyz"] == [10.0, 0.0, 20.0]
    assert kit.execute_tool("view_env", {}).images == opening.images
    assert kit._primitives.captures == [("agentview", 0), ("wrist", 0)]
    result = kit.execute_tool(
        "execute_actions", {"actions": [MOVE], "observe": "wrist"}
    )
    assert result.data["results"][0]["position_error_cm"] == 0.3
    assert result.data["final_state"]["pose"]["xyz"] == MOVE["xyz"]
    assert kit._primitives.calls == [("move_to", [0.2, 0, 0.3])]
    assert len(result.images) == 1
    assert result.images[0] != opening.images[1]
    assert kit._primitives.captures[-1] == ("wrist", 1)
    assert kit._primitives.latest_step == 1
    old = kit.execute_tool(
        "back_project", {"step": 0, "camera": "wrist", "pixel": [0, 0]}
    )
    assert old.data["world_xyz"] == [100, 100, 100]
    new = kit.execute_tool(
        "back_project", {"step": 1, "camera": "wrist", "pixel": [0, 0]}
    )
    assert new.data["world_xyz"] == [200, 200, 200]
    assert len(kit._primitives.captures) == 3


@pytest.mark.parametrize(
    "args",
    [
        {"actions": []},
        {"actions": [MOVE, MOVE, MOVE]},
        {"actions": [GRIP, {"action": "move_to"}]},
        {"actions": [MOVE, {"action": "set_gripper", "opening": -0.5}]},
        {"actions": [MOVE, {"action": "move_to", "xyz": [1, 2]}]},
        {"actions": [MOVE, {"action": "move_to", "xyz": [0, 1, float("nan")]}]},
        {"actions": [MOVE, {"action": "move_to", "xyz": [False, 0, 1]}]},
        {"actions": [MOVE], "observe": "unknown"},
        {"actions": [MOVE], "extra": True},
    ],
)
def test_invalid_batch_never_moves(kit, args):
    result = kit.execute_tool("execute_actions", args)
    assert result.is_error and not result.execution_uncertain
    assert not kit._primitives.calls
    assert kit._primitives.latest_step == 0


@pytest.mark.parametrize(
    "reason,expected",
    [("blocked", 2), ("opening_differs", 2), ("binary_gripper", 2), ("max_steps", 1)],
)
def test_contact_can_continue_but_timeout_stops(kit, reason, expected):
    kit._primitives.gripper_status = reason
    res = kit.execute_tool("execute_actions", {"actions": [GRIP, MOVE]})
    assert res.data["executed_count"] == expected
    assert len(kit._primitives.calls) == expected
    assert kit._primitives.latest_step == expected


def test_error_after_action_never_retries(kit, monkeypatch):
    def fail(**kw):
        kit._primitives.calls.append(kw)
        raise RuntimeError("lost device")

    monkeypatch.setattr(kit._primitives, "move_to", fail)
    args = {"actions": [MOVE, GRIP]}
    assert kit.execute_tool("execute_actions", args).execution_uncertain
    assert kit.completion_result() == {
        "status": "error",
        "reason": "infrastructure_error",
    }
    assert kit.execute_tool("execute_actions", args).is_error
    assert len(kit._primitives.calls) == 1


@pytest.mark.parametrize("native", [True, False])
def test_stop_even_mid_batch(kit, native, monkeypatch):
    arm = kit._primitives

    def move(**kw):
        arm.calls.append(kw)
        arm.success = native
        arm.env_steps = 1 if native else 3
        return ToolResult(data={"status": "reached"})

    monkeypatch.setattr(arm, "move_to", move)
    res = kit.execute_tool("execute_actions", {"actions": [MOVE, GRIP]})
    assert res.data["executed_count"] == 1
    assert res.data["stop_reason"] == ("terminated" if native else "truncated")
    assert kit.completion_result() == {
        "status": "completed",
        "success": native,
        "truncated": not native,
    }
    assert kit.solved() == native
    assert len(arm.calls) == 1


def test_segment_uses_recorded_image_and_measures_returned_mask(kit):
    from components.models.sam3.client import Sam3Result

    sam = kit._primitives._sam3
    sam.segment.return_value = Sam3Result(
        found=True, score=0.9, mask=np.ones((16, 16), dtype=bool)
    )
    opening = kit.initial_observation()
    obj = kit.execute_tool("segment", {"prompt": "cube", "camera": "wrist"})
    assert not obj.is_error
    assert sam.segment.call_args.args[0] == opening.images[1]
    assert obj.data["world_xyz"] == [100, 100, 100]
    kit.execute_tool("execute_actions", {"actions": [MOVE]})
    old = kit.execute_tool("back_project", {"mask_id": obj.data["mask_id"]})
    assert old.data["world_xyz"] == [100, 100, 100]
    assert len(kit._primitives.captures) == 2
    conflicting = kit.execute_tool(
        "back_project", {"mask_id": obj.data["mask_id"], "step": 1}
    )
    assert conflicting.is_error


def test_no_sam_client_means_no_segmentation_tool():
    kit = R1Toolkit(
        primitives=Arm,
        instructions="Measure the scene.",
        runtime_kwargs={
            "env": SimpleNamespace(get_task_language=lambda: "lift"),
            "sam3_client": None,
        },
    )
    try:
        assert [t.name for t in kit.list_tools()] == [
            "view_env",
            "back_project",
            "execute_actions",
        ]
        assert kit.execute_tool("segment", {"prompt": "cube"}).is_error
    finally:
        kit.close()


def test_planner_uses_one_live_episode_and_releases_after_failure(kit, tmp_path):
    import argparse
    from contextlib import contextmanager

    from components.tools.r1.robot import episode_spec, get_toolkit

    released = []

    @contextmanager
    def open_episode(task, **options):
        assert task == {"task_name": "PickCube-v1", "seed": 1}
        assert options["max_episode_steps"] == 150
        try:
            yield kit
        finally:
            kit.close()
            released.append(True)

    spec = episode_spec("maniskill", open_episode)
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        [
            "--r1-task",
            '{"task_name":"PickCube-v1","seed":1}',
            "--max-episode-steps",
            "150",
        ]
    )
    args.output_dir = tmp_path
    config = spec.parse_config(args)
    handles, runtime = spec.init_runtime(args, tmp_path, None, None)
    try:
        prompt = spec.prepare_prompt_vars(args, config, runtime)
        assert "lift" in spec.prompts.render("user", variables=prompt)
        assert "grasp" in spec.prompts.render("system", variables=prompt)
        toolset = get_toolkit(
            runtime_kwargs=runtime, config=config, dashboard_events=None
        )
        assert toolset is kit
        assert "view_initial" in spec.prompts.render("user", variables=prompt)
        assert (
            toolset.execute_tool("view_initial", {}).images
            == toolset.execute_tool("view_env", {}).images
        )
        toolset.close()
    finally:
        for handle in handles:
            handle.stop()
    assert released == [True]


def test_measurement_batch_preserves_call_order_and_frame_isolation(kit, monkeypatch):
    schema = next(t for t in kit.list_tools() if t.name == "segment").args_schema
    validate = Mock(wraps=schema.model_validate)
    monkeypatch.setattr(schema, "model_validate", validate)
    from components.models.sam3.client import Sam3Result

    sam = kit._primitives._sam3
    hit = Sam3Result(found=True, score=0.9, mask=np.ones((16, 16), dtype=bool))
    sam.segment_texts.return_value = [hit, hit]
    sam.segment.return_value = hit
    opening = kit.initial_observation()
    calls = [
        ("segment", {"prompt": "cup", "camera": "wrist"}),
        ("segment", {"prompt": "table"}),
        ("segment", {"prompt": "plate", "camera": "wrist"}),
    ]
    results = kit.execute_readonly_batch(calls)
    assert validate.call_count == len(calls)
    assert [obj.data["mask_id"].rsplit("_", 1)[1] for obj in results] == ["1", "2", "3"]
    sam.segment_texts.assert_called_once_with(
        opening.images[1], ["cup", "plate"], min_score=0.2
    )
    sam.segment.assert_called_once()
    kit.execute_tool(*calls[0])
    assert sam.segment.call_count == 2
    invalid = kit.execute_readonly_batch(
        [calls[0], ("segment", {"prompt": "cup", "point": [1, 1]})]
    )
    assert all(result.is_error for result in invalid)
    assert sam.segment.call_count == 2


def test_dense_and_sparse_projection_ignore_the_same_invalid_depths():
    depth = np.array([[0.0, -1.0, np.nan, np.inf, 2.0]])
    camera = CameraCapture(
        None,
        None,
        depth_m=depth,
        calibration={"intrinsic_K": np.eye(3), "extrinsic_cam2world": np.eye(4)},
    )
    dense = camera.materialize_world()[0]
    sparse = np.stack([camera.sample_pixel(0, i) for i in range(5)])
    np.testing.assert_allclose(dense, sparse)
    assert np.isnan(dense[:4]).all()
    np.testing.assert_array_equal(dense[4], [8, 0, 2])
