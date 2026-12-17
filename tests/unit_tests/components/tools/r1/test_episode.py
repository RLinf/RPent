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

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from components.tools.r1.geometry import (
    Coordinates,
    encode_png,
    mounting_calibration,
    pose_matrix,
)
from components.tools.r1.perception import CameraCapture, RecordedPerception
from components.tools.r1.toolkit import (
    R1Toolkit,
    bind_episode,
    episode_tools,
    openai_tool_schemas,
)
from rpent.r1.scene import SceneCache
from rpent.tools import ToolResult
from rpent.utils.projection import world_from_depth


def test_dual_arm_frame_uses_the_midpoint_and_scalar_first_rotations():
    calibration = mounting_calibration(
        [1.0, 2.0, 1.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.8]
    )
    np.testing.assert_array_equal(calibration["base_xyz"], [1, 1, 1])
    np.testing.assert_array_equal(calibration["base_rotation"], np.eye(3))
    np.testing.assert_array_equal(
        pose_matrix([0, 0, 0, 0, 0, 0, 1]), np.diag([-1, -1, 1, 1])
    )
    with pytest.raises(ValueError, match="mounting"):
        mounting_calibration([1, 2, 0], [1, 2, 1], [0, 0, 0])
    with pytest.raises(ValueError, match="unit"):
        pose_matrix([0] * 7)


class Arm(RecordedPerception):
    cameras = ("agentview", "wrist")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.coordinates = Coordinates(
            origin=np.zeros(3), rotation=np.eye(3), table_height_m=0.0
        )
        self.xyz = [0.1, 0.0, 0.2]
        self.calls = []
        self.captures = []
        self.state_reads = 0
        self.success = False
        self.gripper_status = "blocked"

    def native_success(self):
        return self.success

    def robot_state(self):
        self.state_reads += 1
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


def _make_kit(**kwargs):
    return R1Toolkit(
        primitives=Arm,
        instructions="Measured grasp TCP.",
        runtime_kwargs={
            "env": SimpleNamespace(get_task_language=lambda: "lift"),
            "sam3_client": Mock(),
            "max_episode_steps": 3,
        },
        image_size=16,
        max_actions_per_call=2,
        **kwargs,
    )


@pytest.fixture
def kit():
    episode = _make_kit()
    try:
        yield episode
    finally:
        episode.close()


def test_missing_robot_state_is_a_simulator_failure(monkeypatch):
    monkeypatch.setattr(Arm, "robot_state", Mock(side_effect=KeyError("tools")))
    with pytest.raises(RuntimeError, match="tools"):
        _make_kit()


def test_bind_episode_drops_only_uncertain_scenes(tmp_path):
    instructions = tmp_path / "instructions.md"
    instructions.write_text("Pick up the cup.")
    cache = SceneCache()
    create = Mock(side_effect=Mock)
    for uncertain in (False, True):
        with (
            cache.use("same task", create) as env,
            bind_episode(
                Arm,
                env,
                instructions,
                init_state_id=1,
                max_episode_steps=3,
                cache=cache,
            ) as episode,
        ):
            if uncertain:
                episode._primitives.move_to = Mock(side_effect=TimeoutError("lost"))
                result = episode.execute_tool("execute_actions", {"actions": [MOVE]})
                assert result.execution_uncertain
        assert env.close.call_count == int(uncertain)
    create.assert_called_once_with()
    with cache.use("same task", create) as fresh:
        assert fresh is not env
    cache.close()


@pytest.mark.parametrize("camera", ["wrist", "all"])
def test_camera_disconnect_discards_the_session(kit, camera):
    from contextlib import nullcontext

    from fastapi import HTTPException

    from rpent.r1.server import EpisodeService, ExecuteRequest, OpenRequest

    service = EpisodeService(
        "test", lambda *a, **kw: nullcontext(kit), timeout_s=30, options={}
    )
    try:
        service.open(OpenRequest(task={}), False, "session")
        arm = kit._primitives
        kit.execute_tool("execute_actions", {"actions": [GRIP], "observe": "none"})
        arm.capture = Mock(side_effect=RuntimeError("lost camera"))
        assert kit.execute_tool("view_env", {"camera": "absent"}).is_error
        assert kit.infrastructure_error is None
        req = ExecuteRequest(name="view_env", arguments={"camera": camera})
        with pytest.raises(HTTPException) as error:
            service.execute("session", req, False)
        assert error.value.status_code == 503
        assert not kit.infrastructure_error["execution_uncertain"]
        assert service.health()["active_sessions"] == 0
    finally:
        service.close()


def test_session_saves_dashboard_views_and_keeps_masks_in_memory(tmp_path, monkeypatch):
    from components.models.sam3.client import Sam3Result

    def save_video(path, frames, **kwargs):
        assert len(frames) == 3
        path.write_bytes(b"video")

    monkeypatch.setattr("rpent.session.base.imageio.mimwrite", save_video)
    kit = _make_kit(record_artifacts=True, output_dir=tmp_path)
    try:
        kit._primitives._sam3.segment.return_value = Sam3Result(
            found=True, score=0.9, mask=np.ones((16, 16), dtype=bool)
        )
        obj = kit.execute_tool("segment", {"prompt": "cube", "camera": "wrist"})
        kit.execute_tool("execute_actions", {"actions": [MOVE, GRIP]})
        assert kit._primitives._steps[0].cameras["wrist"].raw_rgb is None
        old = kit.execute_tool("back_project", {"mask_id": obj.data["mask_id"]})
        assert old.data["world_xyz"] == [100, 100, 100]
        for step in (0, 1, 2):
            assert kit.state.get(step).artifacts == {"agentview.png", "wrist.png"}
    finally:
        kit.close()
    assert (tmp_path / "episode.mp4").is_file()
    assert not (tmp_path / "rollout.json").exists()


def test_segmentation_failure_keeps_service_error(kit):
    kit._primitives._sam3.segment.side_effect = TimeoutError("SAM3 timeout")
    result = kit.execute_tool("segment", {"prompt": "cube", "camera": "wrist"})
    assert result.is_error
    assert kit.sam3_service_errors == [
        {
            "step": 0,
            "camera": "wrist",
            "error": {"type": "TimeoutError", "message": "SAM3 timeout"},
        }
    ]


def test_invalid_query_keeps_the_opening_coordinate_convention(kit):
    assert kit.initial_observation().data["position_unit"] == "cm"
    result = kit.execute_tool("back_project", {"step": 0, "pixel": [100, 100]})
    assert result.is_error
    assert "position_unit" not in result.data
    assert "coordinates" not in result.data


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
    assert "set_gripper with opening 0..1" in kit.argument_hints["execute_actions"]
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
    arm = kit._primitives
    arm.private_state_fields = ("finger_gap_m",)
    arm.latest_snapshot.state["finger_gap_m"] = 0.03
    reads = arm.state_reads
    result = kit.execute_tool("execute_actions", args)
    assert result.execution_uncertain
    assert "finger_gap_cm" not in result.data["final_state"]
    assert arm.state_reads == reads
    assert kit.completion_result() == {
        "status": "error",
        "reason": "infrastructure_error",
    }
    assert kit.execute_tool("execute_actions", args).is_error
    assert len(kit._primitives.calls) == 1


@pytest.mark.parametrize("success", [True, False])
def test_final_verdict_preserves_the_step_receipt(kit, success):
    arm = kit._primitives
    arm._max_episode_steps = 1

    def grade():
        arm.success = success
        return ToolResult(data={"verdict": "success" if success else "failure"})

    arm.finish_now = grade
    step = kit.execute_tool("execute_actions", {"actions": [MOVE]})
    assert kit.truncated and not kit.solved()
    kit.finalize_episode()
    assert kit.solved() is success
    assert kit.truncated is (not success)
    assert kit.completion_result()["truncated"] is (not success)
    assert step.data["final_state"]["truncated"] and arm.latest_snapshot.truncated
    assert arm.env_steps == 1


@pytest.mark.parametrize(("native", "steps"), [(True, 1), (False, 3), (False, 0)])
def test_stop_even_mid_batch(kit, native, steps, monkeypatch):
    arm = kit._primitives

    def move(**kw):
        arm.calls.append(kw)
        arm.success = native
        arm.env_steps = steps
        if not steps:
            # A native limit can stop execution before the first waypoint.
            arm._max_episode_steps = 0
        return ToolResult(data={"status": "reached"})

    monkeypatch.setattr(arm, "move_to", move)
    res = kit.execute_tool("execute_actions", {"actions": [MOVE, GRIP]})
    assert res.data["executed_count"] == 1
    assert res.data["stop_reason"] == ("terminated" if native else "truncated")
    assert res.data["final_state"]["truncated"] == (not native)
    assert arm.latest_step == int(steps > 0)
    assert kit.completion_result() == {
        "status": "completed",
        "success": native,
        "truncated": not native,
    }
    assert kit.solved() == native
    assert len(arm.calls) == 1


def test_agent_sees_overlay_but_segmentation_uses_unmodified_pixels(kit, monkeypatch):
    arm = kit._primitives
    monkeypatch.setattr(arm, "annotate", lambda image, *_: image + 1)
    arm._sam3.segment.return_value = SimpleNamespace(found=False)
    view = kit.initial_observation()
    kit.execute_tool("segment", {"prompt": "cube", "camera": "wrist"})
    raw = np.zeros((16, 16, 3), dtype=np.uint8)
    assert view.images[1] == encode_png(raw + 1)
    assert arm._sam3.segment.call_args.args[0] == encode_png(raw)


def test_mask_keeps_original_pixels_across_later_observations(kit):
    from components.models.sam3.client import Sam3Result

    arm = kit._primitives
    shape = (13, 17)
    mask = np.zeros(shape, dtype=bool)
    mask[-3:, -5:] = True
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    world = np.zeros_like(rgb, dtype=float)
    world[mask] = [0.1, 0.2, 0.3]
    arm.capture = Mock(return_value=(rgb, world, {}))
    arm._sam3.segment.return_value = Sam3Result(found=True, mask=mask)
    obj = arm.segment(prompt="cube")
    mid = obj.data["mask_id"]
    # The segmenter may reuse its output buffer for the next query.
    mask.fill(False)
    arm.record_observation()
    arm.record_observation()
    assert arm.back_project(mask_id=mid).data["world_xyz"] == [0.1, 0.2, 0.3]
    assert arm._masks[mid][2].nbytes == (mask.size + 7) // 8
    assert arm.capture.call_count == 1


def test_history_without_segmenter_keeps_depth_without_encoding_rgb(monkeypatch):
    arm = Arm(env=None, check_cancelled=lambda: None)
    arm.record_observation()
    arm._capture_at("wrist", 0)
    encode = Mock(side_effect=AssertionError("unused RGB"))
    monkeypatch.setattr("components.tools.r1.perception.encode_png", encode)
    arm.record_observation()
    arm.record_observation()
    assert arm.back_project(camera="wrist", step=0, pixel=[1, 1]).data["world_xyz"] == [
        1.0,
        1.0,
        1.0,
    ]
    cap = arm._steps[0].cameras["wrist"]
    assert cap.raw_rgb is None and cap.annotated_rgb is None
    encode.assert_not_called()


@pytest.mark.parametrize(
    "box", [None, [0, 1, np.nan, 2], [25, 19, 31, 26], [3, 2, 3, 5]]
)
def test_segment_uses_recorded_image_and_measures_returned_mask(kit, box):
    from components.models.sam3.client import Sam3Result

    sam = kit._primitives._sam3
    sam.segment.return_value = Sam3Result(
        found=True, score=0.9, mask=np.ones((16, 16), dtype=bool), box=box
    )
    opening = kit.initial_observation()
    obj = kit.execute_tool("segment", {"prompt": "cube", "camera": "wrist"})
    assert not obj.is_error
    assert obj.data["box"] == [0, 0, 16, 16]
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


@pytest.mark.parametrize("limit", [1, 3])
def test_no_sam_client_means_no_segmentation_tool(limit):
    kit = R1Toolkit(
        primitives=Arm,
        instructions="Measure with {{measurement_tools}}.",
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
        system, _ = kit.render_prompts(max_parallel_read_calls=limit)
        assert "Measure with back_project." in system
        for text in (system, str(kit.tool_schemas())):
            assert "segment" not in text and "mask_id" not in text
        assert kit.execute_tool("segment", {"prompt": "cube"}).is_error
        assert kit.execute_tool("back_project", {"mask_id": "missing"}).is_error
        pixel = kit.execute_tool("back_project", {"pixel": [0, 0], "step": 0})
        assert pixel.data["world_xyz"] == [100, 100, 100]
    finally:
        kit.close()


def test_planner_uses_one_live_episode_and_records_native_verdict(kit, tmp_path):
    import argparse
    import json
    from contextlib import contextmanager

    from components.tools.r1.robot import episode_spec, get_toolkit
    from rpent.tools.base import finish_payload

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
    assert not config.use_memory
    assert spec.prepare_memory is not None
    spec.prepare_memory(args, config)
    assert "finish" not in {t.name for t in kit.list_tools()}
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
        finish = {"status": "success", "summary": "lifted"}
        assert toolset.execute_tool("finish", finish).is_error
        kit._primitives.success = True
        result = toolset.execute_tool("finish", finish)
        assert finish_payload("finish", result.data)["status"] == "success"
        path = spec.finalize_run(
            SimpleNamespace(
                output_dir=tmp_path,
                robot_name=spec.name,
                task_desc=config.task_desc,
                environment_success=toolset.solved(),
                environment_metrics={},
                finish_result=result.data,
                agent_error=None,
            )
        )
        assert json.loads(path.read_text())["environment_success"] is True

        kit._primitives.infrastructure_error = {"message": "disconnected"}
        assert toolset.execute_tool("view_env", {}).execution_uncertain
        assert toolset.execute_tool("finish", finish).is_error
        failure = toolset.execute_tool(
            "finish", {"status": "failure", "summary": "lost"}
        )
        assert finish_payload("finish", failure.data)["status"] == "failure"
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
    half = Sam3Result(found=True, score=0.8, mask=np.indices((16, 16))[1] < 8)
    sam.segment_texts.return_value = [half, hit]
    sam.segment.return_value = hit
    opening = kit.initial_observation()
    calls = [
        ("segment", {"prompt": "cup", "camera": "wrist"}),
        ("segment", {"prompt": "table"}),
        ("segment", {"prompt": "plate", "camera": "wrist"}),
    ]
    results = kit.execute_readonly_batch(calls)
    assert validate.call_count == len(calls)
    assert [r.data["box"] for r in results] == [
        [0, 0, 16, 8],
        [0, 0, 16, 16],
        [0, 0, 16, 16],
    ]
    assert [obj.data["mask_id"].rsplit("_", 1)[1] for obj in results] == ["1", "2", "3"]
    sam.segment_texts.assert_called_once_with(
        opening.images[1], ["cup", "plate"], min_score=0.2
    )
    sam.segment.assert_called_once()
    kit.execute_tool(*calls[0])
    assert sam.segment.call_count == 2
    invalid = kit.execute_readonly_batch(
        [
            calls[0],
            ("segment", {"prompt": "cup", "point": [1, 1]}),
        ]
    )
    assert all(result.is_error for result in invalid)
    assert sam.segment.call_count == 2


def test_repeated_prompt_uses_one_grouped_query_and_distinct_mask_ids(kit):
    from components.models.sam3.client import Sam3Result

    sam = kit._primitives._sam3
    hit = Sam3Result(found=True, score=0.8, mask=np.ones((16, 16), dtype=bool))
    sam.segment_texts.return_value = [hit]
    sam.segment.return_value = hit
    first, second = kit.execute_readonly_batch([("segment", {"prompt": "cup"})] * 2)
    sam.segment.assert_not_called()
    assert sam.segment_texts.call_args.args[1] == ["cup"]
    assert first.data["mask_id"] != second.data["mask_id"]


def test_dense_and_sparse_projection_ignore_the_same_invalid_depths():
    depth = np.array([[0.0, -1.0, np.nan, np.inf, 2.0]])
    camera = CameraCapture(
        None,
        None,
        depth_m=depth,
        calibration={"intrinsic_K": np.eye(3), "extrinsic_cam2world": np.eye(4)},
    )
    dense = world_from_depth(depth, camera.calibration, dtype=np.float32)[0]
    sparse = np.stack([camera.sample_pixel(0, i) for i in range(5)])
    np.testing.assert_allclose(dense, sparse)
    assert np.isnan(dense[:4]).all()
    np.testing.assert_array_equal(dense[4], [8, 0, 2])


def test_actions_capture_only_views_requested_by_the_model(kit):
    kit.initial_observation()
    kit._primitives.captures.clear()
    kit.execute_tool("execute_actions", {"actions": [MOVE, GRIP]})
    assert kit._primitives.latest_step == 2
    assert not kit._primitives.captures
    kit.execute_tool("view_env", {"camera": "wrist"})
    assert kit._primitives.captures == [("wrist", 2)]


def test_all_views_reuse_the_frame_already_shown_after_an_action(kit, monkeypatch):
    arm = kit._primitives
    calls = Counter()
    capture = arm.capture

    def render(camera):
        calls[camera] += 1
        rgb, world, calibration = capture(camera)
        rgb[..., 0] = calls[camera]
        return rgb, world, calibration

    monkeypatch.setattr(arm, "capture", render)
    first = kit.execute_tool("execute_actions", {"actions": [MOVE], "observe": "wrist"})
    both = kit.execute_tool("view_env", {"camera": "all"})
    assert both.images[1] == first.images[0]
    assert calls == {"wrist": 1, "agentview": 1}


def test_historical_capture_keeps_annotations_at_display_size():
    rgb = np.zeros((16, 32, 3), dtype=np.uint8)
    annotated = rgb.copy()
    annotated[:, :8, 1] = 255
    frame = CameraCapture(rgb, annotated)
    original = frame.raw_png()
    displayed = frame.annotated_png((8, 16))
    assert displayed != CameraCapture(rgb, rgb).annotated_png((8, 16))
    frame.release_uncompressed_rgb()
    assert frame.raw_png() == original
    assert frame.annotated_png((8, 16)) == displayed


def test_only_the_newly_expired_frames_are_compacted(kit, monkeypatch):
    expired = []
    release = CameraCapture.release_uncompressed_rgb

    def track(frame, **kwargs):
        expired.append(frame)
        release(frame, **kwargs)

    monkeypatch.setattr(CameraCapture, "release_uncompressed_rgb", track)
    arm = kit._primitives
    for _ in range(6):
        arm.view_env()
        arm.record_observation()
    # Seven steps, two cameras on the five steps that left the live window.
    assert len(expired) == len(set(map(id, expired))) == 10
    assert all(
        frame.raw_rgb is None and frame.annotated_rgb is None for frame in expired
    )


def test_tool_constraints_are_local_to_the_episode(kit):
    original = kit.tool_schemas()
    other = Arm(env=SimpleNamespace(), sam3_client=None, check_cancelled=lambda: None)
    other.cameras = ("top",)
    tools = {tool.name: tool for tool in episode_tools(None, other, 1)}
    assert "segment" not in tools
    batch = tools["execute_actions"]
    assert batch.input_schema["properties"]["observe"]["enum"] == ["none", "all", "top"]
    assert batch.input_schema["properties"]["actions"]["maxItems"] == 1
    other.cameras = ()
    (actions,) = episode_tools(None, other, 1)
    assert actions.input_schema["properties"]["observe"]["enum"] == ["none", "all"]
    with pytest.raises(ValueError):
        batch.args_schema.model_validate({"actions": [GRIP, MOVE]}, strict=True)
    assert kit.tool_schemas() == original
    assert not kit.execute_tool(
        "execute_actions", {"actions": [GRIP, MOVE], "observe": "wrist"}
    ).is_error


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("segment", {"prompt": "  "}),
        ("segment", {"point": [2, 3]}),
        ("segment", {"prompt": "bowl", "point": [2, 3], "step": 0}),
        ("back_project", {"pixel": [-1, 0], "step": 0}),
        ("back_project", {"pixel": [1, 2], "step": 0, "z_range_cm": [0, 100]}),
        ("back_project", {"box": [0, 0, 2, 3], "step": 0, "mask_id": "m_1"}),
        ("back_project", {"mask_id": "m_1", "z_range_m": [0, 1]}),
    ],
)
def test_measurement_schema_matches_runtime_rejections(kit, name, args):
    tool = next(t for t in kit.list_tools() if t.name == name)
    assert not Draft202012Validator(tool.input_schema).is_valid(args)
    assert kit.execute_tool(name, args).is_error
    assert not kit._primitives.captures
    kit._primitives._sam3.segment.assert_not_called()


def test_coincident_points_have_no_surface_heading():
    from components.tools.r1.geometry import surface_geometry

    points = np.tile(np.array([0.14, 0.35, 0.5], dtype=np.float32), (64, 1))
    assert surface_geometry(points)["axis_yaw"] is None


def test_native_lengths_and_nullable_velocities_are_not_rescaled():
    from components.tools.r1.units import CENTIMETERS

    feedback = {"error_m": 0.02, "commanded_local_velocity": None}
    assert CENTIMETERS.payload(feedback, to_model=False) == feedback
    assert CENTIMETERS.payload({"error_cm": 2}, to_model=False) == {"error_m": 0.02}


def test_measurement_converts_centimetres_once(kit):
    result = kit.execute_tool(
        "back_project", {"step": 0, "box": [0, 0, 8, 8], "z_range_cm": [90, 110]}
    )
    assert result.data["world_xyz"] == [100, 100, 100]


def test_action_state_and_history_share_one_measurement(kit):
    arm = kit._primitives
    kit.initial_observation()
    assert arm.state_reads == 1
    result = kit.execute_tool("execute_actions", {"actions": [MOVE, GRIP]})
    assert arm.state_reads == 3
    assert arm.latest_snapshot.state["pose"]["xyz"] == [0.2, 0, 0.3]
    assert result.data["final_state"]["pose"]["xyz"] == MOVE["xyz"]


def test_final_state_is_refreshed_after_settling(kit, monkeypatch):
    arm = kit._primitives

    def settle():
        arm.xyz = [0.3, 0.1, 0.2]
        arm.success = True

    monkeypatch.setattr(arm, "after_action_batch", settle)
    result = kit.execute_tool("execute_actions", {"actions": [MOVE], "observe": "all"})
    assert result.data["final_state"]["pose"]["xyz"] == [30, 10, 20]
    assert arm.latest_snapshot.state["pose"]["xyz"] == arm.xyz
    assert arm.latest_snapshot.terminated
    assert result.data["stop_reason"] == "terminated"
    assert not result.images


def test_stage3_annotations_use_the_original_camera(kit, monkeypatch):
    arm = kit._primitives
    arm.sim2real_seed = 12
    calibration = {"extrinsic_cam2world": np.eye(4)}
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    annotate = Mock(return_value=image)
    monkeypatch.setattr(arm, "annotate", annotate)
    frame = arm._build_capture("wrist", image, np.ones((2, 2)), calibration, {})
    assert annotate.call_args.args[1] is calibration
    assert frame.calibration is not calibration


def test_stage3_preserves_rgb_and_camera_bias_across_steps(kit):
    changed = _make_kit(sim2real_seed=3915118990)
    try:
        assert changed.initial_observation().images == kit.initial_observation().images
        offsets = []
        for step in (0, 1):
            if step:
                changed.execute_tool("execute_actions", {"actions": [MOVE]})
            capture = changed._primitives._capture_at("agentview", step)
            offsets.append(capture.sample_pixel(0, 0) - (step + 1))
        np.testing.assert_allclose(offsets[0], offsets[1], atol=2e-7)
        assert 0.008 <= np.linalg.norm(offsets[0][:2]) <= 0.020
    finally:
        changed.close()


@pytest.mark.parametrize("key", ["extrinsic_cam2world", "camera_to_world"])
def test_stage3_masks_near_wrist_depth_and_preserves_source_frames(key):
    from rpent.r1.sim2real import perturb_geometry

    matrix = np.eye(4)
    calibration = {key: matrix}
    depth = np.array([[0.11, 0.12, 0.16]], dtype=np.float32)
    masked, moved = perturb_geometry(5, "wrist", ("wrist",), depth, calibration)
    assert np.isnan(masked[0, 0])
    np.testing.assert_array_equal(masked[0, 1:], depth[0, 1:])
    assert np.isfinite(depth).all()
    np.testing.assert_array_equal(calibration[key], np.eye(4))
    offset = np.array(moved[key])[:3, 3]
    assert 0.002 <= np.linalg.norm(offset[:2]) <= 0.008
    world = np.zeros((1, 3, 3), dtype=np.float32)
    world[..., 2] = depth if key == "extrinsic_cam2world" else -depth
    points, _ = perturb_geometry(5, "wrist", ("wrist",), world, calibration)
    assert np.isnan(points[0, 0]).all()
    np.testing.assert_allclose(points[0, 1:], world[0, 1:] + offset, atol=1e-7)
    assert np.isfinite(world).all()
    behind, _ = perturb_geometry(5, "wrist", ("wrist",), -world, calibration)
    assert np.isnan(behind).all()


@pytest.mark.parametrize("moves", [True, False])
def test_settled_views_match_state_and_preserve_opening(kit, monkeypatch, moves):
    arm = kit._primitives
    kit.initial_observation()
    if not moves:
        noop = ToolResult(data={"status": "reached", "env_steps": 0})
        monkeypatch.setattr(arm, "move_to", Mock(return_value=noop))

    def settle():
        arm.collect_views("all")
        arm.env_steps += 1
        arm.xyz = [0.3, 0.1, 0.2]

    monkeypatch.setattr(arm, "after_action_batch", settle)
    result = kit.execute_tool("execute_actions", {"actions": [MOVE], "observe": "all"})
    ticks = 2 if moves else 1
    assert result.data["final_state"]["env_steps"] == ticks
    assert arm.latest_snapshot.state["env_steps"] == ticks
    assert arm.latest_step == 1
    for step, z in [(0, 100), (1, (ticks + 1) * 100)]:
        projected = kit.execute_tool("back_project", {"pixel": [0, 0], "step": step})
        assert projected.data["world_xyz"][2] == z


def test_unknown_native_outcome_stops_batch_without_reading_state(kit, monkeypatch):
    arm = kit._primitives
    move = Mock(
        return_value=ToolResult(data={"status": "reached"}, execution_uncertain=True)
    )
    monkeypatch.setattr(arm, "move_to", move)
    result = kit.execute_tool(
        "execute_actions", {"actions": [MOVE, GRIP], "observe": "all"}
    )
    move.assert_called_once()
    assert result.execution_uncertain and kit.infrastructure_error
    assert not arm.calls and not arm.captures and arm.state_reads == 1
    assert result.data["final_state"]["pose"]["xyz"] == [10, 0, 20]


@pytest.mark.parametrize(
    "native,requested,expected",
    [(False, 1024, (1200, 600)), (True, 256, (1200, 600)), (False, 512, (512, 256))],
)
def test_size_override_applies_to_subclass(monkeypatch, native, requested, expected):
    monkeypatch.setattr(Arm, "display_size", 128)
    kit = R1Toolkit(
        primitives=Arm,
        instructions="lift",
        runtime_kwargs={"env": SimpleNamespace(get_task_language=lambda: "lift")},
        image_size=requested,
        native_image_size=native,
    )
    try:
        assert kit._primitives._display_shape((1200, 600)) == expected
    finally:
        kit.close()


def test_rgb_only_cameras_do_not_offer_back_projection(monkeypatch):
    monkeypatch.setattr(Arm, "has_depth", False)
    kit = _make_kit()
    try:
        system, _ = kit.render_prompts(max_parallel_read_calls=2)
        assert "text-only segment(prompt=...) may query any camera" in system
        assert "back_project" not in system and "mask_id" not in system
        assert {tool.name for tool in kit.list_tools()} == {
            "segment",
            "view_env",
            "execute_actions",
        }
    finally:
        kit.close()
