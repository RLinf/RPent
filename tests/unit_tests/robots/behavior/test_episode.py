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

import json
from unittest.mock import Mock

import numpy as np
import pytest

from components.models.openpi.client import Pi05VLAClient
from components.sim.behavior.env_server import BehaviorEnvFacade
from robots.behavior.env_client import BehaviorEnvClient
from robots.behavior.primitives import BehaviorPrimitives
from robots.behavior.robot_spec import finalize_run, get_robot_spec
from robots.behavior.toolkit import BehaviorToolkit
from robots.behavior.tools import _object_progress, view_env_state
from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager


@pytest.mark.parametrize(
    ("ended", "error", "expected"),
    [(False, "connection error", None), (True, None, False)],
)
def test_only_native_terminal_is_scored(tmp_path, ended, error, expected):
    context = Mock(
        output_dir=tmp_path,
        task_desc={},
        stats={},
        planner="api",
        model="test",
        environment_metrics={"truncated": ended},
        environment_success=False,
        agent_error=error,
    )
    result = json.loads(finalize_run(context).read_text())
    assert result["success"] is expected
    assert result["environment_result_available"] is ended
    assert result["agent_error_present"] is bool(error)


def test_toolkit_dispatches_vla_through_env_rpc_and_records_observation(
    tmp_path, monkeypatch
):
    """Use the registered tool with one action route and the shared step store."""
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path / "run")
    image = np.zeros((1, 2, 2, 3), np.uint8)
    obs = {
        "main_images": image,
        "wrist_images": np.stack([image, image], axis=1),
        "states": np.zeros((1, 61), np.float32),
        "task_descriptions": ["turn on the radio"],
    }
    initial = {
        "episode": {"episode_length": np.array([0]), "success_once": np.array([False])}
    }
    final = {
        "episode": {"episode_length": np.array([1]), "success_once": np.array([True])}
    }
    native = Mock()
    native.reset.return_value = {**obs, "main_depths": np.zeros((1, 2, 2))}, initial
    native.chunk_step.return_value = (
        [None, {**obs, "main_images": image + 1}],
        np.array([[0, 1]]),
        np.array([[False, False]]),
        np.array([[False, True]]),
        [{}, final],
    )
    facade = BehaviorEnvFacade([native], env_config=tmp_path)
    rpc = Mock()
    rpc.call.side_effect = lambda method, args=(), kwargs=None, **opts: (
        facade._dispatch(method, args, kwargs or {})
    )
    env = BehaviorEnvClient(rpc, expected_meta={"env_config": str(tmp_path)})
    model_rpc = Mock()
    model_rpc.call.return_value = np.arange(69, dtype=np.float32).reshape(1, 3, 23)
    model = Pi05VLAClient(model_rpc, embodiment="behavior")
    dashboard = Mock(spec=DashboardEventSink)
    toolkit = BehaviorToolkit(
        env=env,
        model=model,
        output_dir=tmp_path / "run",
        dashboard_events=dashboard,
        memory=MemoryManager(tmp_path / "memory"),
    )

    assert [declaration.name for declaration in toolkit.list_tools()] == [
        "finish",
        "vla_act",
        "move_to",
        "view_env_state",
    ]
    assert dashboard.emit.call_args.args[0].record.step_idx == 0
    objects = {"radio_0": {"category": "radio", "pose": [0, 0, 0, 0, 0, 0, 1]}}
    native.get_scene_state.return_value = obs, {"objects": objects, "scene_step": 0}
    previous = toolkit.state.latest_record()
    finish_args = {"status": "stuck", "summary": "Continuing - not ending run."}
    for status in ("stuck", "failure", "success"):
        refused = toolkit.execute_tool("finish", {**finish_args, "status": status})
        assert refused.is_error and not refused.data.get("_finish")
    assert toolkit.state.latest_record() == previous
    view = toolkit.execute_tool("view_env_state", {})
    assert not view.is_error and view.data["step"] == 0 and len(view.images) == 3
    assert not toolkit.execute_tool("view_env_state", {}).images
    assert toolkit.state.latest_record() == previous
    filtered = toolkit.execute_tool("view_env_state", {"category": "radio"})
    assert filtered.data["objects"] == objects and not filtered.images
    assert filtered.data["scene_step"] == filtered.data["recorded_image_step"] == 0
    assert list(env.scene_views) == [0]
    monkeypatch.setattr(
        "robots.behavior.primitives._solve_arm_ik", lambda *args: (None, 0.04)
    )
    for step in (1, 2):
        failed = toolkit.execute_tool("move_to", {"arm": "left", "xyz": [0.1, 0, 0]})
        assert failed.data["error"]["code"] == "ik_failed" and not failed.images
        assert not failed.execution_uncertain
        receipt = toolkit.state.get(step).result
        assert json.loads(failed.to_text())["error"] == receipt["error"]
        assert receipt["error"]["ik_position_error_m"] == 0.04
        assert receipt["error"]["requested_offset_m"] == pytest.approx(0.1)
        assert receipt["requested_actions"] == receipt["executed_actions"] == 0
        assert receipt["observation_step"] == 0
    assert toolkit.execute_tool("view_env_state", {"step": 2}).images == view.images
    native.chunk_step.assert_not_called()
    result = toolkit.execute_tool("vla_act", {})
    assert not result.is_error and result.data["episode_length"] == 1
    assert result.data["requested_actions"] == 3
    assert result.data["executed_actions"] == 2
    assert result.data["truncated"] and not result.data["terminated"]
    assert len(result.images) == 3 and toolkit.solved()
    assert toolkit.execute_tool(
        "finish", {"status": "success", "summary": "Done."}
    ).data["_finish"]
    wire = model_rpc.call.call_args.kwargs["args"][0]
    assert set(wire) == set(obs)
    for key in obs:
        np.testing.assert_array_equal(wire[key], obs[key])
    np.testing.assert_array_equal(
        native.chunk_step.call_args.args[0], model_rpc.call.return_value
    )
    record = toolkit.state.get(3)
    assert record.command == {"action": "vla_act"}
    assert result.data["log"] == {
        "command": record.command,
        "result": record.result,
        "elapsed_s": record.elapsed_s,
    }
    for index in (3, -1, 0):
        saved = toolkit.execute_tool("view_env_state", {"step": index})
        expected = toolkit.state.get(index)
        assert saved.data["step"] == expected.step_idx
        assert saved.data["state"] == expected.state
        assert saved.data["log"]["result"] == expected.result
        assert saved.data["artifacts"] == sorted(expected.artifacts)
        assert saved.images == (view.images if index == 0 else result.images)
    assert view.images[0] != result.images[0]
    archived = view_env_state(step=0, state=tmp_path / "run")
    assert archived.images == view.images and archived.data["step"] == 0
    historical = toolkit.execute_tool(
        "view_env_state", {"step": 0, "category": "radio"}
    )
    assert historical.is_error
    assert not toolkit.execute_tool("view_env_state", {}).images
    assert native.get_scene_state.call_count == 1
    assert toolkit.state.latest_record() == record
    assert toolkit.execute_tool("vla_act", {}).is_error
    native.chunk_step.assert_called_once()
    np.testing.assert_equal(
        env.gripper_commands, model_rpc.call.return_value[0, 1, [14, 22]]
    )
    env.reset()
    assert env.gripper_commands is None and not env.scene_views

    native.get_scene_state.return_value = {**obs, "main_images": image + 2}, {}
    fresh = toolkit.refresh_observation()
    assert len(fresh.images) == 3 and fresh.images[0] != view.images[0]

    # A directory at the next PNG path makes just the left-wrist write fail.
    step = toolkit.state.latest_step
    toolkit.state.artifact_path("left_wrist.png", step=step + 1).mkdir()
    failed = toolkit.execute_tool("vla_act", {})
    assert failed.is_error and failed.execution_uncertain
    assert toolkit.state.latest_step == step
    assert "left_wrist.png" in failed.data["state_capture_error"]

    env.reset()
    native.chunk_step = Mock(side_effect=TimeoutError("lost acknowledgement"))
    unknown = toolkit.execute_tool("vla_act", {})
    assert unknown.execution_uncertain and unknown.data["executed_actions"] is None
    stopped = toolkit.execute_tool("finish", finish_args)
    assert stopped.data["_finish"] and stopped.data["status"] == "error"
    native.chunk_step.assert_called_once()
    previous = toolkit.state.latest_step
    with pytest.raises(RuntimeError, match="unconfirmed"):
        toolkit.refresh_observation()
    assert toolkit.state.latest_step == previous


@pytest.mark.parametrize(
    ("task", "enabled"), [("first_task", True), ("second_task", False), ("other", True)]
)
@pytest.mark.parametrize("navigate", [False, True])
def test_prompt_selects_current_task_memory_and_available_tools(
    tmp_path, task, enabled, navigate
):
    (tmp_path / "global").mkdir()
    (tmp_path / "global" / "recovery.md").write_text("Shared lesson")
    notes = tmp_path / "task-specific"
    notes.mkdir()
    for name in ("first_task", "second_task"):
        (notes / f"{name}.md").write_text(f"Lesson for {name}")
    variables = {"enable_move_to": enabled, "memory_dir": tmp_path, "task_name": task}
    variables["enable_navigate_to"] = navigate
    prompt = get_robot_spec().prompts.render("system", variables=variables)
    assert "Shared lesson" in prompt and ("move_to" in prompt) == enabled
    assert ("navigate_to" in prompt) == navigate
    for name in ("first_task", "second_task"):
        assert (f"Lesson for {name}" in prompt) == (name == task)


@pytest.mark.parametrize(
    ("arm", "moving", "still"),
    [("left", slice(7, 14), slice(15, 22)), ("right", slice(15, 22), slice(7, 14))],
)
def test_move_to_submits_only_selected_arm_and_reads_actual_pose(
    monkeypatch, arm, moving, still
):
    state = np.zeros((1, 61), np.float32)
    state[0, [23, 48]] = 1  # xyzw wrist orientations
    env = Mock(
        last_obs={"states": state},
        gripper_commands=[-0.75, 0.5],
        execution_unknown=False,
        terminated=False,
        truncated=False,
    )
    env.chunk_step.return_value = (env.last_obs, 0.0, False, False, {})
    solve = Mock(side_effect=[(None, 0.02), (np.full(7, 0.1), None)])
    monkeypatch.setattr("robots.behavior.primitives._solve_arm_ik", solve)
    motion = BehaviorPrimitives(env, Mock(), Mock())
    target = [0.03, 0, 0]
    rejected = motion.move_to(arm=arm, xyz=target)
    assert rejected.data["error"]["code"] == "ik_failed"
    assert rejected.data["requested_actions"] == rejected.data["executed_actions"] == 0
    env.chunk_step.assert_not_called()
    result = motion.move_to(arm=arm, xyz=target)
    assert not result.data["reached"] and result.data["final_dist_m"] == pytest.approx(
        0.03
    )
    (actions,) = env.chunk_step.call_args.args
    assert np.allclose(actions[-1, moving], 0.1) and np.all(actions[:, still] == 0)
    assert np.all(actions[:, [14, 22]] == env.gripper_commands)


@pytest.mark.parametrize("moves_in_room", [False, True])
def test_progress_distinguishes_object_motion_from_base_motion(moves_in_room):
    views = []
    for step in range(3):
        pose = [step * 0.1, 0, 0, 0, 0, 0, 1]
        floor = {
            "category": "floors",
            "pose": [0, *pose[1:]] if moves_in_room else pose,
        }
        obj = {
            "category": "box",
            "pose": pose,
            "parts": {"lid": {"pose": pose}},
            "open": step == 2,
        }
        hands = {"left": {"pose": pose}, "right": {"pose": [0.5, *pose[1:]]}}
        views.append(
            {
                "scene_step": step,
                "objects": {"floor": floor, "box": obj},
                "hands": hands,
            }
        )
    progress = _object_progress(views, "box")
    assert progress["moving_with_hand"] == ("left" if moves_in_room else "unknown")
    assert progress["hand_to_part_m"]["lid"]["right"] == [0.5, 0.4, 0.3]
    assert progress["state_changed"] == ["open"]

    # Both readings see the box move. Only the moving floor confirms base travel.
    env = Mock(terminated=False, truncated=False, execution_unknown=False)
    state = np.arange(61, dtype=np.float32)
    env.last_obs, env.gripper_commands = {"states": [state]}, [-0.75, 0.5]
    env.get_scene_state.side_effect = [(None, view) for view in views]
    env.chunk_step.return_value = (None, 0.0, False, False, {"executed_actions": 24})
    motion = BehaviorPrimitives(env, Mock(), Mock())
    data = motion.navigate_to(xy_base=[-0.2, 0]).data
    assert data["reached"] == (not moves_in_room)
    assert data["final_dist_m"] == pytest.approx(0.2 if moves_in_room else 0.0)
    hold = np.r_[state[53:57], state[3:10], -0.75, state[28:35], 0.5]
    assert np.allclose(env.chunk_step.call_args.args[0][:, 3:], hold)


def test_unknown_execution_is_never_replayed(tmp_path):
    env = Mock()
    env.reset.return_value = ({}, {})
    env.chunk_step.side_effect = TimeoutError("unknown execution")
    facade = BehaviorEnvFacade([env], env_config=tmp_path)
    facade.reset()
    actions = np.zeros((2, 23))
    with pytest.raises(TimeoutError):
        facade.chunk_step(actions)
    with pytest.raises(RuntimeError):
        facade.chunk_step(actions)
    env.chunk_step.assert_called_once()


def test_shared_rpc_routes_each_round_to_its_own_slot(tmp_path):
    envs = [Mock(task_description="turn on the radio") for _ in range(2)]
    for native in envs:
        native.reset.side_effect = lambda *, instance_ids: ({"id": instance_ids[0]}, {})
        native.chunk_step.return_value = (
            [{}],
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            [{}],
        )
    facade = BehaviorEnvFacade(envs, env_config=tmp_path)
    rpc = Mock()
    rpc.call.side_effect = lambda method, args=(), kwargs=None, **opts: (
        facade._dispatch(method, args, kwargs or {})
    )

    for instances in [(301, 302), (303, 304)]:
        clients = [
            BehaviorEnvClient(
                rpc,
                expected_meta={"env_config": str(tmp_path)},
                slot=slot,
                instance_id=instance,
            )
            for slot, instance in enumerate(instances)
        ]
        assert [client.last_obs["id"] for client in clients] == list(instances)
        clients[1].chunk_step(np.ones((1, 23)))

    envs[0].chunk_step.assert_not_called()
    assert envs[1].chunk_step.call_count == 2
    assert [native.reset.call_count for native in envs] == [2, 2]
