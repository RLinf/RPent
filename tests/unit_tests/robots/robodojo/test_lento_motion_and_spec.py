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

"""X5 waypoint mechanics, Lento runtime selection and native finalization."""

import argparse
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.robodojo import robot_spec
from robots.robodojo.lento.tcp_calibration import tcp_from_native
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.robots import runtime
from tests.unit_tests.robots.robodojo.test_lento_surface import Scene, make_toolkit


def test_rotation_keeps_measured_tcp_position(tmp_path):
    scene = Scene()
    kit = make_toolkit(scene, tmp_path, map_on=False)
    start = tcp_from_native([1, 0, 1, 1, 0, 0, 0])
    kit.execute_tool("move_delta", {"rotation_vector_world": [0, 0, 0.3]})
    pose = tcp_from_native(scene.plans[-1]["target_pose"])
    np.testing.assert_allclose(pose[:3, 3], start[:3, 3], atol=1e-10)
    np.testing.assert_allclose(
        pose[:3, :3],
        Rotation.from_rotvec([0, 0, 0.3]).as_matrix() @ start[:3, :3],
        atol=1e-10,
    )
    res = kit.execute_tool("move_pose", {"quaternion_xyzw": [0, 0, 0, 0.9]})
    assert res.data["state"]["semantic_map"] is None
    pose = tcp_from_native(scene.plans[-1]["target_pose"])
    np.testing.assert_allclose(pose[:3, 3], start[:3, 3], atol=1e-10)
    np.testing.assert_allclose(pose[:3, :3], np.eye(3), atol=1e-10)
    kit.close()


@pytest.mark.parametrize("budget,count", [(150, 25), (7, 7), (1, 1)])
def test_waypoint_limits_and_preload_hold(tmp_path, budget, count):
    scene = Scene()
    scene.path = np.linspace([0] * 6, [1] * 6, 60)
    kit = make_toolkit(scene, tmp_path)
    kit.execute_tool(
        "move_delta", {"arm": "left", "max_steps": budget, "gripper": "hold"}
    )
    commands = np.asarray(scene.steps)
    assert commands.shape == (count, 14)
    np.testing.assert_allclose(commands[-1, :6], 1)
    np.testing.assert_allclose(commands[:, 6:12], 0.2)
    np.testing.assert_allclose(commands[:, 12], 0)
    np.testing.assert_allclose(commands[:, 13], 0.8)
    if count > 1:
        np.testing.assert_allclose(
            commands[:, :6], scene.path[np.linspace(0, 59, count).astype(int)]
        )
    kit.close()


def test_gripper_interpolates_previous_commands(tmp_path):
    scene = Scene()
    kit = make_toolkit(scene, tmp_path)
    kit.execute_tool("set_gripper", {"gripper": 1, "steps": 2})
    kit.execute_tool("set_gripper", {"gripper": 0, "steps": 1})
    kit.execute_tool("set_gripper", {"gripper": -1, "steps": 2})
    np.testing.assert_allclose(np.asarray(scene.steps)[:, 13], [0.4, 0, 0, 0.5, 1])
    assert all(row[:13] == [0.1] * 6 + [0.2] * 6 + [0] for row in scene.steps)
    kit.close()


def args_for(tmp_path, *flags):
    parser = argparse.ArgumentParser()
    robot_spec.get_robot_spec().add_cli_args(parser, False)
    parser.set_defaults(
        planner="stateless",
        policy_mode="code",
        ruainfer_url="http://localhost:18080",
        output_dir=tmp_path,
    )
    return parser.parse_args(["--task", "general_pickup", *flags])


def test_lento_config(tmp_path):
    spec = robot_spec.get_robot_spec()
    args = args_for(tmp_path, "--code-api", "lento", "--no-map", "--arm", "left")
    spec.validate_args(args)
    cfg = spec.parse_config(args)
    assert not cfg.use_memory and cfg.prompt_vars["vla_backend"] is None
    assert cfg.prompt_vars["default_arm"] == "left"
    assert not cfg.task_desc["semantic_map_enabled"]
    components = spec.resolve_dashboard(args)["runtime_components"]
    assert [c["name"] for c in components] == ["env", "molmo"]
    args.policy_mode = "tools"
    with pytest.raises(ValueError, match="policy-mode"):
        spec.validate_args(args)


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_perception_failure_rolls_back_only_owned_env(
    monkeypatch, tmp_path, owned, error
):
    args = args_for(tmp_path, "--code-api", "lento")
    grounder = Mock()
    grounder.wait_for_ready.side_effect = error("interrupted")
    args.inference_context = SimpleNamespace(grounder=grounder)
    daemon, rpc = Mock(), Mock()
    monkeypatch.setattr(
        robot_spec, "_spawn_env_server", lambda *a: (daemon if owned else None, rpc)
    )
    monkeypatch.setattr(runtime, "wait_for_ready", lambda *a, **kw: None)
    from robots.robodojo import env_client

    monkeypatch.setattr(env_client, "RoboDojoEnvClient", lambda *a, **kw: object())
    with pytest.raises(error, match="interrupted"):
        robot_spec.get_robot_spec().init_runtime(
            args, tmp_path, NullDashboardEventSink(), None
        )
    assert daemon.stop.call_count == int(owned)
    rpc.close.assert_called_once()
    grounder.close.assert_not_called()


@pytest.mark.parametrize(
    "cancelled,drift", [(False, False), (True, False), (False, True)]
)
def test_lento_finalization_requires_clean_same_episode(tmp_path, cancelled, drift):
    context = RunFinalizationContext(
        output_dir=tmp_path,
        robot_name="robodojo",
        task_desc={"task": "pickup", "layout": 0, "code_api": "lento"},
        planner="stateless",
        model="test",
        reasoning_effort=None,
        max_turns=30,
        planner_timeout_s=600,
        elapsed_s=1.0,
        environment_success=True,
        agent_error=None,
        finish_result=None,
        stats={},
        stop_info={
            "reason": "cancelled" if cancelled else "finish",
            "execution_certain": True,
            "result_delivery_complete": True,
            "cleanup_complete": True,
            "process_interrupted": False,
        },
        environment_metrics={
            "episode_id": "a",
            "sealed_verdict": {
                "episode_id": "b" if drift else "a",
                "task_success": False,
                "terminated": True,
                "score": 22.0,
            },
        },
    )
    result = json.loads(robot_spec.finalize_run(context).read_text())
    if cancelled or drift:
        assert result["success"] is None and not result["environment_result_available"]
        assert result["score"] is None
    else:
        assert result["success"] is False and result["environment_result_available"]
        assert result["score"] == 22.0


@pytest.mark.parametrize("map_on", [True, False])
def test_lento_borrows_only_selected_perception_roles(tmp_path, map_on):
    from rpent.inference.clients import GrounderClient, SegmenterClient

    args = args_for(tmp_path, "--code-api", "lento", "--map" if map_on else "--no-map")
    grounder = Mock(spec=GrounderClient)
    grounder.describe.return_value = {"role": "grounder", "capabilities": ["ground"]}
    seg = Mock(spec=SegmenterClient)
    seg.describe.return_value = {"role": "segmenter", "capabilities": ["perceive"]}
    ctx = SimpleNamespace(grounder=grounder, named_segmenter=Mock(return_value=seg))
    args.inference_context = ctx
    selected = {"molmo", "semantic_map"} if map_on else {"molmo"}
    owned, kw = robot_spec.get_robot_spec().init_runtime(
        args, tmp_path, NullDashboardEventSink(), selected
    )
    assert not owned and kw["molmo_client"].grounder is grounder
    if map_on:
        assert kw["semantic_map_frontend"].segmenter is seg
        ctx.named_segmenter.assert_called_once_with("perceive")
    else:
        assert "semantic_map_frontend" not in kw
        ctx.named_segmenter.assert_not_called()
