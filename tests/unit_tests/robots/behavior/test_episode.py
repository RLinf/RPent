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
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from unittest.mock import Mock

import numpy as np
import pytest

from components.models.openpi.client import Pi05VLAClient
from components.sim.behavior.env_server import (
    BehaviorEnvFacade,
    build_config,
    env_config_meta,
)
from robots.behavior import robot_spec
from robots.behavior.env_client import BehaviorEnvClient
from robots.behavior.primitives import BehaviorPrimitives
from robots.behavior.robot_spec import finalize_run, get_robot_spec, get_toolkit
from robots.behavior.toolkit import BehaviorToolkit
from robots.behavior.tools import _grasp_candidates, _object_progress, view_env_state
from rpent.cli.policy import configure_policy
from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.state import DashboardState
from rpent.memory import MemoryManager
from rpent.robots.robot_spec import RunConfig
from rpent.tools.toolkit import ToolCancelled


def test_local_model_validation_and_service_devices(tmp_path, monkeypatch):
    spec, parser = get_robot_spec(), ArgumentParser()
    spec.add_cli_args(parser, use_dashboard=False)
    config_path = tmp_path / "task.yaml"
    args = parser.parse_args(
        ["--env-config", str(config_path), "--instance-id", "303", "--cuda-device", "2"]
    )
    monkeypatch.delenv("PI05_CHECKPOINT_PATH", raising=False)
    with pytest.raises(ValueError, match="--am-checkpoint"):
        spec.validate_args(args)
    args.am_checkpoint = str(tmp_path)
    spec.validate_args(args)
    monkeypatch.setattr(robot_spec.ProcessDaemon, "start", lambda self: None)
    assert robot_spec._env_config_path(args) == config_path
    env, _ = robot_spec._spawn_env_server(args, config_path, tmp_path)
    assert "--single-env" in env.cmd
    assert env.cmd[env.cmd.index("--instance-id") + 1] == "303"
    vla, _ = robot_spec._spawn_vla_server(args, tmp_path)
    assert {d.subprocess_env["CUDA_VISIBLE_DEVICES"] for d in (env, vla)} == {"2"}
    args.am_endpoint = "http://localhost:5100"
    with pytest.raises(ValueError, match="external model service"):
        spec.validate_args(args)


def test_shared_env_endpoint_and_slot_validation(tmp_path, monkeypatch):
    spec, parser = get_robot_spec(), ArgumentParser()
    spec.add_cli_args(parser, use_dashboard=False)
    config_path = tmp_path / "shared.yaml"
    config_path.write_text("env_type: behavior2026\ntotal_num_envs: 2\n")
    args = parser.parse_args(["--env-config", str(config_path)])
    with pytest.raises(ValueError, match="requires --env-endpoint"):
        spec.parse_config(args)

    args.env_endpoint = "http://localhost:5100"
    connect = Mock()
    monkeypatch.setattr(robot_spec, "make_rpc_client", connect)
    monkeypatch.setattr(robot_spec.ProcessDaemon, "start", pytest.fail)
    daemon, rpc = robot_spec._spawn_env_server(args, config_path, tmp_path)
    connect.assert_called_once_with(args.env_endpoint)
    assert daemon is None and rpc is connect.return_value
    for slot in (-1, 2):
        args.env_slot = slot
        with pytest.raises(ValueError, match="--env-slot"):
            spec.parse_config(args)


def test_build_config_composes_rlinf_evaluation(tmp_path, monkeypatch):
    root = tmp_path / "RLinf"
    monkeypatch.setenv("RPENT_RLINF_ROOT", str(root))
    monkeypatch.delenv("EMBODIED_PATH", raising=False)
    monkeypatch.setenv("OMNIGIBSON_DATA_PATH", str(tmp_path))
    activity = "turning_on_radio"
    scene = "house_double_floor_lower"
    preset = root / "examples/embodiment/config/env/behavior_r1pro.yaml"
    preset.parent.mkdir(parents=True)
    preset.write_text(
        "env_type: behavior\nauto_reset: false\nseed: 0\nomni_config:\n"
        f"  scene: {{scene_model: {scene}, scene_instance: null}}\n"
        f"  task: {{activity_name: {activity}, activity_definition_id: 0, "
        "activity_instance_id: 0, activity_instance_dir: null, instance_resample_mode: disabled}\n"
    )
    evaluation = root / "evaluations/behavior/behavior_openpi_pi05_eval_2026.yaml"
    evaluation.parent.mkdir(parents=True)
    evaluation.write_text(
        "defaults: [env/behavior_r1pro@env.eval, _self_]\n"
        "hydra:\n  searchpath: ['file://${oc.env:EMBODIED_PATH}/config/']\n"
        "runner: {logger: {log_path: eval_logs}}\n"
        "rollout: {model: {num_action_chunks: 32}}\n"
        "env:\n  eval:\n    env_type: behavior2026\n    total_num_envs: 4\n"
        "    max_episode_steps: null\n    max_steps_per_rollout_epoch: null\n"
        "    video_cfg: {video_base_dir: '${runner.logger.log_path}/video/eval'}\n"
    )
    spec, parser = get_robot_spec(), ArgumentParser()
    spec.add_cli_args(parser, use_dashboard=False)
    parser.set_defaults(output_dir=tmp_path, memory_dir=None)
    args = parser.parse_args(["--instance-id", "303"])
    assert robot_spec._env_config_path(args) == evaluation
    identity = spec.parse_config(args).task_desc
    assert (identity["task"], identity["instance"]) == (activity, 303)

    shared = build_config(evaluation, single_env=False)
    assert shared.total_num_envs == 4
    assert shared.omni_config.task.activity_instance_id == 0
    assert shared.omni_config.task.activity_instance_dir is None

    cfg = build_config(evaluation, instance_id=303)
    assert cfg.omni_config.task.activity_instance_id == 303
    assert (
        cfg.omni_config.scene.scene_instance == f"{scene}_task_{activity}_0_0_template"
    )
    external = tmp_path / evaluation.name
    external.write_bytes(evaluation.read_bytes())
    assert build_config(external, instance_id=303) == cfg
    assert cfg.env_type == "behavior2026"
    assert cfg.total_num_envs == 1
    assert cfg.video_cfg.video_base_dir == "eval_logs/video/eval"
    assert cfg.omni_config.task.activity_instance_dir == str(
        tmp_path
        / "2026-challenge-task-instances/scene_test/public"
        / scene
        / "json"
        / f"{scene}_task_{activity}_instances"
    )


def test_build_config_rejects_legacy_env_type(tmp_path):
    config = tmp_path / "behavior.yaml"
    config.write_text("env_type: behavior\ntotal_num_envs: 1\n")
    with pytest.raises(ValueError, match="Set env_type to behavior2026"):
        build_config(config)


def test_build_config_rejects_auto_reset(tmp_path):
    config = tmp_path / "behavior.yaml"
    config.write_text("env_type: behavior2026\ntotal_num_envs: 1\nauto_reset: true\n")
    with pytest.raises(ValueError, match="auto_reset: false"):
        build_config(config)


@pytest.mark.parametrize(
    ("metrics", "success", "error", "expected"),
    [
        ({}, False, "connection error", None),
        ({"truncated": True}, False, None, False),
        ({"terminated": True}, True, None, True),
        ({"terminated": True}, False, None, False),
        ({"terminated": True, "execution_unknown": True}, True, None, None),
    ],
)
def test_only_native_terminal_is_scored(tmp_path, metrics, success, error, expected):
    context = Mock(
        output_dir=tmp_path,
        task_desc={},
        stats={},
        planner="api",
        model="test",
        environment_metrics=metrics,
        environment_success=success,
        agent_error=error,
    )
    result = json.loads(finalize_run(context).read_text())
    assert result["success"] is expected
    assert result["environment_result_available"] is (expected is not None)
    assert result["agent_error_present"] is bool(error)


@pytest.mark.parametrize(
    ("alias", "activity", "instance"),
    [
        ("radio", "turning_on_radio", 303),
        ("popcorn", "make_microwave_popcorn", 309),
        ("trash", "picking_up_trash", 303),
    ],
)
def test_dashboard_command_selects_yaml_and_resets_instance(
    tmp_path, monkeypatch, alias, activity, instance
):
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, use_dashboard=True)
    args = parser.parse_args(["--env-config-dir", str(tmp_path)])
    args.memory_dir = tmp_path
    state = DashboardState(
        output_dir=tmp_path, dashboard_spec=spec.resolve_dashboard(args)
    )
    rpc = Mock(spec=["call"])
    monkeypatch.setattr(
        "robots.behavior.robot_spec._spawn_vla_server", lambda *_: (None, rpc)
    )
    spec.init_runtime(args, tmp_path, state, {"vla"})
    state.shared_services_ready()
    state.submit_input(f"/rpent-task {alias} {instance}")
    claimed = state.wait_for_task(timeout=0)
    vars(args).update(claimed.request, output_dir=claimed.output_dir)
    path = tmp_path / f"{activity}.yaml"
    path.write_text(
        f"env_type: behavior2026\ntotal_num_envs: 1\nseed: 0\nomni_config:\n"
        f"  task: {{activity_name: {activity}, activity_definition_id: 0, activity_instance_id: 1}}\n"
    )
    config = spec.parse_config(args)
    assert (config.task_desc["task"], config.task_desc["instance"]) == (
        activity,
        instance,
    )
    assert config.output_dir.name == f"0001_{alias}_i{instance}"
    native = Mock()
    native.reset.return_value = {}, {}
    server_path = tmp_path / "server" / path.name
    server_path.parent.mkdir()
    server_path.write_bytes(path.read_bytes())
    facade = BehaviorEnvFacade(
        [native], env_meta=env_config_meta(build_config(server_path))
    )
    rpc.call.side_effect = lambda method, args=(), kwargs=None, **opts: (
        facade._dispatch(method, args, kwargs or {})
    )
    spawn = Mock(return_value=(None, rpc))
    monkeypatch.setattr("robots.behavior.robot_spec._spawn_env_server", spawn)
    spec.init_runtime(args, config.output_dir, state, {"env"})
    spawn.assert_called_once_with(args, path, config.output_dir)
    native.reset.assert_called_once_with(instance_ids=[instance])

    path.write_text(path.read_text().replace("seed: 0", "seed: 1"))
    with pytest.raises(RuntimeError, match="env_meta mismatch"):
        spec.init_runtime(args, config.output_dir, state, {"env"})
    path.write_text(path.read_text().replace(activity, "other_task"))
    with pytest.raises(ValueError, match=f"Expected {activity!r}"):
        spec.parse_config(args)


@pytest.fixture
def radio_frame():
    image = np.zeros((1, 2, 2, 3), np.uint8)
    obs = {
        "main_images": image,
        "wrist_images": np.stack([image, image], axis=1),
        "states": np.zeros((1, 61), np.float32),
        "task_descriptions": ["turn on the radio"],
    }
    obs["states"][0, [23, 48]] = 1
    pose = [0, 0, 0, 0, 0, 0, 1]
    objects = {"radio_0": {"category": "radio", "pose": pose}}
    bindings = [
        {
            "task_key": "radio_receiver.n.01_1",
            "object_name": "radio_0",
            "category": "radio",
            "status": "bound",
        },
        {
            "task_key": "receiver.n.01_2",
            "object_name": None,
            "category": None,
            "status": "unbound",
        },
    ]
    return obs, {
        "objects": objects,
        "base_pose_world": pose,
        "task_objects": bindings,
        "scene_step": 0,
    }


@pytest.mark.parametrize("vla_args", [{}, {"instruction": "Pick up the radio."}])
def test_toolkit_dispatches_vla_through_env_rpc_and_records_observation(
    tmp_path, monkeypatch, radio_frame, vla_args
):
    """Use the registered tool with one action route and the shared step store."""
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path / "run")
    obs, scene = radio_frame
    image = obs["main_images"]
    initial = {
        "episode": {"episode_length": np.array([0]), "success_once": np.array([False])}
    }
    final = {
        "episode": {"episode_length": np.array([1]), "success_once": np.array([True])}
    }
    native = Mock()
    native.get_scene_state.return_value = obs, scene
    native.reset.return_value = {**obs, "main_depths": np.zeros((1, 2, 2))}, initial
    native.chunk_step.return_value = (
        [None, {**obs, "main_images": image + 1}],
        np.array([[0, 1]]),
        np.array([[False, False]]),
        np.array([[False, True]]),
        [{}, final],
    )
    facade = BehaviorEnvFacade([native], env_meta={})
    rpc = Mock()
    rpc.call.side_effect = lambda method, args=(), kwargs=None, **opts: (
        facade._dispatch(method, args, kwargs or {})
    )
    env = BehaviorEnvClient(rpc, expected_meta={})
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
        "list_dir",
        "read_text_file",
        "finish",
        "vla_act",
        "move_to",
        "view_env_state",
    ]
    assert dashboard.emit.call_args.args[0].record.step_idx == 0
    previous = toolkit.state.latest_record()
    finish_args = {"status": "success", "summary": "Done."}
    for status in ("success", "stuck", "failure"):
        refused = toolkit.execute_tool("finish", {**finish_args, "status": status})
        assert refused.is_error and not refused.data.get("_finish")
    stopped = toolkit.execute_tool("finish", {**finish_args, "status": "error"})
    assert stopped.data["_finish"] and stopped.data["status"] == "error"
    assert toolkit.state.latest_record() == previous
    view = toolkit.execute_tool("view_env_state", {})
    assert not view.is_error and view.data["step"] == 0 and len(view.images) == 3
    assert view.data["task_objects"] == scene["task_objects"]
    assert view.data["scene_step"] == 0
    assert not toolkit.execute_tool("view_env_state", {}).images
    assert toolkit.state.latest_record() == previous
    filtered = toolkit.execute_tool("view_env_state", {"category": "radio"})
    assert set(filtered.data["objects"]) == {"radio_0"} and not filtered.images
    selected = toolkit.execute_tool("view_env_state", {"object_name": "radio_0"})
    assert set(selected.data["objects"]) == {"radio_0"}
    assert "grasp_candidates" not in selected.data
    for request in ({"arm": "left"}, {"include_grasps": True}):
        candidates = toolkit.execute_tool(
            "view_env_state", {"object_name": "radio_0", **request}
        )
        assert candidates.data["grasp_candidates"]["status"] == "unavailable"
    assert filtered.data["scene_step"] == filtered.data["recorded_image_step"] == 0
    assert list(env.scene_views) == [0]
    monkeypatch.setattr(
        env,
        "solve_tcp_ik",
        Mock(return_value=(None, 0.04)),
    )
    for step in (1, 2):
        failed = toolkit.execute_tool(
            "move_to",
            {
                "arm": "left",
                "xyz_world": [0.1, 0, 0],
                "rpy_world_deg": [0, 0, 0],
                "gripper": 1,
            },
        )
        assert failed.data["error"]["code"] == "ik_failed" and not failed.images
        assert not failed.execution_uncertain
        receipt = toolkit.state.get(step).result
        assert json.loads(failed.to_text())["error"] == receipt["error"]
        assert receipt["error"]["ik_position_error_m"] == 0.04
        assert receipt["gripper_executed_steps"] == 0
        assert receipt["requested_actions"] == receipt["executed_actions"] == 0
        assert receipt["observation_step"] == 0
    assert toolkit.execute_tool("view_env_state", {"step": 2}).images == view.images
    native.chunk_step.assert_not_called()
    native.get_scene_state.return_value = (
        {**obs, "main_images": image + 1},
        {**scene, "scene_step": 1},
    )
    assert toolkit.execute_tool("vla_act", {"instruction": "   "}).is_error
    model_rpc.call.assert_not_called()
    native_language = env.last_obs["task_descriptions"][0]
    instruction = vla_args.get("instruction", native_language)
    result = toolkit.execute_tool("vla_act", vla_args)
    assert result.data["instruction"] == instruction
    assert result.data["task_language"] == native_language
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
        np.testing.assert_array_equal(
            wire[key], [instruction] if key == "task_descriptions" else obs[key]
        )
    np.testing.assert_array_equal(
        native.chunk_step.call_args.args[0], model_rpc.call.return_value
    )
    record = toolkit.state.get(3)
    assert record.command == {"action": "vla_act", **vla_args}
    assert record.result["instruction"] == instruction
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
    assert native.get_scene_state.call_count == 2
    assert toolkit.state.latest_record() == record
    assert toolkit.execute_tool("vla_act", {}).is_error
    native.chunk_step.assert_called_once()
    np.testing.assert_equal(
        env.gripper_commands, model_rpc.call.return_value[0, 1, [14, 22]]
    )
    env.last_info["episode"]["success_once"][0] = False
    assert toolkit.execute_tool("finish", finish_args).is_error
    for status in ("failure", "stuck"):
        stopped = toolkit.execute_tool("finish", {**finish_args, "status": status})
        assert stopped.data["_finish"] and stopped.data["status"] == status
    entered, resume = Event(), Event()

    def delayed_candidates(*args, **kwargs):
        entered.set()
        assert resume.wait(timeout=5)
        return {}

    monkeypatch.setattr("robots.behavior.tools._grasp_candidates", delayed_candidates)
    with ThreadPoolExecutor(max_workers=1) as executor:
        query = executor.submit(
            toolkit.execute_tool,
            "view_env_state",
            {"object_name": "radio_0", "arm": "left"},
        )
        try:
            assert entered.wait(timeout=5)
            env.reset()
        finally:
            resume.set()
        assert not query.result(timeout=5).is_error
    assert env.gripper_commands is None and not env.scene_views

    assert env.get_scene_state()[1]["scene_step"] == 1
    native.get_scene_state.reset_mock()
    native.get_scene_state.return_value = {**obs, "main_images": image + 2}, scene
    fresh = toolkit.refresh_observation()
    native.get_scene_state.assert_called_once_with(0)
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
    assert unknown.data["instruction"] == native_language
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
def test_prompt_exposes_available_tools_without_inlining_task_notes(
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
    dashboard = get_robot_spec().resolve_dashboard(
        Mock(disable_move_to=not enabled, enable_navigate_to=navigate)
    )
    assert ("move_to" in dashboard["primitives"]) == enabled
    assert ("navigate_to" in dashboard["primitives"]) == navigate
    assert dashboard["runtime_components"][1]["role"] == "action_model"
    prompt = get_robot_spec().prompts.render("system", variables=variables)
    assert "read_text_file" in prompt and "Shared lesson" not in prompt
    assert ("move_to" in prompt) == enabled
    assert ("navigate_to" in prompt) == navigate
    for name in ("first_task", "second_task"):
        assert f"Lesson for {name}" not in prompt


def test_task_memory_snapshot_in_initial_user_prompt(tmp_path):
    spec = get_robot_spec()
    notes = tmp_path / "task-specific"
    notes.mkdir()
    content = "First line.\n  {{literal_placeholder}}\n"
    (notes / "radio.md").write_text(content)
    (notes / "other.md").write_text("Unrelated lesson")
    for task in ("radio", "missing"):
        config = RunConfig(
            task,
            tmp_path,
            {"task": task, "instance": 301, "memory_dir": str(tmp_path)},
            {"task": task},
        )
        spec.prepare_memory(Namespace(memory_repo=None), config)
        if task == "radio":
            (notes / "radio.md").write_text("Different next episode")
        user = spec.prompts.render("user", variables=config.prompt_vars)
        system = spec.prompts.render("system", variables=config.prompt_vars)
        assert f"Complete {task} in BEHAVIOR instance 301." in user
        assert user.count(content) == (1 if task == "radio" else 0)
        assert content not in system and "Unrelated lesson" not in user


@pytest.fixture
def env(radio_frame):
    obs, scene = radio_frame
    client = Mock(
        last_obs=obs, terminated=False, truncated=False, execution_unknown=False
    )
    client.gripper_commands = [-0.75, 0.5]
    client.get_scene_state.return_value = obs, scene
    return client


def test_code_policy_builds_toolkit_without_memory(tmp_path, monkeypatch, env):
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
    env.last_info = {"episode": {"episode_length": [0], "success_once": [False]}}
    config = RunConfig("radio", tmp_path, {"memory_dir": str(tmp_path)}, {})
    toolkit = get_toolkit(
        config=configure_policy(config, Namespace(policy_mode="code", no_am=False)),
        runtime_kwargs={"env": env, "model": Mock()},
        dashboard_events=Mock(spec=DashboardEventSink),
    )
    assert "read_text_file" not in {tool.name for tool in toolkit.list_tools()}


def test_vla_prediction_failure_executes_zero_steps(env):
    rpc = Mock()
    rpc.call.side_effect = RuntimeError("Prediction RPC failed")
    model = Pi05VLAClient(rpc, embodiment="behavior")
    result = BehaviorPrimitives(env, model, lambda: None).vla_act()
    assert result.data["error"]["code"] == "vla_prediction_failed"
    assert result.data["executed_actions"] == 0 and not result.execution_uncertain
    env.chunk_step.assert_not_called()


@pytest.mark.parametrize("count", [[1.9], [True], [-0.2], [0, 1], [3], None])
def test_invalid_action_count_leaves_execution_unknown(radio_frame, count):
    obs, _ = radio_frame
    rpc = Mock()
    rpc.call.side_effect = [
        {},
        (obs, {}),
        ({}, 0, True, False, {"executed_actions": count}),
    ]
    env = BehaviorEnvClient(rpc, expected_meta={})
    model = Mock()
    model.predict.return_value = np.zeros((2, 23))
    act = BehaviorPrimitives(env, model, lambda: None).vla_act
    result = act()
    assert result.execution_uncertain and result.data["executed_actions"] is None
    assert env.last_obs is obs and not env.terminated
    assert act().data["submitted_this_call"] is False
    model.predict.assert_called_once()


@pytest.mark.parametrize(
    ("arm", "moving", "still"),
    [("left", slice(7, 14), slice(15, 22)), ("right", slice(15, 22), slice(7, 14))],
)
def test_move_to_submits_only_selected_arm_and_reads_actual_pose(
    monkeypatch, env, arm, moving, still
):
    base = [1, 2, 0, 0, 0, 2**-0.5, 2**-0.5]
    scene = {"base_pose_world": base, "scene_step": 9}
    env.get_scene_state.return_value = env.last_obs, scene
    env.chunk_step.side_effect = lambda actions: (
        env.last_obs,
        0.0,
        False,
        False,
        {"executed_actions": len(actions)},
    )
    solve = Mock(side_effect=[(None, 0.02), (np.full(7, 0.1), None)])
    monkeypatch.setattr(env, "solve_tcp_ik", solve)
    motion = BehaviorPrimitives(env, Mock(), Mock())
    goal = {
        "arm": arm,
        "xyz_world": [1, 2.03, 0],
        "rpy_world_deg": [0, 0, 90],
        "gripper": 1,
    }
    rejected = motion.move_to(**goal)
    assert rejected.data["error"]["code"] == "ik_failed"
    assert rejected.data["requested_actions"] == rejected.data["executed_actions"] == 0
    env.chunk_step.assert_not_called()
    result = motion.move_to(**goal)
    assert not result.data["reached"] and result.data["final_dist_m"] == pytest.approx(
        0.03
    )
    assert result.data["gripper_executed_steps"] == 0
    (actions,) = env.chunk_step.call_args.args
    assert result.data["arm_executed_steps"] == len(actions)
    assert np.allclose(actions[-1, moving], 0.1) and np.all(actions[:, still] == 0)
    assert np.all(actions[:, [14, 22]] == env.gripper_commands)

    for request, y in ((-1, 2), (0, 2), (1, 2.007)):
        at_pose = motion.move_to(**{**goal, "xyz_world": [1, y, 0], "gripper": request})
        assert at_pose.data["reached"] and at_pose.data["arm_executed_steps"] == 0
        assert at_pose.data["scene_step"] == 9
        if request:
            (actions,) = env.chunk_step.call_args.args
            index, other = (14, 22) if arm == "left" else (22, 14)
            assert at_pose.data["gripper_executed_steps"] == len(actions)
            assert np.all(actions[:, index] == -request)
            assert np.all(actions[:, other] == env.gripper_commands[arm == "left"])
        else:
            assert at_pose.data["executed_actions"] == 0


@pytest.mark.parametrize(
    ("forward_m", "alternative", "expected"),
    [
        (0.90, False, "change_stance"),
        (0.70, False, "change_orientation_or_stance"),
        (0.70, True, "change_grasp"),
        (0.30, False, "reobserve"),
    ],
)
def test_ik_failure_guides_recovery_without_moving(
    env, monkeypatch, forward_m, alternative, expected
):
    base = [1, 2, 0, 0, 0, 2**-0.5, 2**-0.5]
    obs = env.last_obs
    obs["states"][0, 20:24] = [0, np.sin(np.deg2rad(40)), 0, np.cos(np.deg2rad(40))]
    env.get_scene_state.return_value = obs, {"base_pose_world": base, "scene_step": 11}
    # Neutral left shoulder in base coordinates, then rotate the base by 90 degrees.
    target = [1 - 0.25199935, 2 - 0.07951818 + forward_m, 1.44529]

    def solve(state, arm, measured_base, xyz, rpy):
        assert np.allclose(xyz, target)
        if alternative and not np.allclose(rpy, [0, 0, 0]):
            return np.zeros(7), None
        return None, 0.08

    monkeypatch.setattr(env, "solve_tcp_ik", solve)
    receipt = (
        BehaviorPrimitives(env, Mock(), Mock())
        .move_to(arm="left", xyz_world=target, rpy_world_deg=[0, 0, 0], gripper=1)
        .data
    )
    assert receipt["error"]["code"] == "ik_failed"
    assert receipt["error"]["recovery"] == expected
    assert ("ik_rpy_world_deg" in receipt["error"]) == alternative
    assert receipt["executed_actions"] == receipt["gripper_executed_steps"] == 0
    env.chunk_step.assert_not_called()


@pytest.mark.parametrize("gripper_steps", [None, 12])
def test_interrupted_closure_retains_confirmed_arm_motion(
    monkeypatch, env, gripper_steps
):
    env.gripper_commands = [1, 1]
    base = [0, 0, 0, 0, 0, 0, 1]
    scene = {"base_pose_world": base, "scene_step": 3138}
    env.get_scene_state.return_value = env.last_obs, scene
    sent = []

    def step(actions):
        sent.append(len(actions))
        if len(sent) == 1:
            scene["scene_step"] += len(actions)
            env.last_obs["states"][0, 17] = 0.05
            return env.last_obs, 0.0, False, False, {"executed_actions": len(actions)}
        if gripper_steps is not None:
            env.truncated = True
            scene["scene_step"] += gripper_steps
            env.last_obs["states"][0, 17] = 0.0656
            return env.last_obs, 0.0, False, True, {"executed_actions": gripper_steps}
        env.execution_unknown = True
        raise TimeoutError("closure acknowledgement lost")

    env.chunk_step.side_effect = step
    monkeypatch.setattr(
        env,
        "solve_tcp_ik",
        Mock(return_value=(np.full(7, 1.1), None)),
    )
    result = BehaviorPrimitives(env, Mock(), Mock()).move_to(
        arm="left", xyz_world=[0.05, 0, 0], rpy_world_deg=[0, 0, 0], gripper=1
    )
    assert sent == [75, 24]
    assert result.data["arm_executed_steps"] == 75
    assert result.data["gripper_start_scene_step"] == 3213
    assert result.data["gripper_requested_steps"] == 24
    assert result.data["gripper_executed_steps"] == gripper_steps
    if gripper_steps is None:
        assert result.execution_uncertain and result.data["executed_actions"] is None
        assert result.data["confirmed_executed_actions"] == 75
    else:
        assert (
            result.data["executed_actions"]
            == result.data["confirmed_executed_actions"]
            == 87
        )
        assert result.data["phase"] == "gripper_partial" and not result.data["reached"]
        assert result.data["scene_step"] == 3225


@pytest.mark.parametrize(
    "category, quat", [("can_of_soda", [0, 0, 0, 1]), ("carton", [0.5, 0.5, 0.5, 0.5])]
)
def test_grasp_candidates_check_clearance_and_both_ik_endpoints(
    monkeypatch, category, quat
):
    state = np.zeros(61)
    state[[23, 48]] = 1
    pose = [0, 0, 0, 0, 0, 0, 1]
    can = {
        "category": category,
        "obb_world": {
            "center": [0.3, 0.3, 0.07],
            "extents": [0.065, 0.065, 0.14],
            "orientation": quat,
        },
    }
    support = {"aabb_world": {"min": [-1, -1, -0.05], "max": [1, 1, 0]}}
    scene = {
        "scene_step": 2,
        "base_pose_world": pose,
        "objects": {"can": can, "floor": support},
    }
    solve = Mock(return_value=(np.zeros(7), None))

    def grasp_candidates():
        return _grasp_candidates(scene, state, "can", "left", solve)

    candidates = grasp_candidates()["candidates"]
    assert candidates and all(c["arm"] == "left" for c in candidates)
    assert solve.call_count == 2 * len(candidates)
    assert all(
        c["pregrasp"]["gripper"] == -1 and c["grasp"]["gripper"] == 1
        for c in candidates
    )
    # Ordinary queries, including a soda can, must not invoke IK.
    can["pose"] = pose
    live = Mock(scene_views={}, scene_lock=Lock())
    live.solve_tcp_ik = solve
    live.get_scene_state.return_value = (
        {"states": state[None], "task_descriptions": ["pick up the object"]},
        scene,
    )
    live.scene_snapshot = live.get_scene_state.return_value
    solve.reset_mock()
    assert (
        "grasp_candidates"
        not in view_env_state(object_name="can", state=Mock(), env=live).data
    )
    solve.assert_not_called()
    can["category"] = "different_category"
    query = view_env_state(object_name="can", arm="left", state=Mock(), env=live)
    assert query.data["grasp_candidates"]["candidates"] == candidates
    # A wrist flip can reach the same opposing contacts when the closest pose fails.
    chain = []

    def solve_after_flip(sample, arm, base, point, rpy):
        chain.append((sample.copy(), np.asarray(point).copy(), np.asarray(rpy)))
        return (None, 0.02) if len(chain) == 1 else (np.full(7, 0.25), None)

    solve.side_effect = solve_after_flip
    flipped = grasp_candidates()["candidates"]
    assert flipped and np.allclose(chain[0][1], chain[1][1])
    assert not np.allclose(chain[0][2], chain[1][2])
    assert np.allclose(chain[2][0][3:10], 0.25) and np.all(state[3:10] == 0)
    solve.side_effect = None
    solve.reset_mock()
    support["aabb_world"]["max"][2] = 1
    blocked = grasp_candidates()
    assert not blocked["candidates"] and blocked["rejected"]["obstacle"] > 0
    solve.assert_not_called()
    # A compound support can enclose an empty corridor in its whole-object AABB.
    clear = {"min": [-1, -1, -0.05], "max": [1, 1, 0]}
    support["collision_aabbs_world"] = [
        clear,
        {"min": [-1, -1, 0], "max": [-0.8, 1, 1]},
    ]
    assert grasp_candidates()["candidates"]
    support["collision_aabbs_world"].append(support["aabb_world"])
    assert not grasp_candidates()["candidates"]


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


@pytest.mark.parametrize(
    ("stop", "blocks"),
    [("stationary", 1), ("wall", 0), ("new_wall", 1), ("cancel", 1), ("unknown", 2)],
)
def test_named_navigation_world_stance_and_receipts(stop, blocks, env):
    _, scene = env.get_scene_state()
    xy = np.zeros(2)
    q = np.sqrt(0.5)
    state = env.last_obs["states"][0]
    state[3:10], state[28:35], state[53:57] = 0.1, -0.1, 0.2
    objects = scene["objects"]
    radio = objects["radio_0"]
    radio["aabb_world"] = {"min": [1.85, -1.15, 0.7], "max": [2.15, -0.85, 0.95]}
    table = {"min": [1.6, -1.4, 0], "max": [2.4, -0.6, 0.7]}
    objects["table"] = {"category": "coffee_table", "aabb_world": table}
    wall = {"category": "walls", "aabb_world": {"min": [0.9, -8, 0], "max": [1, 8, 2]}}

    def pose(x, y, z):
        # With a 90-degree world yaw, world +X is base -Y.
        return [y - xy[1], xy[0] - x, z, 0, 0, -q, q]

    def observe():
        scene["base_pose_world"] = [*xy, 0, 0, 0, q, q]
        scene["scene_step"] = env.chunk_step.call_count
        radio["pose"] = pose(2, -1, 0.8)
        marker = {"type": "toggle_region", "pose": pose(1.95, -1, 0.78)}
        radio["parts"] = {"toggle_marker": marker}
        objects["table"]["pose"] = pose(2, -1, 0.35)
        if stop == "wall" or (stop == "new_wall" and env.chunk_step.called):
            objects["wall"] = wall
        return env.last_obs, scene

    def step(actions):
        if stop == "unknown" and env.chunk_step.call_count == 2:
            env.execution_unknown = True
            raise TimeoutError("second block acknowledgement lost")
        if stop != "stationary":
            xy[:] += np.array([-actions[0, 1], actions[0, 0]]) * 0.1
        return None, 0, False, False, {"executed_actions": len(actions)}

    cancel = Mock()
    if stop == "cancel":
        cancel.side_effect = [None, ToolCancelled("cancelled between blocks")]
    env.get_scene_state.side_effect, env.chunk_step.side_effect = observe, step
    move = BehaviorPrimitives(env, Mock(), cancel).navigate_to
    kwargs = {"object_name": "radio_0", "part_name": "toggle_marker"}
    result = move(**kwargs)
    data = result.data
    sent = [call.args[0] for call in env.chunk_step.call_args_list]
    assert data["requested_actions"] == sum(map(len, sent))
    assert len(sent) == blocks
    if stop == "unknown":
        assert result.execution_uncertain and data["executed_actions"] is None
        assert data["confirmed_executed_actions"] == len(sent[0])
        assert data.get("scene_step") is None and data.get("blocking_objects") is None
        for key in ("base_xy_world", "target_xyz_world", "target_distance_m"):
            assert data.get(key) is None
    else:
        assert data["executed_actions"] == data["requested_actions"]
    if stop == "cancel":
        assert data["error"]["code"] == "tool_cancelled"
    elif stop in {"wall", "new_wall"}:
        assert "wall" in data["blocking_objects"] and not data["reached"]
    elif stop == "stationary":
        assert not data["reached"] and data["target_xyz_world"] == pytest.approx(
            [1.95, -1, 0.78]
        )
        assert np.all(sent[0][0, :2] < 0)
        hold = np.r_[state[53:57], state[3:10], -0.75, state[28:35], 0.5]
        assert np.allclose(sent[0][:, 3:], hold)
        xy[:] = data["stance_xy_world"]
        nearest = np.clip(xy, table["min"][:2], table["max"][:2])
        assert np.linalg.norm(xy - nearest) > 0.402  # R1Pro base and wheel radius.
        env.chunk_step.reset_mock()
        arrived = move(**kwargs).data
        assert arrived["reached"] and arrived["executed_actions"] == 0
        env.chunk_step.assert_not_called()


def test_navigate_around_obstacle_to_reach_stance(env):
    _, scene = env.get_scene_state()
    xy = np.zeros(2)
    barrier = {"min": [1.2, -1.3, 0], "max": [1.6, 1.3, 1.8]}
    scene["objects"]["barrier"] = {"aabb_world": barrier}
    target = np.array([3.4, 0.0])

    def observe():
        scene["base_pose_world"] = [*xy, 0, 0, 0, 0, 1]
        scene["objects"]["radio_0"]["pose"] = [*(target - xy), 1, 0, 0, 0, 1]
        return env.last_obs, scene

    def drive(actions):
        for velocity in actions[:, :2]:
            xy[:] += velocity / 30
            if barrier["min"][0] - 0.43 <= xy[0] <= barrier["max"][0] + 0.43:
                assert abs(xy[1]) > 1.3 + 0.43
        return None, 0, False, False, {"executed_actions": len(actions)}

    env.get_scene_state.side_effect = observe
    env.chunk_step.side_effect = drive
    move = BehaviorPrimitives(env, Mock(), Mock()).navigate_to
    result = move(object_name="radio_0").data
    assert result["confirmed_executed_actions"] == env.chunk_step.call_count * 12
    assert result["reached"] and xy[0] > barrier["max"][0] + 0.43
    assert np.linalg.norm(xy - result["stance_xy_world"]) <= 0.035


@pytest.mark.parametrize(
    ("direction", "outcome"),
    [(1, "aligned"), (-1, "aligned"), (1, "stalled"), (-1, "truncated")],
)
def test_navigate_turns_in_place_to_face_target(env, direction, outcome):
    obs, scene = env.get_scene_state()
    torso_yaw = 0.38
    obs["states"][0, 56] = torso_yaw
    aligned_yaw = 0.8
    yaw = aligned_yaw - direction * 0.64

    def observe():
        bearing = aligned_yaw + torso_yaw - yaw
        scene["objects"]["radio_0"]["pose"] = [
            3 * np.cos(bearing),
            3 * np.sin(bearing),
            0.7,
            0,
            0,
            0,
            1,
        ]
        scene["base_pose_world"] = [1, 2, 0, 0, 0, np.sin(yaw / 2), np.cos(yaw / 2)]
        scene["scene_step"] = env.chunk_step.call_count
        return obs, scene

    def step(actions):
        nonlocal yaw
        assert np.all(actions[:, :2] == 0)
        turns = actions[:, 2]
        assert np.any(direction * turns > 0) and np.all(direction * turns >= 0)
        assert np.allclose(
            actions[:, 3:],
            np.r_[obs["states"][0, 53:57], np.zeros(7), -0.75, np.zeros(7), 0.5],
        )
        if outcome == "aligned":
            yaw = aligned_yaw
        env.truncated = outcome == "truncated"
        return (
            obs,
            0,
            False,
            env.truncated,
            {"executed_actions": 1 if env.truncated else len(actions)},
        )

    env.get_scene_state.side_effect, env.chunk_step.side_effect = observe, step
    face = BehaviorPrimitives(env, Mock(), Mock()).navigate_to
    data = face(object_name="radio_0", face_target=True).data
    env.chunk_step.assert_called_once()
    requested = len(env.chunk_step.call_args.args[0])
    assert data["requested_actions"] == requested
    assert data["executed_actions"] == (1 if outcome == "truncated" else requested)
    assert data["reached"] is (outcome == "aligned")
    if outcome == "aligned":
        assert abs(data["heading_error_deg"]) <= 6
        again = face(object_name="radio_0", face_target=True).data
        assert again["reached"] and again["executed_actions"] == 0
        env.chunk_step.assert_called_once()


def test_ik_rpc_uses_supplied_seed_without_stepping(monkeypatch):
    state = np.arange(61, dtype=np.float32)
    args = (state, "right", [0, 0, 0, 0, 0, 0, 1], [1, 2, 3], [90, 0, 0])
    solve = Mock(return_value=(state[28:35], None))
    monkeypatch.setattr("components.sim.behavior.env_server.solve_tcp_ik", solve)
    native = Mock()
    facade = BehaviorEnvFacade([native], env_meta={})
    rpc = Mock()
    rpc.call.side_effect = lambda method, args=(), **kw: facade._dispatch(
        method, args, {}
    )
    client = BehaviorEnvClient(
        rpc, expected_meta=facade.get_env_meta(), reset_on_connect=False
    )
    joints, residual = client.solve_tcp_ik(*args)
    np.testing.assert_array_equal(joints, state[28:35])
    assert residual is None
    solve.assert_called_once_with(*args)
    native.chunk_step.assert_not_called()


def test_unknown_execution_is_never_replayed():
    env = Mock()
    env.reset.return_value = ({}, {})
    env.chunk_step.side_effect = TimeoutError("unknown execution")
    facade = BehaviorEnvFacade([env], env_meta={})
    facade.reset()
    actions = np.zeros((2, 23))
    with pytest.raises(TimeoutError):
        facade.chunk_step(actions)
    with pytest.raises(RuntimeError):
        facade.chunk_step(actions)
    env.chunk_step.assert_called_once()


def test_shared_rpc_routes_each_round_to_its_own_slot():
    envs = [Mock(task_description=task) for task in ("turn on radio", "pick up trash")]
    for native in envs:
        native.reset.side_effect = lambda *, instance_ids: ({"id": instance_ids[0]}, {})
        native.chunk_step.return_value = (
            [{}],
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            [{}],
        )
    facade = BehaviorEnvFacade(envs, env_meta={})
    rpc = Mock()
    rpc.call.side_effect = lambda method, args=(), kwargs=None, **opts: (
        facade._dispatch(method, args, kwargs or {})
    )

    for instances in [(301, 302), (303, 304)]:
        clients = [
            BehaviorEnvClient(
                rpc,
                expected_meta={},
                slot=slot,
                instance_id=instance,
            )
            for slot, instance in enumerate(instances)
        ]
        assert [client.last_obs["id"] for client in clients] == list(instances)
        assert [client.get_task_language() for client in clients] == [
            env.task_description for env in envs
        ]
        clients[1].chunk_step(np.ones((1, 23)))

    envs[0].chunk_step.assert_not_called()
    assert envs[1].chunk_step.call_count == 2
    assert [native.reset.call_count for native in envs] == [2, 2]
