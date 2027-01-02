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
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rpent.cli.main import _build_argparser
from rpent.cli.policy import configure_policy, planner_policy
from rpent.components.env.action_spec import box_action_spec
from rpent.dashboard.events import NullDashboardEventSink
from rpent.tools import ToolResult
from rpent.tools.direct_action import direct_action_tool
from rpent.tools.robot.action_model import ActionModelProvider
from rpent.utils import templates


@pytest.fixture(params=["libero", "robocasa", "robotwin"])
def robot(request):
    return request.param


def make_primitive(robot, action_size=None, model=None):
    """Keep the real primitive and env client, replacing only RPC and rendering."""
    client_module = importlib.import_module(f"robots.{robot}.env_client")
    class_name = {"libero": "Libero", "robocasa": "RoboCasa", "robotwin": "RoboTwin"}[
        robot
    ]
    client_cls = getattr(client_module, class_name + "EnvClient")
    env = client_cls.__new__(client_cls)
    obs = {"states": np.zeros(8), "main_images": np.zeros((2, 2, 3), dtype=np.uint8)}
    info = {
        "executed_actions": 1,
        "episode_status": {
            "eval_success": False,
            "take_action_cnt": 1,
            "step_lim": 100,
            "actual_seed": 0,
        },
    }
    step_result = (
        (obs, 0.0, False, info)
        if robot == "robocasa"
        else (obs, 0.0, False, False, info)
    )
    size = action_size or {"libero": 7, "robocasa": 12, "robotwin": 14}[robot]
    specs = {"default": box_action_spec([-1] * size, [1] * size)}
    if robot == "robotwin":
        specs = {
            "qpos": box_action_spec([-np.inf] * size, [np.inf] * size),
            "ee": box_action_spec([-np.inf] * 16, [np.inf] * 16),
        }

    def call(method, **kwargs):
        if robot == "robotwin":
            if method == "env.get_env_meta":
                return {"seed": 0}
            if method == "env.reset":
                return obs, {**info, "instruction": "test task"}
        return specs if method == "env.get_action_spec" else step_result

    env._client = SimpleNamespace(call=Mock(side_effect=call))
    if robot == "robotwin":
        env = client_cls(env._client, expected_meta={"seed": 0})
    env.last_obs = obs
    env.last_reset_info = {}
    if robot != "robocasa":
        env.terminated = env.truncated = False
    if robot == "libero":
        from robots.libero.tools import LiberoPrimitives

        primitive = LiberoPrimitives(
            env,
            model,
            None,
            lambda: None,
            policy_kind="vla" if model is not None else None,
        )
    elif robot == "robocasa":
        from robots.robocasa.primitives import RoboCasaPrimitives

        primitive = RoboCasaPrimitives.__new__(RoboCasaPrimitives)
        primitive.env = env
        primitive._check_cancelled = lambda: None
        primitive._rldx = SimpleNamespace(desync=False)
        primitive._vla_desync = False
        primitive.action_model = (
            ActionModelProvider(
                "robocasa.rldx",
                primitive.rldx_skill,
                primitive.rldx_arm,
                model=model,
                env=env,
            )
            if model is not None
            else None
        )
        env.render_camera = lambda **kwargs: obs["main_images"]
    else:
        from robots.robotwin.primitives import RoboTwinPrimitives

        primitive = RoboTwinPrimitives(
            env=env, model=model, seed=0, check_cancelled=lambda: None
        )
    primitive.start_recording()
    return primitive


@pytest.mark.parametrize("enabled,no_am", [(False, False), (True, False), (True, True)])
def test_cli_factory_gates_tool_and_preserves_action_records(
    robot, enabled, no_am, monkeypatch, tmp_path
):
    module = importlib.import_module(f"robots.{robot}.toolkit")
    spec = importlib.import_module(f"robots.{robot}.robot_spec")
    class_name = {"libero": "Libero", "robocasa": "RoboCasa", "robotwin": "RoboTwin"}[
        robot
    ]
    toolkit_cls = getattr(module, class_name + "Toolkit")
    client = (
        None
        if no_am
        else SimpleNamespace(
            predict=lambda obs: [], reset=lambda: None, is_stateless=False
        )
    )
    primitive = make_primitive(robot, model=client)
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "MEMORY.md").write_text("Offline corpus")
    if robot == "robocasa":
        (tmp_path / "memory" / "global").mkdir()
        (tmp_path / "memory" / "global" / "GLOBAL_MEMORY.md").write_text(
            "# Offline global memory\n"
        )
    monkeypatch.setattr(templates, "get_output_dir", lambda: tmp_path)
    monkeypatch.setattr(module, "get_output_dir", lambda: tmp_path)
    if robot == "robotwin":

        def _fake_robotwin_primitives(**kwargs):
            primitive.model = kwargs.get("model")
            primitive.policy_kind = kwargs.get("policy_kind", "vla")
            return primitive

        monkeypatch.setattr(module, "RoboTwinPrimitives", _fake_robotwin_primitives)
    else:

        def _fake_init_primitives(self, **kwargs):
            if robot == "libero":
                primitive.model = kwargs.get("runtime_kwargs", {}).get("model")
            self._primitives = primitive

        monkeypatch.setattr(toolkit_cls, "init_primitives", _fake_init_primitives)

    def capture(self, *, command, result, elapsed_s):
        with self.state.record_step(
            state={}, command=command, result=result, elapsed_s=elapsed_s
        ):
            pass
        return ToolResult(data=result)

    monkeypatch.setattr(toolkit_cls, "get_env_state", capture)
    parser = _build_argparser()
    spec._add_cli_args(parser, use_dashboard=False)
    args = [
        "--robot",
        robot,
        "--seed",
        "0",
        "--memory-profile",
        "local",
        "--output-dir",
        str(tmp_path),
        "--memory-dir",
        str(tmp_path / "memory"),
    ]
    args += (
        ["--suite", "libero_spatial", "--task", "0"]
        if robot == "libero"
        else ["--task-name", "OpenDrawer" if robot == "robocasa" else "test_task"]
    )
    if enabled:
        args.append("--enable-direct-action")
    if no_am:
        args += ["--policy-mode", "code", "--no-am"]
        if robot == "libero":
            args += ["--libero-type", "standard"]
    args = parser.parse_args(args)
    robot_spec = spec.get_robot_spec()
    config = configure_policy(robot_spec.parse_config(args), args)
    runtime = {
        "libero": {"env": primitive.env, "model": client},
        "robotwin": {"env": primitive.env, "model": client},
        "robocasa": {"vla_client": client},
    }.get(robot, {})
    toolkit = spec.get_toolkit(
        runtime_kwargs=runtime,
        dashboard_events=NullDashboardEventSink(),
        config=config,
    )
    names = {definition.name for definition in toolkit.list_tools()}
    assert ("execute_action" in names) == enabled
    assert "move_to" in names
    model_tool = {
        "libero": "pi0_pick",
        "robocasa": "rldx_skill",
        "robotwin": "lingbot_act",
    }[robot]
    assert (model_tool in names) == (not no_am)
    if no_am:
        with planner_policy(toolkit, args, tmp_path, config.prompt_vars) as (
            _planner_tools,
            prompt_vars,
        ):
            prompt = robot_spec.prompts.render("system", variables=prompt_vars)
            assert "robo.move_to(" in prompt
            assert model_tool not in prompt
    values = [0.1] * {"libero": 7, "robocasa": 12, "robotwin": 14}[robot]
    result = toolkit.execute_tool("execute_action", {"values": values}).data
    if not enabled:
        assert "unknown tool" in result["error"]
        assert all(
            call.args[0] != "env.step"
            for call in primitive.env._client.call.call_args_list
        )
        return
    assert "error" not in result
    call = primitive.env._client.call.call_args
    assert call.args[0] == "env.step"
    np.testing.assert_array_equal(call.kwargs["args"][0], values)
    assert primitive.env.last_obs["main_images"].shape == (2, 2, 3)
    assert primitive.recorded_frame_count() == 1
    assert toolkit.state.latest_record().command == {
        "action": "execute_action",
        "values": values,
    }
    if robot == "libero":
        assert primitive._last_obs is primitive.env.last_obs
    elif robot == "robocasa":
        assert primitive._vla_desync is True
    else:
        assert primitive.native_actions == 1
        assert primitive.policy_actions == 0


@pytest.mark.parametrize("invalid", [[], [float("nan")], [float("inf")], [[0.0]]])
def test_invalid_action_never_reaches_environment(robot, invalid):
    primitive = make_primitive(robot)
    dim = {"libero": 7, "robocasa": 12, "robotwin": 14}[robot]
    values = invalid * dim
    with pytest.raises(ValueError):
        primitive.execute_action(values)
    assert all(
        call.args[0] != "env.step" for call in primitive.env._client.call.call_args_list
    )


@pytest.mark.parametrize("robot", ["libero", "robocasa"])
def test_out_of_range_controls_are_rejected(robot):
    primitive = make_primitive(robot)
    with pytest.raises(ValueError, match="environment.*bounds"):
        primitive.execute_action([1.1] * (7 if robot == "libero" else 12))
    assert all(
        call.args[0] != "env.step" for call in primitive.env._client.call.call_args_list
    )


def test_robotwin_ee_action_is_forwarded_with_its_native_type():
    primitive = make_primitive("robotwin")
    values = [0.1, 0.2, 0.3, 1, 0, 0, 0, 1] * 2
    primitive.execute_action(values, action_type="ee")
    call = primitive.env._client.call.call_args
    np.testing.assert_array_equal(call.kwargs["args"][0], values)
    assert call.kwargs["kwargs"] == {"action_type": "ee"}


def test_robotwin_rejects_wrong_layout_and_terminal_episode():
    primitive = make_primitive("robotwin")
    with pytest.raises(ValueError):
        primitive.execute_action([0] * 14, action_type="ee")
    primitive.env.terminated = True
    with pytest.raises(RuntimeError, match="terminal"):
        primitive.execute_action([0] * 14)
    assert all(
        call.args[0] != "env.step" for call in primitive.env._client.call.call_args_list
    )


def test_robocasa_reseeds_vla_after_direct_action():
    from robots.robocasa.rldx_skill import RLDXSkill

    primitive = make_primitive("robocasa")
    primitive.env.last_obs.update(
        {
            "language": "open drawer",
            "robot0_eef_pos": np.zeros(3),
            "robot0_base_pos": np.zeros(3),
            "robot0_base_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "robot0_gripper_qpos": np.zeros(2),
            "robot0_base_to_eef_pos": np.zeros(3),
            "robot0_base_to_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        }
    )
    primitive.env.grasp_contact = lambda: (False, None)
    primitive.env.check_success = lambda: False
    primitive.env.reassemble_env_action = lambda action: np.zeros(12)
    primitive.env.render_camera = lambda *args, **kwargs: np.zeros(
        (4, 4, 3), dtype=np.uint8
    )

    class _Vla:
        is_stateless = False

        def __init__(self) -> None:
            self.reset_flags: list[list[bool]] = []

        def reset(self) -> None:
            pass

        def get_modality_config(self) -> dict[str, object]:
            return {"video_delta_indices": [0], "hist_maxlen": 2}

        def predict(self, obs, options=None) -> dict[str, np.ndarray]:
            self.reset_flags.append(list((options or {}).get("reset_memory", [])))
            return {
                "action.end_effector_position": np.zeros((1, 1, 3)),
                "action.end_effector_rotation": np.zeros((1, 1, 3)),
                "action.gripper_close": np.zeros((1, 1, 1)),
                "action.base_motion": np.zeros((1, 1, 4)),
                "action.control_mode": np.zeros((1, 1, 1)),
            }

    vla = _Vla()
    primitive.action_model = ActionModelProvider(
        "robocasa.rldx",
        primitive.rldx_skill,
        primitive.rldx_arm,
        model=vla,
        env=primitive.env,
    )
    primitive._rldx = RLDXSkill(
        primitive.env, vla_client=vla, action_model=primitive.action_model
    )
    primitive._rldx.VLA_OBS_RES = 4
    primitive._rldx._unmap = lambda _fields: np.zeros(12)
    primitive._vla_desync = False

    primitive.execute_action([0.0] * 12)
    assert primitive._vla_desync is True
    kwargs = {
        "base_clip": None,
        "max_chunks": 1,
        "use_prompt": False,
        "prompt": "open drawer",
        "force_reset": False,
        "n_action_steps": 1,
        "settle_patience": 1,
        "settle_eps": 0.0,
    }
    primitive.run_rldx_skill(**kwargs)
    assert vla.reset_flags == [[True]]
    assert primitive._vla_desync is False
    primitive.run_rldx_skill(**kwargs)
    assert vla.reset_flags == [[True], [False]]


def test_cancelled_direct_action_does_not_step(robot):
    primitive = make_primitive(robot)
    primitive._check_cancelled = Mock(side_effect=RuntimeError("cancelled"))
    with pytest.raises(RuntimeError, match="cancelled"):
        primitive.execute_action(
            [0.0] * {"libero": 7, "robocasa": 12, "robotwin": 14}[robot]
        )
    assert all(
        call.args[0] != "env.step" for call in primitive.env._client.call.call_args_list
    )


@pytest.mark.parametrize("robot", ["libero", "robocasa"])
@pytest.mark.parametrize("size", [3, 9, 20])
def test_direct_action_uses_environment_dimensions(robot, size):
    primitive = make_primitive(robot, action_size=size)
    tool = direct_action_tool(primitive.env.action_specs, primitive.execute_action)
    values_schema = tool.input_schema["properties"]["values"]
    assert values_schema["minItems"] == values_schema["maxItems"] == size
    with pytest.raises(ValueError):
        tool.args_schema.model_validate({"values": [0.0] * (size + 1)})
    primitive.execute_action([0.25] * size)
    call = primitive.env._client.call.call_args
    assert call.args[0] == "env.step"
    np.testing.assert_array_equal(call.kwargs["args"][0], [0.25] * size)
    with pytest.raises(ValueError, match=f"{size} finite"):
        primitive.execute_action([0.0] * (size + 1))
    assert (
        sum(
            c.args[0] == "env.get_action_spec"
            for c in primitive.env._client.call.call_args_list
        )
        == 1
    )


def test_direct_action_uses_per_coordinate_environment_bounds():
    primitive = make_primitive("libero", action_size=3)
    primitive.env.action_specs = {
        "default": box_action_spec(
            [-2, 0, -np.inf],
            [2, 5, np.inf],
            controller="CUSTOM_CTRL",
            segments=[
                {
                    "name": "arm",
                    "kind": "joints",
                    "start": 0,
                    "end": 2,
                    "control_mode": "position",
                    "units": "rad",
                },
                {"name": "gripper", "kind": "gripper", "start": 2, "end": 3},
            ],
        )
    }
    primitive.execute_action([1.5, 4.0, -10.0])
    with pytest.raises(ValueError, match="environment.*bounds"):
        primitive.execute_action([1.5, -0.1, 0.0])
    assert (
        sum(c.args[0] == "env.step" for c in primitive.env._client.call.call_args_list)
        == 1
    )
    tool = direct_action_tool(primitive.env.action_specs, primitive.execute_action)
    assert "CUSTOM_CTRL" in tool.description
    assert "values[0:2]: arm" in tool.description
    assert "values[2]: gripper" in tool.description
    assert "Infinity" not in tool.description


def test_tool_action_types_come_from_environment():
    specs = {
        "velocity": box_action_spec(
            [-2] * 4,
            [2] * 4,
            controller="wheel_velocity",
            segments=[
                {
                    "name": "wheels",
                    "kind": "joints",
                    "start": 0,
                    "end": 4,
                    "units": "rad/s",
                }
            ],
        )
    }
    tool = direct_action_tool(specs, lambda **kwargs: ToolResult())
    assert tool.input_schema["properties"]["action_type"]["const"] == "velocity"
    assert (
        tool.args_schema.model_validate({"values": [0.0] * 4}).action_type == "velocity"
    )
    with pytest.raises(ValueError):
        tool.args_schema.model_validate({"values": [0.0] * 4, "action_type": "invalid"})
    assert tool.input_schema["properties"]["values"]["minItems"] == 4


def test_box_action_spec_rejects_malformed_segments():
    with pytest.raises(ValueError, match="missing indices"):
        box_action_spec(
            [-1, -1, -1],
            [1, 1, 1],
            segments=[{"name": "arm", "kind": "joints", "start": 0, "end": 2}],
        )
    with pytest.raises(ValueError, match="overlaps"):
        box_action_spec(
            [-1, -1, -1],
            [1, 1, 1],
            segments=[
                {"name": "a", "kind": "joints", "start": 0, "end": 2},
                {"name": "b", "kind": "gripper", "start": 1, "end": 3},
            ],
        )
    with pytest.raises(ValueError, match="duplicate action segment name"):
        box_action_spec(
            [-1, -1],
            [1, 1],
            segments=[
                {"name": "arm", "kind": "joints", "start": 0, "end": 1},
                {"name": "arm", "kind": "gripper", "start": 1, "end": 2},
            ],
        )
    with pytest.raises(ValueError, match="axes must list 2"):
        box_action_spec(
            [-1, -1],
            [1, 1],
            segments=[
                {
                    "name": "arm",
                    "kind": "pose",
                    "start": 0,
                    "end": 2,
                    "axes": ["x", "y", "z"],
                }
            ],
        )
    with pytest.raises(ValueError, match="axes must list 2"):
        box_action_spec(
            [-1, -1],
            [1, 1],
            segments=[
                {
                    "name": "arm",
                    "kind": "pose",
                    "start": 0,
                    "end": 2,
                    "axes": ["x", "   "],
                }
            ],
        )
    with pytest.raises(ValueError, match="must be finite"):
        box_action_spec(
            [-1],
            [1],
            segments=[
                {
                    "name": "g",
                    "kind": "gripper",
                    "start": 0,
                    "end": 1,
                    "open": float("inf"),
                }
            ],
        )


def test_box_action_spec_normalizes_numpy_scalars_and_sorts_segments():
    spec = box_action_spec(
        np.array([-1.0, -1.0, -1.0]),
        np.array([1.0, 1.0, 1.0]),
        controller=np.str_("CUSTOM"),
        segments=[
            {
                "name": np.str_("gripper"),
                "kind": np.str_("gripper"),
                "start": np.int64(2),
                "end": np.int32(3),
                "open": np.int64(-1),
                "close": np.int64(1),
                "flag": np.bool_(True),
            },
            {
                "name": np.str_("arm"),
                "kind": np.str_("pose"),
                "start": np.int64(0),
                "end": np.int64(2),
                "frame": np.str_("base"),
                "scale": np.float64(0.5),
                "units": {np.str_("position"): np.str_("m")},
            },
        ],
    )
    assert type(spec["controller"]) is str and spec["controller"] == "CUSTOM"
    assert [seg["name"] for seg in spec["segments"]] == ["arm", "gripper"]
    arm_seg, grip_seg = spec["segments"]
    assert type(arm_seg["start"]) is int and type(arm_seg["end"]) is int
    assert type(arm_seg["frame"]) is str
    assert type(arm_seg["scale"]) is float
    assert type(next(iter(arm_seg["units"].keys()))) is str
    assert type(arm_seg["units"]["position"]) is str
    assert type(grip_seg["open"]) is int
    assert type(grip_seg["flag"]) is bool
    json.dumps(spec, allow_nan=False)


def test_direct_action_tool_validates_external_specs_and_handles_optional_nulls():
    with pytest.raises(ValueError, match="non-empty mapping"):
        direct_action_tool({}, lambda **kwargs: ToolResult())
    with pytest.raises(ValueError, match="equal shape"):
        direct_action_tool(
            {"default": {"low": [-1.0, -1.0], "high": [1.0]}},
            lambda **kwargs: ToolResult(),
        )
    with pytest.raises(ValueError, match="missing indices"):
        direct_action_tool(
            {
                "default": {
                    "low": [-1.0, -1.0],
                    "high": [1.0, 1.0],
                    "segments": [
                        {"name": "arm", "kind": "joints", "start": 0, "end": 1}
                    ],
                }
            },
            lambda **kwargs: ToolResult(),
        )

    with pytest.raises(ValueError, match="not boolean"):
        box_action_spec([None, True], [1.0, 2.0])
    with pytest.raises(ValueError, match="not boolean"):
        box_action_spec([-1.0, 0.0], [1.0, False])

    # Minimal 1-D spec without segments renders singular unit cleanly and tolerates notes.
    minimal = direct_action_tool(
        {"default": {"low": [-1.0], "high": [1.0]}},
        lambda **kwargs: ToolResult(),
        segment_notes={"base_mode": "ignored without segments"},
    )
    assert "Layout 'default' (1 value):" in minimal.description

    # Misspelled segment_notes keys fail fast when segments are declared.
    with pytest.raises(ValueError, match="unknown action segment_notes keys"):
        direct_action_tool(
            {
                "default": box_action_spec(
                    [-1.0],
                    [1.0],
                    segments=[
                        {"name": "gripper", "kind": "gripper", "start": 0, "end": 1}
                    ],
                )
            },
            lambda **kwargs: ToolResult(),
            segment_notes={"typo_key": "never rendered"},
        )

    # Optional None / empty mapping fields never emit broken prose.
    sparse = box_action_spec(
        [-1.0] * 4,
        [1.0] * 4,
        segments=[
            {
                "name": "arm",
                "kind": "pose",
                "start": 0,
                "end": 1,
                "controller": None,
                "units": None,
                "input_min": None,
                "input_max": None,
                "output_min": None,
                "output_max": None,
            },
            {
                "name": "base",
                "kind": "base_velocity",
                "start": 1,
                "end": 4,
                "units": {},
            },
        ],
    )
    rendered = direct_action_tool(
        {"default": sparse}, lambda **kwargs: ToolResult()
    ).description
    assert "None" not in rendered
    assert "; ." not in rendered
    assert ".." not in rendered


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "explore,profile", [(False, "local"), (True, "local"), (False, "hf")]
)
def test_libero_prompt_matches_direct_action_enablement(
    enabled, explore, profile, tmp_path
):
    from robots.libero import robot_spec

    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "MEMORY.md").write_text("Offline memory")
    parser = _build_argparser()
    robot_spec._add_cli_args(parser, use_dashboard=False)
    args = parser.parse_args(
        [
            "--robot",
            "libero",
            "--suite",
            "libero_spatial",
            "--task",
            "0",
            "--memory-profile",
            profile,
            "--memory-dir",
            str(memory),
        ]
    )
    if profile == "hf":
        args.memory_dir = None
    args.enable_direct_action = enabled
    args.explore = explore
    config = robot_spec._parse_config(args)
    from robots.libero.prompt_bundle import system_prompt
    from rpent.prompt.utils import format_prompt

    variables = {**config.prompt_vars, "output_dir": tmp_path}
    prompt = format_prompt(system_prompt(variables), variables=variables)
    action = prompt.split("ACTION AND VERIFICATION", 1)[1].split(
        "RECOVERY AND BUDGET", 1
    )[0]
    assert ("`execute_action`" in action) is enabled
    assert ("`execute_action`" in prompt) is enabled
    assert ("without restarting" in prompt) is not explore
    assert ("Before `reset`" in prompt) is explore


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("mode", ["delta", "absolute"])
def test_libero_rpc_describes_active_controller(legacy, mode):
    from components.sim.libero.env_server import LiberoEnvFacade
    from rpent.tools.direct_action import direct_action_tool

    low, high = np.array([-2.0] * 6 + [-1.0]), np.array([2.0] * 6 + [1.0])
    arm = {
        "type": "OSC_POSE",
        "input_min": -2,
        "input_max": 2,
        "output_min": [-0.02] * 3 + [-0.25] * 3,
        "output_max": [0.02] * 3 + [0.25] * 3,
        "impedance_mode": "fixed",
        "input_ref_frame": "base",
        "input_type": mode,
        "control_delta": mode == "delta",
    }
    config = (
        {"controller_config": arm}
        if legacy
        else {"composite_controller_config": {"body_parts": {"right": arm}}}
    )
    attributes = {"action_spec": (low, high), "robot_configs": [config]}
    worker = SimpleNamespace(
        env_call=Mock(side_effect=lambda method, args, target: attributes[args[0]])
    )
    facade = LiberoEnvFacade(
        SimpleNamespace(env=SimpleNamespace(workers=[worker])), meta={}
    )
    specs = facade.get_action_spec()
    spec = specs["default"]
    assert "description" not in spec
    assert spec["controller"] == "OSC_POSE"
    assert spec["low"] == low.tolist()
    assert spec["high"] == high.tolist()
    json.dumps(specs, allow_nan=False)

    description = direct_action_tool(specs, lambda **kwargs: ToolResult()).description
    assert "[x, y, z, rx, ry, rz]" in description
    assert "values[6]: gripper" in description
    assert ("world" if legacy else "base") + " reference frame" in description
    assert mode + " control" in description
    assert "axis-angle" in description
    assert "-1 opens, +1 closes" in description
    assert "metres" in description and "radians" in description
    if mode == "delta":
        assert "0.02" in description and "0.25" in description
        assert "normalized" in description
    assert "env.get_action_spec" in facade._readonly_methods


@pytest.mark.parametrize(
    ("impedance_mode", "dim", "expected_names"),
    [
        ("variable_kp", 13, ["stiffness_gains", "arm", "gripper"]),
        ("variable", 19, ["damping_ratios", "stiffness_gains", "arm", "gripper"]),
    ],
)
def test_libero_rpc_exposes_variable_impedance_gain_segments(
    impedance_mode, dim, expected_names
):
    from components.sim.libero.env_server import LiberoEnvFacade

    low, high = np.full(dim, -1.0), np.full(dim, 1.0)
    arm = {
        "type": "OSC_POSE",
        "input_min": -1,
        "input_max": 1,
        "output_min": [-0.05] * 3 + [-0.5] * 3,
        "output_max": [0.05] * 3 + [0.5] * 3,
        "impedance_mode": impedance_mode,
        "input_ref_frame": "base",
        "input_type": "delta",
    }
    attributes = {
        "action_spec": (low, high),
        "robot_configs": [
            {"composite_controller_config": {"body_parts": {"right": arm}}}
        ],
    }
    worker = SimpleNamespace(
        env_call=Mock(side_effect=lambda method, args, target: attributes[args[0]])
    )
    facade = LiberoEnvFacade(
        SimpleNamespace(env=SimpleNamespace(workers=[worker])), meta={}
    )
    specs = facade.get_action_spec()
    names = [seg["name"] for seg in specs["default"]["segments"]]
    assert names == expected_names
    description = direct_action_tool(specs, lambda **kwargs: ToolResult()).description
    assert "stiffness_gains" in description
    assert f"values[{dim - 7}:{dim - 1}]: arm" in description


def test_libero_rpc_rejects_unsupported_impedance_mode():
    from components.sim.libero.env_server import LiberoEnvFacade

    attributes = {
        "action_spec": (np.full(7, -1.0), np.full(7, 1.0)),
        "robot_configs": [
            {
                "composite_controller_config": {
                    "body_parts": {
                        "right": {
                            "type": "OSC_POSE",
                            "impedance_mode": "unknown_mode",
                        }
                    }
                }
            }
        ],
    }
    worker = SimpleNamespace(
        env_call=Mock(side_effect=lambda method, args, target: attributes[args[0]])
    )
    facade = LiberoEnvFacade(
        SimpleNamespace(env=SimpleNamespace(workers=[worker])), meta={}
    )
    with pytest.raises(ValueError, match="unsupported LIBERO impedance_mode"):
        facade.get_action_spec()


@pytest.mark.parametrize("base_first", [False, True])
@pytest.mark.parametrize("mode", ["delta", "absolute"])
def test_robocasa_rpc_describes_active_layout(base_first, mode):
    from components.sim.robocasa.env_server import RoboCasaEnvFacade
    from robots.robocasa.toolkit import ROBOCASA_ACTION_SEGMENT_NOTES
    from rpent.tools.direct_action import direct_action_tool

    low, high = np.full(12, -1.0), np.full(12, 1.0)
    arm = SimpleNamespace(
        input_type=mode,
        input_ref_frame="base",
        input_min=np.full(6, -1),
        input_max=np.ones(6),
        output_min=np.array([-0.05] * 3 + [-0.5] * 3),
        output_max=np.array([0.05] * 3 + [0.5] * 3),
    )
    torso = SimpleNamespace(
        input_type=mode,
        input_min=np.array([-1]),
        input_max=np.array([1]),
        output_min=np.array([-0.05]),
        output_max=np.array([0.05]),
    )
    indexes = {"right": (0, 6), "right_gripper": (6, 7)}
    indexes.update(
        {"base": (7, 10), "torso": (10, 11)}
        if base_first
        else {"torso": (7, 8), "base": (8, 11)}
    )
    controller = SimpleNamespace(
        part_controllers={"right": arm, "torso": torso}, _action_split_indexes=indexes
    )
    facade = RoboCasaEnvFacade.__new__(RoboCasaEnvFacade)
    facade.env = SimpleNamespace(
        action_spec=(low, high),
        robots=[SimpleNamespace(composite_controller=controller)],
    )
    specs = facade.get_action_spec()
    spec = specs["default"]
    assert "description" not in spec
    assert spec["controller"] == "HYBRID_MOBILE_BASE"
    assert spec["low"] == low.tolist()
    assert spec["high"] == high.tolist()
    by_name = {seg["name"]: seg for seg in spec["segments"]}
    assert ("input_min" in by_name["right"]) is (mode == "delta")
    assert ("input_min" in by_name["torso"]) is (mode == "delta")
    assert by_name["base_mode"]["threshold"] == 0
    assert by_name["base_mode"]["positive"] == "previous_desired_pose"
    assert by_name["base_mode"]["non_positive"] == "current_achieved_pose"
    json.dumps(specs, allow_nan=False)

    description = direct_action_tool(
        specs,
        lambda **kwargs: ToolResult(),
        segment_notes=ROBOCASA_ACTION_SEGMENT_NOTES,
    ).description
    start, end = indexes["base"]
    assert f"values[{start}:{end}]: base [vx, vy, yaw_rate]" in description
    assert "metres/second" in description and "radians/second" in description
    assert "base reference frame" in description and "axis-angle" in description
    assert "values[11]: base_mode" in description
    assert '"threshold": 0' in description
    assert (
        "previous desired pose" in description
        and "current achieved pose" in description
    )
    assert "-1 opens, +1 closes" in description
    assert ("normalized inputs" in description) is (mode == "delta")
    assert ".." not in description

    # Agent-side description updates do not require changing or restarting the env server.
    custom = direct_action_tool(
        specs,
        lambda **kwargs: ToolResult(),
        segment_notes={"base_mode": "updated agent-side guidance"},
    ).description
    assert "updated agent-side guidance" in custom
    assert "previous desired pose" not in custom


def test_robolab_rpc_emits_structured_spec_and_agent_adds_droid_notes():
    from robots.robolab.env_server import RoboLabEnvFacade
    from robots.robolab.toolkit import ROBOLAB_ACTION_SEGMENT_NOTES

    facade = RoboLabEnvFacade(
        SimpleNamespace(
            action_bounds={"low": np.full(8, -1.0), "high": np.full(8, 1.0)}
        ),
        meta={"task": "demo", "seed": 0},
    )
    specs = facade.get_action_spec()
    spec = specs["default"]
    assert "description" not in spec
    assert spec["controller"] == "joint_position"
    assert [seg["name"] for seg in spec["segments"]] == ["arm", "gripper"]
    json.dumps(specs, allow_nan=False)

    rendered = direct_action_tool(
        specs,
        lambda **kwargs: ToolResult(),
        segment_notes=ROBOLAB_ACTION_SEGMENT_NOTES,
    ).description
    assert (
        "values[0:7]: arm: 7 position joints; radians; DROID arm joint positions."
        in rendered
    )
    assert "values[7]: gripper: DROID gripper command." in rendered
    assert "gripper command; DROID" not in rendered


def test_typed_dual_arm_specs_render_both_layouts_without_server_prose():
    specs = {
        "qpos": box_action_spec(
            [-np.inf] * 6 + [0.0] + [-np.inf] * 6 + [0.0],
            [np.inf] * 6 + [1.0] + [np.inf] * 6 + [1.0],
            controller="joint_waypoint",
            segments=[
                {
                    "name": "left_arm",
                    "kind": "joints",
                    "start": 0,
                    "end": 6,
                    "control_mode": "target",
                    "units": "rad",
                },
                {
                    "name": "left_gripper",
                    "kind": "gripper",
                    "start": 6,
                    "end": 7,
                    "open": 1,
                    "close": 0,
                },
                {
                    "name": "right_arm",
                    "kind": "joints",
                    "start": 7,
                    "end": 13,
                    "control_mode": "target",
                    "units": "rad",
                },
                {
                    "name": "right_gripper",
                    "kind": "gripper",
                    "start": 13,
                    "end": 14,
                    "open": 1,
                    "close": 0,
                },
            ],
        ),
        "ee": box_action_spec(
            [-np.inf] * 7 + [0.0] + [-np.inf] * 7 + [0.0],
            [np.inf] * 7 + [1.0] + [np.inf] * 7 + [1.0],
            controller="ee_waypoint",
            segments=[
                {
                    "name": "left_ee",
                    "kind": "pose",
                    "start": 0,
                    "end": 7,
                    "axes": ["x", "y", "z", "qw", "qx", "qy", "qz"],
                    "frame": "world",
                    "control_mode": "absolute",
                    "rotation": "quaternion_wxyz",
                    "units": {"position": "m"},
                },
                {
                    "name": "left_gripper",
                    "kind": "gripper",
                    "start": 7,
                    "end": 8,
                    "open": 1,
                    "close": 0,
                },
                {
                    "name": "right_ee",
                    "kind": "pose",
                    "start": 8,
                    "end": 15,
                    "axes": ["x", "y", "z", "qw", "qx", "qy", "qz"],
                    "frame": "world",
                    "control_mode": "absolute",
                    "rotation": "quaternion_wxyz",
                    "units": {"position": "m"},
                },
                {
                    "name": "right_gripper",
                    "kind": "gripper",
                    "start": 15,
                    "end": 16,
                    "open": 1,
                    "close": 0,
                },
            ],
        ),
    }
    tool = direct_action_tool(specs, lambda **kwargs: ToolResult())
    assert "Layout 'qpos' (joint_waypoint, 14 values):" in tool.description
    assert "values[0:6]: left_arm: 6 target joints; radians." in tool.description
    assert "values[6]: left_gripper: 1 opens, 0 closes." in tool.description
    assert "Layout 'ee' (ee_waypoint, 16 values):" in tool.description
    assert "quaternion wxyz" in tool.description
    assert "world reference frame" in tool.description
    assert "Infinity" not in tool.description
