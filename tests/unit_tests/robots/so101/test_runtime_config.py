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

"""Offline tests for the SO-101 robot config adapter."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from robots.so101.runtime_config import (
    DEFAULT_CONFIG,
    get_gripper_openings,
    get_policy_mask_config,
    get_policy_start_pans,
    get_reset_joint_qpos,
    get_vla_instruction,
    load_runtime_config,
)


def test_yaml_builds_the_rlinf_so101_adapter(fake_rlinf_so101, write_robot_config):
    runtime = load_runtime_config(write_robot_config(), task_description="pick")

    node_group = runtime.rlinf.cluster.node_groups[0]
    assert node_group.hardware.type == "SO101"
    hardware = node_group.hardware.configs[0]
    assert hardware.serial_port == "/dev/serial/by-id/follower"
    assert hardware.calibration_id == "follower"
    assert hardware.camera_type == "uvc"
    assert list(hardware.camera_serials) == ["/dev/v4l/by-id/wrist"]

    env = runtime.rlinf.env.eval
    assert env.init_params.id == "SO101ReachEnv-v1"
    assert env.main_image_key == "wrist_1"
    assert env.ignore_terminations is True
    assert env.override_cfg.task_description == "pick"
    assert env.override_cfg.reset_on_init is False
    assert env.override_cfg.reset_gripper_position == 0.4
    assert "joint_limit_low" not in env.override_cfg
    # Policy chunks replay at the rate RLinf's SO-101 data is collected at.
    assert env.override_cfg.step_frequency == 15.0


def test_per_step_joint_limit_can_be_turned_off(fake_rlinf_so101, write_robot_config):
    """null matches RLinf's policy evaluation, which runs without the clip."""
    path = write_robot_config(lambda c: c["robot"].update(max_relative_target=None))
    runtime = load_runtime_config(path, task_description="pick")
    hardware = runtime.rlinf.cluster.node_groups[0].hardware.configs[0]
    assert hardware.max_relative_target is None


def test_hardware_validation_can_be_disabled(fake_rlinf_so101, write_robot_config):
    """Non-index0 UVC nodes such as a RealSense colour stream need this."""
    default = load_runtime_config(write_robot_config(), task_description="pick")
    path = write_robot_config(lambda c: c["robot"].update(disable_validate=True))
    disabled = load_runtime_config(path, task_description="pick")

    def flag(runtime):
        return runtime.rlinf.cluster.node_groups[0].hardware.configs[0].disable_validate

    assert flag(default) is False
    assert flag(disabled) is True


def test_control_rate_can_match_a_different_collection_rate(
    fake_rlinf_so101, write_robot_config
):
    path = write_robot_config(lambda c: c.update(control={"step_frequency": 30}))
    runtime = load_runtime_config(path, task_description="pick")
    assert runtime.rlinf.env.eval.override_cfg.step_frequency == 30.0


def test_packaged_example_config_is_a_template(fake_rlinf_so101):
    """The shipped example is a template: device values stay for the user."""
    import yaml

    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    assert "<" in raw["robot"]["serial_port"]
    assert "<" in raw["robot"]["calibration_id"]
    assert all("<" in serial for serial in raw["cameras"]["serials"])
    assert "<" in raw["vla"]["instruction"]
    with pytest.raises(ValueError, match="placeholder"):
        load_runtime_config(DEFAULT_CONFIG, task_description="pick")


@pytest.mark.parametrize(
    ("update", "error"),
    [
        (lambda c: c["robot"].pop("max_relative_target"), "max_relative_target"),
        (lambda c: c["robot"].update(max_relative_target=0), "max_relative_target"),
        (lambda c: c["robot"].update(serial_port=""), "serial_port"),
        (lambda c: c["robot"].update(disable_validate="yes"), "disable_validate"),
        (lambda c: c["cameras"].update(serials=[]), "main camera"),
        (lambda c: c["cameras"].update(serials=["<camera>"]), "placeholder"),
        (lambda c: c.update(control={"step_frequency": 0}), "step_frequency"),
        (lambda c: c["workspace"].pop("reset_joint_qpos"), "reset_joint_qpos"),
        (
            lambda c: c["workspace"].update(joint_limit_low=[0.0, 0.0]),
            "joint_limit_low",
        ),
        (
            lambda c: c["workspace"].update(joint_limit_low=[float("nan")] * 5),
            "finite",
        ),
        (
            lambda c: c["workspace"].update(
                joint_limit_low=[1.0] * 5, joint_limit_high=[-1.0] * 5
            ),
            "below joint_limit_high",
        ),
        (
            lambda c: c["workspace"].update(joint_limit_high=[0.5] * 5),
            "outside workspace.joint_limit_high",
        ),
        (
            lambda c: c["workspace"].update(reset_gripper_position=2.0),
            "reset_gripper_position",
        ),
        (
            lambda c: c["workspace"].update(reset_gripper_position="open"),
            "reset_gripper_position",
        ),
        (lambda c: c["cameras"].update(type="webcam"), "cameras.type"),
        (lambda c: c["cameras"].update(serials=[None]), "must be strings"),
        (lambda c: c["cameras"].update(serials=["/dev/a", "/dev/a"]), "repeat"),
        (
            lambda c: c["workspace"].update(reset_gripper_positon=0.1),
            "reset_gripper_positon",
        ),
        (lambda c: c["robot"].update(port="/dev/ttyACM0"), "unknown key"),
        (lambda c: c.update(controls={"step_frequency": 15}), "unknown key"),
        (lambda c: c["vla"].update(prompt="pick"), "unknown key"),
        (
            lambda c: c.update(control={"step_frequency": float("inf")}),
            "step_frequency",
        ),
    ],
)
def test_invalid_site_config_is_rejected_before_hardware(
    fake_rlinf_so101, write_robot_config, update, error
):
    with pytest.raises(ValueError, match=error):
        load_runtime_config(write_robot_config(update), task_description="pick")


def test_custom_joint_limits_reach_the_rlinf_config(
    fake_rlinf_so101, write_robot_config
):
    path = write_robot_config(
        lambda c: c["workspace"].update(
            joint_limit_low=[-2.0] * 5, joint_limit_high=[2.0] * 5
        )
    )
    env = load_runtime_config(path, task_description="pick").rlinf.env.eval
    assert list(env.override_cfg.joint_limit_low) == [-2.0] * 5
    assert list(env.override_cfg.joint_limit_high) == [2.0] * 5


def test_so101_does_not_import_another_robot_package():
    package = Path(__file__).resolve().parents[4] / "robots" / "so101"
    offenders = []
    for source in package.rglob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [
                f"{source.name}: {name}"
                for name in names
                if name.startswith("robots.") and not name.startswith("robots.so101")
            ]
    assert offenders == []


def test_vla_instruction_is_optional(write_robot_config):
    assert get_vla_instruction(write_robot_config()) == (
        "Pick up the object and place it in the box."
    )
    assert get_vla_instruction(write_robot_config(lambda c: c.pop("vla"))) is None


def test_camera_types_is_only_sent_to_an_rlinf_build_that_has_it():
    """Older RLinf checkouts must still load a config without per-camera types."""
    from dataclasses import dataclass

    from robots.so101 import runtime_config as rc

    @dataclass
    class WithField:
        camera_types: list[str] | None = None

    @dataclass
    class WithoutField:
        pass

    assert rc._per_camera_backends({"a": 1}, WithField, ["uvc"]) == {
        "a": 1,
        "camera_types": ["uvc"],
    }
    assert rc._per_camera_backends({"a": 1}, WithField, None) == {"a": 1}
    with pytest.raises(ValueError, match="camera_types"):
        rc._per_camera_backends({"a": 1}, WithoutField, ["uvc"])


def test_camera_backends_come_from_the_installed_rlinf(
    fake_rlinf_so101, write_robot_config
):
    """A driver RLinf registers, such as ``v4l2``, needs no RPent change."""

    def v4l2(config):
        config["cameras"].update(serials=["/dev/v4l/by-path/wrist"], types=["v4l2"])

    runtime = load_runtime_config(write_robot_config(v4l2), task_description="pick")
    hardware = runtime.rlinf.cluster.node_groups[0].hardware.configs[0]
    assert list(hardware.camera_types) == ["v4l2"]


def test_policy_start_pans_are_optional_and_bounded(write_robot_config):
    """A general policy declares no headings; a trained one declares its own."""
    assert get_policy_start_pans(write_robot_config()) is None

    declared = write_robot_config(
        lambda c: c["vla"].update(start_pans_rad=[-0.9, 0.0, 0.9])
    )
    assert get_policy_start_pans(declared) == [-0.9, 0.0, 0.9]

    beyond = write_robot_config(lambda c: c["vla"].update(start_pans_rad=[2.5]))
    with pytest.raises(ValueError, match="outside"):
        get_policy_start_pans(beyond)


def test_per_camera_backends_reach_the_rlinf_config(
    fake_rlinf_so101, write_robot_config
):
    """A UVC wrist camera can sit beside a RealSense external view."""

    def per_camera(config):
        config["cameras"].update(
            serials=["/dev/v4l/by-id/wrist", "409122274720"],
            types=["uvc", "realsense"],
        )

    runtime = load_runtime_config(
        write_robot_config(per_camera), task_description="pick"
    )
    hardware = runtime.rlinf.cluster.node_groups[0].hardware.configs[0]
    assert list(hardware.camera_types) == ["uvc", "realsense"]
    assert list(hardware.camera_serials) == ["/dev/v4l/by-id/wrist", "409122274720"]


def test_camera_types_must_cover_every_serial(fake_rlinf_so101, write_robot_config):
    def mismatched(config):
        config["cameras"].update(
            serials=["/dev/v4l/by-id/wrist", "409122274720"], types=["uvc"]
        )

    with pytest.raises(ValueError, match="one backend per cameras.serials"):
        load_runtime_config(write_robot_config(mismatched), task_description="pick")


def test_camera_types_reject_an_unknown_backend(fake_rlinf_so101, write_robot_config):
    def unknown(config):
        config["cameras"].update(
            serials=["/dev/v4l/by-id/wrist", "409122274720"],
            types=["uvc", "kinect"],
        )

    with pytest.raises(ValueError, match="cameras.types"):
        load_runtime_config(write_robot_config(unknown), task_description="pick")


def test_reset_pose_is_readable_for_the_planner_tools(write_robot_config):
    assert get_reset_joint_qpos(write_robot_config()) == [0.0, -1.7, 1.6, 1.1, 0.0]
    assert (
        get_reset_joint_qpos(
            write_robot_config(lambda c: c["workspace"].pop("reset_joint_qpos"))
        )
        is None
    )


def test_policy_mask_config_is_read_and_validated(write_robot_config):
    assert get_policy_mask_config(write_robot_config()) is None

    def enable(config):
        config["perception"] = {
            "policy_mask": {
                "sam3_endpoint": "http://127.0.0.1:18202",
                "gripper_points": [[430, 240], [420, 400]],
            }
        }

    mask = get_policy_mask_config(write_robot_config(enable))
    assert mask.gripper_points == ((430, 240), (420, 400))

    def no_points(config):
        enable(config)
        config["perception"]["policy_mask"]["gripper_points"] = [[430]]

    with pytest.raises(ValueError, match="gripper_points"):
        get_policy_mask_config(write_robot_config(no_points))

    def typo(config):
        enable(config)
        config["perception"]["policy_mask"]["prompts"] = ["x"]

    with pytest.raises(ValueError, match="prompts"):
        get_policy_mask_config(write_robot_config(typo))


def test_gripper_openings_default_and_override(write_robot_config):
    assert get_gripper_openings(write_robot_config()) == (0.045, 0.09)

    path = write_robot_config(
        lambda c: c["robot"].update(
            gripper_empty_opening=0.12, gripper_certain_opening=0.2
        )
    )
    assert get_gripper_openings(path) == (0.12, 0.2)

    reversed_openings = write_robot_config(
        lambda c: c["robot"].update(
            gripper_empty_opening=0.2, gripper_certain_opening=0.1
        )
    )
    with pytest.raises(ValueError, match="below"):
        get_gripper_openings(reversed_openings)


def test_policy_start_pans_use_the_pan_joint_range(write_robot_config):
    accepted = write_robot_config(
        lambda c: c["vla"].update(start_pans_rad=[-1.9, 0.0, 1.9])
    )
    assert get_policy_start_pans(accepted) == [-1.9, 0.0, 1.9]

    rejected = write_robot_config(lambda c: c["vla"].update(start_pans_rad=[2.0]))
    with pytest.raises(ValueError, match="1.9"):
        get_policy_start_pans(rejected)
