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

"""User-facing SO-101 config, developer defaults, and RLinf adapter.

Users edit only ``example.yaml``: the follower's serial port and LeRobot
calibration ID, the cameras, the rest pose, and the VLA instruction. The
primitive-control knobs and the ``SO101ReachConfig`` values RPent tunes live
here and are applied over RLinf's dataclass defaults.

``load_runtime_config`` validates every user field it can check without
hardware. Serial ports, calibration files, and cameras are opened only when the
RLinf worker starts, so their errors surface there.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from robots.so101.contracts import (
    ARM_DOF,
    DEFAULT_GRIPPER_CERTAIN,
    DEFAULT_GRIPPER_EMPTY,
    JOINT_NAMES,
    MAIN_CAMERA,
    MAX_POLICY_PAN_RAD,
    RLINF_TASK_ID,
)

DEFAULT_CONFIG = Path(__file__).with_name("config") / "example.yaml"

_robot_config_path: Path | None = None
_PLACEHOLDER = re.compile(r"<[^<>]+>")

# Keys accepted in each section of the user YAML. A misspelled key would
# otherwise fall back to RLinf's default without any sign.
_ALLOWED_KEYS = {
    None: {"robot", "cameras", "workspace", "control", "vla", "perception"},
    "perception": {"wrist_calibration", "policy_mask"},
    "perception.policy_mask": {
        "sam3_endpoint",
        "gripper_points",
        "container_depth_m",
    },
    "robot": {
        "serial_port",
        "calibration_id",
        "max_relative_target",
        "disable_validate",
        "gripper_empty_opening",
        "gripper_certain_opening",
    },
    "cameras": {"type", "serials", "types"},
    "workspace": {
        "reset_joint_qpos",
        "reset_gripper_position",
        "joint_limit_low",
        "joint_limit_high",
    },
    "control": {"step_frequency"},
    "vla": {"instruction", "start_pans_rad"},
}


def set_robot_config_path(path: str | Path | None) -> None:
    """Record the ``--robot-config`` CLI value (``None`` when absent)."""
    global _robot_config_path
    _robot_config_path = Path(path).expanduser() if path else None


def get_robot_config_path(default: str | Path = DEFAULT_CONFIG) -> Path:
    """Return the ``--robot-config`` override, or the packaged example."""
    return Path(_robot_config_path or default)


# Primitive-control knobs consumed by the RPent SO-101 env server. RLinf has
# no equivalent fields, so these live here rather than in any RLinf dataclass.
CONTROL = {
    # Final joint error below which a primitive reports ``ok``. The servos use
    # proportional control only, so joints under gravity load settle short of
    # their target.
    "joint_tolerance_rad": 0.05,
    # Gripper error within which ``gripper_reached`` is reported; jaws stopped
    # by an object stay outside it.
    "gripper_tolerance": 0.05,
    # Shortest primitive trajectory; longer moves are slowed to the reset speed.
    "min_duration_s": 0.5,
    # Time for a full 0 to 1 gripper stroke. The gripper servo is slower than
    # the arm joints, and lerobot clamps every command to max_relative_target,
    # so a shorter trajectory stops before the jaws reach the target.
    "gripper_full_travel_s": 5.0,
}

# ``env.eval.override_cfg`` values RPent sets away from RLinf's
# ``SO101ReachConfig`` defaults; anything omitted keeps RLinf's default.
ENV_DEFAULTS = {
    # RPent records frames through EnvState instead of RLinf's viewer.
    "enable_camera_player": False,
    # The first motion is the reset RPent requests after connecting.
    "reset_on_init": False,
    # RLinf's SO-101 demonstrations are collected and evaluated at 15 Hz, so a
    # policy chunk must replay at the same rate.
    "step_frequency": 15.0,
}


@dataclass(frozen=True)
class SO101RuntimeConfig:
    """Generated RLinf adapter config and RPent primitive settings."""

    rlinf: DictConfig
    controller: dict[str, Any]


def load_mapping(path: str | Path) -> dict[str, Any]:
    """Load a robot YAML config as a plain dict."""
    config_path = Path(path).expanduser().resolve()
    raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(f"robot config must be a mapping: {config_path}")
    return raw


def strict_mapping(
    config_cls: type,
    mapping: dict[str, Any],
    *,
    where: str,
) -> dict[str, Any]:
    """Return ``mapping`` as a plain dict, rejecting keys not on ``config_cls``.

    Args:
        config_cls: The RLinf dataclass whose fields define the valid keys.
        mapping: The adapter keys built from the RPent YAML and defaults.
        where: Human-readable location for error messages.

    Raises:
        ValueError: listing the offending keys and the full valid key set.
    """
    valid = frozenset(f.name for f in dataclasses.fields(config_cls))
    unknown = sorted(set(mapping) - valid)
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {unknown}. Valid keys: {sorted(valid)}."
        )
    return dict(mapping)


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _per_camera_backends(
    fields: dict[str, Any],
    config_cls: type,
    camera_types: list[str] | None,
) -> dict[str, Any]:
    """Add ``camera_types`` only when the installed RLinf SO-101 config has it.

    Passing the field unconditionally made every launch fail on older
    checkouts, because ``strict_mapping`` rejects keys the dataclass does not
    declare.
    """
    if camera_types is None:
        return fields
    if "camera_types" not in {field.name for field in dataclasses.fields(config_cls)}:
        raise ValueError(
            "cameras.types needs an RLinf SO-101 build with the camera_types "
            "field; this checkout does not declare it. Use one camera backend "
            "for every camera, or update RLinf."
        )
    return {**fields, "camera_types": camera_types}


def _reject_unknown_keys(mapping: dict[str, Any], section: str | None) -> None:
    unknown = sorted(set(mapping) - _ALLOWED_KEYS[section])
    if unknown:
        where = "robot config" if section is None else section
        raise ValueError(
            f"{where}: unknown key(s) {unknown}. "
            f"Valid keys: {sorted(_ALLOWED_KEYS[section])}."
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string, got {value!r}")
    if _PLACEHOLDER.search(value):
        raise ValueError(f"{name} still contains a placeholder: {value!r}")
    return value.strip()


def _is_positive_number(value: Any) -> bool:
    return _is_number(value) and math.isfinite(value) and value > 0


def _optional_joint_vector(workspace: dict[str, Any], key: str) -> list[float] | None:
    value = workspace.get(key)
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or len(value) != ARM_DOF
        or not all(_is_number(item) and math.isfinite(item) for item in value)
    ):
        raise ValueError(
            f"workspace.{key} must list {ARM_DOF} finite joint values in radians, "
            f"got {value!r}"
        )
    return [float(item) for item in value]


def _camera_serials(cameras: dict[str, Any]) -> list[str]:
    serials = cameras.get("serials")
    if not isinstance(serials, list) or not serials:
        raise ValueError(
            f"cameras.serials must list at least the main camera ({MAIN_CAMERA}), "
            f"got {serials!r}"
        )
    for serial in serials:
        if not isinstance(serial, str):
            raise ValueError(
                f"cameras.serials[] must be strings, got {serial!r}; quote "
                "numeric serials in the YAML"
            )
    values = [_require_text(serial, "cameras.serials[]") for serial in serials]
    if len(set(values)) != len(values):
        raise ValueError(f"cameras.serials must not repeat a camera, got {values!r}")
    return values


def _camera_types(
    cameras: dict[str, Any], count: int, backends: frozenset[str]
) -> list[str] | None:
    """Read ``cameras.types``: one backend per serial, or ``None`` for one type.

    Cameras can need different backends: the wrist camera is a UVC device while
    an external RealSense relies on its SDK to keep auto exposure, which the UVC
    node does not expose.
    """
    types = cameras.get("types")
    if types is None:
        return None
    if not isinstance(types, list) or len(types) != count:
        raise ValueError(
            "cameras.types must list one backend per cameras.serials entry "
            f"({count}), got {types!r}"
        )
    for camera_type in types:
        if not isinstance(camera_type, str) or camera_type not in backends:
            raise ValueError(
                f"cameras.types[] must be one of {sorted(backends)}, got "
                f"{camera_type!r}"
            )
    return [str(item) for item in types]


def get_vla_instruction(path: str | Path | None = None) -> str | None:
    """Return ``vla.instruction`` from the robot config, if configured."""
    raw = load_mapping(path or get_robot_config_path())
    vla = raw.get("vla")
    if vla is None:
        return None
    instruction = _require_mapping(vla, "vla").get("instruction")
    return (
        None if instruction is None else _require_text(instruction, "vla.instruction")
    )


def get_gripper_openings(
    path: str | Path | None = None,
) -> tuple[float, float]:
    """Return ``(empty, certain)`` openings that separate a miss from a hold.

    The defaults were measured on the reference arm. Another gripper or
    LeRobot calibration can settle a clean close at a different opening, so
    ``robot.gripper_empty_opening`` and ``robot.gripper_certain_opening``
    override them. ``empty`` must be below ``certain`` and both inside 0..1.
    """
    raw = load_mapping(path or get_robot_config_path())
    robot = _require_mapping(raw.get("robot"), "robot")
    empty = robot.get("gripper_empty_opening", DEFAULT_GRIPPER_EMPTY)
    certain = robot.get("gripper_certain_opening", DEFAULT_GRIPPER_CERTAIN)
    for name, value in (
        ("gripper_empty_opening", empty),
        ("gripper_certain_opening", certain),
    ):
        if not _is_number(value) or not 0.0 < float(value) < 1.0:
            raise ValueError(
                f"robot.{name} must be an opening in (0, 1), got {value!r}"
            )
    if float(empty) >= float(certain):
        raise ValueError(
            "robot.gripper_empty_opening must be below "
            f"robot.gripper_certain_opening, got {empty!r} and {certain!r}"
        )
    return float(empty), float(certain)


def get_policy_start_pans(path: str | Path | None = None) -> list[float] | None:
    """Return ``vla.start_pans_rad``, the headings the checkpoint was trained on.

    ``None`` means the policy is not tied to particular start headings: no
    start pose is enforced and ``scan_table`` covers the arm's whole pan range.
    """
    raw = load_mapping(path or get_robot_config_path())
    vla = raw.get("vla")
    if vla is None:
        return None
    pans = _require_mapping(vla, "vla").get("start_pans_rad")
    if pans is None:
        return None
    if not isinstance(pans, (list, tuple)) or not pans:
        raise ValueError(
            f"vla.start_pans_rad must be a non-empty list of radians, got {pans!r}"
        )
    values = [float(pan) for pan in pans]
    for value in values:
        if not math.isfinite(value) or abs(value) > MAX_POLICY_PAN_RAD:
            raise ValueError(
                f"vla.start_pans_rad entry {value!r} is outside "
                f"+-{MAX_POLICY_PAN_RAD} rad"
            )
    return values


def get_wrist_calibration_path(path: str | Path | None = None) -> Path | None:
    """Return ``perception.wrist_calibration``, or ``None`` when not configured.

    A relative path resolves against the robot config's directory, so the
    calibration can sit next to the config it belongs to.
    """
    config_path = Path(path or get_robot_config_path()).expanduser()
    raw = load_mapping(config_path)
    perception = raw.get("perception")
    if perception is None:
        return None
    perception = _require_mapping(perception, "perception")
    _reject_unknown_keys(perception, "perception")
    value = perception.get("wrist_calibration")
    if value is None:
        return None
    calibration = Path(
        _require_text(value, "perception.wrist_calibration")
    ).expanduser()
    if not calibration.is_absolute():
        calibration = config_path.resolve().parent / calibration
    return calibration


@dataclass(frozen=True)
class PolicyMaskConfig:
    """``perception.policy_mask``: where SAM3 runs and where the gripper is."""

    sam3_endpoint: str
    gripper_points: tuple[tuple[int, int], ...]
    #: Depth of the containers, in metres. remember_container lands on the near
    #: table edge of a bin and steps half of this further in to reach its middle.
    container_depth_m: float = 0.14


def get_policy_mask_config(path: str | Path | None = None) -> PolicyMaskConfig | None:
    """Return ``perception.policy_mask``, or ``None`` when not configured."""
    config_path = Path(path or get_robot_config_path()).expanduser()
    perception = load_mapping(config_path).get("perception")
    if perception is None:
        return None
    raw = _require_mapping(perception, "perception").get("policy_mask")
    if raw is None:
        return None
    raw = _require_mapping(raw, "perception.policy_mask")
    _reject_unknown_keys(raw, "perception.policy_mask")
    points = raw.get("gripper_points")
    if not isinstance(points, list) or not points:
        raise ValueError(
            "perception.policy_mask.gripper_points must list [row, col] pixels"
        )
    for point in points:
        if not (
            isinstance(point, list)
            and len(point) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in point)
        ):
            raise ValueError(
                f"perception.policy_mask.gripper_points entries are [row, col]: {point!r}"
            )
    depth = raw.get("container_depth_m", 0.14)
    if not _is_number(depth) or not 0.0 < float(depth) < 0.4:
        raise ValueError(
            "perception.policy_mask.container_depth_m must be a number between "
            f"0 and 0.4, got {depth!r}"
        )
    return PolicyMaskConfig(
        sam3_endpoint=_require_text(
            raw.get("sam3_endpoint"), "perception.policy_mask.sam3_endpoint"
        ),
        gripper_points=tuple((int(r), int(c)) for r, c in points),
        container_depth_m=float(depth),
    )


def get_reset_joint_qpos(path: str | Path | None = None) -> list[float] | None:
    """Return ``workspace.reset_joint_qpos`` from the robot config, if present.

    The planner's tools measure poses against the arm's reset pose, which is
    what ``go_to_rest`` returns to. The environment server reads it from the
    same file, so reading it here keeps both sides on one value.
    """
    raw = load_mapping(path or get_robot_config_path())
    workspace = raw.get("workspace")
    if not isinstance(workspace, dict):
        return None
    return _optional_joint_vector(workspace, "reset_joint_qpos")


def load_runtime_config(
    path: str | Path | None,
    *,
    task_description: str,
) -> SO101RuntimeConfig:
    """Load the user YAML, apply developer defaults, and build the adapter."""
    # Keys are validated against RLinf's dataclasses; importing them here keeps
    # this module importable without RLinf.
    from rlinf.envs.real.so101 import SO101ReachConfig
    from rlinf.robotics.parts.cameras import Camera
    from rlinf.robotics.robots.so101 import SO101Config

    camera_backends = frozenset(Camera.backends())

    raw = load_mapping(path or get_robot_config_path())
    _reject_unknown_keys(raw, None)
    robot = _require_mapping(raw.get("robot"), "robot")
    cameras = _require_mapping(raw.get("cameras"), "cameras")
    workspace = _require_mapping(raw.get("workspace"), "workspace")
    control = _require_mapping(raw.get("control") or {}, "control")
    for section, mapping in (
        ("robot", robot),
        ("cameras", cameras),
        ("workspace", workspace),
        ("control", control),
    ):
        _reject_unknown_keys(mapping, section)
    if raw.get("vla") is not None:
        _reject_unknown_keys(_require_mapping(raw["vla"], "vla"), "vla")
    # The planner process loads the calibration file itself; this only rejects
    # a misspelled perception section before the hardware starts.
    get_wrist_calibration_path(path)
    get_policy_mask_config(path)
    get_gripper_openings(path)

    # Required so that turning the limit off is an explicit choice. RLinf's
    # SO-101 policy evaluation runs with null: a per-step clip makes the arm
    # and gripper lag the policy's chunk.
    if "max_relative_target" not in robot:
        raise ValueError(
            "robot.max_relative_target is required: a positive number of degrees, "
            "or null for no per-step limit"
        )
    max_relative_target = robot["max_relative_target"]
    if max_relative_target is not None and not _is_positive_number(max_relative_target):
        raise ValueError(
            "robot.max_relative_target must be a positive number of degrees or "
            f"null, got {max_relative_target!r}"
        )
    step_frequency = control.get("step_frequency", ENV_DEFAULTS["step_frequency"])
    if not _is_positive_number(step_frequency):
        raise ValueError(
            f"control.step_frequency must be a positive rate in Hz, got {step_frequency!r}"
        )
    disable_validate = robot.get("disable_validate", False)
    if not isinstance(disable_validate, bool):
        raise ValueError(
            f"robot.disable_validate must be true or false, got {disable_validate!r}"
        )
    serials = _camera_serials(cameras)
    camera_type = _require_text(cameras.get("type", "realsense"), "cameras.type")
    if camera_type not in camera_backends:
        raise ValueError(
            f"cameras.type must be one of {sorted(camera_backends)}, got "
            f"{camera_type!r}"
        )
    camera_types = _camera_types(cameras, len(serials), camera_backends)
    reset_joint_qpos = _optional_joint_vector(workspace, "reset_joint_qpos")
    if reset_joint_qpos is None:
        raise ValueError("workspace.reset_joint_qpos is required")
    reset_gripper = workspace.get("reset_gripper_position")
    if reset_gripper is not None and not (
        _is_number(reset_gripper)
        and math.isfinite(reset_gripper)
        and 0.0 <= reset_gripper <= 1.0
    ):
        raise ValueError(
            "workspace.reset_gripper_position must be an opening in [0, 1], "
            f"got {reset_gripper!r}"
        )
    limit_low = _optional_joint_vector(workspace, "joint_limit_low")
    limit_high = _optional_joint_vector(workspace, "joint_limit_high")
    if limit_low is not None and limit_high is not None:
        reversed_joints = [
            name
            for name, low, high in zip(JOINT_NAMES, limit_low, limit_high, strict=True)
            if low >= high
        ]
        if reversed_joints:
            raise ValueError(
                "workspace.joint_limit_low must be below joint_limit_high for "
                f"{reversed_joints}"
            )
    for key, limits, outside in (
        ("joint_limit_low", limit_low, lambda q, bound: q < bound),
        ("joint_limit_high", limit_high, lambda q, bound: q > bound),
    ):
        if limits is None:
            continue
        names = [
            name
            for name, q, bound in zip(
                JOINT_NAMES, reset_joint_qpos, limits, strict=True
            )
            if outside(q, bound)
        ]
        if names:
            raise ValueError(
                f"workspace.reset_joint_qpos lies outside workspace.{key} for {names}"
            )

    hardware_fields = {
        "serial_port": _require_text(robot.get("serial_port"), "robot.serial_port"),
        "calibration_id": _require_text(
            robot.get("calibration_id"), "robot.calibration_id"
        ),
        "max_relative_target": max_relative_target,
        "camera_serials": serials,
        "camera_type": camera_type,
        "disable_validate": disable_validate,
        "node_rank": 0,
    }
    hardware = strict_mapping(
        SO101Config,
        _per_camera_backends(hardware_fields, SO101Config, camera_types),
        where="cluster.node_groups[].hardware.configs[]",
    )
    env_overrides: dict[str, Any] = {
        **ENV_DEFAULTS,
        "step_frequency": float(step_frequency),
        "task_description": task_description,
        "reset_joint_qpos": reset_joint_qpos,
    }
    if reset_gripper is not None:
        env_overrides["reset_gripper_position"] = float(reset_gripper)
    if limit_low is not None:
        env_overrides["joint_limit_low"] = limit_low
    if limit_high is not None:
        env_overrides["joint_limit_high"] = limit_high
    override_cfg = strict_mapping(
        SO101ReachConfig, env_overrides, where="env.eval.override_cfg"
    )

    rlinf = OmegaConf.create(
        {
            "cluster": {
                "num_nodes": 1,
                "component_placement": {"env": {"node_group": "so101", "placement": 0}},
                "node_groups": [
                    {
                        "label": "so101",
                        "node_ranks": 0,
                        "hardware": {"type": "SO101", "configs": [hardware]},
                    }
                ],
            },
            "env": {
                "eval": {
                    "seed": 0,
                    "group_size": 1,
                    "auto_reset": False,
                    # Success is decided by the planner and operator; RLinf's
                    # joint-reach reward must not end a manipulation episode.
                    "ignore_terminations": True,
                    "use_fixed_reset_state_ids": False,
                    "max_episode_steps": None,
                    "no_gripper": False,
                    "main_image_key": MAIN_CAMERA,
                    "keyboard_reward_wrapper": None,
                    "video_cfg": {},
                    "init_params": {"id": RLINF_TASK_ID},
                    "override_cfg": override_cfg,
                }
            },
        }
    )
    return SO101RuntimeConfig(rlinf=rlinf, controller=dict(CONTROL))
