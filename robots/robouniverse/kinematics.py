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

"""Case-calibrated Cartesian targets for RoboUniverse's native joint API."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from components.tools.r1.geometry import Coordinates, rotation_from_wxyz, rpy_of

_ARM_NAMES = {"franka": ("arm",), "agilex": ("left", "right")}
_JOINT_COUNTS = {"franka": 7, "agilex": 6}
_TRANSLATION_TOLERANCE_M = 0.005
_ROTATION_TOLERANCE_RAD = 0.05
_ROTATION_WEIGHT_M_PER_RAD = 0.15
_POSTURE_WEIGHT = 1e-3
_WAYPOINT_TRANSLATION_M = 0.04
_WAYPOINT_ROTATION_RAD = 0.2
_WAYPOINT_JOINT_LIMIT = 0.65
_MAX_WAYPOINTS = 24
_MODELS = Path(__file__).with_name("models")
_FRANKA_TCP_QUAT = [2**-0.5, 0.0, 0.0, 2**-0.5]


@dataclass(frozen=True)
class PoseResidual:
    """Errors against an absolute TCP target in native distance and angle units."""

    position_error_m: float
    rotation_error_rad: float

    @property
    def normalized(self) -> float:
        """Return the larger error relative to its acceptance tolerance."""
        return max(
            self.position_error_m / _TRANSLATION_TOLERANCE_M,
            self.rotation_error_rad / _ROTATION_TOLERANCE_RAD,
        )

    @property
    def within_tolerance(self) -> bool:
        """Return whether both pose errors meet the execution tolerance."""
        return self.normalized <= 1.0


class NoIKSolution(ValueError):
    """No attempted seed yielded a target within the execution tolerance."""

    def __init__(self, residual: PoseResidual) -> None:
        self.residual = residual
        super().__init__(
            "TCP target is unreachable within tolerance; target pose is outside workspace "
            "or constrained by joint limits "
            f"({residual.position_error_m:.4f} m, {residual.rotation_error_rad:.3f} rad)"
        )


def _vector(value: Any, count: int, label: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (count,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} must have {count} finite values")
    return vector


def _rotation(value: Any, label: str) -> Rotation:
    quaternion = _vector(value, 4, label)
    if not np.isclose(np.linalg.norm(quaternion), 1.0, rtol=0, atol=1e-6):
        raise ValueError(f"{label} must be a unit quaternion in WXYZ order")
    return rotation_from_wxyz(quaternion)


@dataclass(frozen=True)
class _Joint:
    offset: np.ndarray
    rotation: Rotation
    axis: np.ndarray | None
    unit: str | None


def _parse_chain(urdf: Path, base: str, tip: str) -> list[_Joint]:
    robot = ET.parse(urdf).getroot()
    links = {link.attrib["name"] for link in robot.findall("link")}
    if base == tip or base not in links or tip not in links:
        raise ValueError("URDF base_link and tip_link must identify different links")
    by_child: dict[str, ET.Element] = {}
    for joint in robot.findall("joint"):
        child = joint.find("child")
        if child is None or child.attrib["link"] in by_child:
            raise ValueError("URDF requires a single joint parent per link")
        by_child[child.attrib["link"]] = joint

    chain = []
    visited = set()
    link = tip
    while link != base:
        joint = by_child.get(link)
        if joint is None or link in visited:
            raise ValueError("URDF tip_link must descend from base_link")
        visited.add(link)
        origin = joint.find("origin")
        attributes = {} if origin is None else origin.attrib
        xyz = _vector(attributes.get("xyz", "0 0 0").split(), 3, "joint origin xyz")
        rpy = _vector(attributes.get("rpy", "0 0 0").split(), 3, "joint origin rpy")
        kind = joint.attrib["type"]
        if kind == "fixed":
            unit, axis = None, None
        elif (
            kind in {"revolute", "continuous", "prismatic"}
            and joint.find("mimic") is None
        ):
            unit = "m" if kind == "prismatic" else "rad"
            axis_element = joint.find("axis")
            axis_value = "1 0 0" if axis_element is None else axis_element.attrib["xyz"]
            axis = _vector(axis_value.split(), 3, "URDF joint axis")
            norm = np.linalg.norm(axis)
            if norm < 1e-8:
                raise ValueError("URDF joint axis must be nonzero")
            axis /= norm
        else:
            raise ValueError(
                f"Unsupported URDF joint on the arm chain: {joint.attrib['name']}"
            )
        chain.append(_Joint(xyz, Rotation.from_euler("xyz", rpy), axis, unit))
        parent = joint.find("parent")
        if parent is None:
            raise ValueError("URDF joint has no parent link")
        link = parent.attrib["link"]

    return list(reversed(chain))


@dataclass(frozen=True)
class _Arm:
    chain: list[_Joint]
    indices: list[int]
    mount: np.ndarray
    mount_rotation: Rotation
    tcp_offset: np.ndarray
    tcp_rotation: Rotation
    fingers: list[int]
    closed: np.ndarray
    opened: np.ndarray

    def fk(self, joints: np.ndarray) -> tuple[np.ndarray, Rotation]:
        position, rotation = self.mount, self.mount_rotation
        values = iter(joints)
        for joint in self.chain:
            position = position + rotation.apply(joint.offset)
            rotation = rotation * joint.rotation
            if joint.unit is None:
                continue
            assert joint.axis is not None
            motion = joint.axis * next(values)
            if joint.unit == "rad":
                rotation = rotation * Rotation.from_rotvec(motion)
            else:
                position = position + rotation.apply(motion)
        return position + rotation.apply(self.tcp_offset), rotation * self.tcp_rotation


def _load_arm(
    definition: Mapping[str, Any],
    directory: Path,
    joint_index: Mapping[str, int],
    units: Sequence[str],
    lower: np.ndarray,
    upper: np.ndarray,
    joint_count: int,
) -> _Arm:
    urdf = directory / Path(definition["urdf"]).expanduser()
    chain = _parse_chain(urdf, definition["base_link"], definition["tip_link"])
    chain_units = [joint.unit for joint in chain if joint.unit is not None]
    indices = [joint_index[name] for name in definition["joint_names"]]
    gripper = definition["gripper"]
    fingers = [joint_index[name] for name in gripper["joint_names"]]
    if (
        len(indices) != joint_count
        or len(chain_units) != joint_count
        or len(fingers) not in (1, 2)
    ):
        raise ValueError(
            "URDF and joint mappings must match the native arm and gripper"
        )
    if chain_units != [units[i] for i in indices] or any(
        units[i] != "m" for i in fingers
    ):
        raise ValueError("URDF joint and gripper units must match native joint units")
    closed = _vector(gripper["closed"], len(fingers), "closed finger targets")
    opened = _vector(gripper["open"], len(fingers), "open finger targets")
    for endpoint in (closed, opened):
        if np.any(endpoint < lower[fingers]) or np.any(endpoint > upper[fingers]):
            raise ValueError(
                "Gripper calibration targets must be inside native joint limits"
            )
    if np.any(np.abs(opened - closed) < 1e-8):
        raise ValueError("Both gripper joints need distinct open and closed targets")
    return _Arm(
        chain,
        indices,
        _vector(definition["mount_xyz_m"], 3, "mount xyz"),
        _rotation(definition["mount_quat_wxyz"], "mount orientation"),
        _vector(definition["tcp_xyz_m"], 3, "TCP xyz"),
        _rotation(definition["tcp_quat_wxyz"], "TCP orientation"),
        fingers,
        closed,
        opened,
    )


def _horizontal_forward(forward: np.ndarray) -> np.ndarray:
    projected = forward.copy()
    projected[2] = 0.0
    norm = np.linalg.norm(projected)
    if norm < 1e-8:
        raise ValueError(
            "Robot mounting frame must provide a horizontal forward direction"
        )
    return projected / norm


def _mounting_frame(
    arms: dict[str, _Arm],
    forward_in_world: Any,
    *,
    table_top_z_m: float | None = None,
) -> Coordinates:
    up = np.array([0.0, 0.0, 1.0])
    origin = np.mean([arm.mount for arm in arms.values()], axis=0)
    if forward_in_world is None:
        forwards = [
            _horizontal_forward(arm.mount_rotation.apply([1, 0, 0]))
            for arm in arms.values()
        ]
        forward = forwards[0]
        if len(forwards) == 2 and float(forward @ forwards[1]) < 1 - 1e-4:
            raise ValueError(
                "Nonparallel arm mounts require a calibrated forward_in_world"
            )
    else:
        forward = _horizontal_forward(
            _vector(forward_in_world, 3, "shared frame forward")
        )
    basis = np.column_stack((forward, np.cross(up, forward), up))
    table_height_m: float | None = None
    if table_top_z_m is not None and np.isfinite(table_top_z_m):
        table_height_m = float(table_top_z_m - origin[2])
    return Coordinates(
        origin,
        basis,
        table_height_m=table_height_m,
        tcp="calibrated_grasp_tcp",
    )


def _workspace_horizontal_delta(
    mounts: Mapping[str, Any],
    origin: np.ndarray,
    meta: Mapping[str, Any] | None = None,
) -> np.ndarray | None:
    """Resolve horizontal vector from dual-arm mount midpoint to scene workspace."""
    candidates: list[Any] = []
    if meta is not None and meta.get("workspace_xyz_m") is not None:
        candidates.append(meta["workspace_xyz_m"])
    for side in ("left", "right"):
        arm_mount = mounts.get(side)
        if (
            isinstance(arm_mount, Mapping)
            and arm_mount.get("workspace_xyz_m") is not None
        ):
            candidates.append(arm_mount["workspace_xyz_m"])
            break
    for raw in candidates:
        try:
            ws = _vector(raw, 3, "workspace xyz")
        except ValueError:
            continue
        delta = ws - origin
        delta[2] = 0.0
        if float(np.linalg.norm(delta)) >= 0.06:
            return delta
    # Fallback: measured initial wrist tip midpoint when both tips are available.
    left_tip = (
        mounts.get("left", {}).get("tip_xyz_m")
        if isinstance(mounts.get("left"), Mapping)
        else None
    )
    right_tip = (
        mounts.get("right", {}).get("tip_xyz_m")
        if isinstance(mounts.get("right"), Mapping)
        else None
    )
    if left_tip is not None and right_tip is not None:
        try:
            tip_mid = 0.5 * (
                _vector(left_tip, 3, "left tip") + _vector(right_tip, 3, "right tip")
            )
            delta = tip_mid - origin
            delta[2] = 0.0
            if float(np.linalg.norm(delta)) >= 0.08:
                return delta
        except ValueError:
            pass
    return None


def _infer_dual_arm_forward(
    mounts: Mapping[str, Any], meta: Mapping[str, Any] | None = None
) -> list[float] | None:
    """Infer a horizontal general-frame +X direction toward the workspace for dual-arm mounts."""
    rot_l = _rotation(mounts["left"]["mount_quat_wxyz"], "left mount orientation")
    rot_r = _rotation(mounts["right"]["mount_quat_wxyz"], "right mount orientation")
    f_l = _horizontal_forward(rot_l.apply([1.0, 0.0, 0.0]))
    f_r = _horizontal_forward(rot_r.apply([1.0, 0.0, 0.0]))
    p_l = _vector(mounts["left"]["mount_xyz_m"], 3, "left mount xyz")
    p_r = _vector(mounts["right"]["mount_xyz_m"], 3, "right mount xyz")
    origin = 0.5 * (p_l + p_r)
    lateral = p_l - p_r
    lateral[2] = 0.0
    lat_norm = float(np.linalg.norm(lateral))
    u_lat = lateral / lat_norm if lat_norm >= 1e-6 else None
    n_pos = None
    if u_lat is not None:
        raw_n = np.cross(u_lat, np.array([0.0, 0.0, 1.0]))
        n_pos = raw_n / np.linalg.norm(raw_n)
    ws_delta = _workspace_horizontal_delta(mounts, origin, meta)

    if float(f_l @ f_r) >= 1.0 - 1e-4:
        # Normal parallel mounts face perpendicular to the inter-arm baseline.
        # Only override when arm_base links were left collinear with the baseline
        # (e.g. yaw=0 along X while joint1=+-pi/2 turns both arms into +-Y workspace).
        if u_lat is None or abs(float(f_l @ u_lat)) <= 0.75:
            return None
        if n_pos is not None:
            if ws_delta is not None:
                proj = float(ws_delta @ n_pos)
                if abs(proj) > 0.06 and abs(proj) > abs(float(ws_delta @ f_l)):
                    return ((-n_pos) if proj < 0.0 else n_pos).tolist()
                if abs(float(ws_delta @ f_l)) > abs(proj) + 0.06:
                    return None
                if proj < 0.0:
                    return (-n_pos).tolist()
            return n_pos.tolist()
        return None

    bisect = f_l + f_r
    bisect[2] = 0.0
    bisect_norm = float(np.linalg.norm(bisect))
    if bisect_norm >= 0.35:
        u_bisect = bisect / bisect_norm
        if u_lat is None or abs(float(u_bisect @ u_lat)) <= 0.75:
            if ws_delta is not None and float(ws_delta @ u_bisect) < -0.10:
                return (-u_bisect).tolist()
            return u_bisect.tolist()

    if n_pos is not None:
        if ws_delta is not None and float(ws_delta @ n_pos) < -0.08:
            return (-n_pos).tolist()
        return n_pos.tolist()
    return f_l.tolist()


def _resolve_arm_joint_names(
    native_names: Sequence[str],
    native_indices: Mapping[str, int],
    native_units: Sequence[str],
    robot: str,
    arm: str,
) -> tuple[list[str], list[str]]:
    if robot == "franka":
        joints: list[str] = []
        for i in range(1, 8):
            exact = f"panda_joint{i}"
            if exact in native_indices:
                joints.append(exact)
                continue
            matched = next(
                (
                    n
                    for n in native_names
                    if re.fullmatch(rf"(?:.*[_/])?panda[_/]joint{i}", n)
                ),
                None,
            )
            if matched is None:
                raise KeyError(exact)
            joints.append(matched)
        fingers = [
            f
            for f in ("panda_finger_joint1", "panda_finger_joint2")
            if f in native_indices
        ]
        if not fingers:
            fingers = [
                n
                for n in native_names
                if re.fullmatch(r"(?:.*[_/])?panda[_/]finger[_/]joint[12]", n)
                and native_units[native_indices[n]] == "m"
            ][:2]
        if not fingers:
            raise KeyError("panda_finger_joint1")
        return joints, fingers

    joints = []
    for i in range(1, 7):
        for cand in (f"{arm}_joint{i}", f"{arm}/joint{i}"):
            if cand in native_indices:
                joints.append(cand)
                break
        else:
            matched = next(
                (
                    n
                    for n in native_names
                    if re.fullmatch(rf"(?:.*[_/])?{re.escape(arm)}[_/]joint{i}", n)
                ),
                None,
            )
            if matched is None:
                raise KeyError(f"{arm}_joint{i}")
            joints.append(matched)

    fingers = []
    for pair in (
        (f"{arm}_joint7", f"{arm}_joint8"),
        (f"{arm}/joint7", f"{arm}/joint8"),
    ):
        if all(f in native_indices for f in pair):
            fingers = list(pair)
            break
    if not fingers:
        fingers = [
            n
            for n in native_names
            if re.fullmatch(
                rf"(?:.*[_/])?{re.escape(arm)}[_/](?:joint[78]|gripper[_/]joint\d+|finger[_/]joint\d+)",
                n,
            )
            and native_units[native_indices[n]] == "m"
        ][:2]
    if not fingers:
        raise KeyError(f"{arm}_joint7")
    return joints, fingers


def _extract_table_top_z_m(
    meta: Mapping[str, Any], mounts: Mapping[str, Any] | None = None
) -> float | None:
    raw = meta.get("table_top_z_m")
    if raw is not None:
        try:
            val = float(raw)
            if np.isfinite(val):
                return val
        except (TypeError, ValueError):
            pass
    if isinstance(mounts, Mapping):
        for entry in mounts.values():
            if isinstance(entry, Mapping) and entry.get("table_top_z_m") is not None:
                try:
                    val = float(entry["table_top_z_m"])
                    if np.isfinite(val):
                        return val
                except (TypeError, ValueError):
                    continue
    return None


def _default_config(
    meta: Mapping[str, Any], mounts: Mapping[str, Any], forward_in_world: Any = None
) -> dict:
    robot = meta["robot"]
    definitions = {}
    native_names = list(meta["joint_names"])
    native_units = list(meta["joint_units"])
    native_indices = {name: index for index, name in enumerate(native_names)}
    for arm in _ARM_NAMES[robot]:
        joints, fingers = _resolve_arm_joint_names(
            native_names, native_indices, native_units, robot, arm
        )
        if robot == "franka":
            urdf = _MODELS / "panda_arm.urdf"
            base, tip = "panda_link0", "panda_hand"
            offset, rotation = [-2e-6, 0.0, 0.103136], _FRANKA_TCP_QUAT
        else:
            arm_mount = mounts[arm]
            is_piper_x = isinstance(arm_mount, Mapping) and (
                str(arm_mount.get("base_link")).lower() == "base_link"
                or arm_mount.get("tip_link") == "Link6"
            )
            if is_piper_x:
                urdf = Path(meta.get("piper_x_urdf") or (_MODELS / "piper_x_arm.urdf"))
                base, tip = "base_link", "Link6"
            else:
                # Original Piper uses the case's URDF, not the bundled Piper-X chain.
                urdf = Path(meta["piper_urdf"])
                base, tip = "arm_base", "link6"
            # Calibrated inner contact-pad grasp center for AgileX Piper / Piper-X (0.122 m from link6/Link6).
            offset, rotation = [0.0, 0.0, 0.122], [1, 0, 0, 0]
        closed_targets = []
        open_targets = []
        for finger in fingers:
            i = native_indices[finger]
            lower = float(meta["action_lower"][i])
            upper = float(meta["action_upper"][i])
            if not (upper > lower + 1e-5):
                raise ValueError(
                    "Default gripper mapping requires finger range > 1e-5 m"
                )
            if abs(upper) >= abs(lower):
                closed_targets.append(lower)
                open_targets.append(upper)
            else:
                closed_targets.append(upper)
                open_targets.append(lower)
        mount_overrides = {
            k: v
            for k, v in mounts[arm].items()
            if k in ("mount_xyz_m", "mount_quat_wxyz", "tcp_xyz_m", "tcp_quat_wxyz")
        }
        definitions[arm] = {
            "urdf": str(urdf),
            "base_link": base,
            "tip_link": tip,
            "joint_names": joints,
            "tcp_xyz_m": offset,
            "tcp_quat_wxyz": rotation,
            **mount_overrides,
            "gripper": {
                "joint_names": fingers,
                "closed": closed_targets,
                "open": open_targets,
            },
        }
    table_top_z_m = _extract_table_top_z_m(meta, mounts)
    cfg = {
        "case": meta["case"],
        "forward_in_world": forward_in_world,
        "arms": definitions,
    }
    if table_top_z_m is not None:
        cfg["table_top_z_m"] = table_top_z_m
    return cfg


@dataclass(frozen=True)
class RoboUniverseKinematics:
    """Convert general-frame TCP targets to native joint position commands."""

    frame: Coordinates
    _models: dict[str, _Arm]
    _lower: np.ndarray
    _upper: np.ndarray

    @classmethod
    def from_config(
        cls,
        calibration: str | Path | Mapping[str, Any],
        meta: Mapping[str, Any],
        *,
        allow_auxiliary_joints: bool = False,
    ) -> RoboUniverseKinematics:
        """Load a trusted per-case calibration and validate the native joint schema.

        The case calibrates each URDF base_link and tip_link, mount_xyz_m and
        mount_quat_wxyz in simulator world, and tcp_xyz_m and tcp_quat_wxyz in tip
        coordinates. The TCP uses +X along the jaw closing axis and +Z along the
        approach axis. List the corresponding native joint_names in URDF chain
        order, including only driven arm joints. The gripper mapping supplies
        two native joint_names and their closed and open endpoints in metres.
        The general frame uses the mounting center or dual-mount midpoint.
        Specify forward_in_world for nonparallel mounts. The horizontal
        projection of the shared +X mount axis provides the default forward.
        Relative URDF paths are resolved alongside the calibration JSON file.
        """
        try:
            directory = Path.cwd()
            if not isinstance(calibration, Mapping):
                path = Path(calibration).expanduser()
                calibration = json.loads(path.read_text(encoding="utf-8"))
                directory = path.parent
            if calibration["case"] != meta["case"]:
                raise ValueError(
                    "RoboUniverse calibration does not match the native case"
                )
            robot = meta["robot"]
            expected = _ARM_NAMES[robot]
            definitions = calibration["arms"]
            if set(definitions) != set(expected):
                raise ValueError(f"{robot} calibration requires arms {expected}")
            names = meta["joint_names"]
            units = meta["joint_units"]
            count = len(names)
            joint_index = {name: idx for idx, name in enumerate(names)}
            if len(joint_index) != count or len(units) != count:
                raise ValueError(
                    "Native joint names and units must have a unique matching order"
                )
            lower = _vector(meta["action_lower"], count, "native action lower limits")
            upper = _vector(meta["action_upper"], count, "native action upper limits")
            if np.any(lower >= upper):
                raise ValueError(
                    "Native action limits must have nonzero increasing ranges"
                )
            models = {
                arm: _load_arm(
                    definitions[arm],
                    directory,
                    joint_index,
                    units,
                    lower,
                    upper,
                    _JOINT_COUNTS[robot],
                )
                for arm in expected
            }
        except (OSError, ET.ParseError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Invalid RoboUniverse Cartesian calibration: {exc}"
            ) from exc

        mapped = [
            idx for arm in models.values() for idx in (*arm.indices, *arm.fingers)
        ]
        if allow_auxiliary_joints:
            if len(set(mapped)) != len(mapped) or any(
                idx < 0 or idx >= count for idx in mapped
            ):
                raise ValueError(
                    "Calibration must map distinct in-range native joint indices"
                )
        elif sorted(mapped) != list(range(count)):
            raise ValueError("Calibration must map every native joint exactly once")
        table_top_z_m = calibration.get("table_top_z_m")
        if table_top_z_m is None:
            table_top_z_m = _extract_table_top_z_m(meta, meta.get("robot_mounts"))
        else:
            try:
                table_top_z_m = float(table_top_z_m)
            except (TypeError, ValueError):
                table_top_z_m = None
        frame = _mounting_frame(
            models,
            calibration.get("forward_in_world"),
            table_top_z_m=table_top_z_m,
        )
        return cls(frame, models, lower, upper)

    @classmethod
    def from_default(
        cls, meta: Mapping[str, Any], joint_position: Sequence[float]
    ) -> RoboUniverseKinematics | None:
        """Resolve the mounting-frame profile from measured or archive-pinned robot poses."""
        pinned = json.loads(
            (_MODELS / "default_mounts.json").read_text(encoding="utf-8")
        )
        case = pinned.get(meta["case"])
        candidates = [(meta.get("robot_mounts"), True)]
        forward = None
        if case and meta.get("archive_sha256") == case["archive_sha256"]:
            forward = case.get("forward_in_world")
            candidates.append((case["arms"], False))
        for mounts, measured in candidates:
            if not mounts:
                continue
            try:
                resolved_forward = forward
                if (
                    resolved_forward is None
                    and meta.get("robot") == "agilex"
                    and {"left", "right"} <= set(mounts)
                ):
                    resolved_forward = _infer_dual_arm_forward(mounts, meta=meta)
                config = _default_config(meta, mounts, resolved_forward)
                model = cls.from_config(config, meta, allow_auxiliary_joints=True)
                if measured:
                    model._check_tip_frames(mounts, joint_position)
                return model
            except (KeyError, ValueError):
                continue
        return None

    def _check_tip_frames(
        self, mounts: Mapping[str, Any], joint_position: Sequence[float]
    ) -> None:
        q = _vector(joint_position, len(self._lower), "measured joint positions")
        for arm, model in self._models.items():
            tcp, grasp_rotation = model.fk(q[model.indices])
            tip_rotation = grasp_rotation * model.tcp_rotation.inv()
            tip = tcp - tip_rotation.apply(model.tcp_offset)
            measured = mounts[arm]
            error = PoseResidual(
                float(
                    np.linalg.norm(
                        tip - _vector(measured["tip_xyz_m"], 3, "native tip")
                    )
                ),
                float(
                    (
                        tip_rotation.inv()
                        * _rotation(measured["tip_quat_wxyz"], "native tip rotation")
                    ).magnitude()
                ),
            )
            if not error.within_tolerance:
                raise ValueError(
                    f"Native {arm} tool frame disagrees with the default URDF"
                )

    @property
    def arms(self) -> tuple[str, ...]:
        """Return supported arm names in native embodiment order."""
        return tuple(self._models)

    def _arm(self, arm: str | None) -> _Arm:
        if arm is None and len(self._models) == 1:
            arm = self.arms[0]
        if arm not in self._models:
            raise ValueError(f"Choose an arm from {self.arms}")
        return self._models[arm]

    def arm_indices(self, arm: str | None = None) -> list[int]:
        """Return the joint slots controlled by TCP motion, excluding gripper fingers."""
        return self._arm(arm).indices.copy()

    def pose(
        self, q: Sequence[float], arm: str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the selected TCP position in metres and fixed-axis RPY in radians."""
        model = self._arm(arm)
        native = _vector(q, len(self._lower), "measured joint position")
        position, rotation = model.fk(native[model.indices])
        return self.frame.points(position), np.asarray(
            rpy_of(self.frame.orientation(rotation.as_matrix()))
        )

    def move(
        self,
        q: Sequence[float],
        arm: str | None,
        xyz_m: Sequence[float],
        rpy_rad: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Solve a bounded TCP target, leaving every other joint target unchanged."""
        model = self._arm(arm)
        native = _vector(q, len(self._lower), "measured joint position")
        current = native[model.indices]
        desired_position = self.frame.world_position(_vector(xyz_m, 3, "TCP xyz"))
        if rpy_rad is None:
            _, desired_rotation = model.fk(current)
        else:
            rpy = _vector(rpy_rad, 3, "TCP RPY")
            matrix = Rotation.from_euler("xyz", rpy).as_matrix()
            desired_rotation = Rotation.from_matrix(
                self.frame.world_orientation(matrix)
            )
        inverse_rotation = desired_rotation.inv()

        def error(joints: np.ndarray) -> np.ndarray:
            position, rotation = model.fk(joints)
            return np.r_[
                position - desired_position,
                _ROTATION_WEIGHT_M_PER_RAD * (inverse_rotation * rotation).as_rotvec(),
            ]

        lower, upper = self._lower[model.indices], self._upper[model.indices]

        def objective(joints: np.ndarray) -> np.ndarray:
            return np.r_[error(joints), _POSTURE_WEIGHT * (joints - current)]

        def solve(
            seed: np.ndarray, lo: np.ndarray, hi: np.ndarray
        ) -> tuple[np.ndarray, PoseResidual]:
            result = least_squares(
                objective, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=220
            )
            pose_error = result.fun[:6]
            return result.x, PoseResidual(
                float(np.linalg.norm(pose_error[:3])),
                float(np.linalg.norm(pose_error[3:]) / _ROTATION_WEIGHT_M_PER_RAD),
            )

        # Search inside the single-waypoint joint continuity box first to avoid
        # unnecessary +-pi spherical-wrist branch flips near joint5 ~= 0.
        local_lo = np.maximum(lower, current - _WAYPOINT_JOINT_LIMIT)
        local_hi = np.minimum(upper, current + _WAYPOINT_JOINT_LIMIT)
        local_residual = PoseResidual(np.inf, np.inf)
        if np.all(local_lo < local_hi):
            joints, local_residual = solve(current, local_lo, local_hi)
            if local_residual.within_tolerance:
                target = native.copy()
                target[model.indices] = joints
                return target

            # Bounded nullspace multi-start restarts strictly within ||q - current||_inf <= 0.65 rad
            # (up to 4 seeds along nullspace / least-stiff Jacobian singular vectors; never jumps
            # to distant flipped-elbow branches).
            dof = len(current)
            eps = 1e-6
            f0 = error(current)
            jac = np.empty((6, dof), dtype=np.float64)
            for idx_j in range(dof):
                step_j = eps if current[idx_j] + eps <= upper[idx_j] else -eps
                q_pert = current.copy()
                q_pert[idx_j] = np.clip(
                    current[idx_j] + step_j, lower[idx_j], upper[idx_j]
                )
                dq_j = q_pert[idx_j] - current[idx_j]
                jac[:, idx_j] = (
                    (error(q_pert) - f0) / dq_j if abs(dq_j) > 1e-12 else 0.0
                )
            try:
                _, _, vh = np.linalg.svd(jac, full_matrices=True)
            except np.linalg.LinAlgError:
                vh = np.eye(dof, dtype=np.float64)

            null_dirs: list[np.ndarray] = []
            for row_idx in (-1, -2):
                if abs(row_idx) <= vh.shape[0]:
                    vec = vh[row_idx].copy()
                    max_abs = float(np.max(np.abs(vec)))
                    if max_abs > 1e-9:
                        null_dirs.append(vec / max_abs)
            null_seeds: list[np.ndarray] = []
            if len(null_dirs) >= 1:
                v1 = null_dirs[0]
                for scale in (0.35, -0.35):
                    null_seeds.append(np.clip(current + scale * v1, local_lo, local_hi))
                if dof >= 7 and len(null_dirs) >= 2:
                    v2 = null_dirs[1]
                    for scale in (0.60, -0.60):
                        null_seeds.append(
                            np.clip(
                                current + scale * (0.75 * v1 + 0.25 * v2),
                                local_lo,
                                local_hi,
                            )
                        )
                else:
                    for scale in (0.65, -0.65):
                        null_seeds.append(
                            np.clip(current + scale * v1, local_lo, local_hi)
                        )

            best_null_joints: np.ndarray | None = None
            best_null_dist = np.inf
            for seed_q in null_seeds[:4]:
                cand_q, cand_res = solve(seed_q, local_lo, local_hi)
                if cand_res.normalized < local_residual.normalized:
                    local_residual = cand_res
                if cand_res.within_tolerance:
                    dist = float(np.linalg.norm(cand_q - current))
                    if dist < best_null_dist:
                        best_null_dist = dist
                        best_null_joints = cand_q
            if best_null_joints is not None:
                target = native.copy()
                target[model.indices] = best_null_joints
                return target

        joints, residual = solve(current, lower, upper)
        best_residual = min(local_residual, residual, key=lambda item: item.normalized)
        if not residual.within_tolerance:
            # Direct single-shot move() fallback when target lies outside the 0.65 rad local box.
            joints, fallback = solve((lower + upper) / 2, lower, upper)
            if not fallback.within_tolerance:
                raise NoIKSolution(
                    min(best_residual, fallback, key=lambda item: item.normalized)
                )
        target = native.copy()
        target[model.indices] = joints
        return target

    def waypoints(
        self,
        q: Sequence[float],
        arm: str | None,
        xyz_m: Sequence[float],
        rpy_rad: Sequence[float],
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Plan bounded linear TCP waypoints and continuous native joint targets."""
        model = self._arm(arm)
        start, start_rpy = self.pose(q, arm)
        offset = _vector(xyz_m, 3, "TCP xyz") - start
        rotation = Rotation.from_euler("xyz", start_rpy)
        desired = Rotation.from_euler("xyz", _vector(rpy_rad, 3, "TCP RPY"))
        twist = (rotation.inv() * desired).as_rotvec()
        count = max(
            1,
            int(np.ceil(np.linalg.norm(offset) / _WAYPOINT_TRANSLATION_M)),
            int(np.ceil(np.linalg.norm(twist) / _WAYPOINT_ROTATION_RAD)),
        )
        if count > _MAX_WAYPOINTS:
            raise ValueError(
                "TCP move exceeds the waypoint budget. Split it into smaller requests."
            )
        current = np.asarray(q, dtype=np.float64)
        path = []
        for index in range(1, count + 1):
            fraction = index / count
            position = start + fraction * offset
            rotation_i = rotation * Rotation.from_rotvec(fraction * twist)
            rpy_i = np.asarray(rpy_of(rotation_i.as_matrix()))
            target = self.move(current, arm, position, rpy_i)
            if (
                np.max(np.abs(target[model.indices] - current[model.indices]))
                > _WAYPOINT_JOINT_LIMIT
            ):
                raise ValueError(
                    "IK needs a discontinuous joint change; target pose exceeds continuous "
                    "joint limits or orientation constraints — choose a reachable pose or adjust orientation."
                )
            path.append((position, rpy_i, target))
            current = target
        return path

    def gripper(
        self, q: Sequence[float], arm: str | None, opening: float
    ) -> np.ndarray:
        """Interpolate the calibrated finger targets while preserving the other joints."""
        if not 0 <= opening <= 1:
            raise ValueError("Gripper opening must lie between 0 and 1")
        model = self._arm(arm)
        target = _vector(q, len(self._lower), "measured joint position").copy()
        target[model.fingers] = model.closed + opening * (model.opened - model.closed)
        return target

    def opening(self, q: Sequence[float], arm: str | None = None) -> float:
        """Measure normalised opening from the calibrated finger positions."""
        model = self._arm(arm)
        native = _vector(q, len(self._lower), "measured joint position")
        fractions = (native[model.fingers] - model.closed) / (
            model.opened - model.closed
        )
        return float(np.clip(np.mean(fractions), 0.0, 1.0))

    def jaw_mm(self, q: Sequence[float], arm: str | None = None) -> float:
        """Measure physical inner jaw clearance in millimetres from prismatic fingers."""
        model = self._arm(arm)
        native = _vector(q, len(self._lower), "measured joint position")
        signs = np.sign(model.opened - model.closed)
        displacements_m = np.maximum(
            0.0, (native[model.fingers] - model.closed) * signs
        )
        scale = 2.0 if len(model.fingers) == 1 else 1.0
        return float(np.sum(displacements_m) * scale * 1000.0)
