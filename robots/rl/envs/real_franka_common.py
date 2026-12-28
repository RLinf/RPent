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

"""Shared geometry, Robotiq/Franka-Hand kinematics, F_T_EE mapping, and safety helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from robots.rl.geometry import Coordinates, grasp_axes, mounting_calibration
from rpent.utils.transforms import rotation_from_wxyz

# Standard Franka Desk factory F_T_EE (T_link8_to_O_T_EE): +10.34 cm Z, -45 deg Z yaw.
FRANKA_DEFAULT_F_T_EE_XYZ_M: tuple[float, float, float] = (0.0, 0.0, 0.1034)
FRANKA_DEFAULT_F_T_EE_RPY_RAD: tuple[float, float, float] = (
    0.0,
    0.0,
    -math.pi / 4.0,
)

EyeOnHandFrame = Literal["auto", "o_t_ee", "flange", "tcp"]


def gripper_outcome(
    *,
    measured: float,
    target: float,
    tolerance: float,
    binary_mismatch: bool,
    feedback: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Report a measured stop separately from evidence of a successful grasp."""
    result: dict[str, Any] = {}
    reason = None
    if feedback is not None:
        result["gripper_feedback"] = dict(feedback)
        if (
            not feedback.get("ok")
            or feedback.get("gGTO") != 1
            or not feedback.get("gOBJ")
        ):
            reason = "gripper_unconfirmed"
        elif feedback["gOBJ"] == 1:
            reason = "opening_obstructed"
            result["grasp_status"] = "contact_opening"
        elif feedback["gOBJ"] == 2:
            reason = "blocked"
            result["grasp_status"] = "contact_closing"
        elif feedback["position_echo"] == 255:
            # No contact detected. Stop the batch before a queued lift.
            reason = "no_contact"
            result["grasp_status"] = "closed_without_contact"
    if reason is None:
        if abs(measured - target) > tolerance:
            reason = "opening_differs"
        elif binary_mismatch:
            reason = "binary_gripper"
    if reason:
        return {**result, "status": "partial", "reason": reason}
    return {**result, "status": "reached"}


@dataclass(frozen=True)
class RobotiqGeometryConfig:
    """Physical gripper mounting geometry expressed in the Franka flange (``panda_link8``) frame.

    Handles both:
    1. ``F_T_EE`` (``T_link8_to_O_T_EE``): the end-effector offset configured in Franka
       Desk that ``franky`` / ``libfranka`` reports as ``O_T_EE`` (``tcp_pose``).
       - ``(0, 0, 0)`` / ``(0, 0, 0)`` when ``tcp_pose`` is raw flange ``panda_link8``
         (or when ``pad_offset_*`` is already expressed relative to ``O_T_EE``).
       - ``f_t_ee_preset: "franka_default"`` sets ``xyz=(0, 0, 0.1034)`` and
         ``rpy=(0, 0, -pi/4)`` (factory FR3/Panda Desk setting), recovering exact
         ``panda_link8`` pose before applying the physical gripper pad offset.
    2. Flange-to-pad TCP geometry:
       - ``closing_axis_in_flange`` / ``approach_axis_in_flange`` build
         ``R_flange_from_tool`` via ``grasp_axes`` (RPent canonical tool frame:
         ``+X`` jaw closing axis, ``+Z`` approach axis).
       - ``pad_offset_open_m`` / ``pad_offset_closed_m`` interpolate the Robotiq
         four-bar linkage inner contact-pad midpoint in ``panda_link8`` across
         ``opening in [0, 1]``.
    3. ``eye_on_hand_frame`` controls which frame eye-in-hand wrist camera YAMLs are
       calibrated against (``"auto"`` inspects ``parameters.robot_effector_frame`` for
       ``*O_T_EE`` / ``*_EE`` vs ``*link8`` / ``*flange*``, defaulting to ``"o_t_ee"``).
    """

    closing_axis_in_flange: tuple[float, float, float] = (0.0, 1.0, 0.0)
    approach_axis_in_flange: tuple[float, float, float] = (0.0, 0.0, 1.0)
    pad_offset_open_m: tuple[float, float, float] = (0.0, 0.0, 0.145)
    pad_offset_closed_m: tuple[float, float, float] = (0.0, 0.0, 0.165)
    max_jaw_mm: float = 85.0
    gripper_mode: Literal["continuous", "binary"] = "continuous"
    f_t_ee_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    f_t_ee_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    eye_on_hand_frame: EyeOnHandFrame = "auto"

    def tool_rotation(self) -> np.ndarray:
        """Return ``R_flange_from_tool`` (3x3) aligning RPent tool +X/+Z to hardware."""
        return grasp_axes(self.closing_axis_in_flange, self.approach_axis_in_flange)

    def pad_offset_in_flange(self, opening: float) -> np.ndarray:
        """Return the inner contact-pad midpoint in ``panda_link8`` for ``opening`` in [0, 1]."""
        alpha = float(np.clip(opening, 0.0, 1.0))
        open_vec = np.asarray(self.pad_offset_open_m, dtype=np.float64)
        closed_vec = np.asarray(self.pad_offset_closed_m, dtype=np.float64)
        return closed_vec + alpha * (open_vec - closed_vec)

    def f_t_ee_matrix(self) -> np.ndarray:
        """Return 4x4 ``F_T_EE`` (``T_link8_from_O_T_EE``)."""
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = Rotation.from_euler("xyz", self.f_t_ee_rpy_rad).as_matrix()
        mat[:3, 3] = np.asarray(self.f_t_ee_xyz_m, dtype=np.float64)
        return mat

    def inv_f_t_ee_matrix(self) -> np.ndarray:
        """Return 4x4 ``(F_T_EE)^-1`` (``T_O_T_EE_from_link8``)."""
        return np.linalg.inv(self.f_t_ee_matrix())

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "RobotiqGeometryConfig":
        if not raw:
            return cls()
        mode = str(raw.get("gripper_mode", "continuous")).strip().lower()
        if mode not in {"continuous", "binary"}:
            raise ValueError(
                f"gripper_mode must be 'continuous' or 'binary', got {mode!r}"
            )
        preset = str(raw.get("f_t_ee_preset", "") or "").strip().lower()
        if preset in {"franka_default", "fr3_default", "desk_default"}:
            default_ft_xyz = FRANKA_DEFAULT_F_T_EE_XYZ_M
            default_ft_rpy = FRANKA_DEFAULT_F_T_EE_RPY_RAD
        elif preset in {"", "identity", "flange", "none"}:
            default_ft_xyz = (0.0, 0.0, 0.0)
            default_ft_rpy = (0.0, 0.0, 0.0)
        else:
            raise ValueError(
                f"Unknown f_t_ee_preset {preset!r}; expected 'franka_default' or 'identity'."
            )

        if "f_t_ee" in raw and raw["f_t_ee"] is not None:
            ft_mat = parse_relative_transform(raw["f_t_ee"])
            ft_xyz = tuple(float(v) for v in ft_mat[:3, 3])
            ft_rpy = tuple(
                float(v) for v in Rotation.from_matrix(ft_mat[:3, :3]).as_euler("xyz")
            )
        else:
            ft_xyz = tuple(float(v) for v in raw.get("f_t_ee_xyz_m", default_ft_xyz))
            if "f_t_ee_rpy_deg" in raw and raw["f_t_ee_rpy_deg"] is not None:
                ft_rpy = tuple(math.radians(float(v)) for v in raw["f_t_ee_rpy_deg"])
            else:
                ft_rpy = tuple(
                    float(v) for v in raw.get("f_t_ee_rpy_rad", default_ft_rpy)
                )

        eoh_frame = str(raw.get("eye_on_hand_frame", "auto")).strip().lower()
        if eoh_frame not in {"auto", "o_t_ee", "flange", "tcp"}:
            raise ValueError(
                f"eye_on_hand_frame must be 'auto', 'o_t_ee', 'flange', or 'tcp'; got {eoh_frame!r}"
            )

        return cls(
            closing_axis_in_flange=tuple(
                float(v) for v in raw.get("closing_axis_in_flange", (0.0, 1.0, 0.0))
            ),
            approach_axis_in_flange=tuple(
                float(v) for v in raw.get("approach_axis_in_flange", (0.0, 0.0, 1.0))
            ),
            pad_offset_open_m=tuple(
                float(v) for v in raw.get("pad_offset_open_m", (0.0, 0.0, 0.145))
            ),
            pad_offset_closed_m=tuple(
                float(v) for v in raw.get("pad_offset_closed_m", (0.0, 0.0, 0.165))
            ),
            max_jaw_mm=float(raw.get("max_jaw_mm", 85.0)),
            gripper_mode=mode,  # type: ignore[arg-type]
            f_t_ee_xyz_m=ft_xyz,  # type: ignore[arg-type]
            f_t_ee_rpy_rad=ft_rpy,  # type: ignore[arg-type]
            eye_on_hand_frame=eoh_frame,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SafetyConfig:
    """Real-hardware Cartesian workspace box, step caps, and wrench stall guards."""

    workspace_min_m: tuple[float, float, float] = (0.15, -0.55, 0.01)
    workspace_max_m: tuple[float, float, float] = (0.85, 0.55, 0.65)
    max_step_m: float = 0.03
    max_step_rad: float = 0.12
    position_tolerance_m: float = 0.012
    rotation_tolerance_rad: float = 0.15
    max_force_n: float = 25.0
    max_torque_nm: float = 5.0
    max_motion_steps: int = 80
    opening_tolerance: float = 0.08
    confirm_before_move: bool = False

    def pose_reached(self, position_error_m: float, rotation_error_rad: float) -> bool:
        """Apply the episode's TCP tolerances to either controller's measured errors."""
        return bool(
            position_error_m <= self.position_tolerance_m
            and rotation_error_rad <= self.rotation_tolerance_rad
        )

    def clip_tcp_general(self, xyz_general: np.ndarray) -> tuple[np.ndarray, bool]:
        lo = np.asarray(self.workspace_min_m, dtype=np.float64)
        hi = np.asarray(self.workspace_max_m, dtype=np.float64)
        clipped = np.clip(xyz_general, lo, hi)
        return clipped, bool(np.any(clipped != xyz_general))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "SafetyConfig":
        if not raw:
            return cls()
        defaults = cls().__dict__.copy()
        for k, v in raw.items():
            if k in defaults:
                defaults[k] = (
                    tuple(float(x) for x in v) if k.startswith("workspace_") else v
                )
        return cls(**defaults)


def parse_relative_transform(spec: Any) -> np.ndarray:
    """Parse a 4x4 homogeneous transform from YAML.

    Accepted formats:
    - 4x4 nested list/array ``T_dst_from_src``;
    - 6-element sequence ``[x, y, z, roll, pitch, yaw]`` (metres, extrinsic XYZ rad);
    - mapping with ``matrix``, or ``translation``/``xyz`` (3) + ``quaternion_xyzw``/
      ``quat_xyzw`` / ``quaternion_wxyz`` / ``quat_wxyz`` / ``rpy``.
    """
    if isinstance(spec, Mapping):
        if "matrix" in spec:
            return parse_relative_transform(spec["matrix"])
        t_raw = spec.get("translation", spec.get("xyz"))
        if t_raw is None:
            raise KeyError("Transform mapping requires 'translation' or 'xyz'")
        t = np.asarray(t_raw, dtype=np.float64).reshape(3)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, 3] = t
        if "quaternion_xyzw" in spec or "quat_xyzw" in spec:
            q_raw = spec.get("quaternion_xyzw", spec.get("quat_xyzw"))
            mat[:3, :3] = Rotation.from_quat(
                np.asarray(q_raw, dtype=np.float64)
            ).as_matrix()
        elif "quaternion_wxyz" in spec or "quat_wxyz" in spec:
            q_raw = spec.get("quaternion_wxyz", spec.get("quat_wxyz"))
            mat[:3, :3] = rotation_from_wxyz(
                np.asarray(q_raw, dtype=np.float64)
            ).as_matrix()
        elif "rpy" in spec:
            mat[:3, :3] = Rotation.from_euler(
                "xyz", np.asarray(spec["rpy"], dtype=np.float64)
            ).as_matrix()
        else:
            raise ValueError(
                "Transform mapping requires quaternion_xyzw/quat_xyzw, "
                "quaternion_wxyz/quat_wxyz, or rpy"
            )
        return mat

    arr = np.asarray(spec, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (6,):
        mat = np.eye(4, dtype=np.float64)
        mat[:3, 3] = arr[:3]
        mat[:3, :3] = Rotation.from_euler("xyz", arr[3:]).as_matrix()
        return mat
    raise ValueError(
        f"Expected 4x4 matrix, 6-vector [x,y,z,r,p,y], or transform dict; got shape {arr.shape}"
    )


def infer_handeye_effector_frame(raw: Mapping[str, Any]) -> Literal["o_t_ee", "flange"]:
    """Infer whether an ``easy_handeye`` YAML was calibrated to ``O_T_EE`` or ``link8``."""
    params = raw.get("parameters")
    if isinstance(params, Mapping):
        eff = str(params.get("robot_effector_frame") or "").strip().lower()
        if any(tok in eff for tok in ("link8", "flange", "link7")):
            return "flange"
        if eff.endswith("_ee") or "o_t_ee" in eff or eff == "ee":
            return "o_t_ee"
    return "o_t_ee"


def load_easy_handeye_entry(
    path: str | Path,
) -> tuple[np.ndarray, Literal["o_t_ee", "flange"]]:
    """Load an ``easy_handeye`` YAML as ``(T_parent_from_cam, effector_frame_hint)``."""
    raw = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Invalid easy_handeye YAML at {path}")
    tf = raw.get("transformation") or raw.get("transform") or raw
    if "translation" in tf and "rotation" in tf:
        tr, ro = tf["translation"], tf["rotation"]
        xyz = [float(tr["x"]), float(tr["y"]), float(tr["z"])]
        quat_xyzw = [
            float(ro["x"]),
            float(ro["y"]),
            float(ro["z"]),
            float(ro["w"]),
        ]
    elif all(k in tf for k in ("x", "y", "z", "qx", "qy", "qz", "qw")):
        xyz = [float(tf["x"]), float(tf["y"]), float(tf["z"])]
        quat_xyzw = [
            float(tf["qx"]),
            float(tf["qy"]),
            float(tf["qz"]),
            float(tf["qw"]),
        ]
    else:
        raise ValueError(
            f"Unrecognized easy_handeye transform keys in {path}: {list(tf)}"
        )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    mat[:3, 3] = xyz
    return mat, infer_handeye_effector_frame(raw)


def load_easy_handeye_matrix(path: str | Path) -> np.ndarray:
    """Load an ``easy_handeye`` YAML calibration file as a 4x4 ``T_parent_from_cam`` matrix."""
    mat, _ = load_easy_handeye_entry(path)
    return mat


def compute_dual_franka_coordinates(
    t_right_from_left: np.ndarray,
    *,
    table_height_in_right_base_m: float = 0.0,
) -> Coordinates:
    """Build midpoint General Frame Coordinates expressed in the ``right_base`` world frame.

    Matches ``robotwin``, ``robodojo``, ``robouniverse`` dual-arm, and dual-arm ``maniskill``:
    - Origin = midpoint of left & right ``panda_link0`` bases;
    - ``+Y`` = right_base -> left_base horizontal vector (robot left);
    - ``+Z`` = world up;
    - ``+X`` = ``+Y x +Z`` (robot forward across the table).
    """
    left_origin = np.asarray(t_right_from_left[:3, 3], dtype=np.float64)
    right_origin = np.zeros(3, dtype=np.float64)
    mid = 0.5 * (left_origin + right_origin)
    table_top = np.array(
        [mid[0], mid[1], float(table_height_in_right_base_m)], dtype=np.float64
    )
    cal = mounting_calibration(
        left_origin, right_origin, table_top, support_surface="table"
    )
    cal["tcp"] = "robotiq_inner_contact_pad_midpoint"
    return Coordinates.from_control({"coordinate_calibration": cal})


def pose_xyzw_to_matrix(pose_xyzw: Sequence[float]) -> np.ndarray:
    """Convert ``[x, y, z, qx, qy, qz, qw]`` (FrankaEnv / scipy order) to a 4x4 matrix."""
    arr = np.asarray(pose_xyzw, dtype=np.float64).reshape(7)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 3] = arr[:3]
    mat[:3, :3] = Rotation.from_quat(arr[3:7]).as_matrix()
    return mat


def matrix_to_pose_xyzw(mat: np.ndarray) -> np.ndarray:
    """Convert a 4x4 homogeneous matrix to ``[x, y, z, qx, qy, qz, qw]``."""
    return np.concatenate([mat[:3, 3], Rotation.from_matrix(mat[:3, :3]).as_quat()])


def o_t_ee_to_flange_matrix(
    o_t_ee_mat: np.ndarray,
    robotiq: RobotiqGeometryConfig,
) -> np.ndarray:
    """Recover ``T_world_from_link8`` from ``T_world_from_O_T_EE`` using ``F_T_EE``."""
    return o_t_ee_mat @ robotiq.inv_f_t_ee_matrix()


def flange_to_o_t_ee_matrix(
    flange_mat: np.ndarray,
    robotiq: RobotiqGeometryConfig,
) -> np.ndarray:
    """Compute ``T_world_from_O_T_EE`` from ``T_world_from_link8`` using ``F_T_EE``."""
    return flange_mat @ robotiq.f_t_ee_matrix()


def flange_to_tcp_pose(
    flange_mat: np.ndarray,
    opening: float,
    robotiq: RobotiqGeometryConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame ``(tcp_xyz, tool_rotation_world)`` from ``panda_link8`` + opening."""
    offset = robotiq.pad_offset_in_flange(opening)
    tcp_xyz = flange_mat[:3, 3] + flange_mat[:3, :3] @ offset
    tool_rot = flange_mat[:3, :3] @ robotiq.tool_rotation()
    return tcp_xyz, tool_rot


def tcp_to_flange_pose(
    tcp_world_xyz: np.ndarray,
    tool_world_rot: np.ndarray,
    opening: float,
    robotiq: RobotiqGeometryConfig,
) -> np.ndarray:
    """Invert ``flange_to_tcp_pose`` to compute commanded 4x4 ``panda_link8`` pose in world frame."""
    flange_rot = tool_world_rot @ robotiq.tool_rotation().T
    offset = robotiq.pad_offset_in_flange(opening)
    flange_xyz = tcp_world_xyz - flange_rot @ offset
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = flange_rot
    mat[:3, 3] = flange_xyz
    return mat


def o_t_ee_to_tcp_pose(
    o_t_ee_mat: np.ndarray,
    opening: float,
    robotiq: RobotiqGeometryConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame ``(tcp_xyz, tool_rotation_world)`` from ``O_T_EE`` + opening."""
    flange_mat = o_t_ee_to_flange_matrix(o_t_ee_mat, robotiq)
    return flange_to_tcp_pose(flange_mat, opening, robotiq)


def tcp_to_o_t_ee_pose(
    tcp_world_xyz: np.ndarray,
    tool_world_rot: np.ndarray,
    opening: float,
    robotiq: RobotiqGeometryConfig,
) -> np.ndarray:
    """Compute commanded 4x4 ``O_T_EE`` pose in world frame from desired pad TCP pose."""
    flange_mat = tcp_to_flange_pose(tcp_world_xyz, tool_world_rot, opening, robotiq)
    return flange_to_o_t_ee_matrix(flange_mat, robotiq)


def resolve_eye_on_hand_parent_matrix(
    o_t_ee_mat: np.ndarray,
    opening: float,
    robotiq: RobotiqGeometryConfig,
    yaml_frame_hint: Literal["o_t_ee", "flange"] = "o_t_ee",
) -> np.ndarray:
    """Return the 4x4 world pose of the frame that an eye-on-hand camera YAML references."""
    frame = (
        yaml_frame_hint
        if robotiq.eye_on_hand_frame == "auto"
        else robotiq.eye_on_hand_frame
    )
    if frame == "o_t_ee":
        return o_t_ee_mat
    if frame == "flange":
        return o_t_ee_to_flange_matrix(o_t_ee_mat, robotiq)
    tcp_xyz, tool_rot = o_t_ee_to_tcp_pose(o_t_ee_mat, opening, robotiq)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = tool_rot
    mat[:3, 3] = tcp_xyz
    return mat


def wrench_exceeds_limit(
    force: Sequence[float] | None,
    torque: Sequence[float] | None,
    safety: SafetyConfig,
) -> bool:
    if (
        force is not None
        and float(np.linalg.norm(np.asarray(force, dtype=float))) > safety.max_force_n
    ):
        return True
    if (
        torque is not None
        and float(np.linalg.norm(np.asarray(torque, dtype=float)))
        > safety.max_torque_nm
    ):
        return True
    return False


ConfirmMoveFn = Callable[[str, np.ndarray, list[float], float], bool]


def cli_confirm_move(
    arm: str, target_xyz_m: np.ndarray, target_rpy: list[float], disp_m: float
) -> bool:
    """Interactive terminal gate for ``--confirm-before-move`` safety trials."""
    cm = [round(float(v) * 100.0, 2) for v in target_xyz_m]
    rpy = [round(float(v), 3) for v in target_rpy]
    ans = (
        input(
            f"[CONFIRM MOVE] arm={arm} target_xyz_cm={cm} rpy_rad={rpy} "
            f"displacement={disp_m * 100.0:.2f}cm | Press [Enter] to execute, [n] to block: "
        )
        .strip()
        .lower()
    )
    return ans in {"", "y", "yes"}


def normalize_realsense_depth_m(
    depth_raw: np.ndarray,
    *,
    depth_scale: float = 1.0,
    depth_unit: str | None = None,
    min_valid_m: float = 0.05,
    max_valid_m: float = 5.0,
) -> np.ndarray:
    """Convert a RealSense depth map into clean float32 metres with [min_valid_m, max_valid_m] masking.

    Prevents ``0xFFFF`` (``65535 * 0.001 = 65.535 m``) saturated RealSense pixels in
    already-scaled float32 metre maps from triggering a double ``* depth_scale`` division,
    and masks out-of-range / sentinel pixels to ``NaN``.
    """
    raw = np.asarray(depth_raw)
    unit = str(depth_unit or "").strip().lower()
    raw_f = raw.astype(np.float32, copy=False)
    if unit in {"m", "meter", "meters", "metre", "metres"}:
        depth_m = raw_f
    elif np.issubdtype(raw.dtype, np.integer) and depth_scale != 1.0:
        valid_int = (raw > 0) & (raw < 65535)
        depth_m = np.where(valid_int, raw_f * float(depth_scale), np.nan)
    else:
        pos = raw_f[np.isfinite(raw_f) & (raw_f > 0.0)]
        is_unscaled = (
            depth_scale != 1.0 and pos.size > 0 and float(np.median(pos)) > 20.0
        )
        depth_m = raw_f * float(depth_scale) if is_unscaled else raw_f
    return np.where(
        np.isfinite(depth_m) & (depth_m >= min_valid_m) & (depth_m <= max_valid_m),
        depth_m,
        np.nan,
    ).astype(np.float32)


_RZ_PI = np.diag([-1.0, -1.0, 1.0])


def resolve_parallel_jaw_orientation(
    current_rot_gen: np.ndarray,
    target_rot_gen: np.ndarray,
    *,
    q7_rad: float | None = None,
    q7_soft_limit: float = 2.40,
) -> np.ndarray:
    """Resolve 180-deg parallel-jaw symmetry about the TCP approach axis (``+Z_tool``).

    A symmetric 2-finger parallel-jaw gripper (Robotiq 2F-85 / Franka Hand) has
    identical finger-pad geometry under a 180-deg flip around ``+Z_tool``
    (``target_rot_gen @ diag(-1, -1, 1)``). On a physical FR3 arm whose home
    wrist joint sits near ``q7 ≈ ±1.56 rad`` (hard limit ``±2.8973 rad``),
    commanding a ~180-deg yaw target drives ``q7`` past its mechanical stop and
    triggers a ``libfranka`` ``joint_velocity_violation`` reflex, whereas the
    180-deg equivalent jaw orientation is a few degrees away and keeps ``q7``
    safely within joint limits.
    """
    cur = np.asarray(current_rot_gen, dtype=np.float64).reshape(3, 3)
    cand0 = np.asarray(target_rot_gen, dtype=np.float64).reshape(3, 3)
    cand1 = cand0 @ _RZ_PI
    rv0 = Rotation.from_matrix(cur.T @ cand0).as_rotvec()
    rv1 = Rotation.from_matrix(cur.T @ cand1).as_rotvec()
    ang0 = float(np.linalg.norm(rv0))
    ang1 = float(np.linalg.norm(rv1))
    if q7_rad is not None and np.isfinite(q7_rad):
        viol0 = max(0.0, abs(float(q7_rad) + float(rv0[2])) - float(q7_soft_limit))
        viol1 = max(0.0, abs(float(q7_rad) + float(rv1[2])) - float(q7_soft_limit))
        if viol1 < viol0 - 1e-3:
            return cand1.copy()
        if viol0 < viol1 - 1e-3:
            return cand0.copy()
    if ang0 > 2.094 and ang1 + 0.15 < ang0:
        return cand1.copy()
    return cand0.copy()


def validate_controller(controller: str) -> str:
    """Reject unsupported motion modes before connecting to a Franka server."""
    if controller not in ("impedance", "waypoint"):
        raise ValueError(f"Unknown Franka controller: {controller!r}")
    return controller


def waypoint_request(
    xyz_world: np.ndarray,
    tool_world: np.ndarray | None,
    opening: float,
    robotiq: RobotiqGeometryConfig,
    safety: SafetyConfig,
    coordinates: Coordinates,
    *,
    base_from_world: np.ndarray | None = None,
) -> dict[str, Any]:
    """Express the pad target and EE rotation in the selected arm's base."""
    transform = np.eye(4) if base_from_world is None else base_from_world
    rotation, offset = transform[:3, :3], transform[:3, 3]
    xyz = rotation @ xyz_world + offset
    quat = None
    if tool_world is not None:
        ee = tcp_to_o_t_ee_pose(xyz, rotation @ tool_world, opening, robotiq)
        quat = matrix_to_pose_xyzw(ee)[3:].tolist()
    # Clip in the original General Frame before converting. A rotated box
    # needs all eight vertices for the native driver's local bounds.
    corners = product(*zip(safety.workspace_min_m, safety.workspace_max_m, strict=True))
    bounds = np.array(
        [rotation @ coordinates.world_position(np.array(c)) + offset for c in corners]
    )
    return {
        "position_xyz": xyz.tolist(),
        "quaternion_xyzw": quat,
        "grasp_tcp_flange_xyz_m": robotiq.pad_offset_in_flange(opening).tolist(),
        "f_t_ee": robotiq.f_t_ee_matrix().tolist(),
        "workspace": {
            "ee_pose_limit_min": bounds.min(axis=0).tolist(),
            "ee_pose_limit_max": bounds.max(axis=0).tolist(),
        },
    }
