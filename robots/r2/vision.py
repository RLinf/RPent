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

"""Real-robot three-camera RGB-D perception and FoundationPose 6D cube tracking for R2.

Uses R2's three onboard RGB-D cameras (``head``, ``wrist_left``, ``wrist_right``)
from :class:`~robots.r2.hardware.r2.R2Connection`, full-body forward kinematics
(waist + neck + dual arms + parallel grippers) from measured joint encoders,
real-time URDF self-occlusion depth filtering, and ``NVlabs/FoundationPose``
with 24-way chiral cubic symmetry canonicalization and multi-camera ``SE(3)``
fusion.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import math
import os
import re
import sys
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import trimesh

if not os.environ.get("DISPLAY") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import numpy as np
from scipy.spatial.transform import Rotation

from robots.r2.hardware.parts import Connection
from robots.r2.hardware.r2 import (
    R2_LEFT_ARM_JOINTS,
    R2_NECK_JOINTS,
    R2_RIGHT_ARM_JOINTS,
    R2_WAIST_JOINTS,
    get_r2_robot_description_xml,
)
from rpent.utils.logging import get_logger

_LOGGER = get_logger("r2.vision")

__all__ = [
    "CUBE_EDGE",
    "CUBE_SYMMETRY_TFS",
    "DEFAULT_FOUNDATIONPOSE_DIR",
    "NECK_PITCH_MODEL",
    "ONBOARD_CAMERAS",
    "REAL_TO_SIM_CAMERA",
    "SIM_TO_REAL_CAMERA",
    "CameraObservation",
    "CameraPoseEstimate",
    "FusedPoseEstimate",
    "R2EnvFoundationPose",
    "R2URDFSelfFilterModel",
    "R2VisionConfig",
    "align_head_to_model",
    "build_chiral_cube_symmetries",
    "build_rubiks_cube_trimesh",
    "canonicalize_cube_rotation",
    "export_rubiks_cube_obj",
    "fit_rgbd",
    "gripper_opening_to_joint",
    "neck_pitch",
]

CUBE_EDGE: float = 0.057
"""Standard 3x3x3 Rubik's cube edge length in metres."""

NECK_PITCH_MODEL: float = -0.698
"""Recommended downward neck pitch (rad, -40 deg) for optimal tabletop + workspace view."""

ONBOARD_CAMERAS: tuple[str, ...] = (
    "head_camera",
    "left_wrist_camera",
    "right_wrist_camera",
)

REAL_TO_SIM_CAMERA: dict[str, str] = {
    "head": "head_camera",
    "wrist_left": "left_wrist_camera",
    "wrist_right": "right_wrist_camera",
}
SIM_TO_REAL_CAMERA: dict[str, str] = {v: k for k, v in REAL_TO_SIM_CAMERA.items()}

_DEFAULT_BUNDLE_ROOT = Path(
    os.environ.get(
        "BUNDLE_ROOT",
        str(Path.home() / "r2_mujoco_rubiks_foundationpose_bundle"),
    )
)

DEFAULT_FOUNDATIONPOSE_DIR: str = os.environ.get(
    "FOUNDATIONPOSE_DIR",
    str(_DEFAULT_BUNDLE_ROOT / "foundationpose_assets" / "FoundationPose"),
)

DEFAULT_LINGBOT_DEPTH_DIR: str = os.environ.get(
    "LINGBOT_DEPTH_DIR",
    str(Path.home() / "lingbot_depth_compare" / "code" / "lingbot-depth-main"),
)
DEFAULT_LINGBOT_DEPTH_WEIGHTS: str = os.environ.get(
    "LINGBOT_DEPTH_WEIGHTS",
    str(Path.home() / "lingbot_depth_compare" / "weights" / "model.pt"),
)

_DEFAULT_MESH_ROOTS: tuple[str, ...] = (
    "/opt/robby/r-model-assets/r2/pvt/meshes",
    "/opt/robby/r-model-assets/r2/dvt/meshes",
    str(_DEFAULT_BUNDLE_ROOT / "r2_assets" / "pvt" / "meshes"),
)

_DEFAULT_CALIB_DIR: str = os.environ.get("R2_CALIB_DIR", "/mnt/ssd/calib")

_CALIB_CAMERA_DIRS: dict[str, str] = {
    "head_camera": "HeadMonoDepthCamera",
    "left_wrist_camera": "LeftWristMonoDepthCamera",
    "right_wrist_camera": "RightWristMonoDepthCamera",
}

_CAMERA_FOVY: float = 58.0
# Optical frame (+Z forward, +Y down) -> MuJoCo camera (-Z forward, +Y up): 180 deg about X
_OPTICAL_TO_CAMERA: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)


@dataclass
class R2VisionConfig:
    """Configuration for real-robot RGB-D segmentation and FoundationPose tracking."""

    width: int = 640
    height: int = 480
    camera_max_age: float = 0.5
    table_height: float = 0.90
    table_clearance_m: float = 0.004
    workspace_x: tuple[float, float] = (0.22, 0.68)
    workspace_y: tuple[float, float] = (-0.28, 0.28)
    workspace_z_max: float = 1.40
    depth_min_m: float = 0.055
    depth_max_m: float = 1.45
    self_filter_margin_m: float = 0.016
    self_filter_dilate_px: int = 19
    in_hand_roi_radius_m: float = 0.085
    #: Physical URDF opening corresponding to a 57 mm Rubik's cube between pads
    #: (~74.9 mm fingertip body spacing minus ~18 mm pad thickness = 57 mm).
    #: On R2 units where a gripper reports commanded closure (opening ~0.006)
    #: even while physically holding the cube, clamping the URDF self-filter
    #: opening to this value prevents closed virtual fingers from carving a hole
    #: in the cube while erasing the true fingers at 57 mm spacing.
    cube_hold_urdf_opening: float = 0.42
    register_iters: int = 5
    track_iters: int = 3
    track_max_residual_mm: float = 4.0
    max_camera_residual_mm: float = 18.0
    outlier_reject_m: float = 0.035
    min_mask_pixels: int = 180
    camera_fovy_deg: float = _CAMERA_FOVY
    calib_dir: Optional[str] = _DEFAULT_CALIB_DIR
    camera_intrinsics_override: dict[str, np.ndarray] = field(default_factory=dict)
    #: Optional LingBot-Depth (MDM) depth refinement applied *before* cube
    #: segmentation and FoundationPose registration.  Off by default so the
    #: baseline pipeline is unchanged.
    lingbot_depth: bool = False
    #: Cameras whose depth is refined by LingBot-Depth.  Head camera only by
    #: default: at wrist close range (10-25 cm) LingBot-Depth pushes the cube
    #: depth away (measured ~105 mm -> ~370 mm on the real R2), which collapses
    #: the in-hand cube mask; the head view (0.5-0.8 m) benefits instead.
    lingbot_depth_cameras: tuple[str, ...] = ("head_camera",)
    lingbot_depth_code_dir: str = DEFAULT_LINGBOT_DEPTH_DIR
    lingbot_depth_weights: str = DEFAULT_LINGBOT_DEPTH_WEIGHTS
    #: On operational in-hand stages, evaluate close-range wrist cameras first and
    #: skip running the distant head camera when a wrist view already achieves
    #: high pixel coverage and low depth residual inside the ROI (~35% faster).
    fast_close_camera_skip: bool = True
    close_camera_min_pixels: int = 8000
    close_camera_max_residual_mm: float = 2.5


@dataclass
class CameraObservation:
    """Single calibrated RGB-D frame and URDF-filtered foreground mask."""

    camera_name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32 in metres
    K: np.ndarray  # (3, 3) float64 pinhole intrinsics
    T_world_from_cam: (
        np.ndarray
    )  # (4, 4) float64 OpenCV optical camera pose in base_link
    robot_depth: np.ndarray  # (H, W) float32 URDF self-mesh depth from joint encoders
    cube_mask: np.ndarray  # (H, W) bool segmented foreground cube mask


@dataclass
class CameraPoseEstimate:
    """6D cube pose estimated from a single onboard RGB-D camera."""

    camera_name: str
    mode: str  # "register" or "track"
    mask_pixels: int
    score: float
    depth_residual_mm: float
    range_m: float
    weight: float
    pos_world: np.ndarray  # (3,) float64
    rot_world: np.ndarray  # (3, 3) float64 canonicalized
    T_cam_from_obj: np.ndarray  # (4, 4) float64 raw camera-frame pose


@dataclass
class FusedPoseEstimate:
    """Multi-camera fused 6D cube pose in ``base_link`` world coordinates."""

    stage: str
    pos_world: np.ndarray  # (3,) float64
    rot_world: np.ndarray  # (3, 3) float64
    active_cameras: list[str]
    camera_estimates: list[CameraPoseEstimate]
    latency_ms: float


# ---------------------------------------------------------------------------
# Cubic symmetry group & 57 mm Rubik's cube CAD mesh
# ---------------------------------------------------------------------------


def build_chiral_cube_symmetries() -> np.ndarray:
    """Return all 24 proper rotations ``(24, 4, 4)`` of the cubic group ``O < SO(3)``."""
    syms: list[np.ndarray] = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            mat = np.zeros((3, 3), dtype=np.float64)
            for row, (col, s) in enumerate(zip(perm, signs)):
                mat[row, col] = s
            if np.linalg.det(mat) > 0.5:
                tf = np.eye(4, dtype=np.float32)
                tf[:3, :3] = mat.astype(np.float32)
                syms.append(tf)
    if len(syms) != 24:
        raise RuntimeError(f"Expected 24 chiral cube symmetries, got {len(syms)}.")
    return np.stack(syms, axis=0)


CUBE_SYMMETRY_TFS: np.ndarray = build_chiral_cube_symmetries()


def build_rubiks_cube_trimesh() -> trimesh.Trimesh:
    """Build an accurate 57 mm 3x3x3 grooved Rubik's cube CAD mesh centered at origin.

    Uses 26 dark grooved cubies and 54 raised neutral-albedo tiles so geometry
    and cubie seam alignment remain invariant across arbitrary scrambles.
    """
    import trimesh

    third = CUBE_EDGE / 3.0
    cubie_half = third * 0.5 - 4e-4
    parts: list[trimesh.Trimesh] = []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                box = trimesh.creation.box(extents=[2.0 * cubie_half] * 3)
                box.apply_translation([ix * third, iy * third, iz * third])
                box.visual.vertex_colors = np.tile(
                    np.array([[28, 28, 28, 255]], dtype=np.uint8),
                    (len(box.vertices), 1),
                )
                parts.append(box)

    sticker_span = 2.0 * (third * 0.5 - 0.0022)
    sticker_thick = 0.0008
    for axis in (0, 1, 2):
        for sign in (-1.0, 1.0):
            for u in (-1, 0, 1):
                for v in (-1, 0, 1):
                    ext = [sticker_span, sticker_span, sticker_span]
                    ext[axis] = sticker_thick
                    pos = [0.0, 0.0, 0.0]
                    pos[axis] = sign * (CUBE_EDGE * 0.5 - 0.5 * sticker_thick)
                    t_axes = [a for a in (0, 1, 2) if a != axis]
                    pos[t_axes[0]] = u * third
                    pos[t_axes[1]] = v * third
                    tile = trimesh.creation.box(extents=ext)
                    tile.apply_translation(pos)
                    tile.visual.vertex_colors = np.tile(
                        np.array([[185, 185, 185, 255]], dtype=np.uint8),
                        (len(tile.vertices), 1),
                    )
                    parts.append(tile)
    return trimesh.util.concatenate(parts)


def export_rubiks_cube_obj(output_path: str | Path) -> str:
    """Export the 57 mm Rubik's cube CAD mesh to an ``.obj`` file and return its path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh = build_rubiks_cube_trimesh()
    mesh.export(str(out))
    return str(out)


def canonicalize_cube_rotation(
    r_raw: np.ndarray,
    r_prior: np.ndarray | None = None,
    sym_tfs: np.ndarray = CUBE_SYMMETRY_TFS,
) -> tuple[np.ndarray, float]:
    """Select the symmetry-equivalent cube rotation closest to ``r_prior``."""
    target = (
        np.eye(3, dtype=np.float64)
        if r_prior is None
        else np.asarray(r_prior, dtype=np.float64)
    )
    best_r = np.asarray(r_raw, dtype=np.float64)
    best_rad = float("inf")
    for s in sym_tfs:
        cand = r_raw @ s[:3, :3].astype(np.float64)
        rad = float(np.linalg.norm(Rotation.from_matrix(cand.T @ target).as_rotvec()))
        if rad < best_rad:
            best_rad = rad
            best_r = cand
    return best_r, math.degrees(best_rad)


def _average_rotations(rotations: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Compute weighted chordal L2 mean on ``SO(3)`` via SVD projection."""
    if len(rotations) == 1:
        return rotations[0].copy()
    acc = np.zeros((3, 3), dtype=np.float64)
    for r, w in zip(rotations, weights):
        acc += float(w) * r
    u, _, vt = np.linalg.svd(acc)
    r_mean = u @ vt
    if np.linalg.det(r_mean) < 0:
        u[:, -1] *= -1.0
        r_mean = u @ vt
    return r_mean


# ---------------------------------------------------------------------------
# Real RGB-D preprocessing & neck alignment helpers
# ---------------------------------------------------------------------------


def fit_rgbd(
    rgb: np.ndarray, depth: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Centre-crop to ``width/height`` aspect, then resize without stretching."""
    import cv2

    rgb = np.asarray(rgb)
    depth = np.asarray(depth, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must be HxWx3, got {rgb.shape}.")
    if depth.shape[:2] != rgb.shape[:2]:
        raise ValueError(
            f"depth shape {depth.shape} does not match rgb {rgb.shape[:2]}."
        )
    src_h, src_w = rgb.shape[:2]
    target_aspect = float(width) / float(height)
    src_aspect = float(src_w) / float(src_h)
    if src_aspect > target_aspect + 1e-6:
        new_w = int(round(src_h * target_aspect))
        x0 = max(0, (src_w - new_w) // 2)
        rgb = rgb[:, x0 : x0 + new_w]
        depth = depth[:, x0 : x0 + new_w]
    elif src_aspect < target_aspect - 1e-6:
        new_h = int(round(src_w / target_aspect))
        y0 = max(0, (src_h - new_h) // 2)
        rgb = rgb[y0 : y0 + new_h]
        depth = depth[y0 : y0 + new_h]
    rgb_out = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    depth_out = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(rgb_out), np.ascontiguousarray(
        depth_out, dtype=np.float32
    )


def fit_intrinsics(
    K_raw: np.ndarray,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> np.ndarray:
    """Transform a ``3x3`` pinhole matrix ``K_raw`` across :func:`fit_rgbd`'s center-crop + resize."""
    K = np.asarray(K_raw, dtype=np.float64).reshape(3, 3)
    target_aspect = float(dst_w) / float(dst_h)
    src_aspect = float(src_w) / float(src_h)
    if src_aspect > target_aspect + 1e-6:
        crop_w = int(round(src_h * target_aspect))
        crop_h = int(src_h)
        x0 = max(0, (int(src_w) - crop_w) // 2)
        y0 = 0
    elif src_aspect < target_aspect - 1e-6:
        crop_w = int(src_w)
        crop_h = int(round(src_w / target_aspect))
        x0 = 0
        y0 = max(0, (int(src_h) - crop_h) // 2)
    else:
        crop_w, crop_h, x0, y0 = int(src_w), int(src_h), 0, 0

    sx = float(dst_w) / float(crop_w)
    sy = float(dst_h) / float(crop_h)
    return np.array(
        [
            [K[0, 0] * sx, 0.0, (K[0, 2] - x0) * sx],
            [0.0, K[1, 1] * sy, (K[1, 2] - y0) * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def load_r2_factory_intrinsics(
    calib_dir: Optional[str],
    dst_w: int,
    dst_h: int,
) -> dict[str, np.ndarray]:
    """Load per-camera factory RGB-D intrinsics from ``/mnt/ssd/calib`` and fit to ``(dst_w, dst_h)``."""
    if not calib_dir or not os.path.isdir(calib_dir):
        return {}
    loaded: dict[str, np.ndarray] = {}
    for cam_name, subdir in _CALIB_CAMERA_DIRS.items():
        for fname in ("color_intrinsic_params.json", "depth_intrinsic_params.json"):
            fpath = os.path.join(calib_dir, subdir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, encoding="utf-8") as f:
                    payload = json.load(f)
                entry = payload["list"][0]
                src_w = int(entry["image_width"])
                src_h = int(entry["image_height"])
                k_flat = np.asarray(entry["image_k"], dtype=np.float64).reshape(3, 3)
                if (
                    src_w > 0
                    and src_h > 0
                    and k_flat[0, 0] > 10.0
                    and k_flat[1, 1] > 10.0
                ):
                    loaded[cam_name] = fit_intrinsics(
                        k_flat, src_w, src_h, dst_w, dst_h
                    )
                    break
            except Exception as exc:
                _LOGGER.warning("Failed reading %s: %s", fpath, exc)
    return loaded


def neck_pitch(connection: Any) -> float:
    """Return the measured neck pitch in radians, or ``nan`` when unreported."""
    state = connection.get_state()
    neck = getattr(state, "neck_positions", None)
    if neck is None:
        return float("nan")
    values = np.asarray(neck, dtype=np.float64).reshape(-1)
    return float(values[-1]) if values.size else float("nan")


def align_head_to_model(
    connection: Any,
    model_pitch: float = NECK_PITCH_MODEL,
    tolerance_rad: float = 0.02,
    duration: float = 2.0,
) -> tuple[float, float]:
    """Pitch the neck downward so ``head_camera`` frames the tabletop and dual-arm zone."""
    before = neck_pitch(connection)
    if not np.isfinite(before) or abs(before - model_pitch) <= tolerance_rad:
        return before, before
    size = np.asarray(getattr(connection.get_state(), "neck_positions", [])).size
    target = np.array([0.0, model_pitch], dtype=np.float64)
    if size == 1:
        target = target[1:]
    if not connection.move_body_smooth(neck=target, duration=duration):
        raise RuntimeError(
            f"R2 did not pitch its neck from {before:.3f} rad to {model_pitch:.3f} rad."
        )
    time.sleep(0.2)
    return before, neck_pitch(connection)


def gripper_opening_to_joint(
    opening: float, joint_open: float, joint_closed: float
) -> float:
    """Map a real gripper opening (``1`` open, ``0`` closed) onto the URDF finger joint."""
    opening = float(np.clip(opening, 0.0, 1.0))
    return float(joint_open + (1.0 - opening) * (joint_closed - joint_open))


# ---------------------------------------------------------------------------
# Full-body URDF FK & real-time self-occlusion depth renderer (no simulator cube)
# ---------------------------------------------------------------------------


def _resolve_mesh(urdf_dir: Optional[str], name: str) -> str:
    """Return an existing STL path for a URDF mesh reference (including ``package://``)."""
    normalized = name.replace("\\", "/")
    if normalized.startswith("package://"):
        pkg_and_rel = normalized[len("package://") :]
        pkg, _, pkg_rel = pkg_and_rel.partition("/")
        try:
            from ament_index_python.packages import get_package_share_directory

            cand = os.path.normpath(
                os.path.join(get_package_share_directory(pkg), pkg_rel)
            )
            if os.path.isfile(cand):
                return cand
        except Exception:
            pass
    elif urdf_dir:
        direct = os.path.normpath(os.path.join(urdf_dir, normalized))
        if os.path.isfile(direct):
            return direct
    elif os.path.isfile(normalized):
        return normalized

    marker = "meshes/"
    rel = (
        normalized.split(marker, 1)[1]
        if marker in normalized
        else os.path.basename(normalized)
    )
    roots: list[str] = []
    env_root = os.environ.get("R2_MESH_DIR")
    if env_root:
        roots.append(env_root)
    if urdf_dir:
        roots.append(os.path.join(urdf_dir, "..", "meshes"))
        roots.append(os.path.join(urdf_dir, "meshes"))
    roots.extend(_DEFAULT_MESH_ROOTS)

    for root in roots:
        candidate = os.path.normpath(os.path.join(root, rel))
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"Cannot resolve R2 URDF mesh {name!r}; searched {roots}.")


def _ensure_dual_gripper_urdf_xml(urdf_xml: str) -> str:
    """Mirror ``right_gripper_base_link`` onto ``left_kw_ft_link`` if ``/robot_description``
    publishes a left sucker while the robot physically carries dual parallel grippers.

    Preserves all calibrated waist, neck, head camera, dual-arm, and right-gripper
    transforms from ``/robot_description`` while restoring the true left parallel
    gripper finger meshes and left-wrist camera extrinsics.
    """
    root = ET.fromstring(urdf_xml.encode("utf-8"))
    joints_by_name = {j.get("name"): j for j in root.findall("joint")}
    links_by_name = {l.get("name"): l for l in root.findall("link")}

    if (
        "left_finger_a_1_joint" in joints_by_name
        or "right_finger_a_1_joint" not in joints_by_name
        or "right_gripper_base_link" not in links_by_name
        or "JF_LeftGripper" not in joints_by_name
    ):
        return urdf_xml

    jf_left = joints_by_name["JF_LeftGripper"]
    left_child_el = jf_left.find("child")
    if left_child_el is None:
        return urdf_xml
    old_left_root = left_child_el.get("link")
    if not old_left_root or old_left_root == "left_gripper_base_link":
        return urdf_xml

    # Build parent -> child joints adjacency map
    children_of: dict[str, list[ET.Element]] = {}
    for j in root.findall("joint"):
        p_el = j.find("parent")
        if p_el is not None and p_el.get("link"):
            children_of.setdefault(p_el.get("link"), []).append(j)

    def _collect_subtree(root_link: str) -> tuple[list[str], list[ET.Element]]:
        sub_links: list[str] = []
        sub_joints: list[ET.Element] = []
        queue = [root_link]
        seen = {root_link}
        while queue:
            lk = queue.pop(0)
            sub_links.append(lk)
            for j in children_of.get(lk, ()):
                sub_joints.append(j)
                c_el = j.find("child")
                if c_el is not None:
                    ck = c_el.get("link")
                    if ck and ck not in seen:
                        seen.add(ck)
                        queue.append(ck)
        return sub_links, sub_joints

    old_links, old_joints = _collect_subtree(old_left_root)
    old_link_set = set(old_links)
    old_joint_set = {j.get("name") for j in old_joints}
    for el in list(root):
        if el.tag == "link" and el.get("name") in old_link_set:
            root.remove(el)
        elif el.tag == "joint" and el.get("name") in old_joint_set:
            root.remove(el)

    left_child_el.set("link", "left_gripper_base_link")

    def _rename_side(val: str) -> str:
        return val.replace("right", "left").replace("Right", "Left")

    def _clone_for_left(el: ET.Element) -> ET.Element:
        cloned = copy.deepcopy(el)
        for node in cloned.iter():
            for attr in ("name", "link", "joint"):
                if attr in node.attrib:
                    node.attrib[attr] = _rename_side(node.attrib[attr])
        return cloned

    r_links, r_joints = _collect_subtree("right_gripper_base_link")
    for lk in r_links:
        if lk in links_by_name:
            root.append(_clone_for_left(links_by_name[lk]))
    for j in r_joints:
        root.append(_clone_for_left(j))

    logging.getLogger(__name__).warning(
        "/robot_description had %r on left arm instead of dual parallel grippers; "
        "mirrored right_gripper_base_link subtree (fingers + left_wrist_camera "
        "extrinsics) onto left_kw_ft_link.",
        old_left_root,
    )
    return ET.tostring(root, encoding="unicode")


class R2URDFSelfFilterModel:
    """Robot-only full-body MuJoCo kinematic model for camera FK and URDF self-depth.

    Loads directly from ROS 2 ``/robot_description`` by default (or from an
    explicit ``urdf_xml`` / ``urdf_path``), keeping all 5 waist joints, 2 neck
    joints, 14 arm joints, and available parallel gripper linkage chains live
    so camera extrinsics and self-occlusion masks match the real robot at any
    measured posture.
    """

    def __init__(
        self,
        urdf_path: Optional[str] = None,
        width: int = 640,
        height: int = 480,
        fovy_deg: float = _CAMERA_FOVY,
        *,
        urdf_xml: Optional[str] = None,
        calib_dir: Optional[str] = _DEFAULT_CALIB_DIR,
    ) -> None:
        import mujoco

        self.urdf_path = str(urdf_path) if urdf_path else None
        self.width = int(width)
        self.height = int(height)
        self.fovy_deg = float(fovy_deg)
        self.calib_dir = calib_dir
        self._calibrated_K: dict[str, np.ndarray] = load_r2_factory_intrinsics(
            calib_dir, self.width, self.height
        )

        if urdf_xml is not None:
            urdf_dir: Optional[str] = (
                os.path.dirname(os.path.abspath(self.urdf_path))
                if self.urdf_path
                else None
            )
            text = str(urdf_xml)
            self.urdf_source = self.urdf_path or "/robot_description"
        elif self.urdf_path is not None:
            urdf_dir = os.path.dirname(os.path.abspath(self.urdf_path))
            with open(self.urdf_path, encoding="utf-8") as f:
                text = f.read()
            self.urdf_source = self.urdf_path
        else:
            urdf_dir = None
            text = get_r2_robot_description_xml()
            self.urdf_source = "/robot_description"

        text = _ensure_dual_gripper_urdf_xml(text)

        def _abs_mesh(match: re.Match) -> str:
            return f'filename="{_resolve_mesh(urdf_dir, match.group(1))}"'

        text = re.sub(r'filename="([^"]+)"', _abs_mesh, text)
        mj_tag = (
            '<mujoco><compiler fusestatic="false" discardvisual="false" '
            'strippath="false"/></mujoco>'
        )
        text = re.sub(r"(<robot[^>]*>)", lambda m: m.group(1) + mj_tag, text, count=1)
        spec = mujoco.MjSpec.from_string(text)

        # Keep waist + neck + dual arms + finger joints; delete chassis wheels / auxiliary joints
        keep_joints = (
            set(R2_WAIST_JOINTS)
            | set(R2_NECK_JOINTS)
            | set(R2_LEFT_ARM_JOINTS)
            | set(R2_RIGHT_ARM_JOINTS)
        )
        for joint in list(spec.joints):
            if joint.name not in keep_joints and "finger" not in joint.name:
                spec.delete(joint)

        # Hide collision spheres from depth rendering; render only true visual meshes!
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.group = 3  # Collision group (not rendered by default)
            else:
                geom.group = 0  # Visual STL meshes (rendered into robot_depth)

        # Mount the 3 onboard cameras on calibrated URDF optical frames (fallback to _fake)
        camera_body_candidates = (
            (
                "left_wrist_camera",
                (
                    "camera_left_hand_color_optical_frame_calibration",
                    "camera_left_hand_color_optical_frame_fake",
                ),
            ),
            (
                "right_wrist_camera",
                (
                    "camera_right_hand_color_optical_frame_calibration",
                    "camera_right_hand_color_optical_frame_fake",
                ),
            ),
            (
                "head_camera",
                (
                    "camera_head_color_optical_frame_calibration",
                    "camera_head_color_optical_frame_fake",
                ),
            ),
        )
        self.camera_frames: dict[str, str] = {}
        for cam_name, body_candidates in camera_body_candidates:
            mounted = False
            for body_name in body_candidates:
                body = spec.body(body_name)
                if body is not None:
                    cam_fovy = self.fovy_deg
                    if cam_name in self._calibrated_K:
                        fy_cal = float(self._calibrated_K[cam_name][1, 1])
                        cam_fovy = math.degrees(
                            2.0 * math.atan((0.5 * self.height) / fy_cal)
                        )
                    body.add_camera(
                        name=cam_name,
                        quat=_OPTICAL_TO_CAMERA,
                        fovy=cam_fovy,
                    )
                    self.camera_frames[cam_name] = body_name
                    mounted = True
                    break
            if not mounted:
                raise ValueError(
                    f"URDF ({self.urdf_source}) lacks optical frame for {cam_name}; "
                    f"tried {body_candidates}."
                )

        # Extract gripper driver joint range before compiling (optional per side)
        self.gripper_joint_open = 0.0
        self.gripper_joint_closed = 1.376
        for drv_name in ("left_finger_a_1_joint", "right_finger_a_1_joint"):
            drv_spec = spec.joint(drv_name)
            if drv_spec is not None:
                self.gripper_joint_open = float(drv_spec.range[0])
                self.gripper_joint_closed = float(drv_spec.range[1])
                break

        self.mj_model = spec.compile()
        self.mj_model.vis.global_.offwidth = max(
            int(self.mj_model.vis.global_.offwidth), self.width
        )
        self.mj_model.vis.global_.offheight = max(
            int(self.mj_model.vis.global_.offheight), self.height
        )
        self.mj_data = mujoco.MjData(self.mj_model)

        self._waist_qadr = self._optional_qadr(R2_WAIST_JOINTS)
        self._neck_qadr = self._optional_qadr(R2_NECK_JOINTS)
        self._left_arm_qadr = self._required_qadr(R2_LEFT_ARM_JOINTS)
        self._right_arm_qadr = self._required_qadr(R2_RIGHT_ARM_JOINTS)

        self._grip_drivers: list[Optional[int]] = []
        self._grip_qadr: list[Optional[int]] = []
        for side in ("left", "right"):
            try:
                jid = int(self.mj_model.joint(f"{side}_finger_a_1_joint").id)
                self._grip_drivers.append(jid)
                self._grip_qadr.append(int(self.mj_model.jnt_qposadr[jid]))
            except KeyError:
                self._grip_drivers.append(None)
                self._grip_qadr.append(None)
        self._finger_couplings: list[tuple[int, int, float, float]] = []
        for side_i, drv in enumerate(self._grip_drivers):
            if drv is None:
                continue
            for eq_i in range(self.mj_model.neq):
                if (
                    self.mj_model.eq_type[eq_i] == mujoco.mjtEq.mjEQ_JOINT
                    and self.mj_model.eq_obj2id[eq_i] == drv
                ):
                    c0, c1 = self.mj_model.eq_data[eq_i][:2]
                    adr = int(self.mj_model.jnt_qposadr[self.mj_model.eq_obj1id[eq_i]])
                    self._finger_couplings.append((side_i, adr, float(c0), float(c1)))

        self._depth_renderer = mujoco.Renderer(
            self.mj_model, height=self.height, width=self.width
        )
        self._depth_renderer.enable_depth_rendering()
        self._scene_opt = mujoco.MjvOption()
        self._scene_opt.geomgroup[:] = 0
        self._scene_opt.geomgroup[0] = 1  # Render visual meshes only

    def _required_qadr(self, names: tuple[str, ...]) -> np.ndarray:
        return np.array(
            [int(self.mj_model.joint(n).qposadr[0]) for n in names], dtype=np.int64
        )

    def _optional_qadr(self, names: tuple[str, ...]) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for idx, name in enumerate(names):
            try:
                adr = int(self.mj_model.joint(name).qposadr[0])
                out.append((idx, adr))
            except KeyError:
                continue
        return out

    def sync_state(
        self,
        *,
        left_arm: np.ndarray,
        right_arm: np.ndarray,
        left_gripper_opening: float = 1.0,
        right_gripper_opening: float = 1.0,
        waist: Optional[np.ndarray] = None,
        neck: Optional[np.ndarray] = None,
    ) -> None:
        """Update robot-only MuJoCo kinematics strictly from measured joint encoders."""
        import mujoco

        d = self.mj_data
        mujoco.mj_resetData(self.mj_model, d)

        if waist is not None:
            w = np.asarray(waist, dtype=np.float64).reshape(-1)
            for idx, adr in self._waist_qadr:
                if idx < w.size and np.isfinite(w[idx]):
                    d.qpos[adr] = float(w[idx])

        if neck is not None:
            n = np.asarray(neck, dtype=np.float64).reshape(-1)
            if n.size == 1:
                # 20-DoF body reports neck pitch only
                for idx, adr in self._neck_qadr:
                    if idx == 1 and np.isfinite(n[0]):
                        d.qpos[adr] = float(n[0])
            else:
                for idx, adr in self._neck_qadr:
                    if idx < n.size and np.isfinite(n[idx]):
                        d.qpos[adr] = float(n[idx])

        d.qpos[self._left_arm_qadr] = np.asarray(left_arm, dtype=np.float64).reshape(7)
        d.qpos[self._right_arm_qadr] = np.asarray(right_arm, dtype=np.float64).reshape(
            7
        )

        grip_vals = [
            gripper_opening_to_joint(
                left_gripper_opening, self.gripper_joint_open, self.gripper_joint_closed
            ),
            gripper_opening_to_joint(
                right_gripper_opening,
                self.gripper_joint_open,
                self.gripper_joint_closed,
            ),
        ]
        for side_i, val in enumerate(grip_vals):
            qadr = self._grip_qadr[side_i]
            if qadr is not None:
                d.qpos[qadr] = val
        for side_i, adr, c0, c1 in self._finger_couplings:
            d.qpos[adr] = c0 + c1 * grip_vals[side_i]

        mujoco.mj_forward(self.mj_model, d)

    def camera_intrinsics(self, camera_name: str) -> np.ndarray:
        """Return ``3x3`` pinhole intrinsics matrix ``K`` for ``camera_name``."""
        if camera_name in self._calibrated_K:
            return self._calibrated_K[camera_name].copy()
        cid = self.mj_model.camera(camera_name).id
        fovy_rad = math.radians(float(self.mj_model.cam_fovy[cid]))
        fy = (0.5 * self.height) / math.tan(0.5 * fovy_rad)
        fx = fy
        cx = 0.5 * self.width
        cy = 0.5 * self.height
        return np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )

    def camera_extrinsics_cv(self, camera_name: str) -> np.ndarray:
        """Return ``4x4`` ``T_base_from_cv_cam`` (OpenCV optical axes) from current FK."""
        cid = self.mj_model.camera(camera_name).id
        cpos = self.mj_data.cam_xpos[cid].copy()
        cmat_mj = self.mj_data.cam_xmat[cid].reshape(3, 3).copy()
        mj_from_cv = np.diag([1.0, -1.0, -1.0])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = cmat_mj @ mj_from_cv
        T[:3, 3] = cpos
        return T

    def render_robot_depth(self, camera_name: str) -> np.ndarray:
        """Render the robot's own URDF visual-mesh depth image from ``camera_name``."""
        self._depth_renderer.update_scene(
            self.mj_data, camera=camera_name, scene_option=self._scene_opt
        )
        return self._depth_renderer.render().copy().astype(np.float32)

    def close(self) -> None:
        if self._depth_renderer is not None:
            self._depth_renderer.close()
            self._depth_renderer = None


# ---------------------------------------------------------------------------
# Multi-camera FoundationPose tracker bound to real R2Env
# ---------------------------------------------------------------------------


class R2EnvFoundationPose:
    """Real-robot multi-camera 6D Rubik's cube pose estimator & tracker for R2.

    Reads calibrated RGB-D streams and full-body joint encoders from an
    :class:`~robots.r2.hardware.r2.R2Connection`, removes robot links/fingers via
    :class:`R2URDFSelfFilterModel`, runs ``NVlabs/FoundationPose`` per visible
    camera, canonicalizes the 24-way cubic symmetry, and fuses valid views in
    ``base_link`` with outlier rejection and inverse-range-squared weighting.
    """

    def __init__(
        self,
        env: Any,
        urdf_path: Optional[str] = None,
        foundationpose_dir: str = DEFAULT_FOUNDATIONPOSE_DIR,
        config: Optional[R2VisionConfig] = None,
        mesh_export_path: Optional[str] = None,
        *,
        urdf_xml: Optional[str] = None,
    ) -> None:
        self.env = env
        self.urdf_path = str(urdf_path) if urdf_path else None
        self.foundationpose_dir = str(foundationpose_dir)
        self.config = config or R2VisionConfig()
        self.neck_pitch_model = float(NECK_PITCH_MODEL)

        self.fk_model = R2URDFSelfFilterModel(
            self.urdf_path,
            width=self.config.width,
            height=self.config.height,
            fovy_deg=self.config.camera_fovy_deg,
            urdf_xml=urdf_xml,
            calib_dir=self.config.calib_dir,
        )

        # Precompute pixel center grid (u+0.5, v+0.5)
        vs, us = np.meshgrid(
            np.arange(self.config.height, dtype=np.float64) + 0.5,
            np.arange(self.config.width, dtype=np.float64) + 0.5,
            indexing="ij",
        )
        self._grid_u = us
        self._grid_v = vs

        # 57 mm grooved neutral-albedo Rubik's cube mesh
        self.mesh = build_rubiks_cube_trimesh()
        if mesh_export_path is None:
            mesh_export_path = os.path.join(
                tempfile.gettempdir(), "r2_rubiks_cube_57mm.obj"
            )
        self.mesh_path = export_rubiks_cube_obj(mesh_export_path)
        self._bbox_3d = np.array(
            [[-0.5 * CUBE_EDGE] * 3, [0.5 * CUBE_EDGE] * 3], dtype=np.float64
        )

        self._estimator, self._nvdiffrast_render = self._load_foundationpose()
        self._prior_rot_world: np.ndarray = np.eye(3, dtype=np.float64)
        self.roi_center_hint: Optional[np.ndarray] = None
        self._last_fused: Optional[FusedPoseEstimate] = None
        self._last_observations: dict[str, CameraObservation] = {}
        self.history: list[dict[str, Any]] = []
        self.hud_frames: list[np.ndarray] = []
        self.record_hud: bool = False
        self._lingbot_model: Any = None
        self._lingbot_device: Any = None

    def _load_foundationpose(self) -> tuple[Any, Any]:
        if not os.path.isdir(self.foundationpose_dir):
            raise FileNotFoundError(
                f"FoundationPose directory not found at {self.foundationpose_dir!r}."
            )
        if self.foundationpose_dir not in sys.path:
            sys.path.insert(0, self.foundationpose_dir)

        warnings.filterwarnings(
            "ignore", message=".*torch.cuda.amp.autocast.*", category=FutureWarning
        )
        import ctypes

        import torch

        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        for lib_name in (
            "libc10.so",
            "libc10_cuda.so",
            "libtorch_cpu.so",
            "libtorch_cuda.so",
            "libtorch.so",
            "libtorch_python.so",
        ):
            lib_path = os.path.join(torch_lib, lib_name)
            if os.path.isfile(lib_path):
                ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)

        from estimater import (
            FoundationPose,
            PoseRefinePredictor,
            ScorePredictor,
            dr,
            nvdiffrast_render,
        )

        logging.getLogger().setLevel(logging.WARNING)

        scorer = ScorePredictor()
        refiner = PoseRefinePredictor()
        glctx = dr.RasterizeCudaContext()
        debug_dir = os.environ.get(
            "FOUNDATIONPOSE_DEBUG_DIR",
            os.path.join(tempfile.gettempdir(), "foundationpose_debug"),
        )
        estimator = FoundationPose(
            model_pts=self.mesh.vertices,
            model_normals=self.mesh.vertex_normals,
            symmetry_tfs=CUBE_SYMMETRY_TFS,
            mesh=self.mesh,
            scorer=scorer,
            refiner=refiner,
            glctx=glctx,
            debug=0,
            debug_dir=debug_dir,
        )
        return estimator, nvdiffrast_render

    @property
    def connection(self) -> Any:
        """Return the :class:`R2Connection` backing this perception instance."""
        if isinstance(self.env, Connection) or hasattr(self.env, "get_camera"):
            return self.env
        if self.env.robot is None:
            raise RuntimeError("R2 environment has no connected robot.")
        arm = self.env.robot.child(self.env.config.active_arms[0]).child("arm")
        return arm.owner

    def close(self) -> None:
        """Release MuJoCo self-filter renderer and nvdiffrast context cleanly."""
        import gc

        self._estimator = None
        self._nvdiffrast_render = None
        self.fk_model.close()
        gc.collect()

    def set_orientation_prior(self, rot_world: np.ndarray) -> None:
        """Update the continuous symmetry-canonicalization reference rotation."""
        self._prior_rot_world = np.asarray(rot_world, dtype=np.float64).copy()

    def reset_tracking(self, prior_rot_world: Optional[np.ndarray] = None) -> None:
        """Clear temporal tracking state (e.g., after a discrete 90 deg reorient)."""
        self._prior_rot_world = (
            np.eye(3, dtype=np.float64)
            if prior_rot_world is None
            else np.asarray(prior_rot_world, dtype=np.float64).copy()
        )
        self._last_fused = None
        self._estimator.pose_last = None

    def neck_pitch(self) -> float:
        """Return measured neck pitch in radians, or ``nan`` when unreported."""
        return neck_pitch(self.connection)

    def align_head_to_model(
        self, tolerance_rad: float = 0.02, duration: float = 2.0
    ) -> tuple[float, float]:
        """Pitch the neck down toward the workspace for optimal head-camera view."""
        return align_head_to_model(
            self.connection,
            self.neck_pitch_model,
            tolerance_rad=tolerance_rad,
            duration=duration,
        )

    @staticmethod
    def _measured_opening(state: Any, side: str) -> float:
        raw = getattr(
            state,
            "left_gripper_position" if side == "left" else "right_gripper_position",
            1.0,
        )
        values = np.asarray(raw, dtype=np.float64).reshape(-1)
        if values.size == 0 or not np.isfinite(values[0]):
            return 1.0
        return float(values[0])

    def sync_fk_from_robot(self, *, holding_cube: bool = False) -> None:
        """Sync waist, neck, dual arms, and grippers from live encoders to URDF FK."""
        state = self.connection.get_state()
        waist = getattr(state, "waist_positions", None)
        neck = getattr(state, "neck_positions", None)
        l_open = self._measured_opening(state, "left")
        r_open = self._measured_opening(state, "right")
        if holding_cube:
            min_cube_open = float(self.config.cube_hold_urdf_opening)
            if l_open < min_cube_open:
                l_open = min_cube_open
            if r_open < min_cube_open:
                r_open = min_cube_open
        self.fk_model.sync_state(
            left_arm=np.asarray(state.left_joint_positions, dtype=np.float64).reshape(
                7
            ),
            right_arm=np.asarray(state.right_joint_positions, dtype=np.float64).reshape(
                7
            ),
            left_gripper_opening=l_open,
            right_gripper_opening=r_open,
            waist=None if waist is None else np.asarray(waist, dtype=np.float64),
            neck=None if neck is None else np.asarray(neck, dtype=np.float64),
        )

    def _read_real_frame(self, sim_name: str) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        real_name = SIM_TO_REAL_CAMERA[sim_name]
        if isinstance(self.env, Connection) or hasattr(self.env, "get_camera"):
            conn = self.connection
            rgb = np.asarray(conn.get_camera(real_name))
            depth = conn.get_camera_depth(real_name)
        else:
            camera = self.env.robot.child(real_name)
            rgb = np.asarray(camera.get_frame(max_age=self.env.config.camera_max_age))
            depth = camera.get_depth()
        if depth is None:
            depth = np.zeros(rgb.shape[:2], dtype=np.float32)
        depth = np.asarray(depth, dtype=np.float32)
        if depth.shape[:2] != rgb.shape[:2]:
            depth = cv2.resize(
                depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        return fit_rgbd(rgb, depth, self.config.width, self.config.height)

    def _load_lingbot_depth(self) -> Any:
        """Lazily load the LingBot-Depth (Masked Depth Modeling) model."""
        if self._lingbot_model is not None:
            return self._lingbot_model
        import torch

        code_dir = str(self.config.lingbot_depth_code_dir)
        if code_dir and code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        weights = str(self.config.lingbot_depth_weights)
        if not os.path.isfile(weights):
            raise FileNotFoundError(
                f"LingBot-Depth weights not found at {weights!r} "
                "(set LINGBOT_DEPTH_WEIGHTS or R2VisionConfig.lingbot_depth_weights)."
            )
        from mdm.model.v2 import MDMModel

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MDMModel.from_pretrained(weights).to(device).eval()
        self._lingbot_model = model
        self._lingbot_device = device
        return model

    def _refine_depth_lingbot(
        self, rgb: np.ndarray, depth: np.ndarray, K: np.ndarray
    ) -> np.ndarray:
        """Refine a metric depth map with LingBot-Depth given RGB + raw depth + K."""
        import torch

        model = self._load_lingbot_depth()
        device = self._lingbot_device
        h, w = depth.shape[:2]
        kn = np.asarray(K, dtype=np.float32).copy()
        kn[0, 0] /= float(w)
        kn[0, 2] /= float(w)
        kn[1, 1] /= float(h)
        kn[1, 2] /= float(h)
        img_t = (
            torch.tensor(rgb / 255.0, dtype=torch.float32, device=device)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        dep_t = torch.tensor(depth, dtype=torch.float32, device=device)
        k_t = torch.tensor(kn, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            out = model.infer(img_t, depth_in=dep_t, apply_mask=False, intrinsics=k_t)
        d = out["depth"].squeeze().float().cpu().numpy()
        return np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32)

    def _segment_cube_mask(
        self,
        depth: np.ndarray,
        robot_depth: np.ndarray,
        K: np.ndarray,
        T_w_c: np.ndarray,
        roi_center: Optional[np.ndarray] = None,
        roi_radius_m: Optional[float] = None,
    ) -> np.ndarray:
        """Real-time URDF self-filtered 3D workspace foreground segmentation."""
        import cv2

        cfg = self.config
        valid_d = (
            (depth > cfg.depth_min_m) & (depth < cfg.depth_max_m) & np.isfinite(depth)
        )
        # Dilate the robot's minimum-depth silhouette in 2D to absorb small real
        # hand-eye calibration offsets along finger/wrist edges.
        r_inf = np.where(
            (robot_depth > 0.04) & (robot_depth < 1.80), robot_depth, 10.0
        ).astype(np.float32)
        if cfg.self_filter_dilate_px > 1:
            k = int(cfg.self_filter_dilate_px) | 1
            r_min = cv2.erode(r_inf, np.ones((k, k), np.uint8))
        else:
            r_min = r_inf
        robot_valid = r_min < 9.0
        not_robot = (~robot_valid) | (depth < (r_min - cfg.self_filter_margin_m))
        fg = valid_d & not_robot

        if int(fg.sum()) < 20:
            return np.zeros_like(fg, dtype=bool)

        xc = (self._grid_u - K[0, 2]) * depth / K[0, 0]
        yc = (self._grid_v - K[1, 2]) * depth / K[1, 1]
        pts_c = np.stack([xc, yc, depth], axis=-1)
        pts_w = pts_c @ T_w_c[:3, :3].T + T_w_c[:3, 3]

        in_workspace = (
            fg
            & (pts_w[..., 0] > cfg.workspace_x[0])
            & (pts_w[..., 0] < cfg.workspace_x[1])
            & (pts_w[..., 1] > cfg.workspace_y[0])
            & (pts_w[..., 1] < cfg.workspace_y[1])
            & (pts_w[..., 2] > cfg.table_height + cfg.table_clearance_m)
            & (pts_w[..., 2] < cfg.workspace_z_max)
        )
        if roi_center is not None and roi_radius_m is not None:
            center = np.asarray(roi_center, dtype=np.float64).reshape(1, 1, 3)
            in_workspace = in_workspace & (
                np.linalg.norm(pts_w - center, axis=-1) < float(roi_radius_m)
            )
        if int(in_workspace.sum()) < 20:
            return np.zeros_like(fg, dtype=bool)

        # When an in-hand ROI center is known, pick the connected foreground
        # component whose 3D centroid is closest to roi_center rather than letting
        # a larger/closer leaked finger patch pull the global median away from the cube.
        if roi_center is not None:
            center_vec = np.asarray(roi_center, dtype=np.float64).reshape(3)
            ws_open = cv2.morphologyEx(
                in_workspace.astype(np.uint8),
                cv2.MORPH_OPEN,
                np.ones((3, 3), np.uint8),
            )
            n_ws, ws_labels, ws_stats, _ = cv2.connectedComponentsWithStats(
                ws_open, connectivity=8
            )
            best_med: Optional[np.ndarray] = None
            best_dist = float("inf")
            for lbl in range(1, n_ws):
                if int(ws_stats[lbl, cv2.CC_STAT_AREA]) < 40:
                    continue
                comp_pts = pts_w[ws_labels == lbl]
                comp_med = np.median(comp_pts, axis=0)
                dist = float(np.linalg.norm(comp_med - center_vec))
                if dist < best_dist:
                    best_dist = dist
                    best_med = comp_med
            med_xyz = (
                best_med
                if best_med is not None
                else np.median(pts_w[in_workspace], axis=0)
            )
        else:
            med_xyz = np.median(pts_w[in_workspace], axis=0)

        tight = in_workspace & (
            np.linalg.norm(pts_w - med_xyz, axis=-1) < (CUBE_EDGE * 1.05)
        )
        mask_u8 = cv2.morphologyEx(
            tight.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_u8, connectivity=8
        )
        if n_labels <= 1:
            return np.zeros_like(fg, dtype=bool)
        largest_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return labels == largest_lbl

    def capture(
        self,
        cameras: tuple[str, ...] = ONBOARD_CAMERAS,
        roi_center: Optional[np.ndarray] = None,
        roi_radius_m: Optional[float] = None,
        holding_cube: bool = False,
    ) -> dict[str, CameraObservation]:
        """Capture live RGB-D frames, encoder FK extrinsics, and URDF self-filtered masks."""
        self.sync_fk_from_robot(holding_cube=holding_cube)
        observations: dict[str, CameraObservation] = {}
        for sim_name in cameras:
            if sim_name not in SIM_TO_REAL_CAMERA:
                raise KeyError(f"No real camera mapped for {sim_name!r}.")
            K = (
                np.asarray(
                    self.config.camera_intrinsics_override[sim_name], dtype=np.float64
                )
                if sim_name in self.config.camera_intrinsics_override
                else self.fk_model.camera_intrinsics(sim_name)
            )
            T_w_c = self.fk_model.camera_extrinsics_cv(sim_name)
            rgb, depth = self._read_real_frame(sim_name)
            if (
                self.config.lingbot_depth
                and sim_name in self.config.lingbot_depth_cameras
            ):
                depth = self._refine_depth_lingbot(rgb, depth, K)
            robot_depth = self.fk_model.render_robot_depth(sim_name)
            mask = self._segment_cube_mask(
                depth,
                robot_depth,
                K,
                T_w_c,
                roi_center=roi_center,
                roi_radius_m=roi_radius_m,
            )
            observations[sim_name] = CameraObservation(
                camera_name=sim_name,
                rgb=rgb,
                depth=depth,
                K=K,
                T_world_from_cam=T_w_c,
                robot_depth=robot_depth,
                cube_mask=mask,
            )
        return observations

    def _depth_consistency_mm(
        self, obs: CameraObservation, T_cam_from_obj: np.ndarray
    ) -> float:
        """Render the 57 mm cube at ``T_cam_from_obj`` and return median depth error in mm."""
        import torch

        H, W = obs.depth.shape[:2]
        pose_t = torch.as_tensor(
            T_cam_from_obj[None], dtype=torch.float32, device="cuda"
        )
        _, depth_ren, _ = self._nvdiffrast_render(
            K=obs.K.astype(np.float32),
            H=H,
            W=W,
            ob_in_cams=pose_t,
            glctx=self._estimator.glctx,
            mesh_tensors=self._estimator.mesh_tensors,
            use_light=False,
        )
        d_pred = depth_ren[0].detach().cpu().numpy()
        overlap = (d_pred > 0.04) & (obs.depth > 0.04) & obs.cube_mask
        if int(overlap.sum()) < 25:
            return 25.0
        return float(np.median(np.abs(d_pred[overlap] - obs.depth[overlap])) * 1000.0)

    def _estimate_single_camera(
        self, obs: CameraObservation, allow_track: bool
    ) -> Optional[CameraPoseEstimate]:
        import torch

        n_px = int(obs.cube_mask.sum())
        if n_px < self.config.min_mask_pixels:
            return None

        K32 = obs.K.astype(np.float32)
        used_mode = "register"
        T_cam_obj: Optional[np.ndarray] = None
        score_val = 0.0
        res_mm = 25.0

        if allow_track and self._last_fused is not None:
            T_c_w = np.linalg.inv(obs.T_world_from_cam)
            T_prior_w = np.eye(4, dtype=np.float64)
            T_prior_w[:3, :3] = self._last_fused.rot_world
            T_prior_w[:3, 3] = self._last_fused.pos_world
            T_seed_c = T_c_w @ T_prior_w
            tf_to_center = (
                self._estimator.get_tf_to_centered_mesh().detach().cpu().numpy()
            )
            pose_seed_centered = T_seed_c @ np.linalg.inv(tf_to_center)
            self._estimator.pose_last = torch.as_tensor(
                pose_seed_centered[None], dtype=torch.float32, device="cuda"
            )
            T_track = self._estimator.track_one(
                rgb=obs.rgb,
                depth=obs.depth,
                K=K32,
                iteration=self.config.track_iters,
            ).astype(np.float64)
            res_mm = self._depth_consistency_mm(obs, T_track)
            if res_mm <= self.config.track_max_residual_mm:
                T_cam_obj = T_track
                used_mode = "track"
                score_val = 10.0 - res_mm

        if T_cam_obj is None:
            T_cam_obj = self._estimator.register(
                K=K32,
                rgb=obs.rgb,
                depth=obs.depth,
                ob_mask=obs.cube_mask,
                iteration=self.config.register_iters,
            ).astype(np.float64)
            used_mode = "register"
            score_val = (
                float(self._estimator.scores[0].item())
                if getattr(self._estimator, "scores", None) is not None
                else 0.0
            )
            res_mm = self._depth_consistency_mm(obs, T_cam_obj)

        T_w_obj = obs.T_world_from_cam @ T_cam_obj
        pos_w = T_w_obj[:3, 3].copy()
        rot_w, _ = canonicalize_cube_rotation(
            T_w_obj[:3, :3], self._prior_rot_world, CUBE_SYMMETRY_TFS
        )
        range_m = max(0.08, float(np.linalg.norm(T_cam_obj[:3, 3])))
        fit_factor = 1.0 / (1.0 + (res_mm / 2.5) ** 2)
        px_factor = min(1.0, math.sqrt(n_px / 1500.0))
        weight = float((fit_factor * px_factor) / (range_m * range_m))

        return CameraPoseEstimate(
            camera_name=obs.camera_name,
            mode=used_mode,
            mask_pixels=n_px,
            score=score_val,
            depth_residual_mm=res_mm,
            range_m=range_m,
            weight=weight,
            pos_world=pos_w,
            rot_world=rot_w,
            T_cam_from_obj=T_cam_obj,
        )

    def estimate_pose(
        self,
        stage: str = "control",
        cameras: tuple[str, ...] = ONBOARD_CAMERAS,
        force_register: bool = False,
    ) -> FusedPoseEstimate:
        """Capture onboard RGB-D views, run FoundationPose, and return fused 6D pose."""
        t0 = time.monotonic()
        table_stages = ("table_survey", "table_closeup_verify")
        use_roi = (stage not in table_stages) and (self.roi_center_hint is not None)
        observations = self.capture(
            cameras=cameras,
            roi_center=self.roi_center_hint if use_roi else None,
            roi_radius_m=self.config.in_hand_roi_radius_m if use_roi else None,
            holding_cube=(stage not in table_stages),
        )
        self._last_observations = observations

        force_reg_stages = (
            "vision_check",
            "in_hand",
            "table_survey",
            "table_closeup_verify",
            "midair_handoff",
            "pickup_complete",
            "switch_grab",
            "switch_after",
            "reorient_grab",
            "reorient_after",
        )
        allow_track = (not force_register) and (stage not in force_reg_stages)

        # Evaluate close-range wrist cameras before distant head_camera during
        # operational in-hand stages so a clean high-coverage wrist fit can
        # short-circuit the low-weight (~8%) distant head inference.
        full_multiview_stages = (
            "vision_check",
            "in_hand",
            "table_survey",
            "table_closeup_verify",
        )
        allow_fast_skip = (
            self.config.fast_close_camera_skip
            and stage not in full_multiview_stages
            and "head_camera" in cameras
            and len(cameras) > 1
        )
        ordered_cameras = (
            tuple(c for c in cameras if c != "head_camera") + ("head_camera",)
            if allow_fast_skip
            else tuple(cameras)
        )
        roi_vec = (
            np.asarray(self.roi_center_hint, dtype=np.float64).reshape(3)
            if (use_roi and self.roi_center_hint is not None)
            else None
        )
        roi_lim = max(0.065, float(self.config.in_hand_roi_radius_m))

        cam_estimates: list[CameraPoseEstimate] = []
        for cname in ordered_cameras:
            if (
                allow_fast_skip
                and cname == "head_camera"
                and any(
                    e.mask_pixels >= self.config.close_camera_min_pixels
                    and e.depth_residual_mm <= self.config.close_camera_max_residual_mm
                    and (
                        roi_vec is None
                        or float(np.linalg.norm(e.pos_world - roi_vec)) <= roi_lim
                    )
                    for e in cam_estimates
                )
            ):
                continue
            est = self._estimate_single_camera(
                observations[cname], allow_track=allow_track
            )
            if (
                est is not None
                and est.depth_residual_mm < self.config.max_camera_residual_mm
            ):
                cam_estimates.append(est)

        if not cam_estimates and allow_track:
            for cname in ordered_cameras:
                est = self._estimate_single_camera(
                    observations[cname], allow_track=False
                )
                if (
                    est is not None
                    and est.depth_residual_mm < self.config.max_camera_residual_mm
                ):
                    cam_estimates.append(est)

        if not cam_estimates:
            mask_summary = {
                cname: int(observations[cname].cube_mask.sum()) for cname in cameras
            }
            raise RuntimeError(
                f"FoundationPose could not detect the Rubik's cube in any onboard camera "
                f"at stage={stage!r} (mask_pixels={mask_summary})."
            )

        # Guard against a close-range leaked finger/wrist mask outvoting valid views
        # during in-hand stages: prefer estimates within the known in-hand ROI first.
        candidates = cam_estimates
        if use_roi and self.roi_center_hint is not None:
            roi_vec = np.asarray(self.roi_center_hint, dtype=np.float64).reshape(3)
            roi_lim = max(0.065, float(self.config.in_hand_roi_radius_m))
            within_roi = [
                e
                for e in cam_estimates
                if float(np.linalg.norm(e.pos_world - roi_vec)) <= roi_lim
            ]
            if within_roi:
                candidates = within_roi
            else:
                candidates = [
                    min(
                        cam_estimates,
                        key=lambda e: float(np.linalg.norm(e.pos_world - roi_vec)),
                    )
                ]

        # Reject occluded camera outliers relative to highest-weight valid view
        best_single = max(candidates, key=lambda e: e.weight)
        inliers = [
            e
            for e in candidates
            if float(np.linalg.norm(e.pos_world - best_single.pos_world))
            < self.config.outlier_reject_m
        ]
        if not inliers:
            inliers = [best_single]

        w_sum = sum(e.weight for e in inliers)
        norm_w = [e.weight / w_sum for e in inliers]
        fused_pos = sum(w * e.pos_world for w, e in zip(norm_w, inliers))
        aligned_rots = [
            canonicalize_cube_rotation(
                e.rot_world, best_single.rot_world, CUBE_SYMMETRY_TFS
            )[0]
            for e in inliers
        ]
        fused_rot = _average_rotations(aligned_rots, norm_w)

        self._prior_rot_world = fused_rot.copy()
        latency_ms = (time.monotonic() - t0) * 1000.0

        fused = FusedPoseEstimate(
            stage=stage,
            pos_world=fused_pos,
            rot_world=fused_rot,
            active_cameras=[e.camera_name for e in inliers],
            camera_estimates=inliers,
            latency_ms=latency_ms,
        )
        self._last_fused = fused

        euler_deg = Rotation.from_matrix(fused_rot).as_euler("xyz", degrees=True)
        self.history.append(
            {
                "index": len(self.history) + 1,
                "stage": stage,
                "active_cameras": list(fused.active_cameras),
                "est_pos": [round(float(v), 5) for v in fused_pos],
                "est_rpy_deg": [round(float(v), 2) for v in euler_deg],
                "latency_ms": round(float(latency_ms), 1),
                "per_camera": [
                    {
                        "camera": e.camera_name,
                        "mode": e.mode,
                        "mask_pixels": int(e.mask_pixels),
                        "depth_residual_mm": round(float(e.depth_residual_mm), 2),
                        "range_m": round(float(e.range_m), 3),
                        "weight": round(float(e.weight), 2),
                        "pos_world": [round(float(v), 5) for v in e.pos_world],
                    }
                    for e in inliers
                ],
            }
        )
        if self.record_hud:
            self.hud_frames.append(
                self.render_multiview_hud(use_cached=True, panel_size=(480, 360))
            )
        return fused

    def sense(self, stage: str = "control") -> tuple[np.ndarray, np.ndarray]:
        """Controller callback returning ``(pos_world, rot_world)`` from FoundationPose."""
        fused = self.estimate_pose(stage=stage)
        return fused.pos_world.copy(), fused.rot_world.copy()

    def summary_metrics(self) -> dict[str, Any]:
        """Return aggregate perception latency and camera-residual telemetry."""
        if not self.history:
            return {"num_queries": 0, "mesh_path": self.mesh_path}
        lats = [float(r["latency_ms"]) for r in self.history]
        residuals = [
            float(c["depth_residual_mm"])
            for r in self.history
            for c in r.get("per_camera", [])
        ]
        return {
            "num_queries": len(self.history),
            "mesh_path": self.mesh_path,
            "mean_latency_ms": round(float(np.mean(lats)), 1),
            "median_depth_residual_mm": (
                round(float(np.median(residuals)), 2) if residuals else None
            ),
            "max_depth_residual_mm": (
                round(float(np.max(residuals)), 2) if residuals else None
            ),
        }

    # -----------------------------------------------------------------------
    # 2x2 real-camera 6D pose overlay HUD
    # -----------------------------------------------------------------------

    def _draw_6d_overlay(
        self,
        rgb: np.ndarray,
        K: np.ndarray,
        T_world_from_cam: np.ndarray,
        pos_w: Optional[np.ndarray],
        rot_w: Optional[np.ndarray],
        mask: Optional[np.ndarray],
        title: str,
    ) -> np.ndarray:
        """Overlay segmented mask contour, 3D 57mm bounding box, and XYZ axes on RGB."""
        import cv2

        canvas = rgb.copy()
        if mask is not None and mask.any():
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(canvas, contours, -1, (0, 255, 255), 1, cv2.LINE_AA)

        if pos_w is not None and rot_w is not None:
            T_w_obj = np.eye(4, dtype=np.float64)
            T_w_obj[:3, :3] = rot_w
            T_w_obj[:3, 3] = pos_w
            T_c_obj = np.linalg.inv(T_world_from_cam) @ T_w_obj

            if T_c_obj[2, 3] > 0.04:
                lo, hi = self._bbox_3d[0], self._bbox_3d[1]
                corners = np.array(
                    [
                        [lo[0], lo[1], lo[2]],
                        [hi[0], lo[1], lo[2]],
                        [hi[0], hi[1], lo[2]],
                        [lo[0], hi[1], lo[2]],
                        [lo[0], lo[1], hi[2]],
                        [hi[0], lo[1], hi[2]],
                        [hi[0], hi[1], hi[2]],
                        [lo[0], hi[1], hi[2]],
                    ],
                    dtype=np.float64,
                )
                pts_c = corners @ T_c_obj[:3, :3].T + T_c_obj[:3, 3]
                if np.all(pts_c[:, 2] > 0.02):
                    proj = pts_c @ K.T
                    uv = np.round(proj[:, :2] / proj[:, 2:3]).astype(np.int32)
                    edges = (
                        (0, 1),
                        (1, 2),
                        (2, 3),
                        (3, 0),
                        (4, 5),
                        (5, 6),
                        (6, 7),
                        (7, 4),
                        (0, 4),
                        (1, 5),
                        (2, 6),
                        (3, 7),
                    )
                    for i0, i1 in edges:
                        cv2.line(
                            canvas,
                            tuple(uv[i0].tolist()),
                            tuple(uv[i1].tolist()),
                            (40, 255, 90),
                            2,
                            cv2.LINE_AA,
                        )

                    axis_pts = np.array(
                        [
                            [0.0, 0.0, 0.0],
                            [0.038, 0.0, 0.0],
                            [0.0, 0.038, 0.0],
                            [0.0, 0.0, 0.038],
                        ],
                        dtype=np.float64,
                    )
                    ax_c = axis_pts @ T_c_obj[:3, :3].T + T_c_obj[:3, 3]
                    if np.all(ax_c[:, 2] > 0.02):
                        ap = ax_c @ K.T
                        auv = np.round(ap[:, :2] / ap[:, 2:3]).astype(np.int32)
                        colors = ((255, 60, 60), (60, 255, 60), (70, 140, 255))
                        for k, col in enumerate(colors, start=1):
                            cv2.line(
                                canvas,
                                tuple(auv[0].tolist()),
                                tuple(auv[k].tolist()),
                                col,
                                2,
                                cv2.LINE_AA,
                            )

        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (18, 22, 28), -1)
        cv2.putText(
            canvas,
            title,
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def render_multiview_hud(
        self,
        use_cached: bool = True,
        panel_size: Optional[tuple[int, int]] = (480, 360),
    ) -> np.ndarray:
        """Render a 2x2 quad-view HUD: 3 onboard RGB-D views + telemetry panel."""
        import cv2

        obs_map = (
            self._last_observations
            if (use_cached and self._last_observations)
            else self.capture(cameras=ONBOARD_CAMERAS)
        )
        est = self._last_fused

        panels: list[np.ndarray] = []
        for cname in ONBOARD_CAMERAS:
            ob = obs_map[cname]
            active_tag = (
                "ACTIVE"
                if (est is not None and cname in est.active_cameras)
                else "standby"
            )
            title = f"{cname} [{active_tag}] mask={int(ob.cube_mask.sum())}px"
            panels.append(
                self._draw_6d_overlay(
                    ob.rgb,
                    ob.K,
                    ob.T_world_from_cam,
                    None if est is None else est.pos_world,
                    None if est is None else est.rot_world,
                    ob.cube_mask,
                    title,
                )
            )

        # Panel 4: Live FoundationPose telemetry + head depth/mask preview
        p4 = np.full((self.config.height, self.config.width, 3), 22, dtype=np.uint8)
        head_ob = obs_map.get("head_camera")
        if head_ob is not None:
            d_vis = np.clip((head_ob.depth - 0.1) / 1.4, 0.0, 1.0)
            d_u8 = (d_vis * 255).astype(np.uint8)
            d_col = np.ascontiguousarray(
                cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)[:, :, ::-1]
            )
            d_col[head_ob.depth <= 0.04] = (20, 24, 30)
            if head_ob.cube_mask.any():
                d_col[head_ob.cube_mask] = (60, 255, 120)
            p4 = d_col

        cv2.rectangle(p4, (0, 0), (p4.shape[1], 145), (18, 22, 28), -1)
        if est is not None:
            rpy = Rotation.from_matrix(est.rot_world).as_euler("xyz", degrees=True)
            lines = [
                f"R2 Real FoundationPose [{est.stage}] {est.latency_ms:.0f} ms",
                f"Active: {', '.join(c.split('_')[0] for c in est.active_cameras)}",
                f"XYZ: [{est.pos_world[0]:.4f}, {est.pos_world[1]:.4f}, {est.pos_world[2]:.4f}] m",
                f"RPY: [{rpy[0]:+.1f}, {rpy[1]:+.1f}, {rpy[2]:+.1f}] deg",
            ]
            for ce in est.camera_estimates[:2]:
                lines.append(
                    f"  {ce.camera_name.split('_')[0]}({ce.mode}): "
                    f"z={ce.range_m:.2f}m px={ce.mask_pixels} res={ce.depth_residual_mm:.1f}mm w={ce.weight:.1f}"
                )
        else:
            lines = ["R2 Real FoundationPose [no estimate yet]"]

        for i, txt in enumerate(lines):
            col = (120, 255, 160) if i == 0 else (235, 245, 255)
            cv2.putText(
                p4,
                txt,
                (10, 22 + i * 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                col,
                1,
                cv2.LINE_AA,
            )
        panels.append(p4)

        if panel_size is not None:
            pw, ph = int(panel_size[0]), int(panel_size[1])
            panels = [
                cv2.resize(p, (pw, ph), interpolation=cv2.INTER_AREA) for p in panels
            ]

        top_row = np.concatenate([panels[0], panels[1]], axis=1)
        bot_row = np.concatenate([panels[2], panels[3]], axis=1)
        return np.concatenate([top_row, bot_row], axis=0)
