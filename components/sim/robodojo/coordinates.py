# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.
"""Calibrate the grasp centre from the loaded X5 collision geometry and live links."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def _grasp_axes(closing: np.ndarray, approach: np.ndarray) -> np.ndarray:
    """Build canonical tool axes from measured jaw and wrist-to-finger directions."""
    x, z = (np.asarray(value, dtype=np.float64).copy() for value in (closing, approach))
    if any(
        value.shape != (3,)
        or not np.isfinite(value).all()
        or np.linalg.norm(value) < 1e-6
        for value in (x, z)
    ):
        raise ValueError("general requires measurable jaw and approach axes")
    x /= np.linalg.norm(x)
    if x[np.argmax(np.abs(x))] < 0:
        x *= -1
    z /= np.linalg.norm(z)
    if abs(x @ z) > 0.1:
        raise ValueError("measured jaw and approach axes are not perpendicular")
    z -= x * (x @ z)
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


def _pose_matrix(pose: Any) -> np.ndarray:
    """Convert a world xyz/wxyz pose to a rigid 4x4 transform."""
    value = np.asarray(pose, dtype=np.float64)
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError("Expected seven finite xyz/wxyz values")
    if not np.isclose(np.linalg.norm(value[3:]), 1, atol=1e-4):
        raise ValueError("Expected a unit wxyz quaternion")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(value[[4, 5, 6, 3]]).as_matrix()
    result[:3, 3] = value[:3]
    return result


def _mounting_calibration(
    left: Any, right: Any, surface: Any, *, support_surface: str = "table"
) -> dict[str, Any]:
    """Construct the shared arm frame and record the measured support surface."""
    if support_surface not in ("table", "floor"):
        raise ValueError("Support surface must be a table or a floor")
    left, right, surface = (
        np.asarray(v, dtype=np.float64) for v in (left, right, surface)
    )
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (left, right, surface)):
        raise ValueError("Mount and support positions must be finite xyz vectors")
    lateral = left - right
    lateral[2] = 0
    if np.linalg.norm(lateral) < 1e-6:
        raise ValueError("Two distinguishable arm mounting centres are required")
    lateral /= np.linalg.norm(lateral)
    up = np.array([0.0, 0.0, 1.0])
    rotation = np.column_stack((np.cross(lateral, up), lateral, up))
    return {
        "base_xyz": ((left + right) / 2).tolist(),
        "base_rotation": rotation.tolist(),
        f"{support_surface}_top_xyz": surface.tolist(),
        "left_mount_xyz": left.tolist(),
        "right_mount_xyz": right.tolist(),
    }


def _finger_contact_centres(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Use the opposed inner faces in native axes where the jaws slide along Y."""
    first_below = (first[:, 1].min() + first[:, 1].max()) < (
        second[:, 1].min() + second[:, 1].max()
    )
    inward_limits = (np.max, np.min) if first_below else (np.min, np.max)
    centres = []
    for vertices, inward in zip((first, second), inward_limits, strict=True):
        lateral = vertices[:, 1]
        face = vertices[np.isclose(lateral, inward(lateral), rtol=0, atol=1e-5)]
        if len(face) < 3:
            raise ValueError("Missing flat inner contact face on a finger")
        centres.append((face.min(axis=0) + face.max(axis=0)) / 2)
    return np.asarray(centres)


def _vertices_in_link(stage, root, link_name):
    """Read collision vertices relative to their rigid link, not a stale USD pose."""
    from pxr import Usd, UsdGeom, UsdPhysics

    # Imported USD assets can repeat the link name under visuals/collisions.
    # Only the rigid body carries the live pose returned by the articulation.
    links = [
        prim
        for prim in Usd.PrimRange(root)
        if prim.GetName() == link_name and prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(links) != 1:
        raise ValueError(f"Expected exactly one loaded robot link {link_name!r}")
    link = links[0]
    cache = UsdGeom.XformCache()
    inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(link)).T)
    meshes = {}
    # The X5 asset applies CollisionAPI to a parent Xform, while its geometry
    # lives on child meshes. Other assets may apply it directly to the mesh.
    for collider in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
        if not collider.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() is False:
            continue
        for prim in Usd.PrimRange(collider, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh):
                meshes[str(prim.GetPath())] = prim
    vertices = []
    for prim in meshes.values():
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        transform = inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        vertices.append(points @ transform[:3, :3].T + transform[:3, 3])
    if not vertices:
        raise ValueError(
            f"No loaded collision mesh for {link_name!r}; cannot calibrate TCP"
        )
    result = np.concatenate(vertices)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite gripper collision geometry")
    return result


def _support_surface(stage, scene_manager, env_idx: int = 0) -> tuple[str, np.ndarray]:
    """Measure the loaded table or the ground in scenes without a table."""
    from pxr import Usd, UsdGeom

    table = scene_manager._tables[env_idx]
    if table is None:
        grounds = scene_manager._grounds[env_idx]
        if len(grounds) != 1:
            raise ValueError("Expected one loaded ground in a scene without a table")
        name, surface = "floor", grounds[0]
    else:
        name, surface = "table", table

    prim = stage.GetPrimAtPath(surface.prim_path)
    if not prim:
        raise ValueError(f"Missing loaded {name} prim: {surface.prim_path}")
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        .ComputeWorldBound(prim)
        .ComputeAlignedRange()
    )
    low, high = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
    if (
        not np.isfinite([low, high]).all()
        or np.any(high[:2] <= low[:2])
        or high[2] < low[2]
        or (name == "table" and high[2] == low[2])
    ):
        raise ValueError(f"Missing measured {name} geometry")
    top = (low + high) / 2
    top[2] = high[2]
    return name, top


def calibrate(env, env_idx: int = 0):
    """Calibrate from live robot links and the loaded support surface for ``env_idx``."""
    import omni.usd

    from components.sim.robodojo.agent_support import _by_env, _motion_robot

    stage = omni.usd.get_context().get_stage()
    manager = env.robot_manager
    mounts, tools = {}, {}
    for arm in ("left", "right"):
        robot = _motion_robot(env, arm)
        articulation = manager.robot_key[manager.robot_list.index(robot)]
        roots = [
            prim
            for prim in stage.Traverse()
            if re.fullmatch(articulation.cfg.prim_path, str(prim.GetPath()))
            and str(prim.GetPath()).startswith(
                manager.scene.env_prim_paths[env_idx] + "/"
            )
        ]
        if len(roots) != 1:
            raise ValueError(
                "Cannot identify the loaded arm articulation for calibration"
            )
        root = roots[0]
        native = _pose_matrix(
            _by_env(
                manager.get_real_endpose(robot, [env_idx], is_relative=False), env_idx
            )
        )
        mount = _by_env(
            manager.get_link_pose(robot, robot.base_link, [env_idx], is_relative=False),
            env_idx,
        )
        mounts[arm] = np.asarray(mount)[:3]
        urdf = ET.parse(Path(robot.urdf_path)).getroot()
        joints = {joint.attrib["name"]: joint for joint in urdf.findall("joint")}
        finger_points = []
        finger_links = []
        finger_poses = []
        for name in robot.gripper_joints_name:
            joint = joints[name]
            if joint.attrib["type"] != "prismatic":
                raise ValueError(
                    "Grasp calibration currently requires a parallel-jaw gripper"
                )
            link = joint.find("child").attrib["link"]
            pose = _pose_matrix(
                _by_env(
                    manager.get_link_pose(robot, link, [env_idx], is_relative=False),
                    env_idx,
                )
            )
            vertices = _vertices_in_link(stage, root, link)
            world = vertices @ pose[:3, :3].T + pose[:3, 3]
            finger_points.append((world - native[:3, 3]) @ native[:3, :3])
            finger_links.append(link)
            finger_poses.append(pose)
        if len(finger_points) != 2:
            raise ValueError("Grasp calibration requires two measured finger links")
        # X5 and Aloha both slide along native Y. The opposing inner faces are
        # measured from meshes; no fixed wrist-to-grasp distance is assumed.
        centres = _finger_contact_centres(*finger_points)
        offset = centres.mean(axis=0)
        pad_offsets_in_finger = []
        for centre, pose in zip(centres, finger_poses, strict=True):
            world_pad = native[:3, :3] @ centre + native[:3, 3]
            pad_offsets_in_finger.append(
                (pose[:3, :3].T @ (world_pad - pose[:3, 3])).tolist()
            )
        tools[arm] = {
            "offset_in_native_m": offset.tolist(),
            "rotation_to_native": _grasp_axes(centres[1] - centres[0], offset).tolist(),
            "contact_centres_in_native_m": centres.tolist(),
            "finger_links": finger_links,
            "pad_offsets_in_finger_m": pad_offsets_in_finger,
            "calibrated_jaw_m": float(np.linalg.norm(centres[1] - centres[0])),
            "native_link": robot.ee_link_name,
            "method": "loaded_collision_inner_faces",
        }
    slot_pad_cal = {
        arm: (
            tools[arm]["finger_links"],
            [
                np.asarray(v, dtype=np.float64)
                for v in tools[arm]["pad_offsets_in_finger_m"]
            ],
        )
        for arm in ("left", "right")
    }
    existing_cal = getattr(env, "_rpent_finger_pad_cal", None)
    if not isinstance(existing_cal, dict) or not all(
        isinstance(k, int) for k in existing_cal
    ):
        existing_cal = {}
    existing_cal[int(env_idx)] = slot_pad_cal
    env._rpent_finger_pad_cal = existing_cal
    support, top = _support_surface(stage, env.scene_manager, env_idx=env_idx)
    frame = _mounting_calibration(
        mounts["left"], mounts["right"], top, support_surface=support
    )
    frame["tcp"] = "calibrated_grasp_tcp"
    return {
        "coordinate_calibration": frame,
        "native_tcp": "native_wrist_ik",
        "tools": tools,
    }
