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


"""Run R1 calibration and trial changes on the Isaac application thread."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from components.sim.robodojo import env_server
from components.sim.robodojo.env_facade import RoboDojoEnvFacade
from components.tools.r1.geometry import (
    finger_contact_centres,
    grasp_axes,
    mounting_calibration,
    pose_matrix,
)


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

    from components.sim.robodojo.agent_support import _motion_robot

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
        native = pose_matrix(
            manager.get_real_endpose(robot, [env_idx], is_relative=False)[env_idx]
        )
        mount = manager.get_link_pose(
            robot, robot.base_link, [env_idx], is_relative=False
        )[env_idx]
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
            pose = pose_matrix(
                manager.get_link_pose(robot, link, [env_idx], is_relative=False)[
                    env_idx
                ]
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
        centres = finger_contact_centres(*finger_points)
        offset = centres.mean(axis=0)
        pad_offsets_in_finger = []
        for centre, pose in zip(centres, finger_poses, strict=True):
            world_pad = native[:3, :3] @ centre + native[:3, 3]
            pad_offsets_in_finger.append(
                (pose[:3, :3].T @ (world_pad - pose[:3, 3])).tolist()
            )
        tools[arm] = {
            "offset_in_native_m": offset.tolist(),
            "rotation_to_native": grasp_axes(centres[1] - centres[0], offset).tolist(),
            "contact_centres_in_native_m": centres.tolist(),
            "finger_links": finger_links,
            "pad_offsets_in_finger_m": pad_offsets_in_finger,
            "calibrated_jaw_m": float(np.linalg.norm(centres[1] - centres[0])),
            "native_link": robot.ee_link_name,
            "method": "loaded_collision_inner_faces",
        }
    support, top = _support_surface(stage, env.scene_manager, env_idx=env_idx)
    frame = mounting_calibration(
        mounts["left"], mounts["right"], top, support_surface=support
    )
    frame["tcp"] = "calibrated_grasp_tcp"
    return {
        "coordinate_calibration": frame,
        "native_tcp": "native_wrist_ik",
        "tools": tools,
    }


def measure_jaws(env, tools: dict) -> dict[str, float]:
    """Measure the distance between the two live finger pads on each arm."""
    from components.sim.robodojo.agent_support import _motion_robot

    widths = {}
    for arm, tool in tools.items():
        robot = _motion_robot(env, arm)
        pads = []
        for link, offset in zip(
            tool["finger_links"], tool["pad_offsets_in_finger_m"], strict=True
        ):
            pose = pose_matrix(
                env.robot_manager.get_link_pose(robot, link, [0], is_relative=False)[0]
            )
            pads.append(pose[:3, :3] @ offset + pose[:3, 3])
        widths[arm] = float(1000 * np.linalg.norm(pads[0] - pads[1]))
    return widths


class EpisodeFacade(RoboDojoEnvFacade):
    """Only the private R1 worker exposes trial selection and jaw measurements."""

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc.update(
            {
                "env.select_trial": self.env.select_trial,
                "env.calibrate": self._calibrate,
                "env.measure_jaws": self._measure_jaws,
            }
        )
        self._readonly_methods.add("env.measure_jaws")

    def _calibrate(self) -> dict:
        frame = calibrate(self.env.env)
        self._tools = frame["tools"]
        return frame

    def _measure_jaws(self) -> dict[str, float]:
        return measure_jaws(self.env.env, self._tools)


if __name__ == "__main__":
    args = env_server.build_parser().parse_args()
    args.mode = "r1"
    os.environ["ROBODOJO_STEP_LIM"] = str(args.max_episode_steps)
    env_server.serve(args, EpisodeFacade)
