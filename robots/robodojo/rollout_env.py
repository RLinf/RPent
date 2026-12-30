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
from typing import Any

import numpy as np

from components.sim.robodojo import env_server
from components.sim.robodojo.env_facade import RoboDojoEnvFacade
from rpent.spatial.calibration import (
    calibrate_finger_pads,
    grasp_axes,
    jaw_width_mm,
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


def _support_surface(stage, scene_manager) -> tuple[str, np.ndarray]:
    """Measure the loaded table or the ground in scenes without a table."""
    from pxr import Usd, UsdGeom

    table = scene_manager._tables[0]
    if table is None:
        grounds = scene_manager._grounds[0]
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


def calibrate(env: Any) -> dict[str, Any]:
    """Calibrate from live robot links and the loaded support surface in the R1 worker."""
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
            and str(prim.GetPath()).startswith(manager.scene.env_prim_paths[0] + "/")
        ]
        if len(roots) != 1:
            raise ValueError(
                "Cannot identify the loaded arm articulation for calibration"
            )
        root = roots[0]
        native = pose_matrix(manager.get_real_endpose(robot, [0], is_relative=False)[0])
        mount = manager.get_link_pose(robot, robot.base_link, [0], is_relative=False)[0]
        mounts[arm] = np.asarray(mount)[:3]
        urdf = ET.parse(Path(robot.urdf_path)).getroot()
        joints = {joint.attrib["name"]: joint for joint in urdf.findall("joint")}
        fingers, finger_links = [], []
        for name in robot.gripper_joints_name:
            joint = joints[name]
            if joint.attrib["type"] != "prismatic":
                raise ValueError(
                    "Grasp calibration currently requires a parallel-jaw gripper"
                )
            link = joint.find("child").attrib["link"]
            pose = pose_matrix(
                manager.get_link_pose(robot, link, [0], is_relative=False)[0]
            )
            finger_links.append(link)
            fingers.append((pose, _vertices_in_link(stage, root, link)))
        centres, pad_offsets = calibrate_finger_pads(native, fingers)
        offset = centres.mean(axis=0)
        tools[arm] = {
            "offset_in_native_m": offset.tolist(),
            "rotation_to_native": grasp_axes(centres[1] - centres[0], offset).tolist(),
            "finger_links": finger_links,
            "pad_offsets_in_finger_m": pad_offsets,
        }
    support, top = _support_surface(stage, env.scene_manager)
    frame = mounting_calibration(
        mounts["left"], mounts["right"], top, support_surface=support
    )
    frame["tcp"] = "calibrated_grasp_tcp"
    return {"coordinate_calibration": frame, "tools": tools}


def measure_jaws(env: Any, tools: dict[str, Any]) -> dict[str, float]:
    """Measure the distance between the two live finger pads on each arm."""
    from components.sim.robodojo.agent_support import _motion_robot

    widths = {}
    for arm, tool in tools.items():
        robot = _motion_robot(env, arm)
        poses = [
            pose_matrix(
                env.robot_manager.get_link_pose(robot, link, [0], is_relative=False)[0]
            )
            for link in tool["finger_links"]
        ]
        widths[arm] = jaw_width_mm(poses, tool["pad_offsets_in_finger_m"])
    return widths


class EpisodeFacade(RoboDojoEnvFacade):
    """Only the private R1 worker exposes trial selection and jaw measurements."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._tools: dict[str, Any] | None = None
        super().__init__(*args, **kwargs)

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc.update(
            {
                "env.select_trial": self._select_trial,
                "env.calibrate": self._calibrate,
                "env.measure_jaws": self._measure_jaws,
            }
        )
        self._readonly_methods.add("env.measure_jaws")

    def _select_trial(self, *args: Any, **kwargs: Any) -> Any:
        self._tools = None
        return self.env.select_trial(*args, **kwargs)

    def _calibrate(self) -> dict:
        frame = calibrate(self.env.env)
        self._tools = frame["tools"]
        return frame

    def _measure_jaws(self) -> dict[str, float]:
        if self._tools is None:
            raise RuntimeError("Call env.calibrate before env.measure_jaws")
        return measure_jaws(self.env.env, self._tools)


if __name__ == "__main__":
    args = env_server.build_parser().parse_args()
    args.mode = "r1"
    os.environ["ROBODOJO_STEP_LIM"] = str(args.max_episode_steps)
    env_server.serve(args, EpisodeFacade)
