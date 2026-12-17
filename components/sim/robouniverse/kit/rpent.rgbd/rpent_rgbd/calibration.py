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


"""Calibrate the robot from the current Kit stage, without changing the scene."""

from __future__ import annotations

from typing import Any

import numpy as np


def _classify_camera_role_name(cam_path: str) -> str:
    low = cam_path.lower()
    if any(
        tok in low
        for tok in ("wrist", "hand", "link6", "gripper", "panda_link", "tool")
    ):
        return "wrist"
    return "external"


def pose(prim, stage_scale):
    """Return the live pose in metres and a wxyz quaternion."""
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.xforms import get_world_pose

    xyz, quat = get_world_pose(
        str(prim.GetPath()), fabric=SimulationManager.is_fabric_enabled()
    )
    if not np.all(np.isfinite(xyz)) or not np.isclose(
        np.linalg.norm(quat), 1.0, atol=1e-4
    ):
        raise ValueError("Invalid rigid pose")
    return (np.asarray(xyz) * stage_scale).tolist(), np.asarray(quat).tolist()


def robot_mounts(stage, robot: str) -> dict[str, Any]:
    """Read rigid robot links from a live stage after reset."""
    from pxr import Usd, UsdGeom, UsdPhysics

    joint_name, base_names, tip_name = (
        ("panda_joint1", ("panda_link0",), "panda_hand")
        if robot == "franka"
        else ("joint1", ("arm_base", "base_link"), "link6")
    )
    expected = {"arm"} if robot == "franka" else {"left", "right"}
    stage_scale = UsdGeom.GetStageMetersPerUnit(stage)
    predicate = Usd.TraverseInstanceProxies()

    def _select_tip(search_root) -> Any | None:
        tips = [
            p
            for p in Usd.PrimRange(search_root, predicate)
            if p.GetName().lower() == tip_name
            and "background" not in str(p.GetPath()).lower()
        ]
        if len(tips) > 1:
            rigid = [p for p in tips if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(rigid) == 1:
                return rigid[0]
            non_geom = [
                p
                for p in (rigid or tips)
                if not any(
                    seg in ("visuals", "collisions", "geometry", "mesh")
                    for seg in str(p.GetPath()).lower().split("/")[:-1]
                )
            ]
            if len(non_geom) == 1:
                return non_geom[0]
        return tips[0] if len(tips) == 1 else None

    mounts: dict[str, Any] = {}

    # Some packages strip joint links. Prefer an explicit joint relationship,
    # then look for rigid, unambiguous bases among the remaining arms.
    bases = []
    for prim in stage.Traverse(predicate):
        if prim.GetName().lower() != joint_name or not prim.IsA(
            UsdPhysics.RevoluteJoint
        ):
            continue
        if "background" in str(prim.GetPath()).lower():
            continue
        rev = UsdPhysics.RevoluteJoint(prim)
        base = None
        for rel in (rev.GetBody0Rel(), rev.GetBody1Rel()):
            targets = rel.GetTargets()
            if len(targets) == 1:
                cand = stage.GetPrimAtPath(targets[0])
                if cand and cand.IsValid() and cand.GetName().lower() in base_names:
                    base = cand
                    break
        if base is None:
            continue

        bases.append(base)
    fallback = [
        p
        for p in stage.Traverse(predicate)
        if p.GetName().lower() in base_names
        and "background" not in str(p.GetPath()).lower()
    ]
    bases.extend(sorted(fallback, key=lambda p: not p.HasAPI(UsdPhysics.RigidBodyAPI)))
    for base in bases:
        key = "arm"
        if robot == "agilex":
            path = str(base.GetPath()).lower()
            sides = [side for side in expected if side in path]
            if len(sides) != 1:
                continue
            key = sides[0]
        tip_prim = None
        anc = base.GetParent()
        for _ in range(3):
            if not anc or not anc.IsValid() or str(anc.GetPath()) in ("/", "/World"):
                break
            tip_prim = _select_tip(anc)
            if tip_prim is not None:
                break
            anc = anc.GetParent()
        if tip_prim is None or key in mounts:
            continue
        try:
            base_pos, base_quat = pose(base, stage_scale)
            tip_pos, tip_quat = pose(tip_prim, stage_scale)
        except ValueError:
            continue
        entry: dict[str, Any] = {
            "mount_xyz_m": base_pos,
            "mount_quat_wxyz": base_quat,
            "tip_xyz_m": tip_pos,
            "tip_quat_wxyz": tip_quat,
        }
        if robot == "agilex" and base.GetName().lower() == "base_link":
            entry["base_link"] = base.GetName()
            entry["tip_link"] = tip_prim.GetName()
        mounts[key] = entry

    if set(mounts) != expected:
        return {}

    # Capture live USD workspace centroid (task rigid bodies or table/deformable target)
    # so dual-arm Coordinates can disambiguate +X toward the front workspace.
    robot_tokens = (
        "/left/",
        "/right/",
        "/franka/",
        "/panda",
        "arm_base",
        "base_link",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "link7",
        "link8",
    )
    ignore_tokens = (
        "mount",
        "pedestal",
        "floor",
        "ground",
        "wall",
        "ceiling",
        "room",
        "background",
    )
    obj_pts: list[list[float]] = []
    support_pts: list[list[float]] = []
    table_top_candidates: list[float] = []
    wrist_camera_arm: str | None = None
    mount_origin = np.mean(
        [
            np.asarray(entry["mount_xyz_m"], dtype=np.float64)
            for entry in mounts.values()
        ],
        axis=0,
    )
    bbox_cache = None
    try:
        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy]
        )
    except Exception:
        bbox_cache = None
    for prim in stage.Traverse(predicate):
        p_str = str(prim.GetPath())
        p_low = p_str.lower()
        if prim.IsA(UsdGeom.Camera) and _classify_camera_role_name(p_str) == "wrist":
            if robot == "agilex" and wrist_camera_arm is None:
                has_left = "left" in p_low
                has_right = "right" in p_low
                if has_left and not has_right:
                    wrist_camera_arm = "left"
                elif has_right and not has_left:
                    wrist_camera_arm = "right"
            elif robot == "franka":
                wrist_camera_arm = "single"
        if any(tok in p_low for tok in robot_tokens) or any(
            tok in p_low for tok in ignore_tokens
        ):
            continue
        name_low = prim.GetName().lower()
        is_rigid = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        is_table_surface = any(
            tok in name_low for tok in ("table", "desk", "counter", "workbench")
        )
        if is_table_surface and bbox_cache is not None and not is_rigid:
            try:
                extent = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if not extent.IsEmpty():
                    mid = (
                        np.asarray(extent.GetMidpoint(), dtype=np.float64) * stage_scale
                    )
                    top_z = float(extent.GetMax()[2]) * stage_scale
                    if (
                        np.isfinite(top_z)
                        and np.linalg.norm(mid[:2] - mount_origin[:2]) <= 2.5
                        and -0.8 <= (top_z - mount_origin[2]) <= 0.8
                    ):
                        table_top_candidates.append(top_z)
            except Exception:
                pass
        is_support_or_soft = any(
            name_low == tok or name_low.startswith(tok)
            for tok in (
                "table",
                "desk",
                "counter",
                "workbench",
                "dough",
                "cloth",
                "towel",
                "garment",
                "rope",
                "cable",
            )
        )
        if not (is_rigid or is_support_or_soft):
            continue
        try:
            pt, _ = pose(prim, stage_scale)
            if not np.isfinite(pt).all():
                continue
        except Exception:
            continue
        if is_rigid and not any(
            name_low.startswith(tok)
            for tok in ("table", "desk", "counter", "workbench")
        ):
            obj_pts.append(pt)
        elif is_support_or_soft:
            support_pts.append(pt)
    chosen_pts = obj_pts or support_pts
    ws_xyz = (
        np.median(np.asarray(chosen_pts, dtype=np.float64), axis=0).tolist()
        if chosen_pts
        else None
    )
    resolved_table_z = max(table_top_candidates) if table_top_candidates else None
    for entry in mounts.values():
        if ws_xyz is not None:
            entry["workspace_xyz_m"] = ws_xyz
        if resolved_table_z is not None:
            entry["table_top_z_m"] = round(float(resolved_table_z), 6)
        if wrist_camera_arm is not None:
            entry["wrist_camera_arm"] = wrist_camera_arm
    return mounts
