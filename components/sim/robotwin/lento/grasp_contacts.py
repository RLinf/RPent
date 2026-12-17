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

"""Finger contact telemetry, without object names, poses or attachment tricks."""

import hashlib
from typing import Any

import numpy as np


def _contact_offset_limit(contact: Any) -> float:
    shapes = contact.shapes
    if len(shapes) != 2:
        raise ValueError("native contact must expose two collision shapes")
    offsets = np.asarray([shape.contact_offset for shape in shapes], dtype=float)
    if not np.isfinite(offsets).all() or np.any(offsets < 0):
        raise ValueError(
            "native collision contact offsets must be finite and nonnegative"
        )
    return float(offsets.sum())


def finger_contacts(task: Any, arm: str, namespace: str) -> dict[str, Any]:
    """Report loaded dynamic-body contacts on each finger in world coordinates."""
    if arm not in {"left", "right"}:
        raise ValueError("explicit left/right arm required")
    robot = task.robot
    fingers = [joint[0].get_child_link() for joint in getattr(robot, f"{arm}_gripper")]
    if len(fingers) != 2:
        raise ValueError("two measured finger links required")
    finger_ids = {
        link.entity.per_scene_id: side
        for link, side in zip(fingers, ("left", "right"), strict=True)
    }
    robot_ids = {
        link.entity.per_scene_id
        for side in ("left", "right")
        for link in getattr(robot, f"{side}_entity").get_links()
    }
    dt = float(task.scene.get_timestep())
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("positive measured physics timestep required")
    touches = {"left": [], "right": []}
    for contact in task.scene.get_contacts():
        separation_limit = _contact_offset_limit(contact)
        for pad, other in (contact.bodies, contact.bodies[::-1]):
            side = finger_ids.get(pad.entity.per_scene_id)
            if side is None or other.entity.per_scene_id in robot_ids:
                continue
            # Static and kinematic scenery cannot qualify as a held payload.
            if not hasattr(other, "get_kinematic") or other.get_kinematic():
                continue
            token = hashlib.sha256(
                f"{namespace}:{other.entity.per_scene_id}".encode()
            ).hexdigest()
            # PhysX generates and loads constraints inside the contact offset,
            # including positive separation. A negative separation denotes
            # penetration, not the existence of a loaded contact. Keep native
            # force and every-substep requirements without requiring penetration.
            for point in contact.points:
                impulse = np.asarray(point.impulse)
                normal = np.asarray(point.normal)
                position = np.asarray(point.position)
                if not all(np.isfinite(v).all() for v in (impulse, normal, position)):
                    continue
                force = float(abs(impulse @ normal) / dt)
                if (
                    not np.isfinite(point.separation)
                    or point.separation > separation_limit
                    or force <= 0.02
                ):
                    continue
                touches[side].append(
                    {
                        "token": token,
                        "normal_force_n": force,
                        "world_contact_xyz": position.tolist(),
                    }
                )
    return {"contacts": touches}
