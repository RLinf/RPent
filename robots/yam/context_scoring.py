# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""YAM command features use the same left-base and WXYZ conventions as dispatch."""

from math import isfinite

import numpy as np

from rpent.planner.context.skim.selection import flatten


def world_relative_quat(
    measured_wxyz: list[float], delta_rpy_deg: list[float]
) -> list[float]:
    """Apply fixed-world X, then Y, then Z rotations to a measured wxyz pose.

    This is orientation composition at the TCP, not rotation of its position.
    """
    q = np.asarray(measured_wxyz, dtype=np.float64)
    delta = np.asarray(delta_rpy_deg, dtype=np.float64)
    if (
        q.shape != (4,)
        or delta.shape != (3,)
        or not np.isfinite(q).all()
        or not np.isfinite(delta).all()
        or np.linalg.norm(q) == 0
    ):
        raise ValueError("rotation requires finite wxyz and three degree angles")
    q = q / np.linalg.norm(q)
    for axis, angle in enumerate(np.deg2rad(delta)):
        w, v = q[0], q[1:]
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        rotation = np.zeros(3)
        rotation[axis] = s
        q = np.r_[c * w - rotation @ v, c * v + w * rotation + np.cross(rotation, v)]
    return (q / np.linalg.norm(q)).tolist()


def command_features(command: dict) -> dict:
    """Expose waypoint XYZ and angular changes without inventing numeric scales."""
    from rpent.planner.context.skim.adapter import vector

    result = flatten(command)
    poses = [("", command)]
    waypoints = command.get("waypoints")
    if isinstance(waypoints, list):
        result["waypoint_count"] = str(len(waypoints))
        poses += [
            (f"waypoints.{i}.", waypoint)
            for i, waypoint in enumerate(waypoints)
            if isinstance(waypoint, dict)
        ]
    for prefix, pose in poses:
        field, quat = "quat", vector(pose.get("quat"), 4)
        delta = vector(pose.get("world_rpy_delta_deg"), 3)
        yaw = pose.get("delta_yaw_deg")
        if delta is not None:
            field = "world_rpy_delta_deg"
            quat = world_relative_quat([1, 0, 0, 0], delta)
        elif type(yaw) in (int, float) and isfinite(yaw):
            field = "delta_yaw_deg"
            quat = world_relative_quat([1, 0, 0, 0], [0, 0, yaw])
        if quat is None or not any(quat):
            continue
        for key in list(result):
            if key == prefix + field or key.startswith(prefix + field + "."):
                result.pop(key)
        result[prefix + "rotation_mode"] = field
        result[prefix + field + "_eef_quat"] = quat
    return result


def command_ranges(command: dict, ranges: dict) -> dict:
    """Reuse configured left-base XYZ extents for each absolute path waypoint."""
    result = dict(ranges)
    waypoints = command.get("waypoints")
    if command.get("action") == "move_path" and isinstance(waypoints, list):
        for i, waypoint in enumerate(waypoints):
            if not isinstance(waypoint, dict):
                continue
            for axis in range(3):
                source = f"command.xyz.{axis}"
                if source in ranges:
                    result[f"command.waypoints.{i}.xyz.{axis}"] = ranges[source]
    return result
