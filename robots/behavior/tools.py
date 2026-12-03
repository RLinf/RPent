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

"""Capture public BEHAVIOR observations using RPent's step store."""

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from robots.behavior.env_client import EEF_XYZ, FINGER_POS, BehaviorEnvClient
from robots.behavior.primitives import pose_in_world, solve_tcp_ik, tcp_pose_world
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool
from rpent.tools.mcp_tools import cap_result_text


class _SceneToolResult(ToolResult):
    """Keep scene measurements within the tool text budget with compact JSON."""

    def to_text(self) -> str:
        return cap_result_text(
            json.dumps(
                self.to_dict(), allow_nan=False, default=str, separators=(",", ":")
            )
        )


def _world_pose(pose, base):
    """Compose two xyz/xyzw poses."""
    xyz, rotation = pose_in_world(pose, base)
    return np.r_[xyz, rotation.as_quat()].round(7).tolist()


def _hand_observations(state, base):
    """Report both hands in the same scene frame for capture and live queries."""
    hands = {}
    for arm, xyz_slice in EEF_XYZ.items():
        start = xyz_slice.start
        hand = {
            "pose": state[start : start + 7].tolist(),
            "finger_positions_m": state[FINGER_POS[arm]].tolist(),
        }
        if base is not None:
            xyz, rotation = pose_in_world(hand["pose"], base)
            hand.update(
                xyz_world=xyz.tolist(),
                tcp_world=xyz.tolist() + rotation.as_quat().tolist(),
                rpy_world_deg=rotation.as_euler("xyz", degrees=True).tolist(),
            )
        hands[arm] = hand
    return hands


def _lift_evidence(env, command, name):
    """Measure a named object and the selected TCP on both sides of a hold move."""
    if not name or command.get("action") != "move_to" or command.get("gripper") != 0:
        return None
    arm = command["arm"]
    evidence = {"object_name": name, "arm": arm, "status": "unknown"}
    samples = []
    for snapshot in (env.before_chunk_scene, env.scene_snapshot):
        if snapshot is None:
            return {**evidence, "reason": "missing pre- or post-lift scene"}
        obs, scene = snapshot
        obj = scene["objects"].get(name)
        base = scene.get("base_pose_world")
        if obj is None or base is None:
            return {**evidence, "reason": "missing named object or world frame"}
        state = np.asarray(obs["states"][0])
        if state.shape != (61,) or not np.isfinite(state).all():
            return {**evidence, "reason": "unavailable R1Pro hand observation"}
        tcp, rotation = tcp_pose_world(state, arm, base)
        xyz = np.array(_world_pose(obj["pose"], base)[:3])
        relative = rotation.inv().apply(xyz - tcp)
        fingers = state[FINGER_POS[arm]].tolist()
        samples.append((scene["scene_step"], xyz[2], tcp[2], relative, fingers))
    steps, obj_z, tcp_z, offsets, fingers = zip(*samples, strict=True)
    if steps[0] >= steps[1]:
        return {**evidence, "reason": "requires two distinct scene steps"}
    obj_dz = float(obj_z[1] - obj_z[0])
    tcp_dz = float(tcp_z[1] - tcp_z[0])
    drift = float(np.linalg.norm(offsets[1] - offsets[0]))
    evidence.update(
        scene_steps=list(steps),
        object_dz_world_m=obj_dz,
        tcp_dz_world_m=tcp_dz,
        tcp_relative_drift_m=drift,
        finger_positions_before_m=fingers[0],
        finger_positions_after_m=fingers[1],
    )
    if tcp_dz < 0.02:
        return {**evidence, "reason": "measured TCP rise below 0.02 m"}
    close_to_tcp = np.linalg.norm(offsets, axis=1).max() <= 0.085
    if not (close_to_tcp and obj_dz >= 0.015 and drift <= 0.012):
        return {**evidence, "status": "did_not_follow_lift"}
    # Public +1 close maps to native -1; retain the confirmed controls on both
    # sides of this hold move. The object can keep loaded fingers partly open.
    index = 0 if arm == "left" else 1
    controls = [
        None if grips is None else float(grips[index])
        for grips in (env.before_chunk_grippers, env.gripper_commands)
    ]
    evidence["native_gripper_controls_before_after"] = controls
    if not all(v is not None and np.isfinite(v) and v <= -0.95 for v in controls):
        return {**evidence, "reason": "close command unconfirmed during lift"}
    if any(sum(pair) >= 0.096 for pair in fingers):
        return {
            **evidence,
            "reason": "open fingers or unavailable aperture during lift",
        }
    return {**evidence, "status": "followed_lift"}


def _can_grasps(scene, state, name, arm):
    """Check R1Pro open-hand approach envelopes and endpoint IK for an upright can."""
    obj = scene["objects"][name]
    obb = obj.get("obb_world")
    result = {
        "candidates": [],
        "scene_step": scene["scene_step"],
        "status": "unavailable",
    }
    if obb is None or scene.get("base_pose_world") is None:
        return {
            **result,
            "reason": "requires an identified soda can, world OBB and base pose",
        }
    size = np.asarray(obb["extents"])
    axes = Rotation.from_quat(obb["orientation"]).as_matrix()
    long_axis = int(np.argmax(size))
    if abs(axes[2, long_axis]) < 0.94:
        return {**result, "reason": "can long axis is tilted"}
    # The TCP +Z points from the palm to the fingertips; the jaws close along Y.
    # Round the open R1Pro palm/finger mesh bounds outward in this local frame.
    hand_min = np.array([-0.031, -0.069, -0.138])
    hand_max = np.array([0.031, 0.069, 0.020])
    half = (hand_max - hand_min) / 2
    middle = (hand_max + hand_min) / 2
    base = scene["base_pose_world"]
    arms = [arm] if arm else ["left", "right"]
    wrists = {side: tcp_pose_world(state, side, base) for side in arms}
    center = np.asarray(obb["center"])
    goal = center + np.array([0.0, 0.0, 0.08 * size[long_axis]])
    up = np.array([0.0, 0.0, 1.0])
    # Compound meshes can occupy disjoint areas inside one building-sized box.
    # The worker only supplies component bounds when it covered every collider.
    bounds = []
    missing = 0
    for key, item in scene["objects"].items():
        if key == name:
            continue
        boxes = item.get("collision_aabbs_world") or [item.get("aabb_world")]
        if boxes[0] is None:
            missing += 1
        else:
            bounds.extend((key, box["min"], box["max"]) for box in boxes)
    result["approach_check"] = (
        "Open palm/finger swept AABB against collision-mesh bounds where available, "
        "otherwise object AABBs. Arm trajectory and camera visibility unchecked."
    )
    result["missing_obstacle_bounds"] = missing
    if not bounds:
        return {**result, "reason": "scene obstacle bounds unavailable"}
    names, lows, highs = zip(*bounds, strict=True)
    lows, highs = np.array(lows), np.array(highs)
    blockers = set()
    proposals = []
    rejected = {"opening": 0, "obstacle": 0, "ik": 0}
    for axis in (i for i in range(3) if i != long_axis):
        jaw = axes[:, axis].copy()
        jaw[2] = 0
        jaw /= np.linalg.norm(jaw)
        width = float(abs(axes.T @ jaw) @ size)
        if width >= 0.095:
            rejected["opening"] += 1
            continue
        horizontal = np.cross(jaw, up)
        for direction in (-up, horizontal, -horizontal):
            approach_distance = float(abs(axes.T @ direction) @ size) / 2 + 0.045
            pre = goal - direction * approach_distance
            axes_tcp = np.column_stack((np.cross(jaw, direction), jaw, direction))
            extent = abs(axes_tcp) @ half
            shift = axes_tcp @ middle
            low = np.minimum(goal, pre) + shift - extent
            high = np.maximum(goal, pre) + shift + extent
            overlap = np.all(low <= highs, axis=1) & np.all(high >= lows, axis=1)
            if overlap.any():
                blockers.update(names[i] for i in np.flatnonzero(overlap))
                rejected["obstacle"] += len(wrists)
                continue
            # The two wrist rotations have the same contacts and open-hand envelope.
            rotations = [
                Rotation.from_matrix(axes_tcp * flip)
                for flip in ([1, 1, 1], [-1, -1, 1])
            ]
            for side, (tcp, wrist_rot) in wrists.items():
                preferred = sorted(
                    rotations, key=lambda rot: (wrist_rot.inv() * rot).magnitude()
                )
                cost = (
                    np.linalg.norm(pre - tcp)
                    + 0.035 * (wrist_rot.inv() * preferred[0]).magnitude()
                )
                proposals.append((cost, side, pre, preferred, width, direction))
    accepted_directions = set()
    for _, side, pre, rotations, width, direction in sorted(
        proposals, key=lambda row: row[0]
    ):
        direction_key = tuple(direction)
        if direction_key in accepted_directions:
            continue
        for rot in rotations:
            rpy = rot.as_euler("xyz", degrees=True).tolist()
            try:
                pre_joints, _ = solve_tcp_ik(state, side, base, pre, rpy)
                if pre_joints is not None:
                    # Seed the closing pose from the branch reached at the pregrasp.
                    seed = state.copy()
                    arm_joints = slice(3, 10) if side == "left" else slice(28, 35)
                    seed[arm_joints] = pre_joints
                    grip_joints, _ = solve_tcp_ik(seed, side, base, goal, rpy)
                    if grip_joints is not None:
                        break
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                result.update(
                    reason=f"IK unavailable: {type(exc).__name__}", rejected=rejected
                )
                return result
            rejected["ik"] += 1
        else:
            continue
        accepted_directions.add(direction_key)
        pose = {"arm": side, "rpy_world_deg": rpy}
        result["candidates"].append(
            {
                "arm": side,
                "object_name": name,
                "projected_width_m": width,
                "approach_axis_world": direction.tolist(),
                "closing_axis_world": rot.as_matrix()[:, 1].tolist(),
                "pregrasp": {**pose, "xyz_world": pre.tolist(), "gripper": -1},
                "grasp": {**pose, "xyz_world": goal.tolist(), "gripper": 1},
            }
        )
        if len(result["candidates"]) == 2:
            break
    result["rejected"] = rejected
    result["blocking_objects"] = sorted(blockers)
    result["status"] = "available" if result["candidates"] else "filtered"
    if not result["candidates"]:
        result["reason"] = (
            "no sampled approach passed the width, obstacle and both endpoint IK checks"
        )
    return result


def dump_state(
    env: BehaviorEnvClient,
    state: EnvState,
    *,
    command: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    elapsed_s: float | None = None,
) -> StepRecord:
    """Save one confirmed observation and return its step record."""
    obs = env.last_obs
    episode = env.last_info["episode"]
    summary = {
        "task": obs["task_descriptions"][0],
        "episode_length": int(episode["episode_length"][0]),
        "success": bool(episode["success_once"][0]),
        "terminated": env.terminated,
        "truncated": env.truncated,
    }
    if obs["states"].shape[-1] == 61:
        summary["eef_xyz_base_m"] = {
            arm: obs["states"][0, section].tolist() for arm, section in EEF_XYZ.items()
        }
    try:
        scene_obs, scene = env.get_scene_state()
    except (OSError, RuntimeError) as exc:
        scene_obs, scene = obs, {}
        summary["scene_error"] = type(exc).__name__
    summary["scene_step"] = scene.get("scene_step")
    if command and command["action"] == "reset":
        summary["task_objects"] = scene.get("task_objects")
    base = scene.get("base_pose_world")
    if base is not None and scene_obs["states"].shape[-1] == 61:
        hands = _hand_observations(scene_obs["states"][0], base)
        for key in ("tcp_world", "rpy_world_deg"):
            summary[key] = {arm: hand[key] for arm, hand in hands.items()}
    if evidence := _lift_evidence(env, command or {}, env.queried_object):
        summary["lift_evidence"] = evidence
    artifacts = (
        ("head.png", obs["main_images"][0]),
        ("left_wrist.png", obs["wrist_images"][0, 0]),
        ("right_wrist.png", obs["wrist_images"][0, 1]),
        ("robot_state.npy", obs["states"][0]),
    )
    with state.record_step(
        state=summary,
        terminated=env.terminated,
        truncated=env.truncated,
        command=command,
        result=result,
        elapsed_s=elapsed_s,
    ) as step:
        for name, value in artifacts:
            if state.save(name, value, step=step) is None:
                raise OSError(f"could not save observation artifact: {name}")

    return state.get(step)


def _object_progress(views: list[dict], name: str) -> dict:
    """Compare the same object across distinct scene steps, oldest first."""
    views = [view for view in views if name in view["objects"]]
    objects = [view["objects"][name] for view in views]
    xyz = np.array([obj["pose"][:3] for obj in objects])

    def offsets(poses):
        frames = np.asarray(poses)
        return Rotation.from_quat(frames[:, 3:]).inv().apply(xyz - frames[:, :3])

    if all(v.get("base_pose_world") is not None for v in views):
        bases = np.array([v["base_pose_world"] for v in views])
        location = Rotation.from_quat(bases[:, 3:]).apply(xyz) + bases[:, :3]
    else:
        # Older servers supplied only base-frame objects. A floor anchors that history.
        floor = next(
            (k for k, o in views[0]["objects"].items() if o["category"] == "floors"),
            None,
        )
        location = (
            offsets([v["objects"][floor]["pose"] for v in views])
            if all(floor in v["objects"] for v in views)
            else xyz[:, 2:3]
        )
    moved = np.max(np.linalg.norm(location - location[0], axis=1)) > 0.02
    following = []
    distances = {}
    for arm in ("left", "right"):
        poses = [v["hands"][arm]["pose"] for v in views]
        if moved and len(views) >= 3:
            relative = offsets(poses)
            if np.max(np.linalg.norm(relative - relative[0], axis=1)) < 0.005:
                following.append(arm)
        for part in objects[-1].get("parts", {}):
            if all(part in o.get("parts", {}) for o in objects):
                points = np.array([o["parts"][part]["pose"][:3] for o in objects])
                gaps = np.linalg.norm(points - np.asarray(poses)[:, :3], axis=1)
                distances.setdefault(part, {})[arm] = gaps.round(3).tolist()
    return {
        "scene_steps": [v["scene_step"] for v in views],
        "moving_with_hand": following[0] if len(following) == 1 else "unknown",
        "hand_to_part_m": distances,
        "state_changed": [
            k for k in ("open", "toggled_on") if len({o.get(k) for o in objects}) > 1
        ],
    }


@tool(readonly=True, exclude=("env", "state"))
def view_env_state(
    category: str | None = None,
    *,
    object_name: str | None = None,
    arm: Literal["left", "right"] | None = None,
    step: int | None = None,
    state: EnvState | Path,
    env: BehaviorEnvClient | None = None,
) -> ToolResult:
    """Call without arguments for the latest recorded state and any new head and wrist images.

    At reset this shows all three cameras. Pass step explicitly to see an image again.
    Query an exact simulator object_name for world geometry and upright soda-can grasp
    candidates (pregrasp and grasp are move_to arguments). Select the bound instance
    from task_objects on the first frame. pose_world and hands[*].tcp_world are
    [x_m,y_m,z_m,qx,qy,qz,qw]. pose remains in base coordinates. scene_step is the
    simulator clock; recorded_image_step identifies the latest saved view for replay.
    Each hand_to_part_m list gives 3D distances in scene_steps order, oldest first.
    Use pose_world[:3] for world xyz. Use the last distance for current clearance.
    moving_with_hand can be unknown when the observation history is insufficient.

    Args:
        category: Query live object poses and recent progress as data only. Omit step.
        object_name: Query one exact bound simulator name. Omit step and category.
        arm: Restrict grasp candidate IK to this hand when querying object_name.
        step: Replay head and wrist images at a recorded index (0 = reset, -1 = latest).
    """
    if (category is not None and object_name is not None) or (arm and not object_name):
        return ToolResult(
            data={"error": "Choose category or object_name. arm requires object_name."}
        )
    if category is None and object_name is None:
        replay = step is not None or env is None
        step = -1 if step is None else step
        steps = None
        try:
            if isinstance(state, Path):
                # A completed session keeps its manifest and artifacts on disk.
                if step < -1:
                    raise ValueError("step must be -1 or nonnegative")
                steps = json.loads((state / "states.json").read_text())["steps"]
                record = StepRecord(**steps[step])
                state = EnvState(state)
            else:
                record = state.get(step)
            image_step = (record.result or {}).get("observation_step", record.step_idx)
            artifacts = record.artifacts
            if image_step is not None and image_step != record.step_idx:
                artifacts = (
                    steps[image_step]["artifacts"]
                    if steps is not None
                    else state.get(image_step).artifacts
                )
        except (LookupError, ValueError, FileNotFoundError) as exc:
            return ToolResult(data={"error": f"state step not available: {exc}"})
        images = []
        with env.image_lock if env is not None else nullcontext():
            if image_step is not None and (replay or image_step > env.last_image_step):
                images = [
                    state.load_bytes(name, step=image_step)
                    for name in ("head.png", "left_wrist.png", "right_wrist.png")
                    if name in artifacts and state.exists(name, step=image_step)
                ]
                if images and env is not None:
                    env.last_image_step = max(env.last_image_step, image_step)
        return ToolResult(
            data={
                **(record.result or {}),
                **record.state,
                "step": record.step_idx,
                "state": record.state,
                "task_language": record.state.get("task"),
                "terminated": record.terminated,
                "truncated": record.truncated,
                "artifacts": sorted(record.artifacts),
                "log": {
                    "command": record.command,
                    "result": record.result,
                    "elapsed_s": record.elapsed_s,
                },
            },
            images=images,
        )
    if step is not None:
        return ToolResult(
            data={"error": "Live object queries require the latest state. Omit step."}
        )
    if env is None:
        return ToolResult(
            data={"error": "A category query requires a live environment."}
        )
    try:
        obs, scene = env.get_scene_state()
    except (RuntimeError, OSError) as exc:
        return ToolResult(
            data={
                "error": "Live scene unavailable.",
                "cause": type(exc).__name__,
                "scene_step": None,
                "object_name": object_name,
            }
        )
    objects = scene["objects"]
    base = scene.get("base_pose_world")
    proprio = obs["states"][0]
    record = state.latest_record() if isinstance(state, EnvState) else None
    data = {"scene_step": scene["scene_step"]}
    if object_name is not None:
        if object_name not in objects:
            return ToolResult(
                data={
                    **data,
                    "error": "Unknown object_name.",
                    "object_name": object_name,
                    "task_objects": scene.get("task_objects"),
                }
            )
        obj = objects[object_name]
        matches = {object_name: obj}
        env.queried_object = object_name
        data["object_name"] = object_name
        # Keep executable candidate arguments ahead of verbose scene geometry.
        if obj["category"] == "can_of_soda" and proprio.shape == (61,):
            data["grasp_candidates"] = _can_grasps(scene, proprio, object_name, arm)
        if (
            record
            and record.state.get("scene_step") == data["scene_step"]
            and ((record.result or {}).get("executed_actions") or 0) > 0
        ):
            evidence = record.state.get("lift_evidence")
            if not evidence or evidence["object_name"] != object_name:
                evidence = _lift_evidence(env, record.command or {}, object_name)
            if evidence:
                data["lift_evidence"] = evidence
    else:
        matches = {
            k: v
            for k, v in objects.items()
            if not category or v["category"] == category
        }
        if category and not matches:
            data["available_categories"] = sorted(
                {v["category"] for v in objects.values()}
            )

    data.update(
        scene,
        objects=matches,
        task=obs["task_descriptions"][0],
        last_action_status={"terminated": env.terminated, "truncated": env.truncated},
    )
    if object_name and "task_objects" in scene:
        data["task_objects"] = [
            item for item in scene["task_objects"] if item["object_name"] == object_name
        ]
    if base is not None:
        data["objects"] = {}
        for name, obj in matches.items():
            entry = {"pose_world": _world_pose(obj["pose"], base), **obj}
            entry.pop("collision_aabbs_world", None)
            entry["parts"] = {
                key: {"pose_world": _world_pose(part["pose"], base), **part}
                for key, part in obj.get("parts", {}).items()
            }
            data["objects"][name] = entry
    data["pose_format"] = (
        "pose_world (objects/parts) and tcp_world (hands): world [x_m,y_m,z_m,qx,qy,qz,qw]. "
        "move_to uses xyz_world and fixed-axis rpy_world_deg. Legacy pose is in robot-base coordinates."
        if base is not None
        else "World frame unavailable; legacy pose is robot-base [x_m,y_m,z_m,qx,qy,qz,qw]."
    )
    if record:
        data["recorded_image_step"] = (record.result or {}).get(
            "observation_step", record.step_idx
        )
    if proprio.shape == (61,):
        data["hands"] = _hand_observations(proprio, base)
        views = env.scene_views
        views.setdefault(scene["scene_step"], {**scene, "hands": data["hands"]})
        for old in sorted(views)[:-3]:
            views.pop(old, None)
        if category or object_name:
            recent = [views[s] for s in sorted(views)]
            data["progress"] = {
                name: _object_progress(recent, name) for name in matches
            }
    return _SceneToolResult(data=data)
