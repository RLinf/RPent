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

"""Action primitives for BEHAVIOR."""

import os
from collections import deque
from collections.abc import Callable, Collection, Sequence
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, FiniteFloat
from scipy.spatial.transform import Rotation

from components.models.openpi.client import Pi05VLAClient
from robots.behavior.env_client import EEF_XYZ, FINGER_POS, BehaviorEnvClient
from rpent.tools import ToolResult, tool, tool_error
from rpent.tools.toolkit import ToolCancelled


class BehaviorPrimitives:
    """Generate and submit robot actions using the current environment state."""

    @tool
    def vla_act(
        self, instruction: Annotated[str, Field(pattern=r"\S")] | None = None
    ) -> ToolResult:
        """Predict and execute one whole-body block. Either hand can move.

        Give one short instruction for the current skill. Include any supporting grip.

        Args:
            instruction: Subtask for this block. Omit or pass null for the environment task.
        """
        # _action_error checks readiness. The VLA predicts and _execute submits one block.
        if error := self._action_error():
            return error
        obs = self.env.last_obs
        if instruction is not None:
            obs = {**obs, "task_descriptions": [instruction]}
        try:
            actions = self.model.predict(obs)
        except Exception as exc:
            result = _block_error("vla_prediction_failed", str(exc))
        else:
            result = self._execute(actions)
        result.data["instruction"] = obs["task_descriptions"][0]
        return result

    @tool
    def move_to(
        self,
        *,
        arm: Literal["left", "right"],
        xyz_world: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)],
        rpy_world_deg: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)],
        gripper: Literal[-1, 0, 1],
    ) -> ToolResult:
        """Move the nominal TCP to a world pose, then apply the gripper command.

        Use a clear, short path. The base, torso and other hand hold their commands.
        The fingertips extend along TCP +Z and the jaws span Y. Use gripper=0 for
        alignment. Follow the current task rules for opening or closing. Within 1 cm
        and 5 degrees the arm stays put. reached describes the final TCP pose.
        gripper_start_scene_step records measured arrival before gripper dispatch.
        Compare gripper_executed_steps to
        gripper_requested_steps for completion and arm_executed_steps for arm motion.
        ik_failed executes zero steps. Use error.recovery to inform the next VLA
        block. ik_rpy_world_deg is an IK-tested orientation at the same XYZ.
        Check contact and path clearance.
        Null executed_actions means execution is unknown.

        Args:
            arm: Selected hand, left or right.
            xyz_world: Absolute TCP [x,y,z] in world metres.
            rpy_world_deg: Absolute fixed-axis [roll,pitch,yaw] in degrees, Rz Ry Rx.
            gripper: -1 open, 0 hold the current command, +1 close.
        """
        # solve_tcp_ik finds a joint target. _execute runs each phase and _merge_blocks tallies it.
        phase = "preflight"
        gripper_start_scene_step = None
        blocks = {}
        measured = {}
        desired = Rotation.from_euler("xyz", rpy_world_deg, degrees=True)
        result = self._action_error() or ToolResult()
        while not result.is_error:
            # Observe at entry and after each confirmed block. Only dispatch the gripper
            # when the latest measured TCP has reached the requested position and rotation.
            try:
                obs, scene = self.env.get_scene_state()
                state = np.asarray(obs["states"][0])
                base = np.asarray(scene["base_pose_world"], dtype=float)
                if (
                    state.shape != (61,)
                    or base.shape != (7,)
                    or not (np.isfinite(state).all() and np.isfinite(base).all())
                ):
                    raise ValueError(
                        "Expected a finite R1Pro state and a world base pose."
                    )
                xyz, rot = tcp_pose_world(state, arm, base)
                distance = float(np.linalg.norm(xyz - xyz_world))
                angle = float(np.degrees((desired.inv() * rot).magnitude()))
                reached = distance <= 0.01 and angle <= 5.0
                measured = {
                    "scene_step": int(scene["scene_step"]),
                    "reached": reached,
                    "final_tcp_world": {
                        "xyz": xyz.tolist(),
                        "quat_xyzw": rot.as_quat().tolist(),
                        "rpy_world_deg": rot.as_euler("xyz", degrees=True).tolist(),
                    },
                    "final_dist_m": distance,
                    "orientation_error_deg": angle,
                    "finger_positions_m": state[FINGER_POS[arm]].tolist(),
                }
            except Exception as exc:
                result = tool_error("observation_unavailable", str(exc))
                break

            if (
                blocks
                and result.data["executed_actions"] < result.data["requested_actions"]
            ):
                phase = f"{phase}_partial"
                break
            if phase == "preflight" and not reached:
                try:
                    joints, residual = solve_tcp_ik(
                        state, arm, base, xyz_world, rpy_world_deg
                    )
                except Exception as exc:
                    result = tool_error("ik_unavailable", str(exc))
                    break
                if joints is None:
                    result = tool_error(
                        "ik_failed",
                        "No IK solution for this TCP pose with the current torso.",
                        ik_position_error_m=residual,
                    )
                    try:
                        result.data["error"].update(
                            _ik_recovery(state, arm, base, xyz_world, desired, rot)
                        )
                    except (RuntimeError, ValueError, OSError, ImportError):
                        result.data["error"]["recovery"] = "reobserve"
                    break
                phase = "arm"
                start = state[3:10] if arm == "left" else state[28:35]
                ramp = max(1, int(np.ceil(np.max(np.abs(joints - start)) / 0.02)))
                actions = np.tile(self._hold_action(state), (ramp + 20, 1))
                moving = slice(7, 14) if arm == "left" else slice(15, 22)
                actions[:ramp, moving] = np.linspace(start, joints, ramp + 1)[1:]
                actions[ramp:, moving] = joints
            elif phase == "arm" and (
                not reached or self.env.terminated or self.env.truncated
            ):
                break
            elif gripper and phase != "gripper":
                phase = "gripper"
                hold = self._hold_action(state)
                # R1Pro uses +1 for open and -1 for closed.
                hold[14 if arm == "left" else 22] = -gripper
                actions = np.tile(hold, (24, 1))
            else:
                phase = "complete"
                break

            result = self._execute(actions)
            if result.data["requested_actions"]:
                blocks[phase] = result.data
                if phase == "gripper":
                    gripper_start_scene_step = measured["scene_step"]
                measured = {}

        grip = blocks.get("gripper", {})
        result.data.update(
            phase=phase,
            arm_executed_steps=blocks.get("arm", {}).get("executed_actions", 0),
            gripper_start_scene_step=gripper_start_scene_step,
            gripper_requested_steps=grip.get("requested_actions", 0),
            gripper_executed_steps=grip.get("executed_actions", 0),
            **measured,
        )
        _merge_blocks(result, blocks.values())
        return result

    @tool
    def navigate_to(
        self,
        *,
        object_name: str,
        part_name: str | None = None,
        face_target: bool = False,
    ) -> ToolResult:
        """Approach a bound instance, or turn in place to face it with the head camera.

        Supply the exact instance from view_env_state and optionally its named part.
        The tool selects a world-frame standoff, searches for a local detour when
        blocked, and checks each drive against the current scene. final_dist_m is
        the remaining distance to the stance. moved_xy_m uses the starting base axes.
        In approach mode reached confirms base XY. In face mode heading_error_deg
        is positive to the left and reached means within 6 degrees horizontally.
        head_target_in_frame is geometric. Check the head RGB for occlusion.
        A blocked route needs a new observation. Null executed_actions is unknown.

        Args:
            object_name: Bound task object instance name.
            part_name: Optional exact part key on this instance, such as toggle_marker.
            face_target: Turn in place with arms and torso held, without approaching.
        """
        # _approach_route plans translation and _head_target_view guides turning.
        # _corridor_hits checks each drive segment before _execute submits it.
        if error := self._action_error(require_proprio=True):
            return error
        receipts, measured = [], {}
        previous_remaining = np.inf
        result = ToolResult()
        while True:
            try:
                obs, scene = self.env.get_scene_state()
                if not any(
                    b["object_name"] == object_name and b["status"] == "bound"
                    for b in scene["task_objects"]
                ):
                    raise ValueError(
                        f"Expected a bound task instance, found {object_name!r}."
                    )
                obj = scene["objects"][object_name]
                pose = (
                    obj["pose"]
                    if part_name is None
                    else obj["parts"][part_name]["pose"]
                )
                base = np.asarray(scene["base_pose_world"], dtype=float)
                target, _ = pose_in_world(pose, base)
                if not np.isfinite(np.r_[target, base]).all():
                    raise ValueError(
                        "Expected finite world poses for the base and target."
                    )
                # Project obstacles from wheel height through tabletop height.
                low_z, high_z = base[2] + 0.02, base[2] + 1.0
                names, boxes = [], []
                for name, item in scene["objects"].items():
                    colliders = item.get("collision_aabbs_world")
                    for box in colliders or [item.get("aabb_world")]:
                        if box and box["max"][2] > low_z and box["min"][2] < high_z:
                            names.append(name)
                            boxes.append([box["min"][:2], box["max"][:2]])
                names, boxes = np.asarray(names), np.asarray(boxes).reshape(-1, 2, 2)
                if face_target:
                    heading, in_frame = _head_target_view(
                        obs["states"][0], base, target
                    )
            except Exception as exc:
                result = _block_error("navigation_state_unavailable", str(exc))
                break
            xy = base[:2]
            rotation = Rotation.from_quat(base[3:])
            if not receipts:
                start = xy.copy()
                start_rotation = rotation
                initial_target = target
                route = (
                    [start] if face_target else _approach_route(xy, target[:2], boxes)
                )
                stance = route[0]
                # Budget up to one drive block per 5 cm grid edge on a detour.
                block_limit = max(12, len(route))
            moved = start_rotation.inv().apply(np.r_[xy - start, 0.0])[:2]
            distance = float(np.linalg.norm(stance - xy))
            if face_target:
                nearest = np.clip(xy, boxes[:, 0], boxes[:, 1])
                hits = np.linalg.norm(nearest - xy, axis=1) <= _BASE_CLEARANCE_M
                remaining, tolerance, min_progress = (
                    abs(heading),
                    np.deg2rad(6),
                    np.deg2rad(0.5),
                )
            else:
                while len(route) > 1 and not _corridor_hits(xy, route[-2], boxes).any():
                    route.pop()
                    previous_remaining = np.inf
                waypoint = route[-1]
                hits = _corridor_hits(xy, waypoint, boxes)
                remaining = float(np.linalg.norm(waypoint - xy))
                tolerance, min_progress = 0.035, 0.003
            measured = {
                "scene_step": scene["scene_step"],
                "target_xyz_world": target.tolist(),
                "stance_xy_world": stance.tolist(),
                "base_xy_world": xy.tolist(),
                "target_distance_m": float(np.linalg.norm(target[:2] - xy)),
                "moved_xy_m": moved.tolist(),
                "moved_m": float(np.linalg.norm(moved)),
                "final_dist_m": distance,
                "blocking_objects": sorted(set(names[hits].tolist())),
                "reached": False,
            }
            if face_target:
                measured.update(
                    heading_error_deg=float(np.rad2deg(heading)),
                    head_target_in_frame=in_frame,
                )
            if self.env.terminated or self.env.truncated:
                measured.update(status="episode_ended", reason="environment_ended")
            elif rotation.as_matrix()[2, 2] < np.cos(np.deg2rad(8)):
                measured.update(status="blocked", reason="base_tilt")
            elif np.linalg.norm(target - initial_target) > 0.05:
                measured.update(status="blocked", reason="target_moved")
            elif hits.any() and not (face_target and remaining <= tolerance):
                measured.update(
                    status="blocked",
                    reason="obstructed_footprint"
                    if face_target
                    else "obstructed_corridor",
                )
            elif len(route) == 1 and remaining <= tolerance:
                measured.update(status="reached", reached=True)
            elif (
                receipts
                and receipts[-1]["executed_actions"] < receipts[-1]["requested_actions"]
            ):
                measured.update(status="partial", reason="partial_execution")
            elif previous_remaining - remaining < min_progress:
                measured.update(status="blocked", reason="no_progress")
            elif len(receipts) >= block_limit:
                measured.update(status="partial", reason="block_limit")
            else:
                previous_remaining = remaining
                actions = np.tile(self._hold_action(), (30 if face_target else 12, 1))
                if face_target:
                    actions[:24, 2] = np.clip(2.5 * heading, -0.85, 0.85)
                else:
                    velocity = (waypoint - xy) / max(1 / 2.5, remaining / 0.30)
                    actions[:8, :2] = rotation.inv().apply(np.r_[velocity, 0.0])[:2]
                result = self._execute(actions)
                receipts.append(result.data)
                if result.data["requested_actions"] > 0:
                    measured.clear()
                if not result.is_error:
                    continue
            break
        if result.is_error:
            measured.update(status=result.data["error"]["code"], reached=False)
            if (
                result.execution_uncertain
                or measured["status"] == "navigation_state_unavailable"
            ):
                measured.update(final_dist_m=None, moved_xy_m=None, moved_m=None)
                if face_target:
                    measured.update(heading_error_deg=None, head_target_in_frame=None)
        _merge_blocks(result, receipts)
        result.data.update(measured)
        return result

    # Shared action execution

    def __init__(
        self,
        env: BehaviorEnvClient,
        model: Pi05VLAClient,
        check_cancelled: Callable[[], None],
    ) -> None:
        self.env = env
        self.model = model
        self._check_cancelled = check_cancelled

    def _action_error(self, *, require_proprio: bool = False) -> ToolResult | None:
        if self.env.execution_unknown:
            result = _block_error(
                "execution_unknown",
                "The last execution could not be confirmed.",
                executed=None,
            )
            result.data.update(prior_execution_unknown=True, submitted_this_call=False)
            return result
        if self.env.terminated or self.env.truncated:
            return _block_error("episode_ended", "The environment episode has ended.")
        if require_proprio and self.env.last_obs["states"][0].shape != (61,):
            return _block_error(
                "unsupported_state", "Expected the 61-value R1Pro evaluation state."
            )
        return None

    def _hold_action(self, state: np.ndarray | None = None) -> np.ndarray:
        if state is None:
            state = self.env.last_obs["states"][0]
        grips = self.env.gripper_commands
        if grips is None:
            # Smooth grippers map a symmetric opening of 0..0.05 m per finger to -1..1.
            openings = [state[FINGER_POS[arm]].mean() for arm in ("left", "right")]
            grips = np.clip(40 * np.array(openings) - 1, -1, 1)
        return np.r_[
            np.zeros(3), state[53:57], state[3:10], grips[0], state[28:35], grips[1]
        ].astype(np.float32)

    def _execute(self, actions: np.ndarray) -> ToolResult:
        try:
            self._check_cancelled()
        except ToolCancelled as exc:
            result = _block_error("tool_cancelled", str(exc))
            result.data.update(code="tool_cancelled", interrupted=True)
            return result
        try:
            _, reward, _, _, info = self.env.chunk_step(actions)
        except Exception as exc:
            if not self.env.execution_unknown:
                raise
            return _block_error(
                "execution_unknown", str(exc), requested=len(actions), executed=None
            )

        if info.get("executed_actions") is None:
            self.env.execution_unknown = True
            return _block_error(
                "execution_unknown",
                "The server omitted the applied control count.",
                requested=len(actions),
                executed=None,
            )
        return ToolResult(
            data={
                "requested_actions": len(actions),
                "executed_actions": info.get("executed_actions"),
                "reward": reward,
            }
        )


# Action receipts


def _block_error(
    code: str, message: str, *, requested: int = 0, executed: int | None = 0
) -> ToolResult:
    """Report a rejected or unconfirmed control block using the shared tool error schema."""
    result = tool_error(code, message)
    result.data.update(requested_actions=requested, executed_actions=executed)
    result.execution_uncertain = executed is None
    return result


def _merge_blocks(result: ToolResult, receipts: Collection[dict]) -> None:
    """Record the totals and confirmed step count for submitted blocks."""
    counts = [r["executed_actions"] for r in receipts]
    confirmed = sum(n for n in counts if n is not None)
    unknown = result.execution_uncertain or None in counts
    result.data.update(
        requested_actions=sum(r["requested_actions"] for r in receipts),
        executed_actions=None if unknown else confirmed,
        reward=sum(r.get("reward", 0.0) for r in receipts),
        confirmed_executed_actions=confirmed,
    )


# R1Pro poses and arm inverse kinematics


# Both R1Pro USD gripper-to-EEF fixed joints have this translation and a
# 180-degree rotation about Y. The observation already reports this EEF/TCP.
_IK_LOCK = Lock()
_GRIP_TO_TCP_POS = np.array([0.0, 0.0, -0.06])
_GRIP_TO_TCP_ROT = Rotation.from_quat([0.0, 1.0, 0.0, 0.0])


def pose_in_world(
    pose: Sequence[float] | np.ndarray, base_pose_world: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, Rotation]:
    """Compose a base-relative XYZ/XYZW pose with the current world base pose."""
    base = Rotation.from_quat(base_pose_world[3:])
    xyz = np.asarray(base_pose_world[:3]) + base.apply(pose[:3])
    return xyz, base * Rotation.from_quat(pose[3:])


def tcp_pose_world(
    state: np.ndarray, arm: str, base_pose_world: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, Rotation]:
    """Return the selected R1Pro TCP in the world frame."""
    start = EEF_XYZ[arm].start
    return pose_in_world(state[start : start + 7], base_pose_world)


def solve_tcp_ik(
    state: np.ndarray,
    arm: str,
    base_pose_world: Sequence[float] | np.ndarray,
    xyz_world: Sequence[float] | np.ndarray,
    rpy_world_deg: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray | None, float | None]:
    """Solve the URDF gripper pose corresponding to a world-frame TCP pose."""
    from curobo.types.math import Pose

    world_to_base = Rotation.from_quat(base_pose_world[3:]).inv()
    tcp = Rotation.from_euler("xyz", rpy_world_deg, degrees=True)
    grip_rot = world_to_base * tcp * _GRIP_TO_TCP_ROT.inv()
    tcp_pos = world_to_base.apply(np.asarray(xyz_world) - base_pose_world[:3])
    grip_pos = tcp_pos - grip_rot.apply(_GRIP_TO_TCP_POS)
    # The cached solver reuses GPU buffers across read-only candidate queries.
    with _IK_LOCK:
        solver = _arm_solver(
            arm,
            tuple(map(float, state[53:57])),
            os.getenv("OMNIGIBSON_DATA_PATH", "../../datasets"),
        )
        device = solver.tensor_args.to_device
        q = device(state[3:10] if arm == "left" else state[28:35]).reshape(1, 7)
        # cuRobo reads WXYZ; OmniGibson and SciPy use XYZW.
        goal = Pose(
            position=device(grip_pos).reshape(1, 3),
            quaternion=device(grip_rot.as_quat()[[3, 0, 1, 2]]).reshape(1, 4),
        )
        result = solver.solve_single(goal, retract_config=q, seed_config=q.unsqueeze(0))
        if result.success.item():
            return result.solution[0, 0].detach().cpu().numpy(), None
        residual = result.position_error.item()
        return None, residual if np.isfinite(residual) else None


@lru_cache(maxsize=2)
def _arm_solver(arm: str, trunk: tuple[float, ...], data_root: str):
    """Reuse the locked-trunk IK model across candidates in the same observation."""
    from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

    data_path = Path(data_root).expanduser()
    if not data_path.is_absolute():
        sdk = find_spec("omnigibson")
        if sdk is None or sdk.origin is None:
            raise ValueError("Set OMNIGIBSON_DATA_PATH to an absolute dataset path.")
        data_path = Path(sdk.origin).resolve().parent / data_path
    kinematics = {
        "urdf_path": str(
            data_path / "omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf"
        ),
        "base_link": "base_link",
        "ee_link": f"{arm}_gripper_link",
        "lock_joints": {f"torso_joint{i}": q for i, q in enumerate(trunk, 1)},
    }
    config = IKSolverConfig.load_from_robot_config(
        {"kinematics": kinematics},
        num_seeds=8,
        self_collision_check=False,
        use_cuda_graph=False,
    )
    return IKSolver(config)


def _ik_recovery(state, arm, base, target, desired, current):
    """Diagnose a failed R1Pro pose at the same measured base and torso state."""
    origin, torso = _torso_pose_world(state, base)
    # Offset to the intersection of the three shoulder axes in torso_link4.
    mount = (
        (-0.00048618, 0.251999, 0.30302)
        if arm == "left"
        else (-0.00048706, -0.252001, 0.30302)
    )
    shoulder_world = origin + torso.apply(mount)
    delta = np.asarray(target) - shoulder_world
    distance = np.linalg.norm(delta)
    # Shoulder-elbow and elbow-wrist lengths; the TCP extends along local +Z.
    wrist_reach = 0.31 + 0.25805
    wrist_to_tcp = 0.22065
    position_tol = 0.01
    wrist_tol = position_tol + 2 * wrist_to_tcp * np.sin(np.deg2rad(5.0 / 2))
    tcp_gap = distance - (wrist_reach + wrist_to_tcp)
    if tcp_gap > position_tol:
        return {"recovery": "change_stance", "tcp_beyond_reach_m": float(tcp_gap)}

    wrist_offset = [0.0, 0.0, wrist_to_tcp]
    wrist_gap = np.linalg.norm(delta - desired.apply(wrist_offset)) - wrist_reach
    details = {"recovery": "reobserve"}
    if wrist_gap > wrist_tol:
        details = {
            "recovery": "change_orientation_or_stance",
            "wrist_beyond_reach_m": float(wrist_gap),
        }
    # Probe alternative endpoint IK without moving. The planner owns contact geometry.
    candidates = [current, Rotation.from_euler("x", 180, degrees=True)]
    if distance > position_tol:
        align, _ = Rotation.align_vectors(delta / distance, desired.apply([0, 0, 1]))
        candidates.append(align * desired)
    for rotation in candidates:
        if (
            np.linalg.norm(delta - rotation.apply(wrist_offset))
            > wrist_reach + wrist_tol
        ):
            continue
        if (rotation.inv() * desired).magnitude() < 1e-5:
            continue
        rpy = rotation.as_euler("xyz", degrees=True).tolist()
        joints, _ = solve_tcp_ik(state, arm, base, target, rpy)
        if joints is not None:
            return {**details, "recovery": "change_grasp", "ik_rpy_world_deg": rpy}
    return details


def _torso_pose_world(state, base):
    """World pose of torso_link4, shared by the shoulders and head camera."""
    # The R1Pro URDF torso pitches about +Y, +Y, -Y, then yaws about +Z.
    q1, q2, q3, yaw = state[53:57]
    pitch = q1 + q2 - q3
    origin = np.array([-0.079032, 0.00000035, 0.34265])
    for angle, length in ((q1, 0.4), (q1 + q2, 0.3), (pitch, 0.09962)):
        origin += length * np.array([np.sin(angle), 0.0, np.cos(angle)])
    rotation = Rotation.from_quat(base[3:])
    return base[:3] + rotation.apply(origin), rotation * Rotation.from_euler(
        "YZ", [pitch, yaw]
    )


# Base navigation


# The R1Pro base and wheels span a 0.402 m radius about the base pose.
_BASE_CLEARANCE_M = 0.43
_BASE_BOX_PADDING = np.array([-_BASE_CLEARANCE_M, _BASE_CLEARANCE_M])[:, None]


def _head_target_view(state, base, target):
    """Return signed horizontal bearing and frustum membership for the R1Pro head RGB."""
    origin, torso = _torso_pose_world(state, base)
    # URDF zed_link mount, then the USD head sensor's offset and optical frame.
    zed = Rotation.from_euler("xyz", [-1.9199, 0.0, -1.5708])
    origin += torso.apply(
        np.array([0.065511, 0.060003, 0.47598]) + zed.apply([0.06, 0, 0.01])
    )
    camera = torso * zed * Rotation.from_euler("x", np.pi)
    delta = target - origin
    forward = camera.apply([0.0, 0.0, -1.0])
    if (
        not np.isfinite(delta).all()
        or min(np.linalg.norm(delta[:2]), np.linalg.norm(forward[:2])) < 1e-6
    ):
        raise ValueError("Head or target has no finite horizontal bearing.")
    error = np.arctan2(
        forward[0] * delta[1] - forward[1] * delta[0], forward[:2] @ delta[:2]
    )
    x, y, z = camera.inv().apply(delta)
    # The 720 x 720 head RGB has focal length 306 px on both axes.
    return error, bool(z < 0 and 306 * max(abs(x), abs(y)) <= -360 * z)


def _approach_route(start, target, boxes):
    """Choose a standoff and return the direct or detour waypoints in reverse order."""
    offset = start - target
    if np.linalg.norm(offset) <= 0.60 and not _corridor_hits(start, start, boxes).any():
        return [start.copy()]
    angles = np.arctan2(offset[1], offset[0]) + np.arange(24) * (np.pi / 12)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    goals = []
    for radius in (0.50, 0.65, 0.80, 0.95, 1.10, 1.25):
        for goal in sorted(
            target + radius * directions, key=lambda p: np.linalg.norm(p - start)
        ):
            if not _corridor_hits(start, goal, boxes).any():
                return [goal]
            if not _corridor_hits(goal, goal, boxes).any():
                goals.append(goal)
    # Preserve the obstructed segment for the zero-step receipt if no route exists.
    if not goals:
        return [target + 0.5 * directions[0]]

    # Search a four-connected 5 cm grid around the start and candidate standoffs.
    spacing = 0.05
    points = np.vstack([start, *goals])
    lower = np.floor((points.min(axis=0) - start - 3.0) / spacing).astype(int)
    upper = np.ceil((points.max(axis=0) - start + 3.0) / spacing).astype(int)
    origin = start + lower * spacing
    free = np.ones(upper - lower + 1, dtype=bool)
    bounds = (boxes - origin + _BASE_BOX_PADDING) / spacing
    for low, high in bounds:
        x, y = np.maximum(np.ceil(low).astype(int), 0)
        end_x, end_y = np.maximum(np.floor(high).astype(int) + 1, 0)
        free[x:end_x, y:end_y] = False

    source = tuple((-lower).tolist())
    if not free[source]:
        return [goals[0]]
    # Each expanded box is wider than one cell along both axes, so a cardinal
    # edge between free cells cannot cross an obstacle.
    free[[0, -1], :] = False
    free[:, [0, -1]] = False
    parents = {source: None}
    queue = deque([source])
    while queue:
        x, y = queue.popleft()
        for cell in ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)):
            if free[cell] and cell not in parents:
                parents[cell] = (x, y)
                queue.append(cell)

    for goal in goals:
        corner = np.floor((goal - origin) / spacing).astype(int)
        for offset in ((0, 0), (0, 1), (1, 0), (1, 1)):
            cell = tuple(corner + offset)
            if (
                cell not in parents
                or _corridor_hits(origin + spacing * np.array(cell), goal, boxes).any()
            ):
                continue
            route = [goal]
            while cell != source:
                route.append(origin + spacing * np.array(cell))
                cell = parents[cell]
            return route
    return [goals[0]]


def _corridor_hits(start, end, boxes):
    """Intersect a straight base sweep with footprint-expanded world boxes."""
    delta = end - start
    # Parallel slabs outside the start coordinate cannot intersect the segment.
    moving = abs(delta) > 1e-10
    expanded = boxes + _BASE_BOX_PADDING
    t = (expanded - start) / np.where(moving, delta, 1)
    near = np.where(moving, t.min(axis=1), -np.inf).max(axis=1)
    far = np.where(moving, t.max(axis=1), np.inf).min(axis=1)
    parallel_ok = moving | ((start >= expanded[:, 0]) & (start <= expanded[:, 1]))
    return parallel_ok.all(axis=1) & (np.maximum(near, 0) <= np.minimum(far, 1))
