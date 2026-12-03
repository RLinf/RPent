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


def _block_error(
    code: str, message: str, *, requested: int = 0, executed: int | None = 0
) -> ToolResult:
    """Report a rejected or unconfirmed control block using the shared tool error schema."""
    result = tool_error(code, message)
    result.data.update(requested_actions=requested, executed_actions=executed)
    result.execution_uncertain = executed is None
    return result


def _merge_blocks(result: ToolResult, receipts: Collection[dict]) -> int:
    """Attach the totals for submitted blocks and return the confirmed step count."""
    counts = [r["executed_actions"] for r in receipts]
    confirmed = sum(n for n in counts if n is not None)
    unknown = result.execution_uncertain or None in counts
    result.data.update(
        requested_actions=sum(r["requested_actions"] for r in receipts),
        executed_actions=None if unknown else confirmed,
        reward=sum(r.get("reward", 0.0) for r in receipts),
    )
    return confirmed


class BehaviorPrimitives:
    """Generate and submit robot actions using the current environment state."""

    def __init__(
        self,
        env: BehaviorEnvClient,
        model: Pi05VLAClient,
        check_cancelled: Callable[[], None],
    ) -> None:
        self.env = env
        self.model = model
        self._check_cancelled = check_cancelled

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
        return ToolResult(
            data={
                "requested_actions": len(actions),
                "executed_actions": info.get("executed_actions"),
                "reward": reward,
            }
        )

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

    @tool
    def vla_act(self) -> ToolResult:
        """Run one whole-body block of the original task policy. Either hand can move. Inspect both wrists before resuming."""
        if error := self._action_error():
            return error
        return self._execute(self.model.predict(self.env.last_obs))

    @tool
    def move_to(
        self,
        *,
        arm: Literal["left", "right"],
        xyz_world: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)],
        rpy_world_deg: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)],
        gripper: Literal[-1, 0, 1],
    ) -> ToolResult:
        """Move the TCP between the fingers to a world pose, then apply the gripper command.

        Use a clear, short path. The base, torso and other hand hold their commands.
        TCP +Z points toward the fingertips and Y spans the jaws. For a can candidate,
        open at pregrasp with -1. Once open, approach grasp with 0, then close at the
        same pose with +1. Read reached and final_tcp_world at scene_step.
        arm_executed_steps and gripper_executed_steps count the two stages separately.
        ik_failed executes zero steps. Null executed_actions means execution is unknown.

        Args:
            arm: Selected hand, left or right.
            xyz_world: Absolute TCP [x,y,z] in world metres.
            rpy_world_deg: Absolute fixed-axis [roll,pitch,yaw] in degrees, Rz Ry Rx.
            gripper: -1 open, 0 hold the current command, +1 close.
        """
        phase = "preflight"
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
                measured = {}
            if not result.is_error and result.data["executed_actions"] is None:
                self.env.execution_unknown = True
                result = _block_error(
                    "execution_unknown",
                    "The server omitted the applied control count.",
                    requested=len(actions),
                    executed=None,
                )

        arm_steps = blocks.get("arm", {}).get("executed_actions", 0)
        grip_steps = blocks.get("gripper", {}).get("executed_actions", 0)
        confirmed = _merge_blocks(result, blocks.values())
        result.data.update(
            phase=phase,
            arm_executed_steps=arm_steps,
            gripper_executed_steps=grip_steps,
            confirmed_executed_actions=confirmed,
            **measured,
        )
        return result

    @tool
    def navigate_to(
        self,
        *,
        xy_base: Annotated[list[FiniteFloat], Field(min_length=2, max_length=2)],
    ) -> ToolResult:
        """Translate the base along a short clear path, holding the arms and grippers.

        Read moved_xy_m and final_dist_m even when reached is false.

        Args:
            xy_base: Floor point for the base centre in metres from the starting base
                (+x forward, +y left). Leave clearance around the target object.
        """
        if error := self._action_error(require_proprio=True):
            return error
        actions = np.tile(self._hold_action(), (24, 1))
        receipts = []
        previous_dist = np.inf
        result = ToolResult()
        for block in range(13):  # Twelve drive blocks plus the final measurement.
            try:
                _, scene = self.env.get_scene_state()
                objects = scene["objects"]
                if not block:
                    floor = next(
                        k for k, obj in objects.items() if obj["category"] == "floors"
                    )
                    initial = objects[floor]["pose"]
                    start_rotation = Rotation.from_quat(initial[3:])
                pose = objects[floor]["pose"]
                # Transform the current base into the starting frame via the fixed floor.
                to_start = start_rotation * Rotation.from_quat(pose[3:]).inv()
                moved = (initial[:3] - to_start.apply(pose[:3]))[:2]
            except Exception as exc:
                result = tool_error(
                    "base_pose_unavailable", str(exc) or "Missing floor."
                )
                break
            gap = xy_base - moved
            distance = float(np.hypot(*gap))
            if not np.isfinite(distance):
                result = tool_error("invalid_waypoint", "Non-finite distance.")
                break
            reached = distance <= 0.02
            ended = self.env.terminated or self.env.truncated
            if reached or ended or previous_dist - distance < 0.003 or block == 12:
                result.data.update(
                    reached=reached,
                    moved_xy_m=moved.tolist(),
                    moved_m=float(np.hypot(*moved)),
                    final_dist_m=distance,
                )
                break
            previous_dist = distance
            # Drive for 20 controls and brake for the last four before measuring again.
            velocity = gap * min(2.5, 0.55 / distance)
            actions[:20, :2] = to_start.inv().apply(np.r_[velocity, 0.0])[:2]
            result = self._execute(actions)
            receipts.append(result.data)
            if result.is_error:
                break
        _merge_blocks(result, receipts)
        return result
