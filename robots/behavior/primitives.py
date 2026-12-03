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
from collections.abc import Callable, Sequence
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, FiniteFloat
from scipy.spatial.transform import Rotation

from components.models.openpi.client import Pi05VLAClient
from robots.behavior.env_client import EEF_XYZ, BehaviorEnvClient
from rpent.tools import ToolResult, tool, tool_error
from rpent.tools.toolkit import ToolCancelled

# Both R1Pro USD gripper-to-EEF fixed joints have this translation and a
# 180-degree rotation about Y. The observation already reports this EEF/TCP.
_IK_LOCK = Lock()
_GRIP_TO_TCP_POS = np.array([0.0, 0.0, -0.06])
_GRIP_TO_TCP_ROT = Rotation.from_quat([0.0, 1.0, 0.0, 0.0])


def tcp_pose_world(
    state: np.ndarray, arm: str, base_pose_world: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, Rotation]:
    """Return the measured USD EEF position and rotation in the world frame."""
    hand = EEF_XYZ[arm]
    base = Rotation.from_quat(base_pose_world[3:])
    wrist = Rotation.from_quat(state[hand.stop : hand.stop + 4])
    return np.asarray(base_pose_world[:3]) + base.apply(state[hand]), base * wrist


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

    base = Rotation.from_quat(base_pose_world[3:])
    tcp = Rotation.from_euler("xyz", rpy_world_deg, degrees=True)
    grip_rot = base.inv() * tcp * _GRIP_TO_TCP_ROT.inv()
    tcp_pos = base.inv().apply(np.asarray(xyz_world) - base_pose_world[:3])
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
        self._check_cancelled()
        try:
            _, reward, _, _, info = self.env.chunk_step(actions)
        except Exception as exc:
            if not self.env.execution_unknown:
                raise
            result = tool_error("execution_unknown", str(exc))
            result.execution_uncertain = True
            result.data.update(requested_actions=len(actions), executed_actions=None)
            return result
        return ToolResult(
            data={
                "requested_actions": len(actions),
                "executed_actions": info.get("executed_actions"),
                "reward": reward,
            }
        )

    def _action_error(self, *, require_proprio: bool = False) -> ToolResult | None:
        if self.env.execution_unknown:
            return tool_error(
                "execution_unknown", "The last execution could not be confirmed."
            )
        if self.env.terminated or self.env.truncated:
            return tool_error("episode_ended", "The environment episode has ended.")
        if require_proprio and self.env.last_obs["states"][0].shape != (61,):
            return tool_error(
                "unsupported_state", "Expected the 61-value R1Pro evaluation state."
            )
        return None

    def _hold_action(self, state: np.ndarray | None = None) -> np.ndarray:
        if state is None:
            state = self.env.last_obs["states"][0]
        grips = self.env.gripper_commands
        if grips is None:
            # Smooth grippers map a symmetric opening of 0..0.05 m per finger to -1..1.
            grips = np.clip(
                40 * np.array([state[24:26].mean(), state[49:51].mean()]) - 1, -1, 1
            )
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
        """Move one TCP to a world pose and change its gripper after measured arrival.

        Use a clear, short path. The base, torso and other hand hold their commands.
        The TCP +Z points toward the fingertips and Y spans the jaws. An open/close
        command reports control steps. Verify a grasp with a measured lift.
        Read reached, final_tcp_world, scene_step and both stage execution counts.
        A null executed count means the submission lacks an exact receipt.

        Args:
            arm: Selected hand, left or right.
            xyz_world: Absolute TCP [x,y,z] in world metres.
            rpy_world_deg: Fixed-axis world [roll,pitch,yaw] in degrees, Rz Ry Rx.
            gripper: -1 open, 0 hold the current command, +1 close.
        """
        counts = {
            "arm_executed_steps": 0,
            "gripper_executed_steps": 0,
            "requested_actions": 0,
            "executed_actions": 0,
            "confirmed_executed_actions": 0,
            "reward": 0.0,
        }
        measured = {}
        phase = "preflight"
        desired = Rotation.from_euler("xyz", rpy_world_deg, degrees=True)

        def outcome(error=None):
            result = error if error is not None else ToolResult()
            result.data.update(counts, phase=phase, **measured)
            return result

        def observe():
            obs, scene = self.env.get_scene_state()
            state = np.asarray(obs["states"][0])
            base = np.asarray(scene["base_pose_world"], dtype=float)
            if (
                state.shape != (61,)
                or base.shape != (7,)
                or not np.isfinite(base).all()
                or not np.isfinite(state).all()
            ):
                raise ValueError("Expected a finite R1Pro state and a world base pose.")
            xyz, rot = tcp_pose_world(state, arm, base)
            distance = float(np.linalg.norm(xyz - xyz_world))
            angle = float(np.degrees((desired.inv() * rot).magnitude()))
            fingers = state[24:26] if arm == "left" else state[49:51]
            measured.update(
                scene_step=int(scene["scene_step"]),
                reached=distance <= 0.01 and angle <= 5.0,
                final_tcp_world={
                    "xyz": xyz.tolist(),
                    "quat_xyzw": rot.as_quat().tolist(),
                    "rpy_world_deg": rot.as_euler("xyz", degrees=True).tolist(),
                },
                final_dist_m=distance,
                orientation_error_deg=angle,
                finger_positions_m=fingers.tolist(),
            )
            return state, base

        def submit(actions):
            # A cancellation raised by _execute occurs before the chunk RPC.
            try:
                response = self._execute(actions)
            except ToolCancelled as exc:
                error = tool_error("tool_cancelled", str(exc))
                error.data.update(code="tool_cancelled", interrupted=True)
                return error
            # Measurements before dispatch no longer describe the final pose.
            measured.clear()
            applied = response.data.get("executed_actions")
            counts[phase + "_executed_steps"] = applied
            counts["requested_actions"] += response.data.get(
                "requested_actions", len(actions)
            )
            counts["executed_actions"] = (
                None if applied is None else counts["executed_actions"] + applied
            )
            counts["confirmed_executed_actions"] += applied or 0
            counts["reward"] += response.data.get("reward", 0.0)
            if response.is_error:
                return response
            if applied is None:
                error = tool_error(
                    "execution_unknown", "The server omitted the applied control count."
                )
                error.execution_uncertain = True
                self.env.execution_unknown = True
                return error
            return None

        if error := self._action_error():
            if self.env.execution_unknown:
                counts["executed_actions"] = None
                error.execution_uncertain = True
                error.data.update(
                    prior_execution_unknown=True, submitted_this_call=False
                )
            return outcome(error)
        try:
            state, base = observe()
        except Exception as exc:
            return outcome(tool_error("observation_unavailable", str(exc)))

        if not measured["reached"]:
            try:
                joints, residual = solve_tcp_ik(
                    state, arm, base, xyz_world, rpy_world_deg
                )
            except Exception as exc:
                return outcome(tool_error("ik_unavailable", str(exc)))
            if joints is None:
                return outcome(
                    tool_error(
                        "ik_failed",
                        "No IK solution for this TCP pose with the current torso.",
                        ik_position_error_m=residual,
                    )
                )
            phase = "arm"
            start = state[3:10] if arm == "left" else state[28:35]
            ramp = max(1, int(np.ceil(np.max(np.abs(joints - start)) / 0.02)))
            actions = np.tile(self._hold_action(state), (ramp + 20, 1))
            moving = slice(7, 14) if arm == "left" else slice(15, 22)
            actions[:ramp, moving] = np.linspace(start, joints, ramp + 1)[1:]
            actions[ramp:, moving] = joints
            if error := submit(actions):
                return outcome(error)
            try:
                state, _ = observe()
            except Exception as exc:
                return outcome(tool_error("observation_unavailable", str(exc)))
            if not measured["reached"] or self.env.terminated or self.env.truncated:
                return outcome()

        if gripper:
            phase = "gripper"
            hold = self._hold_action(state)
            # Smooth R1Pro maps +1 to q=0.05 (open) and -1 to q=0 (closed).
            hold[14 if arm == "left" else 22] = -gripper
            if error := submit(np.tile(hold, (24, 1))):
                return outcome(error)
            try:
                observe()
            except Exception as exc:
                return outcome(tool_error("observation_unavailable", str(exc)))
        phase = "complete"
        return outcome()

    @tool
    def navigate_to(
        self,
        *,
        xy_base: Annotated[list[FiniteFloat], Field(min_length=2, max_length=2)],
    ) -> ToolResult:
        """Translate the base along a short clear path, holding the arms and grippers.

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
            try:
                result = self._execute(actions)
            except ToolCancelled as exc:
                result = tool_error("tool_cancelled", str(exc))
                result.data.update(code="tool_cancelled", interrupted=True)
                break
            receipts.append(result.data)
            if result.is_error:
                break
        counts = [r["executed_actions"] for r in receipts]
        result.data.update(
            requested_actions=len(receipts) * len(actions),
            executed_actions=sum(counts) if None not in counts else None,
            reward=sum(r.get("reward", 0.0) for r in receipts),
        )
        return result
