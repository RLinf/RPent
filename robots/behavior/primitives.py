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
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, FiniteFloat
from scipy.spatial.transform import Rotation

from components.models.openpi.client import Pi05VLAClient
from robots.behavior.env_client import EEF_XYZ, BehaviorEnvClient
from rpent.tools import ToolResult, tool, tool_error
from rpent.tools.toolkit import ToolCancelled


def _solve_arm_ik(
    arm: str, qpos: np.ndarray, trunk: np.ndarray, delta: np.ndarray
) -> tuple[np.ndarray | None, float | None]:
    """Solve the selected R1Pro chain at the measured trunk configuration."""
    from curobo.types.math import Pose
    from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

    data_path = Path(os.getenv("OMNIGIBSON_DATA_PATH", "../../datasets")).expanduser()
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
        "lock_joints": {f"torso_joint{i}": float(q) for i, q in enumerate(trunk, 1)},
    }
    config = IKSolverConfig.load_from_robot_config(
        {"kinematics": kinematics},
        num_seeds=8,
        self_collision_check=False,
        use_cuda_graph=False,
    )
    solver = IKSolver(config)
    q = solver.tensor_args.to_device(qpos).reshape(1, 7)
    grip = solver.fk(q)
    # With fixed orientation, gripper link and measured EEF translate by the same vector.
    goal = Pose(
        position=grip.ee_position + solver.tensor_args.to_device(delta),
        quaternion=grip.ee_quaternion,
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

    def _hold_action(self) -> np.ndarray:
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
        xyz: Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)],
    ) -> ToolResult:
        """Make one short free-space correction with the current wrist orientation and fixed torso.

        The base stays still and the gripper keeps its command. final_dist_m measures wrist-to-xyz error.
        Check the fingers and the object's state separately for contact. For a retreat, choose xyz
        clearly farther from the unwanted part than the current wrist, along a clear path away from it.

        Args:
            arm: Free hand with a clear approach. Keep a supporting hand still.
            xyz: Absolute [x, y, z] in robot-base metres from the latest observation.
                For approach, take a short step from the wrist toward the observed contact surface.
                If the part is outside arm reach, adjust the approach and remeasure it.
        """
        if error := self._action_error(require_proprio=True):
            return error
        state = self.env.last_obs["states"][0]
        target = np.asarray(xyz)
        hand = EEF_XYZ[arm]
        left, right, trunk = state[3:10], state[28:35], state[53:57]
        start = left if arm == "left" else right
        delta = target - state[hand]
        joints, residual = _solve_arm_ik(arm, start, trunk, delta)
        if joints is None:
            result = tool_error(
                "ik_failed",
                "No solution found with the current torso and wrist orientation. "
                "No action was sent. Check reach and clearance. After repositioning, "
                "remeasure the part before retrying.",
                requested_offset_m=float(np.linalg.norm(delta)),
                ik_position_error_m=residual,
            )
            result.data.update(requested_actions=0, executed_actions=0)
            return result

        ramp = max(1, int(np.ceil(np.max(np.abs(joints - start)) / 0.02)))
        # Interpolate absolute joint targets, then allow the position controller to settle.
        actions = np.tile(self._hold_action(), (ramp + 20, 1))
        moving = slice(7, 14) if arm == "left" else slice(15, 22)
        actions[:ramp, moving] = np.linspace(start, joints, ramp + 1)[1:]
        actions[ramp:, moving] = joints
        result = self._execute(actions)
        if result.is_error:
            return result
        final_state = self.env.last_obs["states"][0]
        final = final_state[hand]
        distance = float(np.linalg.norm(final - target))
        quat = slice(hand.stop, hand.stop + 4)
        before, after = Rotation.from_quat([state[quat], final_state[quat]])
        angle_deg = float(np.degrees((after * before.inv()).magnitude()))
        result.data.update(
            reached=distance <= 0.01 and angle_deg <= 5.0,
            final_eef_xyz=final.tolist(),
            final_dist_m=distance,
            orientation_error_deg=angle_deg,
        )
        return result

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
