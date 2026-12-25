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

"""RoboCasaPrimitives — action primitives, perception, and VLA execution for RoboCasa."""

import os
from functools import partial
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from robots.robocasa.rldx_skill import RLDXSkill
from rpent.spatial.orientation import (
    rotmat_to_rotvec,
    rotmat_to_wxyz,
    to_wxyz,
    to_xyzw,
    unit_quat_to_rotmat,
    wrap_angle_rad,
)
from rpent.tools import ToolResult, tool
from rpent.tools.move_to.controller import positive_finite, servo_move_to

OSC_ROT_SCALE = 0.5  # action 1.0 -> 0.5 rad
_Vector3 = Annotated[list[float], Field(min_length=3, max_length=3)]
_Quaternion = Annotated[list[float], Field(min_length=4, max_length=4)]
_Positive = Annotated[float, Field(gt=0)]
_Steps = Annotated[int, Field(ge=1)]


def _positive_steps(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _vector3(values: list[float], name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain three finite numbers, got {values!r}")
    return vector


def _arm_pose_error(
    pose: dict, goal_pos: np.ndarray, goal_ori: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the world displacement and rotation from the measured TCP to the goal."""
    relative = goal_ori @ np.asarray(pose["tcp_ori"]).T
    return goal_pos - pose["tcp_pos"], rotmat_to_rotvec(relative)


def _arm_pose_action(
    displacement: np.ndarray,
    rotation_vector: np.ndarray,
    origin_ori: np.ndarray,
    output_max: np.ndarray,
    step_clip: float,
) -> np.ndarray:
    """Map world errors into a bounded, normalized six-axis OSC command."""
    translation = displacement / max(1.0, np.linalg.norm(displacement) / step_clip)
    # OSC left-multiplies the increment in the controller frame.
    rotation = np.clip(origin_ori.T @ rotation_vector, -0.08, 0.08)
    delta = np.concatenate((origin_ori.T @ translation, rotation))
    return np.clip(delta / output_max, -1.0, 1.0)


def _planar_rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _base_velocity_action(config: dict, yaw: float, velocity: np.ndarray) -> np.ndarray:
    """Convert a world pivot velocity to the current frame's native drive inputs."""
    joint = velocity.copy()
    joint[:2] = np.asarray(config["slide_axes"]) @ velocity[:2]
    gain = np.asarray(config["gain"])
    direction = np.where(np.abs(joint) > 1e-5, np.sign(joint), 0.0)
    command = (
        joint + (joint * config["damping"] + direction * config["frictionloss"]) / gain
    )
    low, high = np.asarray(config["ctrlrange"]).T
    action = (2 * command - high - low) / (high - low)
    # Invert the Legacy controller's rotation from current to reset heading.
    action[:2] = _planar_rotation(config["init_yaw"] - yaw) @ action[:2]
    return np.clip(action, -1, 1)


class RoboCasaPrimitives:
    def __init__(
        self,
        env_client,
        workdir,
        hi_res,
        vla_client=None,
        check_cancelled=None,
        allow_reset: bool | None = None,
    ):
        self.env = env_client
        self.workdir = workdir
        self.hi_res = hi_res
        # Cancellation checkpoint callback (e.g. Toolkit.raise_if_cancelled),
        # invoked before long-running env.step loops so an interrupted tool
        # operation stops promptly instead of draining the whole episode.
        self._check_cancelled = check_cancelled
        # World maps (per-pixel world xyz) are dumped EVERY step — they are how the agent
        # localizes every object, so they are never optional. Disk is bounded by keeping only
        # the last `_keep_heavy` steps' heavy npy on disk (pruned in dump_state) + each
        # launcher's per-cell workdir cleanup.
        self._keep_heavy = int(os.environ.get("RLDX_KEEP_HEAVY_NPY", "25"))
        # reset (restart the episode) is ONLY legitimate in EXPLORE mode (reset-based recipe
        # search). It is FORBIDDEN in multi-seed / matched-scene evaluation (a give-up-and-
        # restart). Gated by RLDX_ALLOW_RESET (default 0 = off); explore runs opt in.
        self._allow_reset = (
            bool(int(os.environ.get("RLDX_ALLOW_RESET", "0")))
            if allow_reset is None
            else bool(allow_reset)
        )
        os.makedirs(workdir, exist_ok=True)
        self.env.reset()
        self._fwd_offset = None  # world_forward_heading = base_yaw + offset
        self._cam_meta_cache = {}
        self._rldx = RLDXSkill(
            self.env, vla_client=vla_client, check_cancelled=check_cancelled
        )
        # "mid-call" desync guard: True whenever a NON-VLA primitive (move/navigate/
        # manual grasp) or a reset has stepped the env since the last rldx_skill call.
        # The next rldx_skill then reseeds its per-sim-step frame history (else the VLA
        # sees a pre-manual history stitched onto a post-manual current frame -> OOD).
        # Consecutive VLA calls with NO manual step in between keep history continuity.
        self._vla_desync = True
        # Recording (off by default — zero overhead when not recording)
        self._recording = False
        self._frames = []

    # ---- recording methods ----
    def start_recording(self):
        self._recording = True
        self._frames = []

    def record_frame(self, img=None):
        """Snapshot the current agentview to the frame buffer, if recording."""
        if img is None:
            img = self.env.render_camera(
                camera_name="agentview",
                height=256,
                width=256,
                depth=False,
            )
            img = np.asarray(img, dtype=np.uint8)
            img = np.ascontiguousarray(img)
        self._frames.append(img)

    def recorded_frame_count(self) -> int:
        return len(self._frames)

    def frame_slice(self, start: int) -> list[np.ndarray]:
        return list(self._frames[int(start) :])

    def stop_recording(self) -> list[np.ndarray]:
        frames = list(self._frames)
        self._recording = False
        self._frames = []
        return frames

    # ---- action helpers ----
    def execute_action(self, values: list[float]) -> ToolResult:
        """Execute one native action and invalidate the VLA frame history."""
        action = self.env.validate_action(values)
        if self._check_cancelled is not None:
            self._check_cancelled()
        self._vla_desync = True
        self.env.step(action)
        if self._recording:
            self.record_frame()
        return ToolResult(data={"executed_steps": 1})

    def _step_motion(
        self,
        action: np.ndarray,
        *,
        pose_feedback: bool = False,
        mobile_feedback: Literal["base", "torso"] | None = None,
    ) -> dict:
        """Send one manual control through the same capture path as native actions."""
        if self._check_cancelled is not None:
            self._check_cancelled()
        self._vla_desync = True
        _, _, _, info = self.env.step(
            action,
            motion_feedback=True,
            pose_feedback=pose_feedback,
            mobile_feedback=mobile_feedback,
        )
        if self._recording:
            self.record_frame()
        return info

    def _zero(self, base_mode=-1.0):
        a = np.zeros(12)
        a[11] = base_mode
        return a

    def _hold_gripper_val(self, g):
        # +1 close/hold, -1 open
        if not np.isfinite(g):
            raise ValueError(f"gripper must be finite, got {g!r}")
        return float(np.clip(g, -1, 1))

    def _resolve_grip(self, gripper: float | str | None, target_q: float) -> float:
        """Hold the starting finger width or apply a bounded close-velocity command."""
        if isinstance(gripper, str) or gripper is None:
            current_q = float(self.env.gripper_qpos[0])
            return float(np.clip(60.0 * (current_q - target_q), -1.0, 1.0))
        return self._hold_gripper_val(float(gripper))

    def _run_motion_steps(
        self, action: np.ndarray, steps: int, gripper: float | str
    ) -> dict[str, bool | int | str]:
        """Repeat a manual command, updating the grip until the episode ends."""
        target_q = None
        if isinstance(gripper, str) or gripper is None:
            target_q = float(self.env.gripper_qpos[0])
        else:
            action[6] = self._hold_gripper_val(gripper)

        used = 0
        for _ in range(steps):
            if self.env.motion_stopped:
                break
            if target_q is not None:
                action[6] = self._resolve_grip(gripper, target_q)
            self._step_motion(action)
            used += 1

        completed = used == steps
        terminal = self.env.motion_stopped
        return {
            "ok": completed,
            "completed": completed,
            "requested_steps": steps,
            "steps": used,
            "episode_terminal": terminal,
            "stop_reason": "episode_terminal" if terminal else "completed",
        }

    # ---- Phase 2: move_to ----
    def _read_position(self) -> np.ndarray:
        return self.env.eef_pos

    def _step_towards(
        self,
        error: np.ndarray,
        _yaw_error: float | None,
        *,
        step_clip: float,
        fixed_grip: float | None,
        target_q: float,
    ) -> None:
        distance = float(np.linalg.norm(error))
        delta = error if distance <= step_clip else (error / distance) * step_clip
        # PandaOmron OSC takes base-frame commands and travels about 0.015 m
        # per unit action in one control step.
        base_rot = unit_quat_to_rotmat(to_wxyz(self.env.base_quat, "xyzw"))
        arm = (base_rot.T @ delta) / 0.015
        action = self._zero()
        action[:3] = arm / max(1.0, float(np.max(np.abs(arm))))
        action[6] = (
            fixed_grip
            if fixed_grip is not None
            else self._resolve_grip("hold", target_q)
        )
        self._step_motion(action)

    @tool
    def move_to(
        self,
        xyz: _Vector3,
        gripper: float | str = "hold",
        step_clip: float = 0.02,
        max_steps: int = 200,
        tol: float = 0.012,
    ) -> ToolResult:
        """Scripted EEF servo to a world-frame XYZ target via the OSC controller. Use move_delta with rotation_vector_world to reorient. gripper='hold' (DEFAULT) maintains current finger width — carry-safe without crushing small objects. Pass +1 to close, -1 to open. NEVER command a single move_to with |dxyz| > 0.30 — OSC flips IK; split long traversal into 2-3 mid waypoints at carry z.

        Args:
            xyz: World-frame target [x, y, z] in meters
            gripper: Gripper: +1 close, -1 open, or 'hold' to maintain current finger width (default 'hold')
            step_clip: Per-step dxyz cap, m (default 0.02)
            max_steps: Step budget (default 200)
            tol: Position tolerance, m (default 0.012)
        """
        step_clip = positive_finite(step_clip, "step_clip")
        target_q = float(self.env.gripper_qpos[0])
        fixed_grip = None
        if gripper is not None and not isinstance(gripper, str):
            fixed_grip = self._resolve_grip(gripper, target_q)

        outcome = servo_move_to(
            xyz,
            read_position=self._read_position,
            step_towards=partial(
                self._step_towards,
                step_clip=step_clip,
                fixed_grip=fixed_grip,
                target_q=target_q,
            ),
            max_steps=max_steps,
            pos_tol=tol,
            is_done=lambda: self.env.motion_stopped,
        )
        return self._move_result(
            outcome.status,
            outcome.steps_used,
            outcome.position_error_m,
            outcome.final_xyz,
        )

    def _move_result(
        self, status: str, steps: int, distance: float, eef: list[float]
    ) -> ToolResult:
        return ToolResult(
            data={
                "ok": status == "reached",
                "reached": status == "reached",
                "move_status": status,
                "steps": steps,
                "episode_terminal": self.env.motion_stopped,
                "final_dist": distance,
                "eef": eef,
                "gripper_qpos": round(float(self.env.gripper_qpos[0]), 4),
            }
        )

    @tool
    def move_delta(
        self,
        dxyz: _Vector3 | None = None,
        gripper: float | str = "hold",
        step_clip: float = 0.02,
        max_steps: int = 80,
        *,
        tol: _Positive = 0.012,
        rotation_vector_world: _Vector3 | None = None,
        ori_tol: _Positive | None = None,
    ) -> ToolResult:
        """Translate or rotate the end effector relative to its starting pose. Supply dxyz, rotation_vector_world or both. For small moves set tolerances below the requested displacement or angle.

        Args:
            dxyz: World displacement [dx, dy, dz] in meters. Omit to rotate in place.
            gripper: Gripper: +1 close, -1 open, or 'hold' (default 'hold')
            step_clip: Per-step dxyz cap, m (default 0.02)
            max_steps: Step budget (default 80)
            tol: Position tolerance in meters (default 0.012)
            rotation_vector_world: World-axis rotation vector in radians. Use [0, 0, 0] to hold the starting orientation.
            ori_tol: Angular tolerance in radians with rotation_vector_world (default 0.05)
        """
        if rotation_vector_world is None:
            if dxyz is None:
                return ToolResult(
                    data={"error": "Provide dxyz or rotation_vector_world."}
                )
            if ori_tol is not None:
                return ToolResult(
                    data={"error": "ori_tol requires rotation_vector_world."}
                )
            return self.move_to(
                self.env.eef_pos + _vector3(dxyz, "dxyz"),
                gripper,
                step_clip,
                max_steps,
                tol=tol,
            )
        from scipy.spatial.transform import Rotation

        delta = np.zeros(3) if dxyz is None else _vector3(dxyz, "dxyz")
        rotation = Rotation.from_rotvec(
            _vector3(rotation_vector_world, "rotation_vector_world")
        )
        if (
            isinstance(max_steps, bool)
            or not isinstance(max_steps, (int, np.integer))
            or max_steps < 0
        ):
            raise ValueError(
                f"max_steps must be a non-negative integer, got {max_steps!r}"
            )
        state = self.env.get_arm_control_state()
        pose = state["pose"]
        return self._servo_arm_pose(
            state,
            np.asarray(pose["tcp_pos"]) + delta,
            rotation.as_matrix() @ pose["tcp_ori"],
            gripper=gripper,
            step_clip=step_clip,
            max_steps=max_steps,
            tol=tol,
            ori_tol=0.05 if ori_tol is None else ori_tol,
        )

    @tool
    def move_pose(
        self,
        quaternion_xyzw: _Quaternion,
        *,
        xyz: _Vector3 | None = None,
        gripper: float | str = "hold",
        max_steps: _Steps = 150,
        tol: _Positive = 0.012,
        ori_tol: _Positive = 0.05,
        step_clip: _Positive = 0.02,
    ) -> ToolResult:
        """Track an absolute world TCP orientation and optionally a world position.

        Args:
            quaternion_xyzw: Unit quaternion [x, y, z, w] rotating TCP axes into world axes.
            xyz: World TCP position in meters. Omit to rotate in place.
            gripper: +1 close, -1 open, or 'hold' to maintain the starting width.
            max_steps: Control step budget (default 150).
            tol: Position tolerance in meters (default 0.012).
            ori_tol: Angular tolerance in radians (default 0.05).
            step_clip: Maximum translation per step in meters (default 0.02).
        """
        _positive_steps(max_steps, "max_steps")
        q = np.asarray(quaternion_xyzw, dtype=float)
        if (
            q.shape != (4,)
            or not np.isfinite(q).all()
            or abs(np.linalg.norm(q) - 1) > 0.01
        ):
            raise ValueError(
                f"Expected a unit quaternion_xyzw, got {quaternion_xyzw!r}"
            )
        goal = None if xyz is None else _vector3(xyz, "xyz")
        state = self.env.get_arm_control_state()
        return self._servo_arm_pose(
            state,
            np.asarray(state["pose"]["tcp_pos"]) if goal is None else goal,
            unit_quat_to_rotmat(to_wxyz(q, "xyzw")),
            gripper=gripper,
            step_clip=step_clip,
            max_steps=max_steps,
            tol=tol,
            ori_tol=ori_tol,
        )

    def _servo_arm_pose(
        self,
        state: dict,
        goal_pos: np.ndarray,
        goal_ori: np.ndarray,
        *,
        gripper: float | str,
        step_clip: float,
        max_steps: int,
        tol: float,
        ori_tol: float,
    ) -> ToolResult:
        """Track a fixed world pose and check both errors after the final action."""
        tol = positive_finite(tol, "tol")
        ori_tol = positive_finite(ori_tol, "ori_tol")
        # Allow for roundoff when converting a unit rotation matrix to a vector.
        angle_limit = ori_tol + np.spacing(max(1.0, ori_tol))
        step_clip = positive_finite(step_clip, "step_clip")
        target_q = float(self.env.gripper_qpos[0])
        if gripper is not None and not isinstance(gripper, str):
            gripper = self._hold_gripper_val(gripper)
        pose = state["pose"]
        scale = np.asarray(state["output_max"])

        steps = 0
        while True:
            error, rotation_error = _arm_pose_error(pose, goal_pos, goal_ori)
            distance = float(np.linalg.norm(error))
            angle = float(np.linalg.norm(rotation_error))
            if distance <= tol and angle < angle_limit:
                status = "reached"
                break
            if self.env.motion_stopped:
                status = "episode_ended"
                break
            if steps == max_steps:
                status = "not_reached"
                break

            action = self._zero()
            action[:6] = _arm_pose_action(
                error, rotation_error, np.asarray(pose["origin_ori"]), scale, step_clip
            )
            action[6] = self._resolve_grip(gripper, target_q)
            pose = self._step_motion(action, pose_feedback=True)["arm_pose"]
            steps += 1

        result = self._move_result(status, steps, distance, pose["tcp_pos"])
        result.data.update(
            orientation_error_rad=angle,
            target_quaternion_xyzw=to_xyzw(rotmat_to_wxyz(goal_ori)).tolist(),
            target_xyz=goal_pos.tolist(),
            final_quaternion_xyzw=to_xyzw(rotmat_to_wxyz(pose["tcp_ori"])).tolist(),
        )
        return result

    @tool
    def move_torso(
        self,
        *,
        position_m: float | None = None,
        delta_m: float | None = None,
        tol: _Positive = 0.003,
        max_steps: _Steps = 120,
    ) -> ToolResult:
        """Raise or lower the torso while keeping the TCP pose relative to the arm mount. Supply exactly one joint target.

        Args:
            position_m: Absolute joint coordinate in meters within torso_limits_m.
            delta_m: Joint displacement in meters from the start. Positive raises the torso.
            tol: Joint position tolerance in meters (default 0.003).
            max_steps: Control step budget (default 120).
        """
        if (position_m is None) == (delta_m is None):
            return ToolResult(
                data={"error": "Provide exactly one of position_m or delta_m."}
            )
        tol = positive_finite(tol, "tol")
        _positive_steps(max_steps, "max_steps")
        config = self.env.get_motion_state("torso")
        state = config["state"]
        start = state["position_m"]
        goal = start + delta_m if delta_m is not None else position_m
        limits = config["limits_m"]
        if not limits[0] <= goal <= limits[1]:
            return ToolResult(
                data={
                    "error": f"Torso target {goal} m outside joint limits {limits} m."
                }
            )

        # Keep the initial TCP transform in link0 coordinates as the torso moves.
        pose = state["pose"]
        inverse = np.asarray(state["mount_ori"]).T
        local_pos = inverse @ (np.asarray(pose["tcp_pos"]) - state["mount_pos"])
        local_ori = inverse @ pose["tcp_ori"]
        scale = np.asarray(config["output_max"])
        lo, hi = config["input_range"]
        out_lo, out_hi = config["output_range"]
        target_q = float(self.env.gripper_qpos[0])
        steps = 0
        while True:
            mount = np.asarray(state["mount_ori"])
            pose = state["pose"]
            dp, dr = _arm_pose_error(
                pose, mount @ local_pos + state["mount_pos"], mount @ local_ori
            )
            distance, angle = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
            hold = distance <= 0.01 and angle <= 0.05
            error = goal - state["position_m"]
            reached = abs(error) <= tol and hold
            if reached or self.env.motion_stopped or steps == max_steps:
                break
            action = self._zero()
            action[:6] = _arm_pose_action(
                dp, dr, np.asarray(pose["origin_ori"]), scale, 0.02
            )
            action[6] = self._resolve_grip("hold", target_q)
            delta = np.clip(error, max(out_lo, -0.01), min(out_hi, 0.01))
            action[10] = lo + (delta - out_lo) * (hi - lo) / (out_hi - out_lo)
            state = self._step_motion(action, mobile_feedback="torso")["mobile_state"]
            steps += 1

        return ToolResult(
            data={
                **self._mobile_outcome(reached, steps),
                "start_position_m": start,
                "target_position_m": goal,
                "position_m": state["position_m"],
                "displacement_m": state["position_m"] - start,
                "position_error_m": abs(error),
                "limits_m": limits,
                "arm_mount_hold": {
                    "reached": hold,
                    "final_dist_m": distance,
                    "orientation_error_rad": angle,
                },
            }
        )

    def _mobile_outcome(self, reached: bool, steps: int) -> dict:
        terminal = self.env.motion_stopped
        return {
            "ok": reached,
            "reached": reached,
            "move_status": "reached"
            if reached
            else "episode_ended"
            if terminal
            else "not_reached",
            "steps": steps,
            "episode_terminal": terminal,
        }

    @tool
    def rotate_pitch(
        self, target_pitch: float = 0.6, gripper: float = 1, n: int = 12
    ) -> ToolResult:
        """Tilt the wrist forward (axis-angle about the control X-axis). This pitches the gripper down/up. Holds xyz fixed. Use before threading the gripper into a narrow opening whose front face normal is along world +/-y.

        Args:
            target_pitch: Absolute pitch target, radians (clamped +/-1.5; default 0.6)
            gripper: Gripper command held during rotation (default +1)
            n: Number of env steps for the rotation (default 12)
        """
        per = float(np.clip(target_pitch, -1.5, 1.5)) / n
        action = self._zero()
        action[3] = np.clip(per / OSC_ROT_SCALE, -1, 1)
        feedback = self._run_motion_steps(action, n, gripper)
        return ToolResult(data={**feedback, "eef": self.env.eef_pos.tolist()})

    @tool
    def set_gripper(
        self, gripper: float = 1, steps: Annotated[int, Field(ge=1)] = 10
    ) -> ToolResult:
        """Drive the gripper while holding the end effector in place. Completion means all requested steps ran. Check contact or finger positions to assess the grasp.

        Args:
            gripper: Gripper command: +1 close, -1 open (default +1)
            steps: Number of env steps to hold (default 10)
        """
        _positive_steps(steps, "steps")
        feedback = self._run_motion_steps(self._zero(), steps, gripper)
        return ToolResult(
            data={**feedback, "gripper_qpos": self.env.gripper_qpos.tolist()}
        )

    @tool
    def release(self, steps: Annotated[int, Field(ge=1)] = 10) -> ToolResult:
        """Open the gripper for `steps` env steps while holding EEF in place. Delegates to set_gripper(-1.0, steps=steps). Use to drop a grasped object.

        Args:
            steps: Number of env steps (default 10)
        """
        return self.set_gripper(-1.0, steps=steps)

    # ---- Phase 4: scripted grasp ----
    @tool
    def scripted_grasp(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        approach_z: float = 0.1,
        grasp_z_offset: float = 0.0,
        step_clip: float = 0.02,
    ) -> ToolResult:
        """Coarse scripted grasp sequence: open -> hover above target -> descend -> close -> lift. A fallback when the VLA closed-loop grasp is unavailable. For hard objects prefer rldx_arm. approach_z and grasp_z_offset are RELATIVE offsets from the target xyz.

        Args:
            xyz: World-frame grasp target [x, y, z] in meters
            approach_z: Z offset above target before descent, m (default 0.10)
            grasp_z_offset: Z offset at grasp point (default 0.0; negative = below target)
            step_clip: Per-step dxyz cap during descent, m (default 0.02)
        """
        t = np.asarray(xyz, dtype=np.float64)
        r = self.set_gripper(-1.0, steps=4)
        if not r.data["ok"] or r.data["episode_terminal"]:
            return ToolResult(data={**r.data, "stage": "open", "ok": False})
        r = self.move_to(t + [0, 0, approach_z], gripper=-1.0, step_clip=step_clip)
        if not r.data["ok"] or r.data["episode_terminal"]:
            return ToolResult(data={**r.data, "stage": "approach", "ok": False})
        r = self.move_to(
            t + [0, 0, grasp_z_offset], gripper=-1.0, step_clip=0.012, tol=0.01
        )
        if not r.data["ok"] or r.data["episode_terminal"]:
            return ToolResult(data={**r.data, "stage": "descent", "ok": False})
        r = self.set_gripper(+1.0, steps=14)
        if not r.data["ok"] or r.data["episode_terminal"]:
            return ToolResult(data={**r.data, "stage": "close", "ok": False})
        r = self.move_to(t + [0, 0, approach_z + 0.05], gripper="hold", step_clip=0.015)
        if not r.data["ok"]:
            return ToolResult(data={**r.data, "stage": "lift"})
        return ToolResult(
            data={
                "ok": True,
                "gripper_qpos": self.env.gripper_qpos.tolist(),
                "eef": self.env.eef_pos.tolist(),
            }
        )

    # ---- Phase 3: navigation ----
    def _base_pose(self):
        o = self.env.current_raw_obs
        return (
            np.asarray(o["robot0_base_pos"], dtype=np.float64),
            np.asarray(o["robot0_base_quat"], dtype=np.float64),
        )

    @tool
    def move_base(
        self,
        forward: float = 0,
        lateral: float = 0,
        turn: float = 0,
        steps: int = 10,
        gripper: float | str = "hold",
    ) -> ToolResult:
        """Drive the base with local velocity commands clamped to [-1, 1]. Positive forward moves ahead, positive lateral moves left (+Y), and positive turn rotates counterclockwise. Use move_base for fine adjustments and navigate_to for longer trips. The gripper holds its starting width by default.

        Args:
            forward: Forward velocity, [-1, 1] (default 0)
            lateral: Lateral velocity in [-1, 1] (default 0). Positive moves left (+Y), negative moves right.
            turn: Yaw rotation velocity, [-1, 1] (default 0)
            steps: Number of env steps (default 10)
            gripper: Gripper while driving: +1 close, -1 open, or 'hold' (default 'hold')
        """
        a = self._zero(base_mode=1.0)
        a[7:10] = [
            np.clip(forward, -1, 1),
            np.clip(lateral, -1, 1),
            np.clip(turn, -1, 1),
        ]
        start = self._base_pose()[0].copy()
        feedback = self._run_motion_steps(a, steps, gripper)
        position, _ = self._base_pose()
        return ToolResult(
            data={
                **feedback,
                "base_moved": (position - start).tolist(),
                "base_pos": position.tolist(),
            }
        )

    @tool
    def move_base_relative(
        self,
        relative_delta: _Vector3,
        steps: _Steps = 80,
        gripper: float | str = "hold",
    ) -> ToolResult:
        """Move the yaw pivot in the starting base frame. Check the final errors after braking.

        Args:
            relative_delta: [forward meters, lateral meters, counterclockwise yaw radians]. In the starting base frame, positive lateral moves left (+Y).
            steps: Control budget including the final stop command (default 80, 1 only brakes).
            gripper: +1 close, -1 open, or 'hold' to maintain the starting width.
        """
        delta = _vector3(relative_delta, "relative_delta")
        _positive_steps(steps, "steps")
        config = self.env.get_motion_state("base")
        state = config["state"]
        start = np.asarray(state["xyyaw"])
        goal = start + np.r_[_planar_rotation(start[2]) @ delta[:2], delta[2]]
        target_q = float(self.env.gripper_qpos[0])
        integral = np.zeros(3)
        bounds = np.array([0.1, 0.1, 0.2])
        previous_yaw = start[2]
        travelled_yaw = 0.0
        used = 0
        braking = False
        while True:
            current = np.asarray(state["xyyaw"])
            travelled_yaw += wrap_angle_rad(current[2] - previous_yaw)
            previous_yaw = current[2]
            error = goal - current
            error[2] = delta[2] - travelled_yaw
            distance = float(np.linalg.norm(error[:2]))
            reached = distance <= 0.005 and abs(float(error[2])) <= 0.02
            if braking or self.env.motion_stopped:
                break
            # Reserve one command for braking, then measure the actual final pose.
            braking = reached or used == steps - 1
            velocity = np.zeros(3)
            if not braking:
                integral = np.clip(
                    integral + error / config["control_freq"], -bounds, bounds
                )
                velocity = 2 * error + integral
                velocity[:2] /= max(1.0, np.linalg.norm(velocity[:2]) / 0.15)
                velocity[2] = np.clip(velocity[2], -0.6, 0.6)
            action = self._zero(base_mode=1.0)
            action[6] = self._resolve_grip(gripper, target_q)
            action[7:10] = _base_velocity_action(config, current[2], velocity)
            state = self._step_motion(action, mobile_feedback="base")["mobile_state"]
            used += 1

        return ToolResult(
            data={
                **self._mobile_outcome(reached, used),
                "relative_delta": delta.tolist(),
                "start_world_xyyaw": start.tolist(),
                "goal_world_xyyaw": goal.tolist(),
                "final_world_xyyaw": current.tolist(),
                "position_error_m": distance,
                "yaw_error_rad": float(error[2]),
                "final_joint_velocity": state["qvel"],
            }
        )

    def _yaw(self):
        from scipy.spatial.transform import Rotation as R

        return float(
            R.from_quat(
                np.asarray(self.env.current_raw_obs["robot0_base_quat"])
            ).as_euler("xyz")[2]
        )

    def _calibrate_forward(
        self, target: np.ndarray, tol: float, gripper: float | str, target_q: float
    ) -> tuple[float, int]:
        """Measure the heading offset and retry on the next call if blocked."""
        position = self._base_pose()[0][:2]
        start = position.copy()
        yaw = self._yaw()
        action = self._zero(base_mode=1.0)
        action[7] = 1.0
        steps = 0
        while steps < 6 and not self.env.motion_stopped:
            action[6] = self._resolve_grip(gripper, target_q)
            self._step_motion(action)
            steps += 1
            position = self._base_pose()[0][:2]
            if np.linalg.norm(target - position) < tol:
                break
        disp = position - start
        if np.linalg.norm(disp) <= 0.005:
            return 0.0, steps
        self._fwd_offset = float(np.arctan2(disp[1], disp[0]) - yaw)
        return self._fwd_offset, steps

    @tool
    def navigate_to(
        self,
        xy: Annotated[list[float], Field(min_length=2, max_length=2)],
        tol: Annotated[float, Field(gt=0)] = 0.2,
        max_steps: Annotated[int, Field(ge=0)] = 300,
        gripper: float | str = "hold",
    ) -> ToolResult:
        """Drive toward a world-frame XY target. The base stops within tol of the target. 'hold' maintains the starting finger width during calibration and driving. control_steps includes both phases.

        Args:
            xy: World-frame target [x, y] in meters
            tol: Distance threshold to stop, m (default 0.20)
            max_steps: Navigation budget excluding up to 6 calibration steps (default 300)
            gripper: Gripper while driving: +1 close, -1 open, or 'hold' (default 'hold')
        """
        tol = positive_finite(tol, "tol")
        target = np.asarray(xy[:2], dtype=np.float64)
        if target.shape != (2,) or not np.isfinite(target).all():
            raise ValueError(f"xy must contain two finite coordinates, got {xy!r}")
        if (
            isinstance(max_steps, bool)
            or not isinstance(max_steps, (int, np.integer))
            or max_steps < 0
        ):
            raise ValueError(
                f"max_steps must be a non-negative integer, got {max_steps!r}"
            )
        target_q = float(self.env.gripper_qpos[0])
        offset = self._fwd_offset
        calibration_controls = steps = 0
        bp, _ = self._base_pose()
        start = bp[:2].copy()
        while steps < max_steps and not self.env.motion_stopped:
            to = target - bp[:2]
            if np.linalg.norm(to) < tol:
                break
            if offset is None:
                offset, calibration_controls = self._calibrate_forward(
                    target, tol, gripper, target_q
                )
                bp, _ = self._base_pose()
                # Navigation displacement excludes the calibration probe.
                start = bp[:2].copy()
                continue
            world_dir = np.arctan2(to[1], to[0])
            cur_forward = self._yaw() + offset
            dyaw = wrap_angle_rad(world_dir - cur_forward)
            a = self._zero(base_mode=1.0)
            a[6] = self._resolve_grip(gripper, target_q)
            if abs(dyaw) > 0.30:  # turn to face the target
                a[9] = float(np.sign(dyaw))
            else:  # drive forward + small steer
                a[7] = 1.0
                a[9] = float(np.clip(dyaw * 1.5, -0.4, 0.4))
            self._step_motion(a)
            steps += 1
            bp, _ = self._base_pose()

        final_dist = float(np.linalg.norm(target - bp[:2]))
        moved = float(np.linalg.norm(bp[:2] - start))
        reached = final_dist < tol
        terminal = self.env.motion_stopped
        if terminal:
            stop_reason = "episode_terminal"
        elif reached:
            stop_reason = "goal_reached"
        else:
            stop_reason = "control_budget_exhausted"
        return ToolResult(
            data={
                "ok": reached,
                "steps": steps,
                "calibration_controls": calibration_controls,
                "control_steps": calibration_controls + steps,
                "episode_terminal": terminal,
                "stop_reason": stop_reason,
                "final_dist": final_dist,
                "moved": moved,
                "stuck": not reached and not terminal and steps > 0 and moved < 0.12,
                "start_pos": start.tolist(),
                "base_pos": bp.tolist(),
            }
        )

    def dump_success_criteria(self):
        """Return this task's EXACT success condition text (the env's _check_success +
        the helper/fixture predicates it calls), so the agent knows WHAT counts as done.
        This is the success LOGIC (conditions on named objects/fixtures + thresholds) —
        it does NOT reveal GT object COORDINATES (the agent still localizes every object
        from perception). The caller writes it to the run's EnvState."""
        return self.env.get_success_criteria_text()

    def task_progress(self):
        """NUMERIC progress signal toward this task's success — generic for ALL tasks.
        The state json only exposes the final `success` bool; an agent driving a task
        whose success is a COUNTER/THRESHOLD (washed_time>=25, success_time>=5) or a set
        of sub-predicates (gripper_obj_far, is_dishwasher_closed, contact_check) is then
        flying blind — it can't tell water-on from water-off, or 3/25 from 24/25.
        We surface the env's OWN intermediate quantities WITHOUT hand-coding any task:
          1) self.<attr> int/float/bool COUNTERS/FLAGS referenced in _check_success
             (washed_time, success_time, _turned_on, ...), read live.
          2) the INTERMEDIATE LOCALS the real _check_success computes this step
             (each sub-predicate bool / distance / range), captured by tracing one
             read-only call of _check_success.
        This is the success CRITERION's current value — NOT ground-truth object coords
        (the agent still localizes objects from perception)."""
        try:
            return self.env.get_task_progress()
        except Exception:
            return {}

    # ---- Phase 1: perception (state dict + rendered arrays) ----
    def current_state_dict(self) -> dict:
        """Return the proprio + task + success state dict (NO object coords).

        Rendered RGB/depth/world arrays are produced by the caller via
        ``_render_observation_artifacts`` (kept out of primitives so the primitives
        object stays free of any output-dir / file-IO concern).
        """
        o = self.env.current_raw_obs
        return {
            "task_language": o.get("language", self.env.get_task_language()) or "",
            "success": self.env.check_success(),
            # NUMERIC progress toward success (counters/sub-predicates the env's own
            # _check_success computes) so the agent has a feedback loop, not just a bool.
            "task_progress": self.task_progress(),
            "robocasa_terminated": self.env.terminated,
            "state": {
                "robot0_eef_pos": self.env.eef_pos.tolist(),
                "robot0_eef_quat": self.env.eef_quat.tolist(),
                "robot0_gripper_qpos": self.env.gripper_qpos.tolist(),
                "robot0_base_pos": np.asarray(o["robot0_base_pos"]).tolist(),
                "robot0_base_quat": np.asarray(o["robot0_base_quat"]).tolist(),
                **self.env.get_motion_state("snapshot"),
            },
        }

    # ---- VLA execution ----
    def run_rldx_skill(
        self,
        base_clip,
        max_chunks,
        use_prompt,
        prompt,
        force_reset,
        n_action_steps,
        settle_patience,
        settle_eps,
    ):
        """Execute RLDX with the environment's live, full task language."""
        del use_prompt  # Accepted for compatibility with historical task recipes.
        configured_max_chunks = os.environ.get("RLDX_MAX_CHUNKS")
        if configured_max_chunks is not None:
            max_chunks = int(configured_max_chunks)
        configured_action_steps = os.environ.get("RLDX_ACTION_STEPS_PER_CHUNK")
        if configured_action_steps is not None:
            n_action_steps = int(configured_action_steps)
        configured_settle_patience = os.environ.get("RLDX_SETTLE_PATIENCE")
        if configured_settle_patience is not None:
            settle_patience = int(configured_settle_patience)
        for name, value in (
            ("max_chunks", max_chunks),
            ("n_action_steps", n_action_steps),
            ("settle_patience", settle_patience),
        ):
            if value < 1:
                return {"error": f"{name} must be positive; VLA was not executed"}
        task_lang = (
            self.env.current_raw_obs.get("language") or self.env.get_task_language()
        )
        if not task_lang:
            return {
                "error": "RoboCasa task language is unavailable; VLA was not executed",
                "effective_prompt": "",
                "prompt_overridden": False,
            }

        prompt_overridden = prompt != task_lang
        # Auto-reseed history if a non-VLA primitive ran since the last VLA call
        # (read _vla_desync BEFORE clearing it)
        fr = bool(force_reset) or self._vla_desync
        self._vla_desync = False
        result = self._rldx.run(
            task_lang,
            max_chunks,
            n_action_steps,
            base_clip=base_clip,
            settle_patience=settle_patience,
            settle_eps=settle_eps,
            force_reset=fr,
            recording=self._recording,
            record_frame=self.record_frame,
        )
        result["effective_prompt"] = task_lang
        result["effective_max_chunks"] = max_chunks
        result["effective_n_action_steps"] = n_action_steps
        result["effective_settle_patience"] = settle_patience
        result["prompt_overridden"] = prompt_overridden
        if prompt_overridden:
            result["requested_prompt"] = prompt
        return result

    # ---- reset ----
    @tool
    def reset(self) -> ToolResult:
        """Restart the episode (new layout / object placement sampled). Base calibration is invalidated on reset. DISABLED in no-reset / matched evaluation — the policy must solve the scene in one shot. Only available in EXPLORE mode when RLDX_ALLOW_RESET is enabled."""
        if not self._allow_reset:
            return ToolResult(
                data={
                    "error": (
                        "reset is DISABLED in this run (no-reset/matched evaluation). "
                        "Solve the scene in one shot; do not restart the episode."
                    )
                }
            )
        # EXPLORE MODE: restart the episode for a fresh attempt. New layout/
        # object placement sampled; base calibration is invalidated.
        self._vla_desync = True
        self.env.reset()
        self._fwd_offset = None
        self._rldx.reset_session()
        return ToolResult(
            data={"ok": True, "reset": True, "eef": self.env.eef_pos.tolist()}
        )

    # ---- VLA wrappers (public API for execute) ----
    @tool(exclude=("use_prompt",), requires_action_model=True)
    def rldx_skill(
        self,
        base_clip: float | None = None,
        max_chunks: int = 70,
        use_prompt=None,
        *,
        prompt: str,
        force_reset: bool = False,
        n_action_steps: int = 8,
        settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
        settle_eps: float = 0.012,
    ) -> ToolResult:
        """RLDX VLA closed-loop skill — FULL base motion allowed. The VLA drives both arm and mobile base. Use for full-body tasks where the base must reposition (e.g. navigating to a counter while reaching). Pass the complete live task_language verbatim; the runtime always uses that environment language for RLDX. Do NOT interrupt consecutive VLA calls with manual primitives — that breaks VLA frame history continuity (sets vla_desync=True).

        Args:
            prompt: Complete live task_language, copied verbatim
            base_clip: Base motion magnitude cap (default null = no clamp)
            max_chunks: Action-chunk budget (default 70)
            force_reset: Force VLA frame history reset (default False)
            n_action_steps: Actions per VLA chunk (default 8)
            settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
            settle_eps: Settle position tolerance, m (default 0.012)
        """
        data = self.run_rldx_skill(
            base_clip,
            max_chunks,
            use_prompt,
            prompt,
            force_reset,
            n_action_steps,
            settle_patience,
            settle_eps,
        )
        return ToolResult(data=data)

    @tool(exclude=("use_prompt",), requires_action_model=True)
    def rldx_arm(
        self,
        base_clip: float | None = 0.1,
        max_chunks: int = 70,
        use_prompt=None,
        *,
        prompt: str,
        force_reset: bool = False,
        n_action_steps: int = 8,
        settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
        settle_eps: float = 0.012,
    ) -> ToolResult:
        """RLDX VLA closed-loop skill — base CLAMPED to small motions (base_clip=0.1 default). The VLA drives the arm for precise micro-alignment (e.g. fine-tuning a grasp approach) but cannot drive the base away. Pass the complete live task_language verbatim; the runtime always uses that environment language for RLDX. Do NOT interrupt consecutive VLA calls with manual primitives.

        Args:
            prompt: Complete live task_language, copied verbatim
            base_clip: Base motion magnitude cap (default 0.1 = small)
            max_chunks: Action-chunk budget (default 70)
            force_reset: Force VLA frame history reset (default False)
            n_action_steps: Actions per VLA chunk (default 8)
            settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
            settle_eps: Settle position tolerance, m (default 0.012)
        """
        data = self.run_rldx_skill(
            base_clip,
            max_chunks,
            use_prompt,
            prompt,
            force_reset,
            n_action_steps,
            settle_patience,
            settle_eps,
        )
        return ToolResult(data=data)
