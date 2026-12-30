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

"""MT1 reset by task index for R1.

The Gym facade samples on reset and enforces its own horizon. R1 selects an
exact MT1 state and controls the native Sawyer for the requested step budget.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np

from components.sim.metaworld.camera import camera_meta, camera_pose
from components.sim.metaworld.config import MAX_EPISODE_STEPS as NATIVE_HORIZON
from components.tools.rollout.toolkit import resolve_render_quality
from rpent.components.env.mujoco import depth_coefficients, support_point
from rpent.components.env.scene import check_step_limit

# Preserve the recorded R1 instructions, including the ten tasks that use
# different planner-facing wording in the ordinary MetaWorld CLI.
TASK_DESCRIPTIONS = {
    "assembly-v3": "Pick up a nut and place it onto a peg",
    "basketball-v3": "Dunk the basketball into the basket",
    "bin-picking-v3": "Grasp the puck from one bin and place it into another bin",
    "box-close-v3": "Grasp the cover and close the box with it",
    "button-press-topdown-v3": "Press a button from the top",
    "button-press-topdown-wall-v3": "Bypass a wall and press a button from the top",
    "button-press-v3": "Press a button",
    "button-press-wall-v3": "Bypass a wall and press a button",
    "coffee-button-v3": "Push a button on the coffee machine",
    "coffee-pull-v3": "Pull a mug from a coffee machine",
    "coffee-push-v3": "Push a mug under a coffee machine",
    "dial-turn-v3": "Rotate a dial 180 degrees",
    "disassemble-v3": "Pick a nut out of a peg",
    "door-close-v3": "Close a door with a revolving joint",
    "door-lock-v3": "Lock the door by rotating the lock clockwise",
    "door-open-v3": "Open a door with a revolving joint",
    "door-unlock-v3": "Unlock the door by rotating the lock counter-clockwise",
    "hand-insert-v3": "Insert the gripper into a hole",
    "drawer-close-v3": "Push and close a drawer",
    "drawer-open-v3": "Open a drawer",
    "faucet-open-v3": "Rotate the faucet counter-clockwise",
    "faucet-close-v3": "Rotate the faucet clockwise",
    "hammer-v3": "Hammer a screw on the wall",
    "handle-press-side-v3": "Press a handle down sideways",
    "handle-press-v3": "Press a handle down",
    "handle-pull-side-v3": "Pull a handle up sideways",
    "handle-pull-v3": "Pull a handle up",
    "lever-pull-v3": "Pull a lever down 90 degrees",
    "peg-insert-side-v3": "Insert a peg sideways",
    "pick-place-wall-v3": "Pick a puck, bypass a wall and place the puck",
    "pick-out-of-hole-v3": "Pick up a puck from a hole",
    "reach-v3": "Reach a goal position",
    "push-back-v3": "Push the puck to a goal",
    "push-v3": "Push the puck to a goal",
    "pick-place-v3": "Pick and place a puck to a goal",
    "plate-slide-v3": "Slide a plate into a cabinet",
    "plate-slide-side-v3": "Slide a plate into a cabinet sideways",
    "plate-slide-back-v3": "Get a plate from the cabinet",
    "plate-slide-back-side-v3": "Get a plate from the cabinet sideways",
    "peg-unplug-side-v3": "Unplug a peg sideways",
    "soccer-v3": "Kick a soccer into the goal",
    "stick-push-v3": "Grasp a stick and push a box using the stick",
    "stick-pull-v3": "Grasp a stick and pull a box with the stick",
    "push-wall-v3": "Bypass a wall and push a puck to a goal",
    "reach-wall-v3": "Bypass a wall and reach a goal",
    "shelf-place-v3": "Pick and place a puck onto a shelf",
    "sweep-into-v3": "Sweep a puck into a hole",
    "sweep-v3": "Sweep a puck off the table",
    "window-open-v3": "Push and open a window",
    "window-close-v3": "Push and close a window",
}

CAMERAS = ("corner2", "gripperPOV")
SIZE = 1024
FAST_SIZE = 512
SERVO_GAIN = 0.15
TCP_TOLERANCE_M = 0.004
MAX_MOTION_STEPS = 100
STALL_STEPS = 15
STALL_PROGRESS_M = 0.002
MAX_GRIPPER_STEPS = 50
OPENING_TOLERANCE = 0.05
GRIPPER_SETTLE_STEPS = 3
GRIPPER_SETTLE_OPENING = 0.01
# Measured with an unloaded Sawyer gripper after 50 native steps at each end.
CLOSED_GAP_M = 0.029667591142120822
OPEN_GAP_M = 0.10034364850608656
# Constant offset between site centres (leftEndEffector/rightEndEffector) and inner rubber pad faces.
_SITE_TO_INNER_PAD_OFFSET_M = 0.01205


@lru_cache(maxsize=128)
def _cached_mt1(task_name: str, mt1_seed: int):
    import metaworld

    return metaworld.MT1(task_name, seed=mt1_seed)


def check_trial(
    task_name: str, index: int, max_episode_steps: int, mt1_seed: int
) -> None:
    """Reject invalid requests before replacing a warm scene."""
    if not isinstance(task_name, str) or task_name not in TASK_DESCRIPTIONS:
        raise ValueError(f"Unknown MetaWorld task: {task_name!r}")
    if type(index) is not int or not 0 <= index < 50:
        raise ValueError("MetaWorld task index must be in [0, 49]")
    if type(mt1_seed) is not int or not 0 <= mt1_seed < 2**32:
        raise ValueError("mt1_seed must be an unsigned 32-bit integer")
    check_step_limit(max_episode_steps)


class IndexedScene:
    """Own the native Sawyer physics and allocate its RGB-D renderer on first view."""

    def __init__(
        self,
        task_name,
        index,
        max_episode_steps=10000,
        *,
        render_quality: str | None = None,
        mt1_seed: int = 0,
    ):
        self.task_name = task_name
        self.render_quality = resolve_render_quality(render_quality)
        self.image_size = FAST_SIZE if self.render_quality == "fast" else SIZE
        self.env = None
        self.renderer = None
        self._vopt = None
        self._rgb_buf = None
        self._depth_buf = None
        try:
            self.reset_episode(index, max_episode_steps, mt1_seed=mt1_seed)
        except BaseException:
            if self.env is not None:
                self.close()
            raise

    def _start(self, limit: int) -> None:
        import mujoco

        self.max_episode_steps = limit
        self.env.max_path_length = limit
        self.model, self.data = self.env.model, self.env.data
        self._configure_model()
        mujoco.mj_forward(self.model, self.data)
        self.grip_command = -1.0
        self.success = False
        self.task_language = TASK_DESCRIPTIONS[self.task_name]

    def get_task_language(self) -> str:
        return self.task_language

    def _configure_model(self) -> None:
        self.model.cam("corner2").pos[:] = [0.75, 0.075, 0.7]
        self.model.vis.map.znear = 0.01
        self.model.vis.global_.offwidth = self.image_size
        self.model.vis.global_.offheight = self.image_size
        # Keep the task goal marker in site group 0 while moving helper/sensor
        # sites (e.g. fingertip/base markers) to a disabled group.
        for site_id in range(self.model.nsite):
            if self.model.site(site_id).name != "goal":
                self.model.site_group[site_id] = 5
        # Multisample depth resolves to a subpixel sample rather than the pixel
        # center advertised by camera_meta. Disable MSAA in all quality modes.
        self.model.vis.quality.offsamples = 0
        if self.render_quality == "fast":
            self.model.vis.quality.shadowsize = 512

    def reset_episode(
        self, index: int, max_episode_steps: int = 10000, *, mt1_seed: int = 0
    ) -> None:
        """Reset this same-task scene to a new task index while reusing its EGL Renderer."""
        check_trial(self.task_name, index, max_episode_steps, mt1_seed)
        benchmark = _cached_mt1(self.task_name, mt1_seed)
        if self.env is None:
            self.env = benchmark.train_classes[self.task_name]()
        else:
            self.env.max_path_length = NATIVE_HORIZON
        self.env.set_task(benchmark.train_tasks[index])
        self.env.seed(index)
        self.env.reset(seed=index)
        if self.env.curr_path_length != 0 or self.env.max_path_length != NATIVE_HORIZON:
            raise RuntimeError("Unexpected MetaWorld native step budget")
        self._start(max_episode_steps)

    def close(self) -> None:
        """Release the offscreen renderer and underlying MetaWorld environment."""
        try:
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None
        finally:
            env, self.env = self.env, None
            if env is not None:
                env.close()

    def calibration(self) -> dict[str, Any]:
        """Measure the robot base frame, table height, and gripper geometry."""
        m, d = self.model, self.data
        base = d.body("base").xpos
        table = d.body("tablelink")
        forward = table.xpos - base
        forward[2] = 0.0
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 0.0, 1.0])
        top = max(
            point[2]
            for i in np.flatnonzero(m.geom_bodyid == table.id)
            if (point := support_point(m, d, i, allow_plane=False)) is not None
        )
        hand = d.body("hand")
        hand_rotation = hand.xmat.reshape(3, 3)
        pads = self.pads()
        jaw_in_hand = hand_rotation.T @ (pads[0] - pads[1])
        approach_in_hand = hand_rotation.T @ (pads.mean(axis=0) - hand.xpos)
        return {
            "coordinate_calibration": {
                "base_xyz": base.tolist(),
                "base_rotation": np.column_stack(
                    (
                        forward,
                        np.cross(up, forward),
                        up,
                    )
                ).tolist(),
                "table_top_xyz": [*table.xpos[:2], top],
                "tcp": "finger_pad_midpoint",
            },
            "jaw_slide_axes_site": [jaw_in_hand.tolist()],
            "wrist_to_site_in_site": approach_in_hand.tolist(),
        }

    def pads(self) -> np.ndarray:
        """Return the ``(2, 3)`` world coordinates of the left and right gripper sites."""
        return np.stack(
            [self.data.site(n).xpos for n in ("leftEndEffector", "rightEndEffector")]
        )

    def _opening_raw(self):
        pads = self.pads()
        gap = float(np.linalg.norm(pads[0] - pads[1]))
        return float(np.clip((gap - CLOSED_GAP_M) / (OPEN_GAP_M - CLOSED_GAP_M), 0, 1))

    def _inner_pad_clearance_m(self, fallback_site_gap_m: float) -> float:
        try:
            lg = self.model.geom("leftpad_geom").id
            rg = self.model.geom("rightpad_geom").id
            center_dist = float(
                np.linalg.norm(self.data.geom_xpos[lg] - self.data.geom_xpos[rg])
            )
            half_thick = float(
                self.model.geom_size[lg][1] + self.model.geom_size[rg][1]
            )
            return max(0.0, center_dist - half_thick)
        except KeyError:
            return max(0.0, fallback_site_gap_m - _SITE_TO_INNER_PAD_OFFSET_M)

    def state(self) -> dict[str, Any]:
        """Return the current TCP pose, gripper clearance, step count, and terminal flags."""
        pads = self.pads()
        gap = float(np.linalg.norm(pads[0] - pads[1]))
        opening = float(
            np.clip((gap - CLOSED_GAP_M) / (OPEN_GAP_M - CLOSED_GAP_M), 0, 1)
        )
        steps = int(self.env.curr_path_length)
        return {
            "tcp_world": pads.mean(axis=0).tolist(),
            "hand_rotation": self.data.body("hand").xmat.reshape(3, 3).copy().tolist(),
            "opening": round(opening, 3),
            "finger_gap_m": round(gap, 5),
            "jaw_mm": round(self._inner_pad_clearance_m(gap) * 1000.0, 1),
            "env_steps": steps,
            "terminated": self.success,
            "truncated": steps >= self.max_episode_steps and not self.success,
        }

    def advance(
        self,
        delta: Any,
        check_cancelled: Callable[[], None] | None = None,
    ) -> bool:
        """Step the simulator by one normalized TCP delta, returning False if ended."""
        if check_cancelled is not None:
            check_cancelled()
        if self.success or self.env.curr_path_length >= self.max_episode_steps:
            return False
        delta_arr = np.asarray(delta, dtype=float)
        peak = float(np.max(np.abs(delta_arr)))
        if peak > 1.0:
            delta_arr = delta_arr / peak
        _, _, _, _, info = self.env.step(np.r_[delta_arr, self.grip_command])
        self.success |= bool(info["success"])
        return True

    def move_to(
        self,
        target: Any,
        check_cancelled: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Servo the gripper pad midpoint to a finite 3D world position."""
        target = np.asarray(target, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Expected a finite TCP position")
        errors: list[float] = []
        reason: str | None = None
        for steps in range(MAX_MOTION_STEPS + 1):
            delta = target - self.pads().mean(axis=0)
            error = float(np.linalg.norm(delta))
            errors.append(error)
            if error <= TCP_TOLERANCE_M:
                break
            if self.success or self.env.curr_path_length >= self.max_episode_steps:
                reason = "terminated" if self.success else "truncated"
                break
            if (
                len(errors) > STALL_STEPS
                and errors[-1 - STALL_STEPS] - error < STALL_PROGRESS_M
            ):
                reason = "stalled"
                break
            if steps >= MAX_MOTION_STEPS:
                reason = "max_steps"
                break
            if not self.advance(
                SERVO_GAIN * delta / self.env.action_scale, check_cancelled
            ):
                reason = "terminated" if self.success else "truncated"
                break
        error = float(np.linalg.norm(target - self.pads().mean(axis=0)))
        if error <= TCP_TOLERANCE_M:
            reason = None
        state = self.state()
        return {
            "status": "reached" if reason is None else "partial",
            **({} if reason is None else {"reason": reason}),
            "position_error_m": round(error, 4),
            **state,
        }

    def set_gripper(
        self,
        opening: float,
        check_cancelled: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Hold the TCP pose and drive the gripper opening in ``[0, 1]`` until settled."""
        if not 0 <= opening <= 1:
            raise ValueError("Expected opening in [0,1]")
        hold_tcp = self.pads().mean(axis=0)
        previous = self._opening_raw()
        still = 0
        reason: str | None = None
        for steps in range(MAX_GRIPPER_STEPS + 1):
            current = self._opening_raw()
            diff = float(opening - current)
            if steps > 0:
                still = (
                    still + 1 if abs(current - previous) < GRIPPER_SETTLE_OPENING else 0
                )
            previous = current
            if opening in (0, 1):
                self.grip_command = 1.0 - 2.0 * opening
            else:
                self.grip_command = (
                    0.0
                    if abs(diff) <= OPENING_TOLERANCE
                    else float(-np.clip(diff * 5.0, -1, 1))
                )
            if abs(diff) <= OPENING_TOLERANCE and (
                steps == 0 or still >= GRIPPER_SETTLE_STEPS
            ):
                if opening not in (0, 1):
                    self.grip_command = 0.0
                break
            if self.success or self.env.curr_path_length >= self.max_episode_steps:
                reason = "terminated" if self.success else "truncated"
                break
            if still >= GRIPPER_SETTLE_STEPS and diff < 0:
                reason = "blocked"
                break
            if steps >= MAX_GRIPPER_STEPS:
                reason = "max_steps"
                break
            if not self.advance(
                SERVO_GAIN
                * (hold_tcp - self.pads().mean(axis=0))
                / self.env.action_scale,
                check_cancelled,
            ):
                reason = "terminated" if self.success else "truncated"
                break
        current = self._opening_raw()
        diff = float(opening - current)
        state = self.state()
        return {
            "status": "reached" if reason is None else "partial",
            **({} if reason is None else {"reason": reason}),
            "opening_error": round(diff, 3),
            **state,
        }

    def frame(self, camera: str) -> dict[str, Any]:
        """Render RGB, metric depth, and camera calibration for a named MetaWorld view."""
        import mujoco

        if camera not in CAMERAS:
            raise ValueError("Unknown camera")
        size = self.image_size
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=size, width=size)
            self._vopt = mujoco.MjvOption()
            self._vopt.sitegroup[:] = 0
            self._vopt.sitegroup[0] = 1
            self._rgb_buf = np.empty((size, size, 3), dtype=np.uint8)
            self._depth_buf = np.empty((size, size), dtype=np.float32)
        renderer = self.renderer
        renderer.update_scene(self.data, camera=camera, scene_option=self._vopt)
        if self.render_quality == "fast":
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        rgb = renderer.render(out=self._rgb_buf).copy()
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render(out=self._depth_buf).copy()
        finally:
            renderer.disable_depth_rendering()
        meta = camera_meta(self.env, self.model.cam(camera).id, size)
        transform = camera_pose(meta)
        if camera == "corner2":
            rgb, depth = rgb[::-1, ::-1], depth[::-1, ::-1]
            transform[:3, :3] = transform[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
        near, far = meta["clip_range"]
        # Renderer returns metric depth, including a rounded value for empty pixels.
        scale, offset = depth_coefficients(near, far)
        cutoff = far * (1 - 1e-5)
        if offset > 0:
            cutoff = min(cutoff, np.float32(scale / offset))
        depth[(depth <= near * (1 + 1e-4)) | (depth >= cutoff)] = np.nan
        return {
            "rgb": np.ascontiguousarray(rgb),
            "depth_m": np.ascontiguousarray(depth, dtype=np.float32),
            "intrinsic_K": meta["intrinsics"],
            "extrinsic_cam2world": transform.tolist(),
        }
