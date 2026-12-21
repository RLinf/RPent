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

"""Read the actual grasp site, OSC limits and workspace of a LIBERO scene."""

from __future__ import annotations

import re
from collections.abc import Callable
from io import BytesIO
from typing import Any

import numpy as np

from rpent.components.env.mujoco import (
    body_subtree,
    depth_coefficients,
    jaw_slide_axes,
    support_point,
)


class ControlObservation:
    """Attach tool coordinates to the existing worker observation."""

    def __init__(self, env: Any, *, fast_size: int | None = None) -> None:
        self.env = env
        self._fast_size = fast_size
        self._seed = None
        self._coordinate_calibration = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def seed(self, seed: int) -> Any:
        """Remember the worker seed for LIBERO's legacy fixture samplers."""
        self._seed = int(seed)
        return self.env.seed(seed)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        """Invalidate calibration when the native scene resets."""
        self._coordinate_calibration = None
        # Saved states omit fixed bodies. robosuite seeds its Generator, but
        # LIBERO also samples cabinet and stove poses with np.random.uniform.
        if self._seed is None:
            obs = self.env.reset(*args, **kwargs)
        else:
            state = np.random.get_state()
            try:
                np.random.seed(self._seed)
                obs = self.env.reset(*args, **kwargs)
            finally:
                np.random.set_state(state)
        # Invisible sites such as the gripper marker must not occlude wrist
        # depth. Only the materialized scene belongs in a measurement.
        context = self.env.sim._render_context_offscreen
        if self._fast_size is not None:
            import mujoco

            # Use the existing framebuffer. Preserve the native RGB sampling
            # in high quality. Both modes read depth in a separate pass.
            quality = context.model.vis.quality
            quality.offsamples = 0
            quality.shadowsize = 512
            context.update_offscreen_size(self._fast_size, self._fast_size)
            context.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        context.vopt.sitegroup[:] = 0
        context.vopt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        return obs

    def render(
        self, *, camera_name: str, width: int, height: int, depth: bool
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Render bottom-up RGB and optional metric depth in the worker's context."""
        sim = self.env.sim
        rgb = sim.render(width=width, height=height, camera_name=camera_name)
        if not depth:
            return rgb
        # The color buffer can blend foreground and background depths at edges.
        context = sim._render_context_offscreen
        context.render(
            width, height, sim.model.camera_name2id(camera_name), segmentation=True
        )
        import mujoco

        # Reading ordinary Z discards low bits before inversion. That can
        # change even a rounded object height reported by segment.
        old = context.con.readDepthMap
        context.con.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
        try:
            _, depth_map = context.read_pixels(width, height, depth=True)
        finally:
            context.con.readDepthMap = old

        extent = context.model.stat.extent
        clip = context.model.vis.map
        scale, offset = depth_coefficients(clip.znear * extent, clip.zfar * extent)
        # Reversed Z stores background as zero. Its rounded metric depth
        # can fall inside the far plane, so exclude it before back-projection.
        depth_m = scale / (depth_map.astype(np.float64) + offset)
        depth_m[depth_map <= 0] = np.nan
        return rgb, depth_m.astype(np.float32)

    def step(self, action: np.ndarray) -> tuple:
        """Return measured state in the same transaction as the action."""
        obs, reward, done, info = self.env.step(action)
        state = self._control_state()
        state["finger_gap_m"] = float(np.abs(obs["robot0_gripper_qpos"]).sum())
        return {"control_state": state}, reward, done, info

    @staticmethod
    def _support_surface(native: Any) -> tuple[str, np.ndarray]:
        """Measure the arena's table or floor from compiled collision geometry."""
        model, data = native.sim.model, native.sim.data
        try:
            arena = native.model.mujoco_arena
        except AttributeError as exc:
            raise ValueError(
                "Grasp calibration requires the compiled LIBERO arena model"
            ) from exc
        for field in (
            "table_body",
            "living_room_table_body",
            "coffee_table_body",
            "floor_body",
        ):
            body = getattr(arena, field, None)
            if body is not None:
                break
        else:
            raise ValueError(
                "Grasp calibration requires a supported LIBERO support body"
            )
        kind = "floor" if field == "floor_body" else "table"
        root = model.body_name2id(body.get("name"))
        descendants = body_subtree(model, root)
        surfaces = []
        for geom in range(model.ngeom):
            if int(model.geom_bodyid[geom]) in descendants:
                point = support_point(model, data, geom, allow_plane=kind == "floor")
                if point is not None:
                    surfaces.append(point)
        if not surfaces:
            raise ValueError(
                "Grasp calibration requires measured LIBERO support collision boxes or an upward floor plane"
            )
        return kind, max(surfaces, key=lambda point: point[2])

    def _calibration(self, native: Any, robot: Any) -> dict:
        """Read the installed base and support surface from compiled geometry."""
        sim = native.sim
        if self._coordinate_calibration is None:
            base = sim.model.body_name2id(robot.robot_model.root_body)
            kind, surface = self._support_surface(native)
            self._coordinate_calibration = {
                "base_xyz": sim.data.body_xpos[base].copy(),
                "base_rotation": sim.data.body_xmat[base].reshape(3, 3).copy(),
                "tcp": "grip_site",
                f"{kind}_top_xyz": np.asarray(surface, dtype=float).copy(),
            }
        return self._coordinate_calibration

    def _control_state(self) -> dict:
        """Read MuJoCo's site frame and the active OSC controller configuration."""
        native = self.env.env
        model, data = native.sim.model, native.sim.data
        robot = native.robots[0]
        # LIBERO-plus uses robosuite 1.4's single arm and world-frame OSC.
        if hasattr(robot, "part_controllers"):
            arm = robot.arms[0]
            controller = robot.part_controllers[arm]
            delta = controller.input_type == "delta"
            site, wrist = robot.eef_site_id[arm], robot.robot_model.eef_name[arm]
            gripper = robot.gripper[arm]
            origin = (
                np.eye(3)
                if controller.input_ref_frame == "world"
                else np.asarray(controller.origin_ori)
            )
        else:
            controller = robot.controller
            delta = controller.use_delta
            site, wrist = robot.eef_site_id, robot.robot_model.eef_name
            gripper = robot.gripper
            origin = np.eye(3)
        if controller.name != "OSC_POSE" or not delta:
            raise ValueError(
                "Grasp control requires the native delta OSC_POSE controller"
            )
        body = model.body_name2id(wrist)
        site_rotation = data.site_xmat[site].reshape(3, 3).copy()
        if origin.shape != (3, 3):
            raise ValueError("native OSC origin rotation is unavailable")
        gripper_indices = [model.joint_name2id(joint) for joint in gripper.joints]
        max_finger_gap_m = float(
            np.sum(np.ptp(np.asarray(model.jnt_range)[gripper_indices], axis=1))
        )
        return {
            "coordinate_calibration": self._calibration(native, robot),
            "jaw_slide_axes_site": jaw_slide_axes(native.sim, gripper, site_rotation),
            "max_finger_gap_m": max_finger_gap_m,
            "xyz": data.site_xpos[site].copy(),
            "rotation": site_rotation,
            "wrist_to_site_in_site": site_rotation.T
            @ (data.site_xpos[site] - data.body_xpos[body]),
            "control_to_world_rotation": origin.copy(),
            "input_min": np.asarray(controller.input_min).copy(),
            "input_max": np.asarray(controller.input_max).copy(),
            "output_min": np.asarray(controller.output_min).copy(),
            "output_max": np.asarray(controller.output_max).copy(),
        }


def _create_fast_env(factory: Callable[[], Any], size: int) -> Any:
    """Limit texture resolution during construction in the private RLinf worker."""
    import mujoco
    from PIL import Image

    # Retain the staticmethod descriptor so even a failed build restores it exactly.
    compile_model = vars(mujoco.MjModel)["from_xml_string"]

    def compile_fast(xml: str, assets=None):
        files = dict(assets or {})

        def resize(match: re.Match[str]) -> str:
            path = match[1]
            try:
                with Image.open(path) as image:
                    scale = size / max(image.size)
                    if scale >= 1:
                        return match[0]
                    shape = tuple(max(1, round(n * scale)) for n in image.size)
                    buffer = BytesIO()
                    image.resize(shape, Image.Resampling.LANCZOS).save(
                        buffer, image.format
                    )
            except OSError:
                return match[0]
            # MuJoCo's in-memory file system keys by basename across directories.
            key = f"rpent_{len(files)}.{path.rsplit('.', 1)[-1]}"
            files[key] = buffer.getvalue()
            return f'file="{key}"'

        xml = re.sub(r'file="([^"]+\.(?:png|jpe?g))"', resize, xml, flags=re.I)
        return compile_model(xml, files)

    # robosuite compiles the model before exposing its XML processor API.
    mujoco.MjModel.from_xml_string = staticmethod(compile_fast)
    try:
        return factory()
    finally:
        mujoco.MjModel.from_xml_string = compile_model


def wrap_factory(
    factory: Callable[[], Any], fast_size: int | None
) -> Callable[[], ControlObservation]:
    """Wrap one existing RLinf factory. Only the worker imports the simulator."""

    def create() -> ControlObservation:
        native = (
            factory() if fast_size is None else _create_fast_env(factory, fast_size)
        )
        return ControlObservation(native, fast_size=fast_size)

    return create
