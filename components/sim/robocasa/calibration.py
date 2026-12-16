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


"""Measure the active PandaOmron mount and use its native composite controller."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


class BaseVelocityError(ValueError):
    """The requested velocity exceeds actuator limits in the reset frame."""


class PandaOmron:
    """Local calibration and physical-to-controller conversion for one reset scene."""

    def __init__(self, env):
        self.env = env
        self._support_surface_cache = None
        robot = env.robots[0]
        self.controller = robot.composite_controller
        self.parts = self.controller.part_controllers
        if not {"right", "right_gripper", "base", "torso"} <= self.parts.keys():
            raise ValueError("R1 requires the PandaOmron mobile controller")
        for key in ("right", "torso"):
            if self.parts[key].input_type != "delta":
                raise ValueError(f"{key} requires delta control")
        self.controller.update_state()
        self.frequency = float(env.control_freq)
        model = env.sim.model
        indices = [
            model.joint_name2id(joint) for joint in robot.gripper["right"].joints
        ]
        self.max_gap = float(
            np.sum(np.ptp(np.asarray(model.jnt_range)[indices], axis=1))
        )
        if self.frequency <= 0 or self.max_gap <= 0:
            raise ValueError("Expected positive control frequency and finger limits")

    def _normalized(self, name, physical):
        part = self.parts[name]
        low, high = np.asarray(part.output_min), np.asarray(part.output_max)
        value = np.clip(physical, low, high)
        return part.input_min + (value - low) / (high - low) * (
            np.asarray(part.input_max) - part.input_min
        )

    def _base_velocity(self, velocity):
        # The pinned controller rotates into the reset frame *before* applying
        # actuator limits. Invert that order for non-uniform velocity bounds.
        base = self.parts["base"]
        _, current = base.get_base_pose()

        def yaw(matrix):
            return np.arctan2(matrix[1, 0], matrix[0, 0])

        theta = yaw(current) - yaw(base.init_ori)
        rotation = Rotation.from_euler("z", -theta).as_matrix()
        low, high = np.asarray(base.actuator_min), np.asarray(base.actuator_max)
        local = rotation @ velocity
        if np.any(local < low) or np.any(local > high):
            raise BaseVelocityError("Base velocity exceeds actuator bounds")
        return rotation.T @ ((local - (high + low) / 2) / ((high - low) / 2))

    def action(self, *, grip, arm=None, velocity=None, lift=0.0):
        """Build one native step, using the controller's own part ordering."""
        values = {"right_gripper": [grip], "base_mode": 1 if arm is None else -1}
        if arm is not None:
            frame = self.parts["right"]
            delta = np.array(arm, dtype=float, copy=True)
            if frame.input_ref_frame == "base":
                delta[:3] = frame.origin_ori.T @ delta[:3]
                delta[3:] = frame.origin_ori.T @ delta[3:]
            elif frame.input_ref_frame != "world":
                raise ValueError("Unknown arm control frame")
            values["right"] = self._normalized("right", delta)
        else:
            values["base"] = self._base_velocity(
                np.zeros(3) if velocity is None else velocity
            )
            values["torso"] = self._normalized("torso", np.array([lift]))
        return self.controller.create_action_vector(values)

    @staticmethod
    def _id_name(model, kind: str, idx: int) -> str:
        fn = getattr(model, f"{kind}_id2name", None)
        if callable(fn):
            return str(fn(idx) or "")
        names = getattr(model, f"{kind}_names", None)
        if names is not None and 0 <= idx < len(names):
            return str(names[idx] or "")
        return ""

    def _support_surface(self) -> tuple[str, np.ndarray, str]:
        """Measure the task counter top or fall back to compiled floor collision geometry."""
        if self._support_surface_cache is not None:
            return self._support_surface_cache
        counter = getattr(self.env, "counter", None)
        if counter is not None and hasattr(counter, "get_ext_sites"):
            try:
                sites = counter.get_ext_sites(relative=False)
            except (KeyError, ValueError):
                # Fixtures without a main or bbox region have no measured top.
                sites = None
            try:
                top = np.asarray(sites[3], dtype=np.float64)
            except (IndexError, KeyError, TypeError, ValueError):
                top = None
            if top is not None and top.shape == (3,) and np.isfinite(top).all():
                source = str(getattr(counter, "name", "counter"))
                self._support_surface_cache = ("table", top.copy(), source)
                return self._support_surface_cache

        model, data = self.env.sim.model, self.env.sim.data
        floor_geoms = set()
        fixtures = getattr(self.env, "fixtures", {})
        if fixtures:
            from robocasa.models.fixtures.others import Floor

            for fixture in fixtures.values():
                if isinstance(fixture, Floor):
                    floor_geoms.update(fixture.contact_geoms)
        floor_bodies: set[int] = set()
        arena = getattr(getattr(self.env, "model", None), "mujoco_arena", None)
        for field in ("floor_body", "floor"):
            body = getattr(arena, field, None)
            name = body.get("name") if hasattr(body, "get") else None
            if name:
                try:
                    root = int(model.body_name2id(name))
                    floor_bodies.add(root)
                    for b in range(root + 1, int(model.nbody)):
                        if int(model.body_parentid[b]) in floor_bodies:
                            floor_bodies.add(b)
                except Exception:
                    pass

        named_floor_surfaces: list[tuple[np.ndarray, str]] = []
        plane_surfaces: list[tuple[np.ndarray, str]] = []
        for geom in range(int(model.ngeom)):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            geom_type = int(model.geom_type[geom])
            rotation = np.asarray(data.geom_xmat[geom], dtype=np.float64).reshape(3, 3)
            point = np.asarray(data.geom_xpos[geom], dtype=np.float64).copy()
            # MuJoCo box=6 and plane=0. A plane's size is not its thickness.
            if geom_type == 6:
                if np.max(np.abs(rotation[2])) < 1 - 1e-6:
                    continue
                point[2] += float(
                    np.abs(rotation[2])
                    @ np.asarray(model.geom_size[geom], dtype=np.float64)
                )
            elif geom_type == 0:
                if rotation[2, 2] < 1 - 1e-6:
                    continue
            else:
                continue

            body_id = int(model.geom_bodyid[geom])
            geom_name = self._id_name(model, "geom", geom)
            body_name = self._id_name(model, "body", body_id)
            source = geom_name or body_name or f"geom_{geom}"
            # Appliances also have collision parts named e.g. slotR_floor.
            # Only use fixture-owned floors, arena floor bodies or world ground.
            world_floor = body_id == 0 and (
                geom_name.lower() == "floor" or geom_name.lower().startswith("floor_")
            )
            if geom_name in floor_geoms or body_id in floor_bodies or world_floor:
                named_floor_surfaces.append((point, source))
            elif body_id == 0 and geom_type == 0:
                plane_surfaces.append((point, source))

        if named_floor_surfaces:
            surface, source = max(named_floor_surfaces, key=lambda item: item[0][2])
        elif plane_surfaces:
            surface, source = min(plane_surfaces, key=lambda item: item[0][2])
        else:
            raise ValueError(
                "R1 requires a calibrated RoboCasa counter or measured floor collision geometry"
            )
        self._support_surface_cache = ("floor", surface.copy(), source)
        return self._support_surface_cache

    def coordinate_calibration(self):
        """Measure the arm mount, native grip site, jaw axes and support surface."""
        model, data = self.env.sim.model, self.env.sim.data
        robot = self.env.robots[0]
        mount = model.site_name2id("mobilebase0_center")
        support = model.body_name2id("mobilebase0_support")
        if int(model.site_bodyid[mount]) != int(support):
            raise ValueError("Panda mounting centre is not on the lifting support")
        gripper = robot.gripper["right"]
        site = robot.eef_site_id["right"]
        hand = model.body_name2id(robot.robot_model.eef_name["right"])
        site_rotation = (
            np.asarray(data.site_xmat[site], dtype=np.float64).reshape(3, 3).copy()
        )
        jaw_axes = []
        for name in gripper.joints:
            joint = model.joint_name2id(name)
            joint_body = model.jnt_bodyid[joint]
            axis_world = np.asarray(
                data.body_xmat[joint_body], dtype=np.float64
            ).reshape(3, 3) @ np.asarray(model.jnt_axis[joint], dtype=np.float64)
            jaw_axes.append(site_rotation.T @ axis_world)
        mobile_base = model.body_name2id("mobilebase0_base")
        kind, surface, source = self._support_surface()
        return {
            "coordinate_calibration": {
                "tcp": "grip_site",
                "base_xyz": np.asarray(data.site_xpos[mount], dtype=np.float64).copy(),
                "base_rotation": np.asarray(data.body_xmat[support], dtype=np.float64)
                .reshape(3, 3)
                .copy(),
                f"{kind}_top_xyz": surface.copy(),
            },
            "support_surface_kind": kind,
            "support_surface_source": source,
            "mobile_base_xyz": np.asarray(
                data.body_xpos[mobile_base], dtype=np.float64
            ).copy(),
            "mobile_base_rotation": np.asarray(
                data.body_xmat[mobile_base], dtype=np.float64
            )
            .reshape(3, 3)
            .copy(),
            "lift_m": float(
                data.qpos[model.get_joint_qpos_addr("mobilebase0_joint_torso_height")]
            ),
            "site_xyz": np.asarray(data.site_xpos[site], dtype=np.float64).copy(),
            "site_rotation": site_rotation,
            "wrist_to_site_in_site": site_rotation.T
            @ (data.site_xpos[site] - data.body_xpos[hand]),
            "jaw_slide_axes_site": np.asarray(jaw_axes, dtype=np.float64),
        }
