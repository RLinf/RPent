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


"""ManiSkill task creation, seeded resets and updates to native camera definitions."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# Planner instructions for the scored ManiSkill tasks.
TASK_DESCRIPTIONS = {
    "DrawSVG-v1": "Trace the given SVG outline on the canvas with a red line.",
    "DrawTriangle-v1": "Trace the triangular outline on the canvas with a red line.",
    "FMBAssembly1Easy-v1": "Fit the green bridge piece onto the red assembly board.",
    "LiftPegUpright-v1": "Stand the peg upright on the table.",
    "PegInsertionSide-v1": "Insert the orange end of the peg into the hole in the box.",
    "PickCube-v1": "Pick up the red cube and hold it at the green target sphere.",
    "PickCubeSO100-v1": "Pick up the red cube and hold it at the green target sphere.",
    "PickCubeWidowXAI-v1": "Pick up the red cube and hold it at the green target sphere.",
    "PickSingleYCB-v1": "Pick up the object and hold it at the green target sphere.",
    "PlaceSphere-v1": "Leave the sphere resting in the center of the shallow bin.",
    "PlugCharger-v1": "Plug the charger into the socket.",
    "PokeCube-v1": "Use the peg to push the red cube into the target region.",
    "PullCube-v1": "Pull the cube into the target region.",
    "PullCubeTool-v1": "Use the L-shaped tool to pull the distant cube within reach.",
    "PushCube-v1": "Push the cube across the table into the target region.",
    "PushT-v1": "Push the T-shaped block until it overlaps the matching target.",
    "RollBall-v1": "Roll the ball into the target region at the far end of the table.",
    "SO100GraspCube-v1": "Hold the cube off the table with the arm in its rest pose.",
    "StackCube-v1": "Stack the red cube on the green cube and leave it balanced there.",
    "StackPyramid-v1": "Build a pyramid with the red and green cubes side by side and the blue cube on top.",
    "TwoRobotPickCube-v1": "Use the two arms to bring the red cube to the green target sphere.",
    "TwoRobotStackCube-v1": "Stack the blue cube on the green cube in the target region and release both cubes.",
}


def transform(pose):
    """ManiSkill CPU poses have a leading environment dimension."""
    return np.asarray(pose.to_transformation_matrix(), dtype=float).reshape(4, 4)


def unbatch(value):
    from mani_skill.utils import common

    return common.unbatch(common.to_numpy(value))


def _panda_hand_wristcam_pose():
    """Return exact panda_v3.urdf camera_link pose expressed in panda_hand."""
    import sapien

    realsense_rot = Rotation.from_euler("xyz", [0.0, -np.pi / 2, np.pi]).as_quat()
    # scipy returns xyzw; sapien.Pose expects wxyz
    realsense_q = [
        realsense_rot[3],
        realsense_rot[0],
        realsense_rot[1],
        realsense_rot[2],
    ]
    return sapien.Pose(p=[0.035, 0.0, 0.036], q=realsense_q) * sapien.Pose(
        p=[0.0, 0.02, 0.0115], q=[1.0, 0.0, 0.0, 0.0]
    )


def _synthetic_wrist_camera_mount(sub_agent):
    """Find ``(mount_link, local_sapien_pose)`` for an agent without a built-in wrist cam."""
    import sapien
    from mani_skill.utils import sapien_utils

    links = sub_agent.robot.links_map
    if "camera_link" in links:
        return links["camera_link"], sapien.Pose(
            p=[0.0, 0.0, 0.0], q=[1.0, 0.0, 0.0, 0.0]
        )
    if "panda_hand" in links:
        return links["panda_hand"], _panda_hand_wristcam_pose()

    # Generic gripper robot (e.g. SO-100, WidowXAI): mount on the gripper base link
    # looking cleanly along the jaw approach direction toward the fingertips.
    mount_link = (
        links.get("Fixed_Jaw")
        or getattr(sub_agent, "ee_link", None)
        or getattr(getattr(sub_agent, "finger1_link", None), "joint", None)
    )
    if mount_link is not None and not hasattr(mount_link, "pose"):
        mount_link = getattr(mount_link, "parent_link", None)
    if mount_link is None:
        mount_link = (
            getattr(sub_agent, "finger1_link", None) or sub_agent.robot.links[-1]
        )

    inv_mount = np.linalg.inv(transform(mount_link.pose))
    f1_link = getattr(sub_agent, "finger1_tip", None) or getattr(
        sub_agent, "finger1_link", None
    )
    f2_link = getattr(sub_agent, "finger2_tip", None) or getattr(
        sub_agent, "finger2_link", None
    )
    tcp_pose = getattr(sub_agent, "tcp_pose", None)
    if tcp_pose is not None:
        tcp_local = (inv_mount @ transform(tcp_pose))[:3, 3]
    elif f1_link is not None and f2_link is not None:
        p1 = (inv_mount @ transform(f1_link.pose))[:3, 3]
        p2 = (inv_mount @ transform(f2_link.pose))[:3, 3]
        tcp_local = 0.5 * (p1 + p2)
    else:
        tcp_local = np.array([0.0, 0.0, 0.08], dtype=float)

    approach_norm = float(np.linalg.norm(tcp_local))
    approach = (
        tcp_local / approach_norm if approach_norm > 1e-4 else np.array([0.0, 0.0, 1.0])
    )
    if f1_link is not None and f2_link is not None:
        p1 = (inv_mount @ transform(f1_link.pose))[:3, 3]
        p2 = (inv_mount @ transform(f2_link.pose))[:3, 3]
        closing = p1 - p2
        closing = closing - approach * float(closing @ approach)
        closing_norm = float(np.linalg.norm(closing))
        closing = (
            closing / closing_norm if closing_norm > 1e-4 else np.array([1.0, 0.0, 0.0])
        )
    else:
        ref = (
            np.array([1.0, 0.0, 0.0])
            if abs(approach[0]) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        closing = ref - approach * float(ref @ approach)
        closing /= float(np.linalg.norm(closing))
    up = np.cross(closing, approach)
    up_norm = float(np.linalg.norm(up))
    up = up / up_norm if up_norm > 1e-4 else np.array([0.0, 0.0, 1.0])
    eye = tcp_local - 0.08 * approach + 0.045 * up
    target = tcp_local + 0.03 * approach
    pose = sapien_utils.look_at(eye=eye, target=target, up=up)
    if hasattr(pose, "sp"):
        pose = pose.sp
    if hasattr(pose, "raw_pose"):
        raw = np.asarray(pose.raw_pose, dtype=float).reshape(-1)
        pose = sapien.Pose(p=raw[:3], q=raw[3:7])
    return mount_link, pose


_DYNAMIC_ASSET_TASKS = frozenset({"PickSingleYCB-v1", "DrawSVG-v1", "DrawTriangle-v1"})


def _resolve_render_quality(render_quality: str | None) -> str:
    value = (
        (render_quality or os.environ.get("RPENT_RENDER_QUALITY") or "fast")
        .strip()
        .lower()
    )
    if value not in ("high", "fast"):
        raise ValueError(
            f"Invalid ManiSkill render_quality={value!r}; expected 'high' or 'fast'"
        )
    return value


def _attach_missing_wrist_cameras(
    native, size: int = 1024, *, shader_pack: str = "default"
) -> None:
    """Attach wrist RGB-D cameras for single-arm and dual-arm gripper agents."""
    from mani_skill.sensors.camera import Camera, CameraConfig

    agent = getattr(native, "agent", None)
    if agent is None:
        return
    targets: list[tuple[str, Any]] = []
    group = getattr(agent, "agents_dict", None)
    if group is not None:
        for side in ("left", "right"):
            sub = getattr(native, f"{side}_agent", None)
            if sub is not None and bool(getattr(sub, "gripper_joint_names", ())):
                targets.append((f"{side}_hand_camera", sub))
    elif bool(getattr(agent, "gripper_joint_names", ())):
        targets.append(("hand_camera", agent))

    for uid, sub_agent in targets:
        if uid in native._sensors:
            continue
        mount_link, local_pose = _synthetic_wrist_camera_mount(sub_agent)
        cfg = CameraConfig(
            uid=uid,
            pose=local_pose,
            width=size,
            height=size,
            fov=float(np.pi / 2),
            near=0.01,
            far=100.0,
            mount=mount_link,
            shader_pack=shader_pack,
        )
        native._sensor_configs[uid] = cfg
        native._agent_sensor_configs[uid] = cfg
        cam = Camera(cfg, native.scene, articulation=sub_agent.robot)
        native._sensors[uid] = cam
        native.scene.sensors[uid] = cam


def _unhide_goal_site(native) -> bool:
    """Make hidden floating green goal spheres visible in RGB and depth."""
    site = getattr(native, "goal_site", None)
    hidden = getattr(native, "_hidden_objects", None)
    if site is None or not hidden or site not in hidden:
        return False
    hidden[:] = [obj for obj in hidden if obj is not site]
    show = getattr(site, "show_visual", None)
    if callable(show):
        show()
    return True


def _configure_sapien_color_format(render_quality: str) -> None:
    """Explicitly set SAPIEN Color texture format (8-bit unorm in fast, float32 in high)."""
    import sapien

    fmt = "r8g8b8a8unorm" if render_quality == "fast" else "r32g32b32a32sfloat"
    sapien.render.set_picture_format("Color", fmt)
    sapien.render.set_picture_format("ColorRaw", fmt)


class ManiSkillScene:
    """Own a single seeded native RGB-D episode with deferred camera rendering."""

    def __init__(
        self,
        task_name: str,
        seed: int,
        max_episode_steps: int = 10000,
        *,
        render_quality: str | None = None,
    ):
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401 - register native tasks
        from mani_skill.utils.registration import REGISTERED_ENVS

        self.env_id = "PickCube-v1" if task_name == "pick_cube" else task_name
        if self.env_id not in TASK_DESCRIPTIONS:
            raise ValueError(f"Unsupported ManiSkill task: {self.env_id}")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        self.max_episode_steps = int(max_episode_steps)
        self.render_quality = _resolve_render_quality(render_quality)
        self.image_size = 512 if self.render_quality == "fast" else 1024
        self._shader_pack = (
            os.environ.get("RPENT_MANISKILL_SHADER", "default").strip() or "default"
            if self.render_quality == "fast"
            else "default"
        )
        _configure_sapien_color_format(self.render_quality)

        modes = REGISTERED_ENVS[self.env_id].cls.SUPPORTED_OBS_MODES
        obs_mode = (
            "rgbd" if "any_textures" in modes or "rgbd" in modes else "rgb+segmentation"
        )
        # SAPIEN uses the device assigned to this process. Transfer images to the CPU.
        self.scene = gym.make(
            self.env_id,
            obs_mode=obs_mode,
            sim_backend="physx_cpu",
            render_backend="sapien_cpu",
            max_episode_steps=self.max_episode_steps,
            enable_shadow=(self.render_quality == "high"),
            human_render_camera_configs={"width": 16, "height": 16},
            sensor_configs={"shader_pack": self._shader_pack},
        )
        try:
            native = self.scene.unwrapped
            configs = {}
            for name, camera in native._sensor_configs.items():
                scale = self.image_size / max(camera.width, camera.height)
                configs[name] = {
                    "width": round(camera.width * scale),
                    "height": round(camera.height * scale),
                    "shader_pack": self._shader_pack,
                }
                if camera.intrinsic is not None:
                    configs[name]["intrinsic"] = (
                        np.diag([scale, scale, 1]) @ camera.intrinsic
                    )
            native._custom_sensor_configs = configs
            self.reset_episode(
                seed=int(seed),
                max_episode_steps=self.max_episode_steps,
                reconfigure=True,
            )
            self.task_language = TASK_DESCRIPTIONS[self.env_id]
        except BaseException:
            self.scene.close()
            raise

    @property
    def is_static_asset_task(self) -> bool:
        return self.env_id not in _DYNAMIC_ASSET_TASKS

    def reset_episode(
        self,
        *,
        seed: int,
        max_episode_steps: int | None = None,
        reconfigure: bool = False,
    ) -> None:
        """Reset this scene to ``seed``; skip full SAPIEN reconfigure on static-asset tasks."""
        if max_episode_steps is not None:
            limit = int(max_episode_steps)
            if limit < 1:
                raise ValueError("max_episode_steps must be positive")
            self.max_episode_steps = limit
            if hasattr(self.scene, "_max_episode_steps"):
                self.scene._max_episode_steps = limit
        native = self.scene.unwrapped
        # Defer full camera rendering during reset: unhide goal_site first, then
        # let ManiSkillPrimitives inspect sensor declarations without double rendering.
        mode = native.obs_mode
        try:
            native._obs_mode = "state_dict"
            options = {"reconfigure": True} if reconfigure else {"reconfigure": False}
            _obs, self.info = self.scene.reset(seed=int(seed), options=options)
            if reconfigure:
                _attach_missing_wrist_cameras(
                    native, size=self.image_size, shader_pack=self._shader_pack
                )
            _unhide_goal_site(native)
        finally:
            native._obs_mode = mode
        # Populate lightweight sensor metadata without forcing a full multi-camera GPU render.
        sensors = getattr(native, "_sensors", {}) or {}
        sensor_names = tuple(sensors.keys())
        self.obs = {
            "sensor_data": {name: {"rgb": None} for name in sensor_names},
            "sensor_param": {
                name: {"intrinsic_cv": None, "extrinsic_cv": None}
                for name in sensor_names
            },
        }
        self.last_info = {"init_state_id": int(seed)}

    def get_task_language(self) -> str:
        return self.task_language

    def close(self) -> None:
        self.scene.close()
