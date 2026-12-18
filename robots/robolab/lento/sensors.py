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

"""Atomic measured RGB-D snapshots inside the official RoboLab worker.

Isaac imports stay inside construction, after the worker's AppLauncher.
Native base_link remains explicitly labeled alongside the calibrated public TCP.
"""

from typing import Any

import numpy as np

from .tcp_calibration import POSE_CONTRACT, tcp_from_native, validate_asset

SNAPSHOT_VERSION = "rpent.robolab.snapshot.v2"
CAMERAS = {"agentview": "over_shoulder_left_camera", "wrist": "wrist_cam"}
WIDTH, HEIGHT = 512, 288


def host_array(tensor: Any) -> np.ndarray:
    """Copy a device tensor into independent host storage."""
    return tensor.detach().cpu().numpy().copy()


def robot_state(robot: Any) -> dict:
    """Read the DROID arm, finger angle and measured grasp pose."""
    arm_names = [f"panda_joint{i}" for i in range(1, 8)]
    arm_ids = [robot.joint_names.index(name) for name in arm_names]
    body_id = robot.body_names.index("base_link")
    gripper_id = robot.joint_names.index("finger_joint")
    q = host_array(robot.data.joint_pos[0])
    position = host_array(robot.data.body_pos_w[0, body_id])
    quaternion = host_array(robot.data.body_quat_w[0, body_id])[[1, 2, 3, 0]]
    if not all(np.isfinite(value).all() for value in (q, position, quaternion)):
        raise ValueError("non-finite measured RoboLab robot state")
    tcp_position, tcp_quaternion = tcp_from_native(position, quaternion)
    return {
        "pose_contract": POSE_CONTRACT,
        "eef_position_world_m": tcp_position,
        "eef_quaternion_xyzw": tcp_quaternion,
        "gripper_qpos_m": [],  # Robotiq provides an angular joint, not a linear finger joint.
        "arm_joint_names": arm_names,
        "arm_joint_positions_rad": q[arm_ids],
        "native_eef": {
            "reference": "base_link",
            "position_world_m": position,
            "quaternion_xyzw": quaternion,
        },
        "gripper_joint_names": ["finger_joint"],
        "gripper_joint_positions_rad": q[[gripper_id]],
        "contact": {"available": False, "reason": "native pad readings unavailable"},
    }


class RoboLabSensors:
    """Capture synchronized native cameras and joint telemetry."""

    @staticmethod
    def configure(cfg: Any) -> None:
        """Configure native rendering before environment creation; no resizing."""
        for name in CAMERAS.values():
            camera = getattr(cfg.scene, name)
            camera.width, camera.height = WIDTH, HEIGHT
            camera.data_types = list(dict.fromkeys([*camera.data_types, "depth"]))
            # Camera's USD-based pose cache is not used as current extrinsics.

    def __init__(self, env: Any) -> None:
        import usdrt
        from isaacsim.core.utils.stage import get_current_stage

        if env.num_envs != 1:
            raise ValueError("RoboLab snapshots require one environment per worker")
        self.env = env
        self.robot = env.scene["robot"]
        validate_asset(self.robot.cfg.spawn.usd_path)
        self.stage = get_current_stage(fabric=True)
        self.hierarchy = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
            self.stage.GetFabricId(), self.stage.GetStageIdAsStageId()
        )
        self.paths = {
            alias: usdrt.Sdf.Path(
                env.scene[name].cfg.prim_path.replace("env_.*", "env_0")
            )
            for alias, name in CAMERAS.items()
        }
        if any(
            not self.stage.GetPrimAtPath(path).IsValid() for path in self.paths.values()
        ):
            raise ValueError("RoboLab camera path missing in the live scene")
        self.sequence = 0

    def capture(self, *, context: dict[str, Any]) -> dict:
        """Flush rendering and read live Fabric poses without advancing physics."""
        from scipy.spatial.transform import Rotation

        episode_id = context["episode_id"]
        if episode_id is None:
            raise RuntimeError("reset RoboLab before requesting a snapshot")
        control_steps = context["control_steps"]
        env = self.env
        before = (float(env.sim.current_time), int(env.common_step_counter))
        joints = host_array(self.robot.data.joint_pos[0])
        # Render/flush only. Never env.step, sim.step, or a hold action.
        for _ in range(2):
            env.sim.render()
        self.hierarchy.update_world_xforms()
        frames = []
        for alias, native in CAMERAS.items():
            camera = env.scene[native]
            camera.update(0.0, force_recompute=True)
            data = camera.data
            rgb = host_array(data.output["rgb"][0])[..., :3]
            depth = host_array(data.output["depth"][0]).squeeze(-1)
            if rgb.shape != (HEIGHT, WIDTH, 3) or depth.shape != (HEIGHT, WIDTH):
                raise ValueError("RoboLab native RGB-D resolution mismatch")
            depth[~np.isfinite(depth) | (depth <= 0)] = 0
            k = host_array(data.intrinsic_matrices[0])
            transform = self.hierarchy.get_world_xform(self.paths[alias])
            quaternion = transform.RemoveScaleShear().ExtractRotationQuat()
            pose = np.eye(4)
            pose[:3, 3] = np.asarray(transform.ExtractTranslation())
            pose[:3, :3] = Rotation.from_quat(
                [*quaternion.GetImaginary(), quaternion.GetReal()]
            ).as_matrix() @ np.diag([1.0, -1.0, -1.0])
            if not np.isfinite(k).all() or not np.isfinite(pose).all():
                raise ValueError("non-finite RoboLab camera calibration")
            frames.append(
                {
                    "camera": alias,
                    "native_camera": native,
                    "depth_encoding": "metric_top_down",
                    "rgb_top_down": rgb,
                    "depth_meters": depth,
                    "calibration": {
                        "intrinsic_K": k,
                        "extrinsic_cam2world": pose,
                        "height": HEIGHT,
                        "width": WIDTH,
                    },
                }
            )
        measured = robot_state(self.robot)
        measured["control_steps"] = control_steps
        after = (float(env.sim.current_time), int(env.common_step_counter))
        if before != after or not np.array_equal(
            joints, host_array(self.robot.data.joint_pos[0])
        ):
            raise RuntimeError("physics changed while capturing RoboLab observation")
        self.sequence += 1
        return {
            "schema_version": SNAPSHOT_VERSION,
            "episode_id": episode_id,
            "observation_id": f"{episode_id}:{self.sequence}",
            "capture_index": self.sequence,
            "control_steps": control_steps,
            "simulation_time_s": before[0],
            "robot": measured,
            "cameras": frames,
            "task_status": context["task_status"],
        }
