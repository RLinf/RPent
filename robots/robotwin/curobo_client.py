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

"""Client-side drop-in ``CuroboPlanner`` proxy backed by a shared per-GPU CuRobo server.

All SAPIEN/Vulkan pose transforms and gripper linear interpolation run locally
in the RoboTwin worker with zero PyTorch/CUDA imports; only pure float poses,
joint angles, and canonical world/robot configs cross the HTTP RPC boundary.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import numpy as np

from robots.robotwin.curobo_server import canonical_json_hash, to_plain_json
from rpent.utils.rpc import RpcClient, RpcError, make_rpc_client

_CLIENTS_LOCK = threading.Lock()
_SHARED_CLIENTS: dict[str, RpcClient] = {}


def _get_shared_client(endpoint: str) -> RpcClient:
    key = endpoint.rstrip("/")
    with _CLIENTS_LOCK:
        client = _SHARED_CLIENTS.get(key)
        if client is None:
            client = make_rpc_client(key)
            _SHARED_CLIENTS[key] = client
        return client


def _trans_from_world_to_base(
    base_pose: np.ndarray, target_pose: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact replica of ``robotwin.envs.robot.planner.CuroboPlanner._trans_from_world_to_base``."""
    base_p, base_q = base_pose[0:3], base_pose[3:]
    target_p, target_q = target_pose[0:3], target_pose[3:]
    rel_p = target_p - base_p
    try:
        import transforms3d as t3d

        w_r_b = t3d.quaternions.quat2mat(base_q)
        w_r_t = t3d.quaternions.quat2mat(target_q)
        result_p = w_r_b.T @ rel_p
        result_q = t3d.quaternions.mat2quat(w_r_b.T @ w_r_t)
        return result_p, result_q
    except ImportError:
        from scipy.spatial.transform import Rotation

        # transforms3d uses [w, x, y, z]; scipy uses [x, y, z, w].
        w_r_b = Rotation.from_quat(
            [base_q[1], base_q[2], base_q[3], base_q[0]]
        ).as_matrix()
        w_r_t = Rotation.from_quat(
            [target_q[1], target_q[2], target_q[3], target_q[0]]
        ).as_matrix()
        result_p = w_r_b.T @ rel_p
        xyzw = Rotation.from_matrix(w_r_b.T @ w_r_t).as_quat()
        result_q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
        return result_p, result_q


def build_table_world_config(robot_origion_pose: Any) -> dict[str, Any]:
    """Build the exact static table cuboid config from upstream ``CuroboPlanner.__init__``."""
    p = np.asarray(robot_origion_pose.p, dtype=float)
    return {
        "cuboid": {
            "table": {
                "dims": [0.7, 2, 0.04],
                "pose": [
                    float(p[1]),
                    0.0,
                    float(0.74 - p[2]),
                    1,
                    0,
                    0,
                    0.0,
                ],
            },
        }
    }


class RemoteCuroboPlanner:
    """Drop-in replacement for ``robotwin.envs.robot.planner.CuroboPlanner``.

    Preserves all attributes read by RoboTwin and ``LocalRoboTwinEnv``
    (``robot_config``, ``robot_origion_pose``, ``active_joints_name``,
    ``all_joints``, ``frame_bias``, ``motion_gen_batch``) while delegating
    CUDA motion generation to the per-GPU shared ``CuroboFacade`` RPC server.
    """

    def __init__(
        self,
        robot_origion_pose: Any,
        active_joints_name: list[str],
        all_joints: list[str],
        robot_config: dict[str, Any] | None = None,
        *,
        endpoint: str | None = None,
        timeout_s: float | None = None,
        client: RpcClient | None = None,
    ) -> None:
        if robot_config is None:
            raise ValueError("[Planner.py]: CuroboPlanner robot_config is None!")
        self.robot_config = robot_config
        self.robot_origion_pose = robot_origion_pose
        self.active_joints_name = list(active_joints_name)
        self.all_joints = list(all_joints)
        self.frame_bias = list(self.robot_config["planner"]["frame_bias"])
        self.motion_gen = None
        self.motion_gen_batch = None

        resolved_endpoint = (
            endpoint or os.environ.get("RPENT_CUROBO_ENDPOINT") or ""
        ).strip()
        if client is None and not resolved_endpoint:
            raise ValueError(
                "RemoteCuroboPlanner requires endpoint or RPENT_CUROBO_ENDPOINT"
            )
        self._timeout_s = float(
            timeout_s
            if timeout_s is not None
            else os.environ.get("RPENT_CUROBO_TIMEOUT_S", "120.0")
        )
        self._client = (
            client if client is not None else _get_shared_client(resolved_endpoint)
        )
        self._interpolation_dt = 1.0 / 250.0
        self._num_trajopt_seeds = 1
        self._plain_robot_config = to_plain_json(self.robot_config)
        self._planner_key = canonical_json_hash(
            {
                "robot_config": self._plain_robot_config,
                "interpolation_dt": self._interpolation_dt,
                "num_trajopt_seeds": self._num_trajopt_seeds,
            }
        )
        self._world_config = build_table_world_config(self.robot_origion_pose)
        self._world_hash = canonical_json_hash(self._world_config)
        self._call_with_retry(
            "curobo.ensure_planner",
            planner_key=self._planner_key,
            robot_config=self._plain_robot_config,
            world_config=self._world_config,
            world_hash=self._world_hash,
            interpolation_dt=self._interpolation_dt,
            num_trajopt_seeds=self._num_trajopt_seeds,
        )

    def _call_with_retry(
        self, method: str, *, retries: int = 2, **kwargs: Any
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return self._client.call(
                    method, kwargs=kwargs, timeout_s=self._timeout_s
                )
            except RpcError as exc:
                last_exc = exc
                msg = str(exc)
                if "Unknown planner_key" in msg and method != "curobo.ensure_planner":
                    # CuRobo server restarted; re-register planner config transparently.
                    self._client.call(
                        "curobo.ensure_planner",
                        kwargs={
                            "planner_key": self._planner_key,
                            "robot_config": self._plain_robot_config,
                            "world_config": self._world_config,
                            "world_hash": self._world_hash,
                            "interpolation_dt": self._interpolation_dt,
                            "num_trajopt_seeds": self._num_trajopt_seeds,
                        },
                        timeout_s=self._timeout_s,
                    )
                    continue
                if attempt < retries:
                    time.sleep(0.2 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _extract_joint_angles(self, curr_joint_pos: Any) -> list[float]:
        joint_indices = [
            self.all_joints.index(name)
            for name in self.active_joints_name
            if name in self.all_joints
        ]
        # Match upstream planner.py:397 exact rounding precision.
        return [round(float(curr_joint_pos[idx]), 5) for idx in joint_indices]

    def _goal_pose_in_base(self, target_gripper_pose: Any) -> list[float]:
        world_base_pose = np.concatenate(
            [
                np.array(self.robot_origion_pose.p),
                np.array(self.robot_origion_pose.q),
            ]
        )
        world_target_pose = np.concatenate(
            [
                np.array(target_gripper_pose.p),
                np.array(target_gripper_pose.q),
            ]
        )
        target_pose_p, target_pose_q = _trans_from_world_to_base(
            world_base_pose, world_target_pose
        )
        target_pose_p[0] += self.frame_bias[0]
        target_pose_p[1] += self.frame_bias[1]
        target_pose_p[2] += self.frame_bias[2]
        return [float(x) for x in target_pose_p] + [float(x) for x in target_pose_q]

    def plan_path(
        self,
        curr_joint_pos: Any,
        target_gripper_pose: Any,
        constraint_pose: Any = None,
        arms_tag: Any = None,
    ) -> dict[str, Any]:
        del arms_tag
        goal_pose_list = self._goal_pose_in_base(target_gripper_pose)
        joint_angles = self._extract_joint_angles(curr_joint_pos)
        plain_constraint = (
            to_plain_json(constraint_pose) if constraint_pose is not None else None
        )
        return self._call_with_retry(
            "curobo.plan_path",
            planner_key=self._planner_key,
            world_config=self._world_config,
            world_hash=self._world_hash,
            active_joints_name=self.active_joints_name,
            joint_angles=joint_angles,
            goal_pose_list=goal_pose_list,
            constraint_pose=plain_constraint,
            interpolation_dt=self._interpolation_dt,
            num_trajopt_seeds=self._num_trajopt_seeds,
        )

    def plan_batch(
        self,
        curr_joint_pos: Any,
        target_gripper_pose_list: list[Any],
        constraint_pose: Any = None,
        arms_tag: Any = None,
    ) -> dict[str, Any]:
        del arms_tag
        poses_list = [self._goal_pose_in_base(p) for p in target_gripper_pose_list]
        joint_angles = self._extract_joint_angles(curr_joint_pos)
        plain_constraint = (
            to_plain_json(constraint_pose) if constraint_pose is not None else None
        )
        try:
            res = self._call_with_retry(
                "curobo.plan_batch",
                planner_key=self._planner_key,
                world_config=self._world_config,
                world_hash=self._world_hash,
                active_joints_name=self.active_joints_name,
                joint_angles=joint_angles,
                goal_poses_list=poses_list,
                constraint_pose=plain_constraint,
                interpolation_dt=self._interpolation_dt,
                num_trajopt_seeds=self._num_trajopt_seeds,
                warmup_batch=max(10, len(poses_list)),
            )
        except Exception:
            return {"status": ["Failure" for _ in range(max(10, len(poses_list)))]}
        res["status"] = np.array(res["status"], dtype=object)
        return res

    def plan_grippers(self, now_val: float, target_val: float) -> dict[str, Any]:
        num_step = 200
        dis_val = target_val - now_val
        step = dis_val / num_step
        return {
            "num_step": num_step,
            "per_step": step,
            "result": np.linspace(now_val, target_val, num_step),
        }

    def _trans_from_world_to_base(
        self, base_pose: np.ndarray, target_pose: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return _trans_from_world_to_base(base_pose, target_pose)
