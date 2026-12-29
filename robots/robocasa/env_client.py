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

"""RoboCasa env client — thin RPC layer over the env server."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from rpent.components.env.client import BaseEnvClient

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient

CAM_ALIAS = {
    "agentview": "robot0_agentview_left",
    "agentview_left": "robot0_agentview_left",
    "agentview_right": "robot0_agentview_right",
    "wrist": "robot0_eye_in_hand",
    "eye_in_hand": "robot0_eye_in_hand",
    "robot0_eye_in_hand": "robot0_eye_in_hand",
    "robot0_agentview_left": "robot0_agentview_left",
    "robot0_agentview_right": "robot0_agentview_right",
    "navview": "mobilebase0_navview",  # base-mounted forward-down floor/nav camera
    "mobilebase0_navview": "mobilebase0_navview",
}


class RoboCasaEnvClient(BaseEnvClient):
    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "env.grasp_contact": 10.0,
    }

    def __init__(self, client: RpcClient, *, expected_meta: dict):
        # Only the server can compare the installed task source with the registry.
        meta = client.call("env.get_env_meta", timeout_s=self._TIMEOUT_S["default"])
        reported = {k: v for k, v in meta.items() if k == "task_feedback_available"}
        self.task_feedback_available = reported.get("task_feedback_available", False)
        super().__init__(client, expected_meta={**expected_meta, **reported})
        self.camera_h = expected_meta["camera_h"]
        self.camera_w = expected_meta["camera_w"]

    def _resolve_cam(self, name):
        return CAM_ALIAS.get(name, name)

    # ---- state accessors ----
    def reset(self):
        self.episode_id = None
        self.control_steps = 0
        self._step_done = self._step_truncated = False
        self.last_obs = self._client.call(
            "env.reset", timeout_s=self._TIMEOUT_S["env.reset"]
        )
        return self.last_obs

    def step(self, flat_action):
        result = self._client.call(
            "env.step", args=(flat_action,), timeout_s=self._TIMEOUT_S["env.step"]
        )
        self.last_obs = result[0]
        return result

    def check_success(self):
        return self._client.call(
            "env.check_success", timeout_s=self._TIMEOUT_S["default"]
        )

    @property
    def terminated(self):
        return self.check_success()

    @property
    def current_raw_obs(self):
        return self.last_obs

    @property
    def eef_pos(self):
        return np.array(self.last_obs["robot0_eef_pos"], dtype=np.float64)

    @property
    def eef_quat(self):
        return np.array(self.last_obs["robot0_eef_quat"], dtype=np.float64)

    @property
    def gripper_qpos(self):
        return np.array(self.last_obs.get("robot0_gripper_qpos", []), dtype=np.float64)

    # ---- task info ----
    def get_success_criteria_text(self):
        return self._client.call(
            "env.get_success_criteria_text", timeout_s=self._TIMEOUT_S["default"]
        )

    def get_task_progress(self):
        return self._client.call(
            "env.get_task_progress", timeout_s=self._TIMEOUT_S["default"]
        )

    def get_task_feedback(self) -> dict:
        """Read reviewed native task conditions validated at the current control step."""
        return self._read_boundary("get_task_feedback")

    # ---- rendering / perception ----
    def render_camera(self, camera_name, height=None, width=None, depth=False):
        """Agent-facing: vertically flip to top-down so the rgb reads naturally and
        is pixel-aligned with world_map()."""
        cam = self._resolve_cam(camera_name)
        h = height or self.camera_h
        w = width or self.camera_w
        if depth:
            rgb, real = super().render_camera(cam, height=h, width=w, depth=True)
            return rgb[::-1], real[::-1]
        return super().render_camera(cam, height=h, width=w, depth=False)[::-1]

    def get_camera_meta(self, camera_name, height=None, width=None):
        cam = self._resolve_cam(camera_name)
        h = height or self.camera_h
        w = width or self.camera_w
        return super().get_camera_meta(cam, height=h, width=w)

    def world_map(self, camera_name, height=None, width=None):
        """HxWx3 world xyz per pixel, TOP-DOWN (row 0 = image top), pixel-aligned
        with render_camera()'s rgb. Uses robosuite's camera transform matrix; the
        sim's OpenGL depth is bottom-up, so it is vertically flipped to match the
        transform's top-down convention (VERIFIED: GT object back-projects within
        ~2cm). Dense vectorized: world = T_p2w @ [col*z, row*z, z, 1]."""
        cam = self._resolve_cam(camera_name)
        h = height or self.camera_h
        w = width or self.camera_w
        _, z_native = super().render_camera(
            cam, height=h, width=w, depth=True
        )  # metric depth, bottom-up
        z = z_native[::-1]  # -> top-down
        T_p2w = self._client.call(
            "env.get_camera_transform",
            kwargs={"camera_name": cam, "height": h, "width": w},
            timeout_s=self._TIMEOUT_S["default"],
        )
        rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        homog = np.stack([cols * z, rows * z, z, np.ones_like(z)], axis=-1)  # HxWx4
        world = homog @ T_p2w.T  # HxWx4
        return world[..., :3]  # top-down, aligned with rgb

    def world_xyz_at(self, camera_name, row, col, height=None, width=None):
        return self.world_map(camera_name, height, width)[row, col]

    # ---- other ----
    def grasp_contact(self):
        return self._client.call(
            "env.grasp_contact", timeout_s=self._TIMEOUT_S["env.grasp_contact"]
        )

    def reassemble_env_action(self, unmap_result):
        return self._client.call(
            "env.reassemble_env_action",
            args=(unmap_result,),
            timeout_s=self._TIMEOUT_S["default"],
        )

    def _read_boundary(self, method: str) -> dict:
        data = self._client.call("env." + method, timeout_s=30.0)
        self._check_boundary(data, self.control_steps)
        return data

    def _check_boundary(self, data: dict, expected: int) -> None:
        if data["episode_id"] != self.episode_id or data["control_steps"] != expected:
            raise RuntimeError(
                f"Expected RoboCasa episode/step {self.episode_id}/{expected}, "
                f"found {data['episode_id']}/{data['control_steps']}"
            )

    def sensor_snapshot(self) -> dict:
        """Bind the first capture to the reset episode and check later captures."""
        if self.episode_id is not None:
            return self._read_boundary("sensor_snapshot")
        data = self._client.call("env.sensor_snapshot", timeout_s=60.0)
        self.episode_id = data["episode_id"]
        self._check_boundary(data, 0)
        return data

    def robot_model_state(self) -> dict:
        """Read the arm pose and controller for the current control step."""
        return self._read_boundary("robot_model_state")

    def mobile_model_state(self) -> dict:
        """Read the base calibration and torso for the current control step."""
        return self._read_boundary("mobile_model_state")

    def task_status(self) -> dict:
        """Read native success without inferring it from episode termination."""
        return self._read_boundary("task_status")

    @property
    def motion_stopped(self) -> bool:
        """Stop feedback on a verified goal, native done or time limit."""
        return self._step_done or self._step_truncated

    def step_lento(self, action: np.ndarray) -> None:
        """Submit one composite action and require a matching acknowledgement."""
        if self.episode_id is None or self.motion_stopped:
            raise RuntimeError("Expected an active RoboCasa episode")
        obs, _, done, info = self._client.call(
            "env.step",
            args=(action, self.episode_id, self.control_steps),
            timeout_s=self._TIMEOUT_S["env.step"],
        )
        self._check_boundary(info, self.control_steps + 1)
        self._step_done = bool(done or info["episode_terminated"])
        self._step_truncated = info["TimeLimit.truncated"]
        self.control_steps += 1
        self.last_obs = obs
