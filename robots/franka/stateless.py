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

"""Single-Franka observation and grounding tools for the stateless planner."""

import base64
from functools import partial
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from scipy.spatial.transform import Rotation

from robots.franka import perception as franka_perception
from robots.franka.flash.common import localize, tcp_pose, vector
from robots.franka.native.symmetry import (
    canonicalize_parallel_jaw_goal,
    rotation_within_workspace,
)
from robots.franka.runtime_config import get_robot_config_path, load_mapping
from robots.franka.toolkit import FrankaToolkit
from robots.franka.tools import view_env_state
from rpent.session import StepRecord
from rpent.tools import ToolResult, iter_tools, tool

XYZ = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
Quaternion = Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class VisualTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    camera: Literal["agentview", "wrist"] = "agentview"
    intent: Literal["locate", "pregrasp"] = "locate"
    offset_xyz: XYZ = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class StatelessFrankaToolkit(FrankaToolkit):
    """Bind Lento turn boundaries to RPent step records and environment RPC."""

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        task_requirements: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._task_requirements = task_requirements or {}
        runtime = dict(runtime_kwargs)
        reference = runtime.pop("reference_image", None)
        self._native = runtime["env"].meta.get("backend") == "native_fr3"
        self._grasp_offset = vector(
            runtime["env"].meta.get("global_grasp_offset_base_m", [0, 0, 0])
        )
        self._gripper_failed = False
        self._selector = runtime.pop("stateless_grounder")
        self._workspace = load_mapping(get_robot_config_path())["workspace"]
        super().__init__(runtime_kwargs=runtime, **kwargs)
        if reference is not None:
            from PIL import Image

            with Image.open(reference.expanduser()) as img:
                self.state.save(
                    "reference.png", np.asarray(img.convert("RGB")), step=None
                )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Replan before issuing further actuations after a failed native grasp."""
        if self._gripper_failed and name in {
            "finish",
            "move_pose",
            "move_delta",
            "rotate_delta",
            "set_gripper",
            "open_gripper",
            "close_gripper",
        }:
            return ToolResult(
                data={
                    "error": "Gripper command failed this turn; observe and replan.",
                    "motion_attempted": False,
                }
            )
        result = super().execute_tool(name, input_dict)
        if name == "observe" and not result.is_error:
            self._gripper_failed = False
        if self._native and name in {"set_gripper", "open_gripper", "close_gripper"}:
            receipt = result.data.get("result") or result.data
            if (
                not receipt.get("aborted")
                and not receipt.get("interrupted")
                and (result.is_error or receipt.get("ok") is False)
            ):
                self._gripper_failed = True
        return result

    def _register_tools(self) -> None:
        # Register only the clean Lento/stateless Franka tool surface (avoiding
        # duplicate open_gripper/close_gripper and raw-pixel back_project tools
        # that conflict with set_gripper/ground).
        for definition in iter_tools(self._primitives):
            if definition.name in {"move_delta", "rotate_delta"}:
                self.add_tool(definition)
        for definition in iter_tools(franka_perception):
            if definition.name == "view_perception_setup":
                self.add_tool(
                    definition.with_handler(partial(definition, state=self._state))
                )
        self.add_tool(self.set_gripper)
        self.add_tool(
            self.move_pose if self._selector is not None else self._move_pose_fixed
        )
        self.add_tool(self.observe)
        self.add_tool(self.data_state)
        self.add_tool(self.data_read)
        if self._selector is not None:
            self.add_tool(self.ground)

    def dashboard_observation(
        self, previous: str, pixel: tuple[str, int, int] | None
    ) -> dict[str, Any]:
        """Use the recorded step for both display and calibrated projection."""
        if not self._native:
            raise ValueError("The control panel requires the native FR3 backend")
        record = self._state.get()
        step = record.step_idx
        key = str(step)
        raw = record.state.get("raw_base_state", {})
        result = {
            "id": key,
            "frame": "Base",
            "pose": np.asarray(raw["tcp_pose"], dtype=float).tolist()
            if raw.get("tcp_pose") is not None
            else None,
            "open": raw.get("gripper_open"),
        }
        cameras = {"agentview": "camera.png", "wrist": "wrist.png"}
        if pixel is not None:
            camera, x, y = pixel
            if previous != key or camera not in cameras:
                raise ValueError("Select a current camera frame")
            point = franka_perception.back_project(
                state=self._state,
                step=step,
                row=y,
                col=x,
                camera="wrist" if camera == "wrist" else "third_person",
            ).data
            if "world_xyz" not in point:
                raise ValueError("No calibrated depth at this pixel")
            result["xyz"] = point["world_xyz"]
        elif previous != key:
            result["images"] = {
                name: self._state.load_bytes(path, step=step)
                for name, path in cameras.items()
                if self._state.exists(path, step=step)
            }
        return result

    def snapshot_observation_images(self) -> tuple[list[dict], list[bytes]]:
        """Return cached RGB views for asynchronous action monitoring."""
        snapshot = view_env_state(state=self.state)
        return snapshot.data["images"], snapshot.images

    def _turn_state(self, record: StepRecord) -> dict[str, Any]:
        pose = tcp_pose(record.state, "franka")
        opened = record.state["raw_base_state"].get("gripper_open")
        receipt = record.result or {}
        return {
            "task": self._primitives.task_description,
            **self._task_requirements,
            "step_idx": record.step_idx,
            "observation_id": str(record.step_idx),
            "robot": {
                "eef_position_world_m": pose[:3].tolist(),
                "eef_quaternion_xyzw": pose[3:].tolist(),
                "gripper_open": None if opened is None else bool(opened),
                **{
                    key: record.state["raw_base_state"][key]
                    for key in ("motion_reference", "gripper", "board_z_m")
                    if key in record.state["raw_base_state"]
                },
            },
            "observation_refs": [
                f"{record.step_idx}/{name}"
                for name in (
                    "camera.png",
                    "wrist.png",
                    "camera_depth.npy",
                    "wrist_depth.npy",
                )
                if name in record.artifacts
            ]
            + (
                ["reference.png"]
                if self.state.exists("reference.png", step=None)
                else []
            ),
            "command": record.command,
            "result": {
                key: receipt[key]
                for key in (
                    "ok",
                    "error",
                    "aborted",
                    "final_error_m",
                    "command_completed",
                    "target_reached",
                    "symmetry_flipped",
                    "object_detected",
                    "opening_obstructed",
                    "final_error_rad",
                    "pen_motion_warning",
                    "gripper",
                )
                if key in receipt
            },
        }

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Read the last completed observation with its global and wrist views."""
        record = self.state.get()
        snapshot = view_env_state(record.step_idx, state=self.state)
        metadata, images = snapshot.data["images"], snapshot.images
        if not images:
            raise RuntimeError(
                f"Franka step {record.step_idx} contains no camera images"
            )
        if self.state.exists("reference.png", step=None):
            metadata.append({"camera": "target", "role": "task_reference"})
            images.append(self.state.load_bytes("reference.png", step=None))
        return ToolResult(
            data={"state": self._turn_state(record), "images": metadata}, images=images
        )

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Read the current recorded step including measured TCP pose and last action result."""
        return ToolResult(data=self._turn_state(self.state.get()))

    @tool(readonly=True)
    def data_read(self, ref: str) -> ToolResult:
        """Read a current observation_refs entry as a NumPy array; depth is in metres."""
        record = self.state.get()
        if ref not in self._turn_state(record)["observation_refs"]:
            raise ValueError("Unknown or expired observation reference")
        if ref == "reference.png":
            array = self.state.load(ref, step=None)
        else:
            array = self.state.load(ref.split("/", 1)[1], step=record.step_idx)
        value = np.ascontiguousarray(array)
        return ToolResult(
            data={
                "__ndarray__": {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "b64": base64.b64encode(value.tobytes()).decode("ascii"),
                }
            }
        )

    @tool(readonly=True)
    def ground(
        self,
        query: str,
        camera: Literal["agentview", "wrist"] = "agentview",
        intent: Literal["locate", "pregrasp"] = "locate",
    ) -> ToolResult:
        """Locate a visible point in base metres. Use intent=pregrasp for a grasp target."""
        if not query.strip():
            raise ValueError("ground requires a nonempty query")
        step = self.state.get().step_idx
        xyz = localize(
            self.state,
            "franka",
            {
                "camera": "third_person" if camera == "agentview" else camera,
                "phrase": query,
            },
            self._selector,
            step=step,
        )
        offset = (
            self._grasp_offset
            if camera == "agentview" and intent == "pregrasp"
            else np.zeros(3)
        )
        return ToolResult(
            data={
                "world_xyz": (xyz + offset).tolist(),
                "raw_world_xyz": xyz.tolist(),
                "applied_offset_base_m": offset.tolist(),
                "frame": "base",
                "units": "m",
                "camera": camera,
                "step_idx": step,
            }
        )

    @tool
    def set_gripper(
        self,
        open: bool | None = None,
        mode: Literal["open", "close"] | None = None,
    ) -> ToolResult:
        """Open or close the gripper (accepts open=True/False or mode='open'/'close') and wait for feedback."""
        if open is None and mode is None:
            raise ValueError("set_gripper requires either open or mode")
        if open is not None and mode is not None and bool(open) != (mode == "open"):
            raise ValueError("open and mode disagree")
        target_open = bool(open) if open is not None else (mode == "open")
        action = (
            self._primitives.open_gripper
            if target_open
            else self._primitives.close_gripper
        )
        return action()

    @tool(name="move_pose")
    def _move_pose_fixed(
        self,
        position_xyz: XYZ,
        quaternion_xyzw: Quaternion | None = None,
        target_yaw: FiniteFloat | None = None,
    ) -> ToolResult:
        """Move to absolute base-frame XYZ in meters with optional orientation (quaternion_xyzw or target_yaw)."""
        return self.move_pose(
            position_xyz=position_xyz,
            quaternion_xyzw=quaternion_xyzw,
            target_yaw=target_yaw,
        )

    @tool
    def move_pose(
        self,
        position_xyz: XYZ | None = None,
        target: VisualTarget | None = None,
        quaternion_xyzw: Quaternion | None = None,
        target_yaw: FiniteFloat | None = None,
    ) -> ToolResult:
        """Move to absolute XYZ or freshly locate target.query, with optional orientation (quaternion_xyzw or target_yaw; parallel-jaw 180-deg symmetry canonicalized when open)."""
        if (position_xyz is None) == (target is None):
            raise ValueError("supply exactly one of position_xyz or target")
        if quaternion_xyzw is not None and target_yaw is not None:
            raise ValueError("supply at most one of quaternion_xyzw or target_yaw")
        if target is not None:
            if self._selector is None:
                raise ValueError("a visual target requires a configured grounder")
            record = self._tools_module.dump_state(
                self._primitives,
                self.state,
                command={"action": "locate_move_target"},
                result=None,
                elapsed_s=None,
            )
            self._publish_step(record)
            self.raise_if_cancelled()
            grounding = self.ground(target.query, target.camera, target.intent).data
            destination = vector(grounding["world_xyz"]) + vector(target.offset_xyz)
        else:
            destination = vector(position_xyz)
        lower = vector(self._workspace["ee_pose_limit_min"][:3])
        upper = vector(self._workspace["ee_pose_limit_max"][:3])
        if np.any(destination < lower) or np.any(destination > upper):
            raise ValueError("target is outside the configured arm workspace")
        robot_state = self._primitives.env.get_robot_state()
        pose = tcp_pose(robot_state, "franka")
        current_rot = Rotation.from_quat(pose[3:])

        goal_quat: list[float] | None = None
        if quaternion_xyzw is not None:
            q_arr = np.asarray(quaternion_xyzw, dtype=float)
            norm = float(np.linalg.norm(q_arr))
            if not np.isfinite(q_arr).all() or abs(norm - 1.0) > 0.05 or norm < 1e-6:
                raise ValueError("quaternion_xyzw must be a finite unit quaternion")
            goal_quat = (q_arr / norm).tolist()
        elif target_yaw is not None:
            current_yaw = float(current_rot.as_euler("xyz")[2])
            delta_z = _wrap_angle(float(target_yaw) - current_yaw)
            goal_rot = Rotation.from_euler("z", delta_z) * current_rot
            goal_quat = goal_rot.as_quat().tolist()

        self.raise_if_cancelled()
        if self._native:
            data = self._primitives.env.move_pose(
                destination.tolist(), quaternion_xyzw=goal_quat
            )
            self._primitives._raise_if_aborted(data)
            result = ToolResult(data=data)
        else:
            result = self._primitives.move_delta((destination - pose[:3]).tolist())
            if goal_quat is not None and result.data.get("ok") is True:
                raw_state = (robot_state or {}).get("raw_base_state") or {}
                gripper_open = raw_state.get("gripper_open")
                allow_flip = bool(gripper_open)
                goal_rot, flipped = canonicalize_parallel_jaw_goal(
                    current_rot,
                    Rotation.from_quat(goal_quat),
                    allow_flip=allow_flip,
                    is_within_workspace=lambda rot: rotation_within_workspace(
                        rot, self._workspace
                    ),
                )
                delta_rpy = (goal_rot * current_rot.inv()).as_euler("xyz")
                self.raise_if_cancelled()
                rot_res = self._primitives.rotate_delta(delta_rpy.tolist())
                merged = dict(result.data)
                merged.update(rot_res.data)
                merged["symmetry_flipped"] = bool(flipped)
                result = ToolResult(data=merged)

        if target is not None:
            result.data.update(grounding=grounding, target_xyz=destination.tolist())
        if result.data.get("ok") is not True:
            result.data.setdefault("error", "Franka did not confirm target arrival")
        return result

    def refresh_observation_for_replan(self) -> bool:
        """Capture the scene after a planning interruption."""
        self.refresh_observation()
        return True
