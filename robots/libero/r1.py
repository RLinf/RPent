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

"""LIBERO's calibrated, centimetre-based R1 actions and camera views."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.libero.suites import resolve_libero_type
from components.tools.r1.geometry import Coordinates, grasp_axes
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.servo import (
    CartesianServoMixin,
    ControlConfig,
    Measurement,
    _clip_norm,
)
from components.tools.r1.toolkit import R1Toolkit, bind_episode
from robots.libero.env_client import LiberoEnvClient, metric_depth
from rpent.r1.scene import LocalClient, SceneCache
from rpent.tools import ToolResult

SIM_CAMERAS: dict[str, str] = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
IMAGE_SIZE = 1024
FAST_IMAGE_SIZE = 512


class LiberoEpisodePrimitives(CartesianServoMixin, RecordedPerception):
    """Servo one LIBERO Franka Panda arm and query recorded RGB-D views."""

    cameras = tuple(SIM_CAMERAS)
    defer_unrecorded_capture = True

    def __init__(
        self,
        *,
        env: Any,
        sam3_client: Any = None,
        state: Any = None,
        check_cancelled,
        config: ControlConfig = ControlConfig(),
        max_episode_steps: int = 10000,
        render_size: int = FAST_IMAGE_SIZE,
        record_artifacts: bool = False,
    ) -> None:
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            max_episode_steps=max_episode_steps,
            record_artifacts=record_artifacts,
            segment_min_score=config.segment_min_score,
        )
        self._config = config
        self._render_size = render_size
        control = env.last_obs["control_state"]
        self.coordinates = Coordinates.from_control(control)
        self.tool_rotation = grasp_axes(
            control["jaw_slide_axes_site"][0], control["wrist_to_site_in_site"]
        )
        self._save_artifact("coordinates.json", self.coordinates.metadata(), None)
        self._open_gap = max(self._finger_gap(), 1e-6)

    @property
    def ended(self) -> bool:
        return self.env.terminated or self.env.truncated

    def native_success(self) -> bool:
        return bool(self.env.terminated)

    def _ended_reason(self) -> str:
        return "terminated" if self.env.terminated else "truncated"

    def _finger_gap(self) -> float:
        return self.env.last_obs["control_state"]["finger_gap_m"]

    def _measure_native(self) -> Measurement:
        control = self.env.last_obs["control_state"]
        return Measurement(
            xyz=np.asarray(control["xyz"], dtype=np.float64),
            rotation=np.asarray(control["rotation"], dtype=np.float64),
            opening=min(1.0, self._finger_gap() / self._open_gap),
        )

    def jaw_mm(self) -> float:
        return round(max(0.0, self._finger_gap()) * 1000.0, 1)

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        del state
        return {
            "terminated": bool(self.env.terminated),
            "truncated": bool(self.env.truncated),
        }

    def model_robot_state(self) -> dict[str, Any]:
        return {**self.measure().state(), "env_steps": self.env_steps}

    def robot_state(self) -> dict[str, Any]:
        return {
            **self.measure().state(),
            "finger_gap_m": round(self._finger_gap(), 5),
            "env_steps": self.env_steps,
        }

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        sim_camera = SIM_CAMERAS[camera]
        size = self._render_size
        rgb, depth = self.env.render_camera(sim_camera, size, size, depth=True)
        meta = self.env.get_camera_meta(sim_camera, size, size)
        if meta is None:
            raise RuntimeError(f"{sim_camera} camera metadata is unavailable")
        # robosuite returns bottom-up OpenGL RGB and NDC depth.
        rgb_out = np.asarray(rgb)[::-1]
        metric = metric_depth(depth, meta, dtype=np.float64)[::-1].astype(np.float32)
        valid = (
            np.isfinite(metric)
            & (metric > meta["depth_near"] * (1 + 1e-4))
            & (metric < meta["depth_far"] * (1 - 1e-5))
        )
        depth_m = np.where(valid, metric, np.nan).astype(np.float32)
        calibration = {
            **meta,
            "coordinates": self.coordinates.metadata(),
            "tool_rotation_to_native": self.tool_rotation.tolist(),
        }
        return rgb_out, depth_m, calibration

    def _step(self, action: np.ndarray) -> None:
        self._check_cancelled()
        self.env.step(action)
        self.env_steps += 1

    def _pose_action(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        position_error = xyz - current.xyz
        rotation_error = Rotation.from_matrix(rotation @ current.rotation.T).as_rotvec()
        action = np.zeros(7)
        control = self.env.last_obs["control_state"]
        frame = np.asarray(control["control_to_world_rotation"], dtype=np.float64)
        delta = np.concatenate(
            [
                frame.T @ _clip_norm(position_error, self._config.position_step_m),
                frame.T @ _clip_norm(rotation_error, self._config.rotation_step_rad),
            ]
        )
        low, high = np.asarray(control["output_min"]), np.asarray(control["output_max"])
        input_low, input_high = (
            np.asarray(control["input_min"]),
            np.asarray(control["input_max"]),
        )
        if np.any(high <= low):
            raise ValueError("native OSC controller has invalid output bounds")
        action[:6] = (delta - (high + low) / 2) * (input_high - input_low) / (
            high - low
        ) + (input_high + input_low) / 2
        if np.any(action[:6] < input_low - 1e-8) or np.any(
            action[:6] > input_high + 1e-8
        ):
            raise ValueError("servo step exceeds the native controller bounds")
        return (
            action,
            float(np.linalg.norm(position_error)),
            float(np.linalg.norm(rotation_error)),
        )

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Servo the grip_site toward an absolute world pose, without collision avoidance."""
        return self._run_move_to(xyz=xyz, orientation_rpy=orientation_rpy)

    def set_gripper(self, opening: float) -> ToolResult:
        """Drive the gripper to a normalized opening while holding the end-effector pose."""

        def _apply(
            action: np.ndarray, target_opening: float, error: float, within: bool
        ) -> None:
            # Keep full closing/opening effort at the endpoints (0.0 / 1.0) so thin
            # objects (< 6.4 mm) are firmly clamped instead of freezing at partial force.
            if target_opening <= 0.01:
                action[6] = 1.0
            elif target_opening >= 0.99:
                action[6] = -1.0
            else:
                action[6] = 0.0 if within else float(-np.sign(error))

        return self._run_set_gripper(opening, apply_gripper=_apply)


@contextmanager
def open_episode(
    task: dict[str, Any],
    *,
    max_episode_steps: int = 10000,
    sam3_client: Any = None,
    cache: SceneCache | None = None,
    render_quality: str = "fast",
    **options: Any,
) -> Iterator[R1Toolkit]:
    """Reset one native task. Without an explicit cache the worker exits on close."""
    from components.sim.libero.env_server import LiberoEnvFacade, make_env

    suite = str(task.get("suite", "libero_spatial"))
    task_id = int(task["task"])
    seed = int(task.get("seed", task.get("init_state_id", 0)))
    if seed < 0:
        raise ValueError("seed must be non-negative")
    variant = resolve_libero_type(suite, task.get("libero_type"))
    if render_quality not in ("fast", "high"):
        raise ValueError("render_quality must be fast or high")
    if max_episode_steps < 1:
        raise ValueError("max_episode_steps must be positive")
    if os.environ.setdefault("LIBERO_TYPE", variant) != variant:
        raise ValueError("LIBERO variants require separate processes")
    meta = {"suite": suite, "task_id": task_id, "seed": seed}
    fast_size = FAST_IMAGE_SIZE if render_quality == "fast" else None
    key = (variant, suite, task_id, seed, max_episode_steps, render_quality)

    def create() -> LiberoEnvFacade:
        env = make_env(
            task_id,
            seed,
            suite,
            max_episode_steps,
            control_state=True,
            fast_render_size=fast_size,
        )
        return LiberoEnvFacade(env, meta=meta)

    with cache.use(key, create) if cache is not None else closing(create()) as facade:
        client = LiberoEnvClient(LocalClient(facade), expected_meta=meta)
        with bind_episode(
            LiberoEpisodePrimitives,
            client,
            Path(__file__).parent / "prompts/r1.md",
            init_state_id=facade.trial_id,
            max_episode_steps=max_episode_steps,
            sam3_client=sam3_client,
            cache=cache,
            primitive_options={"render_size": fast_size or IMAGE_SIZE},
            **options,
        ) as toolkit:
            yield toolkit
