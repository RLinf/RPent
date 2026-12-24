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

"""RPC environment server for Robbyant R2 real-world Rubik's Cube solving."""

from __future__ import annotations

import argparse
import collections
import contextlib
import math
import os
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.r2.contracts import (
    R2_CAMERA_NAMES,
    R2_POSE_SOURCES,
    R2_TASKS,
    env_runtime_contract,
    resolve_r2_task,
)
from robots.r2.cube import R2CubeFault, R2CubeReal, R2CubeRealConfig
from robots.r2.cube_state import ALL_MOVES, SINGMASTER_FACES, CubeState, parse_moves
from robots.r2.hardware.parts import FaultLevel, HealthStatus
from robots.r2.hardware.r2 import (
    R2_LEFT_READY_QPOS,
    R2_MODE_SERVOJ,
    R2_RIGHT_READY_QPOS,
    R2Connection,
    R2KinematicsAdapter,
    R2RobotState,
    deferred_interrupts,
    unlock_r2_robot,
)
from robots.r2.llm_planner import render_cube_net_rgb
from robots.r2.move_compiler import MoveToArmCompiler, _mat_key, _rot90_mat
from rpent.components.env.facade import BaseEnvFacade
from rpent.utils.logging import get_logger
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin

logger = get_logger("r2.env_server")


def _build_unrotate_to_canonical_table() -> dict[
    tuple[int, ...], tuple[tuple[tuple[int, int, int], int], ...]
]:
    """Precompute whole-cube quarter-turn sequences mapping ``r_cube`` back to ``I``."""
    axes = (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1)))
    identity = np.eye(3, dtype=np.int64)
    table: dict[tuple[int, ...], tuple[tuple[tuple[int, int, int], int], ...]] = {
        _mat_key(identity): ()
    }
    queue = collections.deque([identity])
    while queue:
        cur = queue.popleft()
        cur_steps = table[_mat_key(cur)]
        for ax_name, ax_vec in axes:
            for qt in (1, -1):
                nxt = _rot90_mat(ax_name, qt) @ cur
                key = _mat_key(nxt)
                if key not in table:
                    table[key] = ((ax_vec, -qt),) + cur_steps
                    queue.append(nxt)
    return table


_UNROTATE_TO_CANONICAL = _build_unrotate_to_canonical_table()


def _pose_dict(pos: np.ndarray, rot: np.ndarray) -> dict[str, Any]:
    rpy = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
    return {
        "pos_m": [round(float(v), 5) for v in np.asarray(pos).reshape(3)],
        "rpy_deg": [round(float(v), 2) for v in rpy],
    }


def _alignment_stats(state: CubeState) -> tuple[int, int]:
    """Return ``(solid_1x3_bars, center_matches)`` out of ``(36, 54)``."""
    bars = 0
    matches = 0
    for face in SINGMASTER_FACES:
        grid = state.face_grid(face)
        center = grid[1][1]
        for r in range(3):
            if grid[r][0] == grid[r][1] == grid[r][2]:
                bars += 1
            for c in range(3):
                if grid[r][c] == center:
                    matches += 1
        for c in range(3):
            if grid[0][c] == grid[1][c] == grid[2][c]:
                bars += 1
    return bars, matches


def _one_step_outcomes(state: CubeState) -> dict[str, dict[str, Any]]:
    """Compute 1-step forward outcomes across all 18 legal Singmaster turns."""
    cur_bars, cur_matches = _alignment_stats(state)
    outcomes: dict[str, dict[str, Any]] = {}
    for mv in ALL_MOVES:
        nxt = state.copy()
        nxt.apply_move(mv)
        bars, matches = _alignment_stats(nxt)
        outcomes[mv] = {
            "solid_1x3_bars": bars,
            "delta_bars": bars - cur_bars,
            "center_matches": matches,
            "delta_matches": matches - cur_matches,
            "is_solved": nxt.is_solved(),
            "facelet_string": nxt.to_facelet_string(),
        }
    return outcomes


class DummyR2Connection:
    """Offline kinematic R2 connection for dry-run and unit-test verification."""

    def __init__(self) -> None:
        self._waist = np.zeros(5, dtype=np.float64)
        self._neck = np.array([0.0, -0.698], dtype=np.float64)
        self._left_fk = R2KinematicsAdapter("left", waist_qpos=self._waist)
        self._right_fk = R2KinematicsAdapter("right", waist_qpos=self._waist)
        self.joints = {
            "left": np.asarray(R2_LEFT_READY_QPOS, dtype=np.float64).copy(),
            "right": np.asarray(R2_RIGHT_READY_QPOS, dtype=np.float64).copy(),
        }
        self.gripper = {"left": 0.42, "right": 1.0}
        self.cube_opening = 0.42
        self.camera_names = R2_CAMERA_NAMES
        self._connected = True
        self.hold_calls = 0

    @property
    def is_connected(self) -> bool:
        """Whether this dummy connection is active."""
        return self._connected

    def connect(self) -> None:
        """Mark the dummy connection open."""
        self._connected = True

    def disconnect(self) -> None:
        """Mark the dummy connection closed."""
        self._connected = False

    def hold(self) -> None:
        """Record a stop/hold request."""
        self.hold_calls += 1

    def diagnose(self) -> HealthStatus:
        """Report healthy controller status."""
        return HealthStatus(healthy=True, level=FaultLevel.OK)

    def clear_errors(self) -> bool:
        """Succeed immediately in dummy mode."""
        return True

    def recover(self, trigger: str = "manual") -> HealthStatus:
        """Return healthy status after simulated recovery."""
        del trigger
        return self.diagnose()

    def _tcp_pose6(self, side: str) -> np.ndarray:
        adapter = self._left_fk if side == "left" else self._right_fk
        tf = adapter.fk(self.joints[side])
        rpy = Rotation.from_matrix(tf[:3, :3]).as_euler("xyz")
        return np.concatenate([tf[:3, 3], rpy]).astype(np.float32)

    def get_state(self) -> R2RobotState:
        """Synthesize a realistic :class:`R2RobotState` from current joint angles."""
        return R2RobotState(
            waist_positions=self._waist.astype(np.float32).copy(),
            left_joint_positions=self.joints["left"].astype(np.float32).copy(),
            right_joint_positions=self.joints["right"].astype(np.float32).copy(),
            neck_positions=self._neck.astype(np.float32).copy(),
            left_gripper_position=np.array([self.gripper["left"]], dtype=np.float32),
            right_gripper_position=np.array([self.gripper["right"]], dtype=np.float32),
            left_tcp_pose=self._tcp_pose6("left"),
            right_tcp_pose=self._tcp_pose6("right"),
        )

    def read_state(self) -> dict[str, Any]:
        """Return the current state as a dictionary."""
        return self.get_state().to_dict()

    def move_left_arm_joint(self, q: np.ndarray) -> None:
        """Update left arm joints instantaneously."""
        self.joints["left"] = np.asarray(q, dtype=np.float64).reshape(7).copy()

    def move_right_arm_joint(self, q: np.ndarray) -> None:
        """Update right arm joints instantaneously."""
        self.joints["right"] = np.asarray(q, dtype=np.float64).reshape(7).copy()

    def move_body_smooth(self, **command: Any) -> bool:
        """Apply a multi-group joint/gripper command instantaneously."""
        for side in ("left", "right"):
            arm_key = f"{side}_arm"
            grip_key = f"{side}_gripper"
            if arm_key in command and command[arm_key] is not None:
                self.joints[side] = (
                    np.asarray(command[arm_key], dtype=np.float64).reshape(7).copy()
                )
            if grip_key in command and command[grip_key] is not None:
                target = float(command[grip_key])
                if target < self.gripper[side]:
                    self.gripper[side] = max(target, self.cube_opening)
                else:
                    self.gripper[side] = target
        if "neck" in command and command["neck"] is not None:
            self._neck = np.asarray(command["neck"], dtype=np.float64).reshape(2).copy()
        return True

    def get_camera(self, camera_name: str) -> np.ndarray:
        """Generate a synthetic 640x480 RGB camera frame."""
        if camera_name not in R2_CAMERA_NAMES:
            raise ValueError(f"Unknown R2 camera {camera_name!r}.")
        img = np.full((480, 640, 3), 28, dtype=np.uint8)
        idx = R2_CAMERA_NAMES.index(camera_name)
        img[20:44, 20:220, idx] = 160
        img[180:300, 260:380] = (70, 120, 190)
        return img

    def get_camera_depth(self, camera_name: str) -> np.ndarray:
        """Generate a synthetic 640x480 depth frame in metres."""
        if camera_name not in R2_CAMERA_NAMES:
            raise ValueError(f"Unknown R2 camera {camera_name!r}.")
        depth = np.full((480, 640), 0.85, dtype=np.float32)
        depth[180:300, 260:380] = 0.42 if camera_name == "head" else 0.24
        return depth


class R2CubeService:
    """Stateful R2 Rubik's Cube environment backing :class:`R2EnvFacade`."""

    def __init__(
        self,
        *,
        task: str = "solve_held",
        seed: int = 42,
        scramble_steps: int = 4,
        scramble_moves: str | None = None,
        no_scramble: bool = False,
        pose_source: str = "foundationpose",
        holder: str = "left",
        already_holding: bool = False,
        unlock: bool = False,
        urdf_path: str | None = None,
        foundationpose_dir: str | None = None,
        table_height: float = 0.90,
        lingbot_depth: bool = False,
        lingbot_depth_cameras: tuple[str, ...] = ("head_camera",),
        fast_vision_skip: bool = True,
        skip_neck_align: bool = False,
        save_video: bool = True,
        dummy: bool = False,
        cube_config: R2CubeRealConfig | None = None,
    ) -> None:
        self.task_spec = resolve_r2_task(task)
        if pose_source not in R2_POSE_SOURCES:
            raise ValueError(
                f"pose_source must be one of {R2_POSE_SOURCES}, got {pose_source!r}."
            )
        if holder not in ("left", "right"):
            raise ValueError(f"holder must be 'left' or 'right', got {holder!r}.")

        self.seed = int(seed)
        self.scramble_steps = int(scramble_steps)
        self.scramble_moves_arg = scramble_moves
        self.no_scramble = bool(no_scramble)
        self.pose_source = pose_source
        self.initial_holder = holder
        self.dummy = bool(dummy)
        self.save_video = bool(save_video)

        if urdf_path and os.path.isfile(urdf_path):
            os.environ["R2_URDF_PATH"] = urdf_path
            self.urdf_path: str | None = urdf_path
        else:
            if not self.dummy:
                os.environ.pop("R2_URDF_PATH", None)
            self.urdf_path = None

        if self.dummy:
            cfg = cube_config or R2CubeRealConfig(ik_restarts=4, settle_s=0.001)
            self.connection: Any = DummyR2Connection()
            self.vision: Any = None
            dummy_pos = np.asarray(cfg.cube_position, dtype=np.float64)
            self.cube = R2CubeReal(
                self.connection,
                cfg,
                pose_provider=lambda _stage: (dummy_pos.copy(), np.eye(3)),
            )
            starts = self.cube.start_targets()
            for side in ("left", "right"):
                q = self.cube._solve(
                    side,
                    starts[side][0],
                    starts[side][1],
                    self.connection.joints[side],
                    restarts=16,
                    max_delta=math.inf,
                )
                if q is not None:
                    self.connection.joints[side] = q
        else:
            cfg = cube_config or R2CubeRealConfig()
            if unlock:
                logger.info("Running pre-connect R2 21-axis unlock...")
                if not unlock_r2_robot(target_mode=R2_MODE_SERVOJ):
                    raise RuntimeError(
                        "R2 remained in FAULT state after unlock_r2_robot(); aborting."
                    )
            motion_profile_cfg = {
                "effector_settle_s": min(0.15, max(0.05, float(cfg.settle_s)))
            }
            use_vision = self.pose_source == "foundationpose"
            self.connection = R2Connection(
                end_effector_type="gripper",
                enable_base=False,
                cameras=R2_CAMERA_NAMES if use_vision else (),
                enable_depth=use_vision,
                use_compressed_camera=False,
                controller_mode=R2_MODE_SERVOJ,
                motion_profile=motion_profile_cfg,
            )
            self.connection.connect()
            try:
                init_diag = self.connection.diagnose()
                if (
                    not init_diag.healthy
                    and init_diag.level != FaultLevel.UNRECOVERABLE_FAULT
                ):
                    logger.info(
                        "Clearing residual recoverable R2 fault on startup: %s",
                        init_diag.error_message,
                    )
                    self.connection.clear_errors()

                if use_vision:
                    from robots.r2.vision import (
                        DEFAULT_FOUNDATIONPOSE_DIR,
                        R2EnvFoundationPose,
                        R2VisionConfig,
                    )

                    self.vision = R2EnvFoundationPose(
                        self.connection,
                        self.urdf_path,
                        foundationpose_dir=foundationpose_dir
                        or DEFAULT_FOUNDATIONPOSE_DIR,
                        config=R2VisionConfig(
                            table_height=table_height,
                            lingbot_depth=lingbot_depth,
                            lingbot_depth_cameras=lingbot_depth_cameras,
                            fast_close_camera_skip=fast_vision_skip,
                        ),
                    )
                    self.vision.record_hud = self.save_video
                    if not skip_neck_align:
                        before_n, after_n = self.vision.align_head_to_model()
                        logger.info(
                            "Aligned R2 neck pitch %.3f -> %.3f rad",
                            before_n,
                            after_n,
                        )
                else:
                    self.vision = None
            except BaseException:
                self.connection.disconnect()
                raise

            self.cube = R2CubeReal(
                self.connection,
                cfg,
                pose_provider=self.vision.sense if self.vision is not None else None,
                on_discrete_reorient=(
                    self.vision.reset_tracking if self.vision is not None else None
                ),
            )

        self.cube.holder = self.initial_holder
        if self.vision is not None:
            self.vision.roi_center_hint = self.cube.nominal_position.copy()

        self.compiler = MoveToArmCompiler(
            holder=self.cube.holder, free_park=self.cube.free_park
        )
        self.cube_acquired = bool(
            already_holding or self.task_spec.initial_mode == "already_holding"
        )
        self.scramble_sequence = self._build_scramble()
        self.executed_moves: list[str] = []
        self.execution_trace: list[dict[str, Any]] = []
        self._prepare_initial_state()

    def _build_scramble(self) -> list[str]:
        if self.scramble_moves_arg:
            return parse_moves(self.scramble_moves_arg)
        if self.scramble_steps <= 0 or not self.task_spec.requires_solved_cube:
            return []
        _, moves = CubeState.random_scramble(
            self.scramble_steps, seed=self.seed, allow_half_turns=True
        )
        return moves

    def _prepare_initial_state(self) -> None:
        if self.cube_acquired and not self.dummy:
            if self.cube.normalize_holding_posture():
                logger.info(
                    "Normalized tilted holding posture back to horizontal hold."
                )
            self.cube.sync_free_park_from_fk()
            self.cube.ensure_holder_grip(verify=False)
            if self.vision is not None:
                self.vision.roi_center_hint = self.cube.holder_centre()
                self.cube.sense_cube_pose("in_hand")
            else:
                self.cube.rebase_to_holder()

        self.compiler = MoveToArmCompiler(
            holder=self.cube.holder, free_park=self.cube.free_park
        )
        self.cube.cube = CubeState()
        if self.scramble_sequence and (self.cube_acquired or self.dummy):
            self._apply_initial_scramble_on_acquire()

    def _apply_initial_scramble_on_acquire(self) -> list[dict[str, Any]]:
        """Apply ``self.scramble_sequence`` once the cube is held in R2's gripper."""
        self.compiler = MoveToArmCompiler(
            holder=self.cube.holder, free_park=self.cube.free_park
        )
        self.cube.cube = CubeState()
        if not self.scramble_sequence:
            return []
        if self.no_scramble or self.dummy:
            self.cube.cube.apply_moves(self.scramble_sequence)
            return []
        logger.info(
            "Executing initial %d-move physical scramble on R2: %s",
            len(self.scramble_sequence),
            " ".join(self.scramble_sequence),
        )
        return self._execute_compiled("scramble", self.scramble_sequence)

    def _canonical_cube_state(self) -> CubeState:
        """Return ``self.cube.cube`` expressed in canonical center-fixed Singmaster frame."""
        canonical = self.cube.cube.copy()
        for ax_vec, qt in _UNROTATE_TO_CANONICAL.get(
            _mat_key(self.compiler.r_cube), ()
        ):
            canonical.rotate_whole_cube(ax_vec, qt)
        return canonical

    def _execute_compiled(
        self,
        phase: str,
        moves: list[str],
        *,
        allow_opposite_commute: bool = True,
    ) -> list[dict[str, Any]]:
        ops = self.compiler.execute_moves(
            self.cube,
            moves,
            allow_opposite_commute=allow_opposite_commute,
            verbose=True,
        )
        del ops
        new_rows: list[dict[str, Any]] = []
        for row in self.compiler.last_execution_trace:
            tagged = dict(row)
            tagged["op_index"] = len(self.execution_trace) + 1
            tagged["phase"] = phase
            self.execution_trace.append(tagged)
            new_rows.append(tagged)
        return new_rows

    def get_env_meta(self) -> dict[str, Any]:
        """Return runtime metadata matching :func:`env_runtime_contract`."""
        return env_runtime_contract(
            task=self.task_spec.name,
            seed=self.seed,
            scramble_steps=self.scramble_steps,
            pose_source=self.pose_source,
            dummy=self.dummy,
        )

    def get_task_language(self) -> str:
        """Return the task instruction string."""
        return self.task_spec.instruction

    def is_terminated(self) -> bool:
        """Return whether the native environment solve condition holds."""
        if not self.task_spec.requires_solved_cube:
            return False
        return bool(self.cube_acquired and self.cube.cube.is_solved())

    def _capture_views(self) -> dict[str, dict[str, Any]]:
        views: dict[str, dict[str, Any]] = {}
        has_cameras = bool(getattr(self.connection, "camera_names", ()))
        if not has_cameras:
            return views
        if self.vision is not None:
            with contextlib.suppress(Exception):
                self.vision.sync_fk_from_robot(holding_cube=self.cube_acquired)
        for cam in R2_CAMERA_NAMES:
            try:
                rgb = np.asarray(self.connection.get_camera(cam), dtype=np.uint8)
            except Exception:
                continue
            entry: dict[str, Any] = {"rgb": rgb}
            with contextlib.suppress(Exception):
                depth = self.connection.get_camera_depth(cam)
                if depth is not None:
                    entry["depth"] = np.asarray(depth, dtype=np.float32)
            if self.vision is not None:
                from robots.r2.vision import REAL_TO_SIM_CAMERA

                sim_name = REAL_TO_SIM_CAMERA[cam]
                K = self.vision.fk_model.camera_intrinsics(sim_name)
                T_w_c = self.vision.fk_model.camera_extrinsics_cv(sim_name)
                entry["camera_meta"] = {
                    "camera_name": cam,
                    "sim_camera_name": sim_name,
                    "intrinsic_K": K.tolist(),
                    "extrinsic_world_from_cam": T_w_c.tolist(),
                    "frame": "base_link",
                }
            views[cam] = entry
        return views

    def _render_hud(self) -> np.ndarray | None:
        if self.vision is not None:
            with contextlib.suppress(Exception):
                return np.asarray(
                    self.vision.render_multiview_hud(
                        use_cached=True, panel_size=(640, 480)
                    ),
                    dtype=np.uint8,
                )
        return None

    def _robot_state_snapshot(self) -> dict[str, Any]:
        try:
            health_dict = self.connection.diagnose().to_dict()
        except Exception as exc:
            health_dict = {
                "healthy": False,
                "level": FaultLevel.UNRECOVERABLE_FAULT.name,
                "error_message": str(exc),
            }
        raw = self.connection.get_state()
        report = self.cube.pose_report()
        pose_table: dict[str, Any] = {}
        for side in ("left", "right"):
            row = report[side]
            fk_pos = np.asarray(row["fk_position"], dtype=np.float64)
            rep_pos = np.asarray(row["reported_position"], dtype=np.float64)
            tgt_pos = np.asarray(row["start_target"], dtype=np.float64)
            pose_table[side] = {
                "fk_position_m": [round(float(v), 5) for v in fk_pos],
                "reported_tcp_m": [round(float(v), 5) for v in rep_pos],
                "start_target_m": [round(float(v), 5) for v in tgt_pos],
                "fk_vs_reported_mm": round(
                    float(np.linalg.norm(fk_pos - rep_pos) * 1000.0), 2
                ),
                "dist_to_start_mm": round(
                    float(np.linalg.norm(fk_pos - tgt_pos) * 1000.0), 2
                ),
            }
        l_open = float(np.asarray(raw.left_gripper_position).reshape(-1)[0])
        r_open = float(np.asarray(raw.right_gripper_position).reshape(-1)[0])
        return {
            "health": health_dict,
            "left_joint_positions": [
                round(float(v), 5)
                for v in np.asarray(raw.left_joint_positions).reshape(7)
            ],
            "right_joint_positions": [
                round(float(v), 5)
                for v in np.asarray(raw.right_joint_positions).reshape(7)
            ],
            "waist_positions": [
                round(float(v), 5) for v in np.asarray(raw.waist_positions).reshape(-1)
            ],
            "neck_positions": [
                round(float(v), 5) for v in np.asarray(raw.neck_positions).reshape(-1)
            ],
            "gripper_opening": {
                "left": round(l_open, 4),
                "right": round(r_open, 4),
            },
            "arms": pose_table,
        }

    def _cube_state_snapshot(self) -> dict[str, Any]:
        pos, rot = self.cube.cube_pose()
        canonical = self._canonical_cube_state()
        bars, matches = _alignment_stats(canonical)
        active_faces = MoveToArmCompiler._active_faces_summary(self.compiler.r_cube)
        dist_nom_mm = float(np.linalg.norm(pos - self.cube.nominal_position) * 1000.0)
        return {
            "acquired": self.cube_acquired,
            "holder": self.cube.holder,
            "free_park": self.cube.free_park,
            "pose_source": "dummy" if self.dummy else self.pose_source,
            "pose": _pose_dict(pos, rot),
            "nominal_center_m": [
                round(float(v), 5) for v in self.cube.nominal_position
            ],
            "dist_to_nominal_mm": round(dist_nom_mm, 2),
            "active_faces": active_faces,
            "is_solved": canonical.is_solved(),
            "facelet_string": canonical.to_facelet_string(),
            "pretty_net": canonical.to_pretty_net(),
            "solid_1x3_bars": bars,
            "center_matches": matches,
            "one_step_outcomes": _one_step_outcomes(canonical),
            "scramble_moves": list(self.scramble_sequence),
            "executed_moves": list(self.executed_moves),
            "stats": {
                "control_steps": self.cube.stats.control_steps,
                "vision_queries": self.cube.stats.vision_queries,
                "pickups_executed": self.cube.stats.pickups_executed,
                "twists_executed": self.cube.stats.twists_executed,
                "top_twists_executed": self.cube.stats.top_twists_executed,
                "side_twists_executed": self.cube.stats.side_twists_executed,
                "handoffs_executed": self.cube.stats.handoffs_executed,
                "reorients_executed": self.cube.stats.reorients_executed,
                "retries": self.cube.stats.retries,
            },
        }

    def observe(
        self, *, refresh_pose: bool = False, force_register: bool = False
    ) -> dict[str, Any]:
        """Return a synchronized robot, camera, HUD, and 3x3 cube snapshot."""
        if refresh_pose:
            if self.vision is not None:
                if self.cube_acquired:
                    self.vision.roi_center_hint = self.cube.holder_centre()
                stage = "vision_check" if force_register else "control"
                fused = self.vision.estimate_pose(
                    stage=stage, force_register=force_register
                )
                self.cube.cube_position = fused.pos_world.copy()
                self.cube.cube_rotation = fused.rot_world.copy()
                self.cube.stats.vision_queries += 1
            elif self.cube_acquired:
                self.cube.rebase_to_holder()

        views = self._capture_views()
        hud = self._render_hud()
        net_rgb = render_cube_net_rgb(self._canonical_cube_state())
        return {
            "task": self.task_spec.name,
            "task_language": self.task_spec.instruction,
            "terminated": self.is_terminated(),
            "truncated": False,
            "robot_state": self._robot_state_snapshot(),
            "cube_state": self._cube_state_snapshot(),
            "views": views,
            "vision_hud": hud,
            "cube_net": net_rgb,
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset symbolic scramble state without moving physical R2 arms unexpectedly."""
        del options
        if seed is not None:
            self.seed = int(seed)
            self.scramble_sequence = self._build_scramble()
        self.executed_moves.clear()
        self.execution_trace.clear()
        self.compiler = MoveToArmCompiler(
            holder=self.cube.holder, free_park=self.cube.free_park
        )
        self.cube.cube = CubeState()
        if self.scramble_sequence:
            self.cube.cube.apply_moves(self.scramble_sequence)
        snap = self.observe(refresh_pose=False)
        return snap, {"terminated": snap["terminated"]}

    def diagnose(self) -> dict[str, Any]:
        """Return detailed controller health and FK/TCP pose diagnostics."""
        return self._robot_state_snapshot()

    def recover_robot(self) -> dict[str, Any]:
        """Execute tiered R2 fault recovery and re-assert holder clamping when holding."""
        t0 = time.monotonic()
        if not self.dummy:
            status = self.connection.diagnose()
            if not status.healthy:
                ok = self.connection.clear_errors()
                if not ok:
                    ok = unlock_r2_robot(target_mode=R2_MODE_SERVOJ)
                if not ok:
                    raise R2CubeFault(
                        f"R2 recovery did not clear fault: {self.connection.diagnose().error_message}"
                    )
        if self.cube_acquired:
            self.cube.ensure_holder_grip(verify=False, force=True)
        return {
            "ok": True,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "health": self.connection.diagnose().to_dict(),
            "holder": self.cube.holder,
            "cube_acquired": self.cube_acquired,
        }

    def move_to_start(self) -> dict[str, Any]:
        """Move both R2 arms safely to the collision-free start pose with grippers open."""
        t0 = time.monotonic()
        self.cube.move_to_start()
        self.cube_acquired = False
        self.compiler = MoveToArmCompiler(
            holder=self.cube.holder, free_park=self.cube.free_park
        )
        return {
            "ok": True,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "holder": self.cube.holder,
            "free_park": self.cube.free_park,
        }

    def handoff_cube(
        self,
        *,
        move_start_first: bool = False,
        settle_after_grip_s: float = 0.0,
    ) -> dict[str, Any]:
        """Clamp the cube in the holding gripper, sense its 6D pose, and apply initial scramble."""
        t0 = time.monotonic()
        if move_start_first:
            self.cube.move_to_start()
        opening = self.cube.grip_cube()
        self.cube_acquired = True
        if settle_after_grip_s > 0.0 and self.vision is not None and not self.dummy:
            time.sleep(float(settle_after_grip_s))
        if self.vision is not None:
            self.vision.roi_center_hint = self.cube.holder_centre()
            pos, rot = self.cube.sense_cube_pose("in_hand")
        else:
            pos = self.cube.rebase_to_holder()
            _, rot = self.cube.cube_pose()
        scramble_trace = self._apply_initial_scramble_on_acquire()
        pos_after, rot_after = self.cube.cube_pose()
        return {
            "ok": True,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "holder": self.cube.holder,
            "free_park": self.cube.free_park,
            "grip_opening": round(float(opening), 4),
            "in_hand_pose": _pose_dict(pos, rot),
            "pose_after_scramble": _pose_dict(pos_after, rot_after),
            "scramble_ops_executed": len(scramble_trace),
        }

    def pickup_cube(self) -> dict[str, Any]:
        """Run four-stage autonomous tabletop visual pickup and midair handoff."""
        t0 = time.monotonic()
        if self.dummy:
            self.cube.holder = "left"
            self.cube.free_park = "top"
            self.cube.stats.pickups_executed += 1
            self.cube_acquired = True
            self._apply_initial_scramble_on_acquire()
            pos, rot = self.cube.cube_pose()
            return {
                "ok": True,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "holder": self.cube.holder,
                "in_hand_pose": _pose_dict(pos, rot),
            }
        info = self.cube.pickup_from_table()
        self.cube_acquired = True
        scramble_trace = self._apply_initial_scramble_on_acquire()
        return {
            "ok": True,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "pickup": info,
            "holder": self.cube.holder,
            "free_park": self.cube.free_park,
            "scramble_ops_executed": len(scramble_trace),
        }

    def recenter_cube(self) -> dict[str, Any]:
        """Run visual negative-feedback recentering toward ``(0.42, 0.00, 1.15) m``."""
        t0 = time.monotonic()
        pos_before, _ = self.cube.cube_pose()
        self.cube._recenter_cube_to_nominal_hold()
        pos_after, rot_after = self.cube.cube_pose()
        return {
            "ok": True,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "dist_before_mm": round(
                float(np.linalg.norm(pos_before - self.cube.nominal_position) * 1000.0),
                2,
            ),
            "dist_after_mm": round(
                float(np.linalg.norm(pos_after - self.cube.nominal_position) * 1000.0),
                2,
            ),
            "pose_after": _pose_dict(pos_after, rot_after),
        }

    def normalize_posture(self) -> dict[str, Any]:
        """Normalize a tilted holding posture back to horizontal hold."""
        t0 = time.monotonic()
        normalized = self.cube.normalize_holding_posture()
        self.cube.sync_free_park_from_fk()
        self.compiler.holder = self.cube.holder
        self.compiler.free_park = self.cube.free_park
        return {
            "ok": True,
            "normalized": bool(normalized),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "holder": self.cube.holder,
            "free_park": self.cube.free_park,
        }

    def compile_moves(
        self, moves: str | list[str], *, allow_opposite_commute: bool = True
    ) -> dict[str, Any]:
        """Preview 96-state DP compiled operations and symbolic post-state without motion."""
        tokens = parse_moves(moves)
        preview_compiler = MoveToArmCompiler(
            r_cube=self.compiler.r_cube.copy(),
            holder=self.cube.holder,
            free_park=self.cube.free_park,
        )
        ops = preview_compiler.compile_moves(
            tokens, allow_opposite_commute=allow_opposite_commute
        )
        preview_state = self._canonical_cube_state()
        preview_state.apply_moves(tokens)
        bars, matches = _alignment_stats(preview_state)
        handoffs = sum(
            1 for op in ops if op.kind in ("switch_holder", "reorient_handoff")
        )
        return {
            "ok": True,
            "moves": tokens,
            "num_moves": len(tokens),
            "num_compiled_ops": len(ops),
            "estimated_handoffs": handoffs,
            "compiled_ops": [
                {
                    "kind": op.kind,
                    "axis": op.axis,
                    "quarter_turns": op.quarter_turns,
                    "source_move": op.source_move,
                }
                for op in ops
            ],
            "preview_is_solved": preview_state.is_solved(),
            "preview_solid_1x3_bars": bars,
            "preview_center_matches": matches,
            "preview_facelet_string": preview_state.to_facelet_string(),
            "preview_pretty_net": preview_state.to_pretty_net(),
        }

    def apply_moves(
        self, moves: str | list[str], *, allow_opposite_commute: bool = True
    ) -> dict[str, Any]:
        """Compile ``moves`` with the 96-state DP compiler and execute closed-loop on R2."""
        if not self.cube_acquired:
            raise R2CubeFault(
                "Cube is not held yet; run handoff_cube or pickup_cube before apply_moves."
            )
        tokens = parse_moves(moves)
        if not tokens:
            raise ValueError("moves must contain at least one Singmaster move.")
        t0 = time.monotonic()
        rows = self._execute_compiled(
            "solve", tokens, allow_opposite_commute=allow_opposite_commute
        )
        self.executed_moves.extend(tokens)
        canonical = self._canonical_cube_state()
        bars, matches = _alignment_stats(canonical)
        return {
            "ok": True,
            "moves_executed": tokens,
            "ops_executed": len(rows),
            "trace": rows,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "holder_after": self.cube.holder,
            "free_park_after": self.cube.free_park,
            "is_solved": canonical.is_solved(),
            "terminated": self.is_terminated(),
            "solid_1x3_bars": bars,
            "center_matches": matches,
            "facelet_after": canonical.to_facelet_string(),
        }

    def twist_top(self, quarter_turns: int = -1) -> dict[str, Any]:
        """Twist the current world ``+Z`` top face by ``quarter_turns * 90 deg``."""
        if quarter_turns not in (-2, -1, 1, 2):
            raise ValueError(
                f"quarter_turns must be -2, -1, 1, or 2, got {quarter_turns!r}."
            )
        t0 = time.monotonic()
        active_top = MoveToArmCompiler._active_faces_summary(self.compiler.r_cube)[
            "top(+z)"
        ]
        suffix = {1: "'", -1: "", 2: "2", -2: "2"}[int(quarter_turns)]
        move_tok = f"{active_top}{suffix}"
        self.cube.twist_top(int(quarter_turns))
        self.compiler.holder = self.cube.holder
        self.compiler.free_park = self.cube.free_park
        self.executed_moves.append(move_tok)
        return {
            "ok": True,
            "primitive": "twist_top",
            "quarter_turns": int(quarter_turns),
            "effective_move": move_tok,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "holder": self.cube.holder,
            "free_park": self.cube.free_park,
            "is_solved": self.cube.cube.is_solved(),
            "terminated": self.is_terminated(),
        }

    def twist_side(self, quarter_turns: int = -1) -> dict[str, Any]:
        """Twist the outer ``-Y``/``+Y`` side face exposed to the free gripper."""
        if quarter_turns not in (-2, -1, 1, 2):
            raise ValueError(
                f"quarter_turns must be -2, -1, 1, or 2, got {quarter_turns!r}."
            )
        t0 = time.monotonic()
        faces = MoveToArmCompiler._active_faces_summary(self.compiler.r_cube)
        side_key = "right_side(-y)" if self.cube.holder == "left" else "left_side(+y)"
        active_side = faces[side_key]
        suffix = {1: "'", -1: "", 2: "2", -2: "2"}[int(quarter_turns)]
        move_tok = f"{active_side}{suffix}"
        self.cube.twist_side(int(quarter_turns))
        self.compiler.holder = self.cube.holder
        self.compiler.free_park = self.cube.free_park
        self.executed_moves.append(move_tok)
        return {
            "ok": True,
            "primitive": "twist_side",
            "quarter_turns": int(quarter_turns),
            "effective_move": move_tok,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "holder": self.cube.holder,
            "free_park": self.cube.free_park,
            "is_solved": self.cube.cube.is_solved(),
            "terminated": self.is_terminated(),
        }

    def switch_holder(self) -> dict[str, Any]:
        """Transfer the cube hold to the opposite gripper in place (0-deg rotation)."""
        t0 = time.monotonic()
        before = self.cube.holder
        self.cube.switch_holder()
        self.compiler.holder = self.cube.holder
        self.compiler.free_park = self.cube.free_park
        return {
            "ok": True,
            "primitive": "switch_holder",
            "holder_before": before,
            "holder_after": self.cube.holder,
            "free_park_after": self.cube.free_park,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    def reorient_handoff(
        self, axis: str = "y", quarter_turns: int = 1
    ) -> dict[str, Any]:
        """Rotate the whole cube by ``quarter_turns * 90 deg`` about ``axis`` and hand off."""
        if axis not in ("x", "y"):
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}.")
        if quarter_turns not in (-1, 1):
            raise ValueError(f"quarter_turns must be -1 or 1, got {quarter_turns!r}.")
        t0 = time.monotonic()
        before = self.cube.holder
        self.cube.reorient_handoff(axis, int(quarter_turns))
        self.compiler.r_cube = (
            _rot90_mat(axis, int(quarter_turns)) @ self.compiler.r_cube
        )
        self.compiler.holder = self.cube.holder
        self.compiler.free_park = self.cube.free_park
        return {
            "ok": True,
            "primitive": "reorient_handoff",
            "axis": axis,
            "quarter_turns": int(quarter_turns),
            "holder_before": before,
            "holder_after": self.cube.holder,
            "free_park_after": self.cube.free_park,
            "active_faces": MoveToArmCompiler._active_faces_summary(
                self.compiler.r_cube
            ),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    def get_camera_meta(self, camera_name: str) -> dict[str, Any]:
        """Return camera intrinsics and extrinsics for ``camera_name``."""
        if camera_name not in R2_CAMERA_NAMES:
            raise ValueError(
                f"Unknown R2 camera {camera_name!r}; expected one of {R2_CAMERA_NAMES}."
            )
        if self.vision is not None:
            from robots.r2.vision import REAL_TO_SIM_CAMERA

            with contextlib.suppress(Exception):
                self.vision.sync_fk_from_robot(holding_cube=self.cube_acquired)
            sim_name = REAL_TO_SIM_CAMERA[camera_name]
            K = self.vision.fk_model.camera_intrinsics(sim_name)
            return {
                "camera_name": camera_name,
                "sim_camera_name": sim_name,
                "intrinsic_K": K.tolist(),
                "extrinsic_world_from_cam": self.vision.fk_model.camera_extrinsics_cv(
                    sim_name
                ).tolist(),
                "frame": "base_link",
            }
        return {"camera_name": camera_name, "frame": "base_link"}

    def render_camera(self, camera_name: str, *, depth: bool = False) -> Any:
        """Render one named R2 view (``head``, ``wrist_left``, ``wrist_right``, ``hud``, ``net``)."""
        if camera_name == "net":
            return render_cube_net_rgb(self._canonical_cube_state())
        if camera_name == "hud":
            hud = self._render_hud()
            return (
                hud
                if hud is not None
                else render_cube_net_rgb(self._canonical_cube_state())
            )
        if camera_name not in R2_CAMERA_NAMES:
            raise ValueError(
                f"Unsupported camera_name {camera_name!r}; expected {(*R2_CAMERA_NAMES, 'hud', 'net')}."
            )
        rgb = np.asarray(self.connection.get_camera(camera_name), dtype=np.uint8)
        if not depth:
            return rgb
        d = self.connection.get_camera_depth(camera_name)
        return {
            "rgb": rgb,
            "depth": None if d is None else np.asarray(d, dtype=np.float32),
        }

    def get_hud_frames(self) -> list[np.ndarray]:
        """Return and clear accumulated 2x2 FoundationPose HUD frames for episode video."""
        if self.vision is None or not self.vision.hud_frames:
            return []
        frames = [np.asarray(f, dtype=np.uint8) for f in self.vision.hud_frames]
        self.vision.hud_frames.clear()
        return frames

    def request_stop(self) -> dict[str, Any]:
        """Hold active joints in place immediately."""
        with contextlib.suppress(Exception):
            self.connection.hold()
        return {"stop_requested": True}

    def close(self) -> None:
        """Hold joints and release FoundationPose, MuJoCo, and RFrame resources safely."""
        with deferred_interrupts():
            with contextlib.suppress(Exception):
                self.connection.hold()
            if self.vision is not None:
                with contextlib.suppress(Exception):
                    self.vision.close()
                self.vision = None
            with contextlib.suppress(Exception):
                self.connection.disconnect()


class R2EnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """RPC facade dispatching R2 EGL/FoundationPose operations on the main thread."""

    def __init__(self, env: R2CubeService) -> None:
        self._env = env
        super().__init__()

    def _dispatch_main_thread(
        self,
        method: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> Any:
        if method == "env.request_stop":
            return self.request_stop()
        return super()._dispatch_main_thread(
            method, args, kwargs, session_id=session_id
        )

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc.update(
            {
                "env.observe": self.observe,
                "env.diagnose": self.diagnose,
                "env.recover_robot": self.recover_robot,
                "env.move_to_start": self.move_to_start,
                "env.handoff_cube": self.handoff_cube,
                "env.pickup_cube": self.pickup_cube,
                "env.recenter_cube": self.recenter_cube,
                "env.normalize_posture": self.normalize_posture,
                "env.compile_moves": self.compile_moves,
                "env.apply_moves": self.apply_moves,
                "env.twist_top": self.twist_top,
                "env.twist_side": self.twist_side,
                "env.switch_holder": self.switch_holder,
                "env.reorient_handoff": self.reorient_handoff,
                "env.get_hud_frames": self.get_hud_frames,
                "env.request_stop": self.request_stop,
            }
        )
        self._readonly_methods.difference_update(
            {"env.render_camera", "env.get_camera_meta"}
        )
        self._readonly_methods.update({"env.compile_moves"})

    def _dispatch(
        self,
        method: str,
        args: Any,
        kwargs: Any,
        *,
        session_id: str | None = None,
    ) -> Any:
        if method == "env.request_stop":
            return self.request_stop()
        return super()._dispatch(method, args, kwargs, session_id=session_id)

    def get_env_meta(self) -> dict[str, Any]:
        """Return R2 environment launch metadata."""
        return self._env.get_env_meta()

    def get_task_language(self) -> str:
        """Return the active task instruction."""
        return self._env.get_task_language()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset symbolic scramble state without moving physical R2 arms."""
        return self._env.reset(seed=seed, options=options)

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Execute a Singmaster move token passed as ``action``."""
        result = self._env.apply_moves(str(action))
        obs = self._env.observe(refresh_pose=False)
        term = bool(obs["terminated"])
        return obs, (1.0 if term else 0.0), term, False, result

    def chunk_step(
        self, actions: Any, *, return_all_frames: bool = False
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Execute a batch of Singmaster move tokens."""
        del return_all_frames
        moves = [str(a) for a in actions]
        result = self._env.apply_moves(moves)
        obs = self._env.observe(refresh_pose=False)
        term = bool(obs["terminated"])
        return obs, (1.0 if term else 0.0), term, False, result

    def get_camera_meta(self, camera_name: str) -> dict[str, Any]:
        """Return camera intrinsics and extrinsics."""
        return self._env.get_camera_meta(camera_name)

    def render_camera(self, camera_name: str, *, depth: bool = False) -> Any:
        """Render a camera, HUD, or cube net frame."""
        return self._env.render_camera(camera_name, depth=depth)

    def observe(
        self, *, refresh_pose: bool = False, force_register: bool = False
    ) -> dict[str, Any]:
        """Capture a synchronized R2 observation."""
        return self._env.observe(
            refresh_pose=refresh_pose, force_register=force_register
        )

    def diagnose(self) -> dict[str, Any]:
        """Return controller health and FK/TCP pose diagnostics."""
        return self._env.diagnose()

    def recover_robot(self) -> dict[str, Any]:
        """Execute tiered fault recovery and re-assert holder clamping."""
        return self._env.recover_robot()

    def move_to_start(self) -> dict[str, Any]:
        """Move both R2 arms safely to the start pose."""
        return self._env.move_to_start()

    def handoff_cube(
        self,
        *,
        move_start_first: bool = False,
        settle_after_grip_s: float = 0.0,
    ) -> dict[str, Any]:
        """Clamp the cube in the holding gripper and sense its initial 6D pose."""
        return self._env.handoff_cube(
            move_start_first=move_start_first,
            settle_after_grip_s=settle_after_grip_s,
        )

    def pickup_cube(self) -> dict[str, Any]:
        """Run four-stage autonomous tabletop visual pickup."""
        return self._env.pickup_cube()

    def recenter_cube(self) -> dict[str, Any]:
        """Run visual pad-slip recentering."""
        return self._env.recenter_cube()

    def normalize_posture(self) -> dict[str, Any]:
        """Normalize tilted holding posture back to horizontal hold."""
        return self._env.normalize_posture()

    def compile_moves(
        self, moves: str | list[str], *, allow_opposite_commute: bool = True
    ) -> dict[str, Any]:
        """Preview 96-state DP compiled operations and post-state."""
        return self._env.compile_moves(
            moves, allow_opposite_commute=allow_opposite_commute
        )

    def apply_moves(
        self, moves: str | list[str], *, allow_opposite_commute: bool = True
    ) -> dict[str, Any]:
        """Compile and execute Singmaster moves closed-loop on R2."""
        return self._env.apply_moves(
            moves, allow_opposite_commute=allow_opposite_commute
        )

    def twist_top(self, quarter_turns: int = -1) -> dict[str, Any]:
        """Twist the current world ``+Z`` top face."""
        return self._env.twist_top(quarter_turns)

    def twist_side(self, quarter_turns: int = -1) -> dict[str, Any]:
        """Twist the outer ``-Y``/``+Y`` side face."""
        return self._env.twist_side(quarter_turns)

    def switch_holder(self) -> dict[str, Any]:
        """Transfer the cube hold to the opposite gripper in place."""
        return self._env.switch_holder()

    def reorient_handoff(
        self, axis: str = "y", quarter_turns: int = 1
    ) -> dict[str, Any]:
        """Rotate the whole cube 90 degrees and hand off."""
        return self._env.reorient_handoff(axis=axis, quarter_turns=quarter_turns)

    def get_hud_frames(self) -> list[np.ndarray]:
        """Return accumulated 2x2 HUD frames for video export."""
        return self._env.get_hud_frames()

    def request_stop(self) -> dict[str, Any]:
        """Hold active R2 joints immediately."""
        return self._env.request_stop()

    def close(self) -> None:
        """Close the underlying R2 cube service."""
        self._env.close()


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ``python -m robots.r2.env_server``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(R2_TASKS), default="solve_held")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scramble-steps", type=int, default=4)
    parser.add_argument("--scramble-moves", default=None)
    parser.add_argument("--no-scramble", action="store_true")
    parser.add_argument(
        "--pose-source", choices=R2_POSE_SOURCES, default="foundationpose"
    )
    parser.add_argument("--holder", choices=("left", "right"), default="left")
    parser.add_argument("--already-holding", action="store_true")
    parser.add_argument("--unlock", action="store_true")
    parser.add_argument("--urdf", default=None)
    parser.add_argument("--foundationpose-dir", default=None)
    parser.add_argument("--table-height", type=float, default=0.90)
    parser.add_argument("--lingbot-depth", action="store_true")
    parser.add_argument("--lingbot-depth-cameras", default="head_camera")
    parser.add_argument("--no-fast-vision-skip", action="store_true")
    parser.add_argument("--skip-neck-align", action="store_true")
    parser.add_argument("--speed-scale", type=float, default=1.0)
    parser.add_argument("--hold-opening", type=float, default=0.0)
    parser.add_argument("--pad-depth", type=float, default=0.073)
    parser.add_argument("--verify-grip", action="store_true")
    parser.add_argument("--no-stream-arcs", action="store_true")
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8120)
    parser.add_argument("--transport", choices=("http", "socket"), default="http")
    parser.add_argument("--parent-watch", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Start the R2 Rubik's Cube RPC server."""
    args = build_arg_parser().parse_args(argv)
    cube_cfg = R2CubeRealConfig(
        hold_opening=args.hold_opening,
        pad_depth=args.pad_depth,
        speed_scale=args.speed_scale,
        stream_arcs=not bool(args.no_stream_arcs),
        verify_grip=bool(args.verify_grip),
        ik_restarts=16 if args.dummy else 64,
        settle_s=0.001 if args.dummy else 0.15,
    )
    service = R2CubeService(
        task=args.task,
        seed=args.seed,
        scramble_steps=args.scramble_steps,
        scramble_moves=args.scramble_moves,
        no_scramble=args.no_scramble,
        pose_source=args.pose_source,
        holder=args.holder,
        already_holding=args.already_holding,
        unlock=args.unlock,
        urdf_path=args.urdf,
        foundationpose_dir=args.foundationpose_dir,
        table_height=args.table_height,
        lingbot_depth=args.lingbot_depth,
        lingbot_depth_cameras=tuple(
            c.strip() for c in str(args.lingbot_depth_cameras).split(",") if c.strip()
        ),
        fast_vision_skip=not bool(args.no_fast_vision_skip),
        skip_neck_align=args.skip_neck_align,
        dummy=args.dummy,
        cube_config=cube_cfg,
    )
    facade = R2EnvFacade(service)
    try:
        facade.serve(
            host=args.host,
            port=args.port,
            transport=args.transport,
            parent_watch=args.parent_watch,
        )
    except KeyboardInterrupt:
        pass
    finally:
        facade.close()


if __name__ == "__main__":
    main()
