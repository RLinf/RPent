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

"""RoboCasaPrimitives — action primitives, perception, and VLA execution for RoboCasa."""

import os
from functools import partial
from typing import Annotated

import numpy as np
from pydantic import Field

from robots.robocasa.rldx_skill import RLDXSkill
from rpent.spatial.orientation import quat_to_rotmat, rotmat_to_rpy, to_wxyz
from rpent.tools import ToolResult, tool
from rpent.tools.motion import positive_finite, servo_move_to

OSC_POS_SCALE = 0.05  # action 1.0 -> 0.05 m target delta
OSC_ROT_SCALE = 0.5  # action 1.0 -> 0.5 rad
_RLDX_MAX_CHUNKS = Annotated[
    int,
    Field(
        strict=True,
        ge=1,
        le=200,
        description="Maximum number of action-model chunks to predict and execute (default 70, max 200).",
        json_schema_extra={"default": 70},
    ),
]


class RoboCasaPrimitives:
    def __init__(
        self,
        env_client,
        workdir,
        hi_res,
        vla_client=None,
        check_cancelled=None,
        allow_reset: bool | None = None,
    ):
        self.env = env_client
        self.workdir = workdir
        self.hi_res = hi_res
        # Cancellation checkpoint callback (e.g. Toolkit.raise_if_cancelled),
        # invoked before long-running env.step loops so an interrupted tool
        # operation stops promptly instead of draining the whole episode.
        self._check_cancelled = check_cancelled
        # World maps (per-pixel world xyz) are dumped EVERY step — they are how the agent
        # localizes every object, so they are never optional. Disk is bounded by keeping only
        # the last `_keep_heavy` steps' heavy npy on disk (pruned in dump_state) + each
        # launcher's per-cell workdir cleanup.
        self._keep_heavy = int(os.environ.get("RLDX_KEEP_HEAVY_NPY", "25"))
        # reset (restart the episode) is ONLY legitimate in EXPLORE mode (reset-based recipe
        # search). It is FORBIDDEN in multi-seed / matched-scene evaluation (a give-up-and-
        # restart). Gated by RLDX_ALLOW_RESET (default 0 = off); explore runs opt in.
        self._allow_reset = (
            bool(int(os.environ.get("RLDX_ALLOW_RESET", "0")))
            if allow_reset is None
            else bool(allow_reset)
        )
        os.makedirs(workdir, exist_ok=True)
        self.env.reset()
        self._fwd_offset = None  # world_forward_heading = base_yaw + offset
        self._cam_meta_cache = {}
        self._rldx = RLDXSkill(
            self.env, vla_client=vla_client, check_cancelled=check_cancelled
        )
        # "mid-call" desync guard: True whenever a NON-VLA primitive (move/navigate/
        # manual grasp) or a reset has stepped the env since the last rldx_skill call.
        # The next rldx_skill then reseeds its per-sim-step frame history (else the VLA
        # sees a pre-manual history stitched onto a post-manual current frame -> OOD).
        # Consecutive VLA calls with NO manual step in between keep history continuity.
        self._vla_desync = True
        # Recording (off by default — zero overhead when not recording)
        self._recording = False
        self._frames = []

    # ---- recording methods ----
    def start_recording(self):
        self._recording = True
        self._frames = []

    def record_frame(self, img=None):
        """Snapshot the current agentview to the frame buffer, if recording."""
        if img is None:
            img = self.env.render_camera(
                camera_name="agentview",
                height=256,
                width=256,
                depth=False,
            )
            img = np.asarray(img, dtype=np.uint8)
            img = np.ascontiguousarray(img)
        self._frames.append(img)

    def recorded_frame_count(self) -> int:
        return len(self._frames)

    def frame_slice(self, start: int) -> list[np.ndarray]:
        return list(self._frames[int(start) :])

    def stop_recording(self) -> list[np.ndarray]:
        frames = list(self._frames)
        self._recording = False
        self._frames = []
        return frames

    # ---- action helpers ----
    def execute_action(self, values: list[float]) -> ToolResult:
        """Execute one native action and invalidate the VLA frame history."""
        action = self.env.validate_action(values)
        if self._check_cancelled is not None:
            self._check_cancelled()
        self._vla_desync = True
        self.env.step(action)
        if self._recording:
            self.record_frame()
        return ToolResult(data={"executed_steps": 1})

    def _zero(self, base_mode=-1.0):
        a = np.zeros(12)
        a[11] = base_mode
        return a

    def _hold_gripper_val(self, g):
        # +1 close/hold, -1 open
        return float(np.clip(g, -1, 1))

    def _resolve_grip(self, gripper: float | str | None, target_q: float) -> float:
        """Hold the starting finger width or apply a bounded close-velocity command."""
        if isinstance(gripper, str) or gripper is None:
            current_q = float(self.env.gripper_qpos[0])
            return float(np.clip(60.0 * (current_q - target_q), -1.0, 1.0))
        grip_val = float(gripper)
        if not np.isfinite(grip_val):
            raise ValueError(f"gripper must be finite, got {gripper!r}")
        return self._hold_gripper_val(grip_val)

    def _step_arm(self, dpos=(0, 0, 0), drot=(0, 0, 0), gripper=-1.0, n=1):
        a = self._zero(base_mode=-1.0)
        a[0:3] = np.clip(np.asarray(dpos) / OSC_POS_SCALE, -1, 1)
        a[3:6] = np.clip(np.asarray(drot) / OSC_ROT_SCALE, -1, 1)
        a[6] = self._hold_gripper_val(gripper)
        for _ in range(n):
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        return self.env.eef_pos

    # ---- Phase 2: move_to ----
    def _read_position(self) -> np.ndarray:
        return self.env.eef_pos

    def _step_towards(
        self,
        error: np.ndarray,
        _yaw_error: float | None,
        *,
        step_clip: float,
        fixed_grip: float | None,
        target_q: float,
    ) -> None:
        if self._check_cancelled is not None:
            self._check_cancelled()
        distance = float(np.linalg.norm(error))
        delta = error if distance <= step_clip else (error / distance) * step_clip
        # PandaOmron OSC takes base-frame commands and travels about 0.015 m
        # per unit action in one control step.
        base_rot = quat_to_rotmat(to_wxyz(self.env.base_quat, "xyzw"))
        arm = (base_rot.T @ delta) / 0.015
        action = self._zero()
        action[:3] = arm / max(1.0, float(np.max(np.abs(arm))))
        action[6] = (
            fixed_grip
            if fixed_grip is not None
            else self._resolve_grip("hold", target_q)
        )
        self.env.step(action)
        if self._recording:
            self.record_frame()

    @tool
    def move_to(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        gripper: float | str = "hold",
        step_clip: float = 0.02,
        max_steps: int = 200,
        tol: float = 0.012,
    ) -> ToolResult:
        """Scripted EEF servo to a world-frame XYZ target via the OSC controller. Holds pitch/yaw orientation (use rotate_pitch to reorient). gripper='hold' (DEFAULT) maintains current finger width — carry-safe without crushing small objects. Pass +1 to close, -1 to open. NEVER command a single move_to with |dxyz| > 0.30 — OSC flips IK; split long traversal into 2-3 mid waypoints at carry z.

        Args:
            xyz: World-frame target [x, y, z] in meters
            gripper: Gripper: +1 close, -1 open, or 'hold' to maintain current finger width (default 'hold')
            step_clip: Per-step dxyz cap, m (default 0.02)
            max_steps: Step budget (default 200)
            tol: Position tolerance, m (default 0.012)
        """
        self._vla_desync = True
        step_clip = positive_finite(step_clip, "step_clip")
        target_q = float(self.env.gripper_qpos[0])
        fixed_grip = None
        if gripper is not None and not isinstance(gripper, str):
            fixed_grip = self._resolve_grip(gripper, target_q)

        outcome = servo_move_to(
            xyz,
            read_position=self._read_position,
            step_towards=partial(
                self._step_towards,
                step_clip=step_clip,
                fixed_grip=fixed_grip,
                target_q=target_q,
            ),
            max_steps=max_steps,
            pos_tol=tol,
        )
        return ToolResult(
            data={
                "ok": outcome.reached,
                "reached": outcome.reached,
                "move_status": outcome.status,
                "steps": outcome.steps_used,
                "final_dist": outcome.position_error_m,
                "eef": outcome.final_xyz,
                "gripper_qpos": round(float(self.env.gripper_qpos[0]), 4),
            }
        )

    @tool
    def move_delta(
        self,
        dxyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        gripper: float | str = "hold",
        step_clip: float = 0.02,
        max_steps: int = 80,
    ) -> ToolResult:
        """Relative EEF displacement from the current position. Computes target = current_eef + dxyz and delegates to move_to. Use for small adjustments (micro-align for grasp, approach). gripper='hold' (DEFAULT) maintains current finger width.

        Args:
            dxyz: Relative displacement [dx, dy, dz] in meters
            gripper: Gripper: +1 close, -1 open, or 'hold' (default 'hold')
            step_clip: Per-step dxyz cap, m (default 0.02)
            max_steps: Step budget (default 80)
        """
        self._vla_desync = True
        return self.move_to(
            self.env.eef_pos + np.asarray(dxyz), gripper, step_clip, max_steps
        )

    @tool
    def rotate_pitch(
        self, target_pitch: float = 0.6, gripper: float = 1, n: int = 12
    ) -> ToolResult:
        """Tilt the wrist forward (axis-angle about the control X-axis). This pitches the gripper down/up. Holds xyz fixed. Use before threading the gripper into a narrow opening whose front face normal is along world +/-y.

        Args:
            target_pitch: Absolute pitch target, radians (clamped +/-1.5; default 0.6)
            gripper: Gripper command held during rotation (default +1)
            n: Number of env steps for the rotation (default 12)
        """
        self._vla_desync = True
        per = float(np.clip(target_pitch, -1.5, 1.5)) / n
        for _ in range(n):
            self._step_arm(drot=(per, 0, 0), gripper=gripper, n=1)
        return ToolResult(data={"ok": True, "eef": self.env.eef_pos.tolist()})

    @tool
    def set_gripper(self, gripper: float = 1, steps: int = 10) -> ToolResult:
        """Hold the current EEF pose and drive the gripper command for `steps` env steps. Use to firm up a grip mid-carry or to actively open/close the gripper.

        Args:
            gripper: Gripper command: +1 close, -1 open (default +1)
            steps: Number of env steps to hold (default 10)
        """
        self._vla_desync = True
        g = self._hold_gripper_val(gripper)
        a = self._zero()
        a[6] = g
        for _ in range(steps):
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        return ToolResult(
            data={"ok": True, "gripper_qpos": self.env.gripper_qpos.tolist()}
        )

    @tool
    def release(self, steps: int = 10) -> ToolResult:
        """Open the gripper for `steps` env steps while holding EEF in place. Delegates to set_gripper(-1.0, steps=steps). Use to drop a grasped object.

        Args:
            steps: Number of env steps (default 10)
        """
        return self.set_gripper(-1.0, steps=steps)

    # ---- Phase 4: scripted grasp ----
    @tool
    def scripted_grasp(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        approach_z: float = 0.1,
        grasp_z_offset: float = 0.0,
        step_clip: float = 0.02,
    ) -> ToolResult:
        """Coarse scripted grasp sequence: open -> hover above target -> descend -> close -> lift. A fallback when the VLA closed-loop grasp is unavailable. For hard objects prefer rldx_arm. approach_z and grasp_z_offset are RELATIVE offsets from the target xyz.

        Args:
            xyz: World-frame grasp target [x, y, z] in meters
            approach_z: Z offset above target before descent, m (default 0.10)
            grasp_z_offset: Z offset at grasp point (default 0.0; negative = below target)
            step_clip: Per-step dxyz cap during descent, m (default 0.02)
        """
        t = np.asarray(xyz, dtype=np.float64)
        self.set_gripper(-1.0, steps=4)
        r = self.move_to(t + [0, 0, approach_z], gripper=-1.0, step_clip=step_clip)
        if not r.data["ok"]:
            return ToolResult(data={**r.data, "stage": "approach"})
        r = self.move_to(
            t + [0, 0, grasp_z_offset], gripper=-1.0, step_clip=0.012, tol=0.01
        )
        if not r.data["ok"]:
            return ToolResult(data={**r.data, "stage": "descent"})
        self.set_gripper(+1.0, steps=14)
        r = self.move_to(t + [0, 0, approach_z + 0.05], gripper="hold", step_clip=0.015)
        if not r.data["ok"]:
            return ToolResult(data={**r.data, "stage": "lift"})
        return ToolResult(
            data={
                "ok": True,
                "gripper_qpos": self.env.gripper_qpos.tolist(),
                "eef": self.env.eef_pos.tolist(),
            }
        )

    # ---- Phase 3: navigation ----
    def _base_pose(self):
        o = self.env.current_raw_obs
        return (
            np.asarray(o["robot0_base_pos"], dtype=np.float64),
            np.asarray(o["robot0_base_quat"], dtype=np.float64),
        )

    @tool
    def move_base(
        self,
        forward: float = 0,
        lateral: float = 0,
        turn: float = 0,
        steps: int = 10,
        gripper: float | str = "hold",
    ) -> ToolResult:
        """Raw base velocity commands in the robot's LOCAL frame. +forward = drive forward, +lateral = strafe right, +turn = rotate CCW (yaw). All values clamped [-1, 1]. Use move_base for fine base adjustments near a target; use navigate_to for long-range navigation. gripper='hold' (DEFAULT) maintains finger width while driving.

        Args:
            forward: Forward velocity, [-1, 1] (default 0)
            lateral: Lateral / strafe velocity, [-1, 1] (default 0)
            turn: Yaw rotation velocity, [-1, 1] (default 0)
            steps: Number of env steps (default 10)
            gripper: Gripper while driving: +1 close, -1 open, or 'hold' (default 'hold')
        """
        self._vla_desync = True
        target_q = float(self.env.gripper_qpos[0])
        a = self._zero(base_mode=1.0)
        a[7:10] = [
            np.clip(forward, -1, 1),
            np.clip(lateral, -1, 1),
            np.clip(turn, -1, 1),
        ]
        bp0, _ = self._base_pose()
        for _ in range(steps):
            a[6] = self._resolve_grip(gripper, target_q)
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        bp1, _ = self._base_pose()
        return ToolResult(
            data={
                "ok": True,
                "base_moved": (bp1 - bp0).tolist(),
                "base_pos": bp1.tolist(),
            }
        )

    def _yaw(self) -> float:
        rot = quat_to_rotmat(
            to_wxyz(self.env.current_raw_obs["robot0_base_quat"], "xyzw")
        )
        return float(rotmat_to_rpy(rot, orthogonalize=False)[2])

    def _calibrate_forward(self, gripper=1.0):
        """Drive forward briefly, measure the WORLD direction the base actually goes,
        so navigate_to can steer regardless of the base->world frame offset."""
        p0, _ = self._base_pose()
        y0 = self._yaw()
        a = self._zero(base_mode=1.0)
        a[6] = self._hold_gripper_val(gripper)
        a[7] = 1.0
        for _ in range(6):
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        p1, _ = self._base_pose()
        disp = (p1 - p0)[:2]
        if np.linalg.norm(disp) > 0.005:
            self._fwd_offset = np.arctan2(disp[1], disp[0]) - y0
        else:
            self._fwd_offset = 0.0
        return self._fwd_offset

    @tool
    def navigate_to(
        self,
        xy: Annotated[list[float], Field(min_length=2, max_length=2)],
        tol: float = 0.2,
        max_steps: int = 300,
        gripper: float | str = "hold",
    ) -> ToolResult:
        """Drive the mobile base toward a WORLD (x, y) target. Online-calibrates the base forward-heading, then turns to face + drives forward closed-loop. Holds the arm in place. gripper='hold' (DEFAULT) maintains current finger width while driving (carry-safe). Use tol = expected approach distance + object radius.

        Args:
            xy: World-frame target [x, y] in meters (z ignored if provided)
            tol: Distance threshold to stop, m (default 0.20)
            max_steps: Step budget (default 300)
            gripper: Gripper while driving: +1 close, -1 open, or 'hold' (default 'hold')
        """
        self._vla_desync = True
        target = np.asarray(xy[:2], dtype=np.float64)
        target_q = float(self.env.gripper_qpos[0])
        if self._fwd_offset is None:
            self._calibrate_forward(self._resolve_grip(gripper, target_q))
        start = self._base_pose()[0][:2].copy()
        for i in range(max_steps):
            bp, _ = self._base_pose()
            to = target - bp[:2]
            dist = float(np.linalg.norm(to))
            if dist < tol:
                moved = float(np.linalg.norm(bp[:2] - start))
                return ToolResult(
                    data={
                        "ok": True,
                        "steps": i,
                        "final_dist": dist,
                        "moved": moved,
                        "start_pos": start.tolist(),
                        "base_pos": bp.tolist(),
                    }
                )
            world_dir = np.arctan2(to[1], to[0])
            cur_forward = self._yaw() + self._fwd_offset
            dyaw = (world_dir - cur_forward + np.pi) % (2 * np.pi) - np.pi
            a = self._zero(base_mode=1.0)
            a[6] = self._resolve_grip(gripper, target_q)
            if abs(dyaw) > 0.30:  # turn to face the target
                a[9] = float(np.sign(dyaw))
            else:  # drive forward + small steer
                a[7] = 1.0
                a[9] = float(np.clip(dyaw * 1.5, -0.4, 0.4))
            if self._check_cancelled is not None:
                self._check_cancelled()
            self.env.step(a)
            if self._recording:
                self.record_frame()
        bp, _ = self._base_pose()
        moved = float(np.linalg.norm(bp[:2] - start))
        # stuck = ran out of steps having barely moved (rammed a fixture, no path-planning)
        return ToolResult(
            data={
                "ok": False,
                "steps": max_steps,
                "final_dist": float(np.linalg.norm(target - bp[:2])),
                "moved": moved,
                "stuck": moved < 0.12,
                "start_pos": start.tolist(),
                "base_pos": bp.tolist(),
            }
        )

    def dump_success_criteria(self):
        """Return this task's EXACT success condition text (the env's _check_success +
        the helper/fixture predicates it calls), so the agent knows WHAT counts as done.
        This is the success LOGIC (conditions on named objects/fixtures + thresholds) —
        it does NOT reveal GT object COORDINATES (the agent still localizes every object
        from perception). The caller writes it to the run's EnvState."""
        return self.env.get_success_criteria_text()

    def task_progress(self):
        """NUMERIC progress signal toward this task's success — generic for ALL tasks.
        The state json only exposes the final `success` bool; an agent driving a task
        whose success is a COUNTER/THRESHOLD (washed_time>=25, success_time>=5) or a set
        of sub-predicates (gripper_obj_far, is_dishwasher_closed, contact_check) is then
        flying blind — it can't tell water-on from water-off, or 3/25 from 24/25.
        We surface the env's OWN intermediate quantities WITHOUT hand-coding any task:
          1) self.<attr> int/float/bool COUNTERS/FLAGS referenced in _check_success
             (washed_time, success_time, _turned_on, ...), read live.
          2) the INTERMEDIATE LOCALS the real _check_success computes this step
             (each sub-predicate bool / distance / range), captured by tracing one
             read-only call of _check_success.
        This is the success CRITERION's current value — NOT ground-truth object coords
        (the agent still localizes objects from perception)."""
        try:
            return self.env.get_task_progress()
        except Exception:
            return {}

    # ---- Phase 1: perception (state dict + rendered arrays) ----
    def current_state_dict(self) -> dict:
        """Return the proprio + task + success state dict (NO object coords).

        Rendered RGB/depth/world arrays are produced by the caller via
        ``_render_observation_artifacts`` (kept out of primitives so the primitives
        object stays free of any output-dir / file-IO concern).
        """
        o = self.env.current_raw_obs
        return {
            "task_language": o.get("language", self.env.get_task_language()) or "",
            "success": self.env.check_success(),
            # NUMERIC progress toward success (counters/sub-predicates the env's own
            # _check_success computes) so the agent has a feedback loop, not just a bool.
            "task_progress": self.task_progress(),
            "robocasa_terminated": self.env.terminated,
            "state": {
                "robot0_eef_pos": self.env.eef_pos.tolist(),
                "robot0_eef_quat": self.env.eef_quat.tolist(),
                "robot0_gripper_qpos": self.env.gripper_qpos.tolist(),
                "robot0_base_pos": np.asarray(o["robot0_base_pos"]).tolist(),
                "robot0_base_quat": np.asarray(o["robot0_base_quat"]).tolist(),
            },
        }

    # ---- VLA execution ----
    def _prepare_rldx_call(
        self, max_chunks, n_action_steps, settle_patience, prompt, force_reset
    ):
        """Resolve env overrides and validate preconditions before RLDX runs."""
        configured_max_chunks = os.environ.get("RLDX_MAX_CHUNKS")
        if configured_max_chunks is not None:
            max_chunks = int(configured_max_chunks)
        configured_action_steps = os.environ.get("RLDX_ACTION_STEPS_PER_CHUNK")
        if configured_action_steps is not None:
            n_action_steps = int(configured_action_steps)
        configured_settle_patience = os.environ.get("RLDX_SETTLE_PATIENCE")
        if configured_settle_patience is not None:
            settle_patience = int(configured_settle_patience)
        for name, value in (
            ("max_chunks", max_chunks),
            ("n_action_steps", n_action_steps),
            ("settle_patience", settle_patience),
        ):
            if value < 1:
                return ToolResult(
                    data={"error": f"{name} must be positive; VLA was not executed"}
                )
        task_lang = (
            self.env.current_raw_obs.get("language") or self.env.get_task_language()
        )
        if not task_lang:
            return ToolResult(
                data={
                    "error": "RoboCasa task language is unavailable; VLA was not executed",
                    "effective_prompt": "",
                    "prompt_overridden": False,
                }
            )
        prompt_overridden = prompt != task_lang
        prev_desync = self._vla_desync
        fr = bool(force_reset) or prev_desync
        self._vla_desync = False
        return (
            task_lang,
            max_chunks,
            n_action_steps,
            settle_patience,
            prompt_overridden,
            prev_desync,
            fr,
        )

    def _finish_rldx_result(
        self,
        result,
        task_lang,
        max_chunks,
        n_action_steps,
        settle_patience,
        prompt_overridden,
        prompt,
    ):
        result["effective_prompt"] = task_lang
        result["effective_max_chunks"] = max_chunks
        result["effective_n_action_steps"] = n_action_steps
        result["effective_settle_patience"] = settle_patience
        result["prompt_overridden"] = prompt_overridden
        if prompt_overridden:
            result["requested_prompt"] = prompt
        return result

    def _rldx_tool_config(
        self,
        base_clip,
        max_chunks,
        use_prompt,
        prompt,
        force_reset,
        n_action_steps,
        settle_patience,
        settle_eps,
    ):
        """Build ``ActionModelProvider`` hooks or an early refusal ``ToolResult``."""
        del use_prompt  # Accepted for compatibility with historical task recipes.
        prep = self._prepare_rldx_call(
            max_chunks, n_action_steps, settle_patience, prompt, force_reset
        )
        if isinstance(prep, ToolResult):
            return prep
        task_lang, max_chunks, n_action_steps, settle_patience, over, prev, fr = prep
        cfg = self._rldx.build_run_config(
            task_lang,
            max_chunks,
            n_action_steps,
            base_clip=base_clip,
            settle_patience=settle_patience,
            settle_eps=settle_eps,
            force_reset=fr,
            recording=self._recording,
            record_frame=self.record_frame,
        )
        inner_fmt = cfg.pop("format_result")
        inner_err = cfg.pop("on_error")

        def _on_error(exc: BaseException) -> None:
            if not getattr(self._rldx, "_last_run_committed", True):
                self._vla_desync = prev
            inner_err(exc)

        return {
            **cfg,
            "format_result": lambda r: self._finish_rldx_result(
                inner_fmt(r),
                task_lang,
                max_chunks,
                n_action_steps,
                settle_patience,
                over,
                prompt,
            ),
            "on_error": _on_error,
        }

    def run_rldx_skill(
        self,
        base_clip,
        max_chunks,
        use_prompt,
        prompt,
        force_reset,
        n_action_steps,
        settle_patience,
        settle_eps,
    ):
        """Execute RLDX with the environment's live, full task language."""
        del use_prompt  # Accepted for compatibility with historical task recipes.
        prep = self._prepare_rldx_call(
            max_chunks, n_action_steps, settle_patience, prompt, force_reset
        )
        if isinstance(prep, ToolResult):
            return prep.data
        task_lang, max_chunks, n_action_steps, settle_patience, over, prev, fr = prep
        try:
            result = self._rldx.run(
                task_lang,
                max_chunks,
                n_action_steps,
                base_clip=base_clip,
                settle_patience=settle_patience,
                settle_eps=settle_eps,
                force_reset=fr,
                recording=self._recording,
                record_frame=self.record_frame,
            )
        except BaseException:
            if not getattr(self._rldx, "_last_run_committed", True):
                self._vla_desync = prev
            raise
        return self._finish_rldx_result(
            result,
            task_lang,
            max_chunks,
            n_action_steps,
            settle_patience,
            over,
            prompt,
        )

    # ---- reset ----
    @tool
    def reset(self) -> ToolResult:
        """Restart the episode (new layout / object placement sampled). Base calibration is invalidated on reset. DISABLED in no-reset / matched evaluation — the policy must solve the scene in one shot. Only available in EXPLORE mode when RLDX_ALLOW_RESET is enabled."""
        if not self._allow_reset:
            return ToolResult(
                data={
                    "error": (
                        "reset is DISABLED in this run (no-reset/matched evaluation). "
                        "Solve the scene in one shot; do not restart the episode."
                    )
                }
            )
        # EXPLORE MODE: restart the episode for a fresh attempt. New layout/
        # object placement sampled; base calibration is invalidated.
        self._vla_desync = True
        self.env.reset()
        self._fwd_offset = None
        self._rldx.reset()
        return ToolResult(
            data={"ok": True, "reset": True, "eef": self.env.eef_pos.tolist()}
        )

    # ---- VLA wrappers (public API for execute) ----
    def rldx_skill(
        self,
        base_clip: float | None = None,
        max_chunks: _RLDX_MAX_CHUNKS = 70,
        use_prompt=None,
        *,
        prompt: str,
        force_reset: bool = False,
        n_action_steps: int = 8,
        settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
        settle_eps: float = 0.012,
    ):
        """RLDX VLA closed-loop skill — FULL base motion allowed. The VLA drives both arm and mobile base. Use for full-body tasks where the base must reposition (e.g. navigating to a counter while reaching). Pass the complete live task_language verbatim; the runtime always uses that environment language for RLDX. Do NOT interrupt consecutive VLA calls with manual primitives — that breaks VLA frame history continuity (sets vla_desync=True).

        Args:
            prompt: Complete live task_language, copied verbatim
            base_clip: Base motion magnitude cap (default null = no clamp)
            force_reset: Force VLA frame history reset (default False)
            n_action_steps: Actions per VLA chunk (default 8)
            settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
            settle_eps: Settle position tolerance, m (default 0.012)
        """
        return self._rldx_tool_config(
            base_clip,
            max_chunks,
            use_prompt,
            prompt,
            force_reset,
            n_action_steps,
            settle_patience,
            settle_eps,
        )

    def rldx_arm(
        self,
        base_clip: float | None = 0.1,
        max_chunks: _RLDX_MAX_CHUNKS = 70,
        use_prompt=None,
        *,
        prompt: str,
        force_reset: bool = False,
        n_action_steps: int = 8,
        settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
        settle_eps: float = 0.012,
    ):
        """RLDX VLA closed-loop skill — base CLAMPED to small motions (base_clip=0.1 default). The VLA drives the arm for precise micro-alignment (e.g. fine-tuning a grasp approach) but cannot drive the base away. Pass the complete live task_language verbatim; the runtime always uses that environment language for RLDX. Do NOT interrupt consecutive VLA calls with manual primitives.

        Args:
            prompt: Complete live task_language, copied verbatim
            base_clip: Base motion magnitude cap (default 0.1 = small)
            force_reset: Force VLA frame history reset (default False)
            n_action_steps: Actions per VLA chunk (default 8)
            settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
            settle_eps: Settle position tolerance, m (default 0.012)
        """
        return self._rldx_tool_config(
            base_clip,
            max_chunks,
            use_prompt,
            prompt,
            force_reset,
            n_action_steps,
            settle_patience,
            settle_eps,
        )
