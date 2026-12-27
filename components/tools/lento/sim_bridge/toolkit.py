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

"""Lento 1.0 StatelessCodeLoop + Molmo2-8B + FastSAM-x/SigLIP2 bridge toolkit.

Adapts Lento's native code-policy loop, perception stack, and prompt contract to
four external simulation benchmarks bridged over ``worker.py``:
- ``metaworld``: single-arm Sawyer XYZ translation (``has_orientation=False``),
  RGB-D Molmo grounding, FastSAM-x/SigLIP2 ``SemanticMap``, live-verdict gating.
- ``maniskill``: single-arm and dual-arm (``robo.parallel``) SAPIEN RGB-D robots,
  live-verdict gating.
- ``robouniverse``: single-arm Franka and tilted 6-DoF dual-arm AgileX in Isaac
  Sim 5.0 with reachable starting-orientation guidance and final-submission grading.
- ``robopaint``: Unity AgentArk calibrated 2-camera RGB-only painting (no depth,
  no gripper, no practice sheet), numeric single-target ``move_pose`` / ``move_delta``,
  ``robopaint:target`` + per-camera ``observation_id`` ``data.read`` support,
  96-action attempt budget, and DINOv2+SigLIP2 submission scoring.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import threading
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field
from scipy.spatial.transform import Rotation

from components.models.fast_perception.client import FastPerceptionClient
from components.models.molmo.client import MolmoClient
from components.tools.lento import inject_parallel_composition_schema
from components.tools.lento import state_format as sf
from components.tools.lento.semantic_map import SemanticMap, format_semantic_map_view
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.capabilities import ModelRequestOverrides
from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    HISTORY_FIRST_INPUT_GUIDANCE,
    LEGACY_HISTORY_INPUT_GUIDANCE,
    QWEN_PYTHON_FORMAT,
    STATELESS_RETURN_CONTRACT,
    STRUCTURED_FULL_FEEDBACK_HISTORY,
    STRUCTURED_PERSISTENCE_AND_BUDGET,
    STRUCTURED_SUBMISSION_PROTOCOL,
    StatelessCodePrompt,
    StatelessToolPresentation,
    render_stateless_code_prompt,
    stateless_code_json_api_reference,
)
from rpent.prompt.utils import format_prompt
from rpent.session import EnvState
from rpent.stateless import MAP_INPUT_GUIDANCE
from rpent.stateless.backends import ApiStatelessBackend
from rpent.stateless.contracts import (
    DEFAULT_MAX_CELLS,
    DEFAULT_STATELESS_CODE_MAX_CALLS,
    StatelessLimits,
)
from rpent.stateless.loop import StatelessCodeLoop
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit, iter_tools
from rpent.utils.logging import init_output_dir

from .client import SimBridgeClient

ROBOPAINT_PER_CELL_MAX_CALLS = 32
ROBOPAINT_MODEL_IMAGE_SIZE = 512

SEMANTIC_MAP_ENABLED_GUIDANCE = (
    "Semantic map enabled: coarse segmented regions, category guesses and surface "
    "bounds are estimates, not verified object identities or complete geometry. "
    "IDs can change after motion; overlapping regions can duplicate one object. "
    "observed means seen this capture, historical means not refreshed. Relations "
    "are estimated near/above only, not containment, possession or task success. "
    "Compare with current images and ground measurements."
)

SEMANTIC_MAP_DISABLED_GUIDANCE = (
    "Semantic map disabled: no object-map memory or map relations are available. "
    "Use current images, measured robot state and action feedback; do not assume "
    "missing map information has been verified."
)

# Maps external simulator TCP (+X closes jaws, +Z approaches) -> Lento canonical
# TCP (+Z approaches toward fingertips, +/-Y opens/closes jaws):
# R_lento = R_ours @ _R_OURS_TO_LENTO ; R_ours = R_lento @ _R_OURS_TO_LENTO.T
_R_OURS_TO_LENTO = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _ours_rotmat_to_lento(rot_mat_ours: Any, has_gripper: bool) -> Rotation:
    r_ours = np.asarray(rot_mat_ours, dtype=np.float64)
    r_lento = (r_ours @ _R_OURS_TO_LENTO) if has_gripper else r_ours
    return Rotation.from_matrix(r_lento)


def _lento_quat_to_ours(quat_xyzw: Any, has_gripper: bool) -> list[float]:
    if not isinstance(quat_xyzw, (list, tuple, np.ndarray)) or len(quat_xyzw) != 4:
        raise ValueError("quaternion_xyzw must be a 4-element [x, y, z, w] sequence")
    q = np.asarray([float(v) for v in quat_xyzw], dtype=np.float64)
    if not np.isfinite(q).all():
        raise ValueError("quaternion_xyzw must contain finite floats")
    norm = float(np.linalg.norm(q))
    if not (0.85 <= norm <= 1.15):
        raise ValueError(f"quaternion_xyzw must be unit length (got norm={norm:.4f})")
    q_unit = q / norm
    if not has_gripper:
        return q_unit.tolist()
    r_lento = Rotation.from_quat(q_unit).as_matrix()
    r_ours = r_lento @ _R_OURS_TO_LENTO.T
    return Rotation.from_matrix(r_ours).as_quat().tolist()


def _is_motion_ok(act_res: Any) -> bool:
    if not isinstance(act_res, dict) or act_res.get("error"):
        return False
    return act_res.get("status") in {"reached", "ok", "completed"}


def _is_gripper_ok(act_res: Any) -> bool:
    if not isinstance(act_res, dict) or act_res.get("error"):
        return False
    return act_res.get("status") != "error"


def _enrich_execution(act_res: dict[str, Any]) -> dict[str, Any]:
    ex = dict(act_res)
    if "position_error_m" in ex and "final_dist_m" not in ex:
        ex["final_dist_m"] = ex["position_error_m"]
    if "rotation_error_rad" in ex:
        ex.setdefault("orientation_error_rad", ex["rotation_error_rad"])
        ex.setdefault("final_orientation_error_rad", ex["rotation_error_rad"])
    if "env_steps" in ex:
        ex.setdefault("steps_used", ex["env_steps"])
    elif "env_steps_consumed" in ex:
        ex.setdefault("steps_used", ex["env_steps_consumed"])
    if "reason" in ex and "stop_reason" not in ex:
        ex["stop_reason"] = ex["reason"]
    elif ex.get("status") == "reached" and "stop_reason" not in ex:
        ex["stop_reason"] = "reached"
    return ex


def _to_tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


Vec3 = Annotated[
    tuple[sf.FiniteFloat, sf.FiniteFloat, sf.FiniteFloat],
    BeforeValidator(_to_tuple),
]
Quat4 = Annotated[
    tuple[sf.FiniteFloat, sf.FiniteFloat, sf.FiniteFloat, sf.FiniteFloat],
    BeforeValidator(_to_tuple),
]


class MolmoTarget(BaseModel):
    """Molmo-grounded visible surface target."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    query: Annotated[str, Field(min_length=1)] = Field(
        description="Precise visual description of the visible target surface point."
    )
    camera: str = "head"
    offset_xyz: Vec3 = (0.0, 0.0, 0.0)


_CLEAN_RUNTIME_RULES = """robo exposes only the methods in the API reference. Call them with keyword
arguments. The adapter validates the schema and executes each ACT. Computed dxyz/angles/offsets are
allowed. In Molmo mode with ground enabled, absolute movement requires target.query and optional
offset_xyz; direct xyz is disabled, even if computed from ground. Results are dictionaries:
r['result'] is the ACT receipt; r['state'] is the updated snapshot. Check r['result']['status']
('completed', 'execution_failed', 'localization_failed', 'argument_error', or 'task_not_complete')
and r['result']['execution'] after each action. Ordinary failures return dictionaries, not exceptions.
A completed motion does not prove holding or task completion; execution_failed may leave partial motion
or zero movement (e.g., IK rejection).

data.state() reads the current cached state as an independent dictionary, with the same structure
as an ACT state (note: call data.state(), NOT robo.state()). It never moves the robot, steps the
simulator, captures images or refreshes maps. After movement use r['state'] or call data.state() again.
Saved snapshots do not update themselves. Persistent variables/arrays remain historical; check
observation_id before reusing measurements. data.read(ref) (NOT robo.read(ref)) reads authorized
RGB/depth/calibration arrays advertised in state['observation_refs'] as NumPy copies. References
remain valid within the cell and expire at its end. Original configured camera images and their
observation IDs are supplied to the next model decision after a cell ends. End the cell when you
need to inspect fresh images before deciding; use bounded loops for numeric feedback.

Motion boundaries own observation and semantic-map refresh. There is no observe ACT and repeated
ground uses the current cached RGB-D. Move the arm with move_pose/move_delta for a new view.
Do not infer that servo motion is collision-checked. Use only the advertised API."""

_ROBOPAINT_RUNTIME_RULES = """robo and data are injected into every Python cell; use them directly without importing them.
robo exposes ONLY the robot methods in the API reference (robo.move_pose, robo.move_trajectory, robo.move_delta, robo.finish);
read-only helpers live on data (call data.state() and data.read(ref), NEVER robo.state() or robo.read()).
Call all robo methods with keyword arguments. Each method returns a dictionary r with r['result']
(ACT receipt with status='completed', 'execution_failed', or 'argument_error', plus
r['result']['execution']['remaining_actions_in_attempt']) and r['state'] (updated state snapshot).
Inspect actual status and measured flange pose before continuing. The namespace survives ordinary cell failures.
stdout and stderr are local archives only; structured receipts and exceptions are the feedback.

data.state() reads the current cached state dictionary (robot pose, episode_status, observation_refs) without
stepping the simulator. data.read(ref) returns a native-resolution NumPy RGB copy for any entry in
state['observation_refs']—including the fixed target reference image (camera='target',
observation_id='robopaint:target', kind='rgb') and the latest live 'overhead' and 'side' camera arrays.
Use short cells with finite loops and end the cell after a color or stroke group to visually inspect
fresh overhead/side canvas images before continuing. Respect the 96-action episode budget, cell budget,
and per-cell ACT/time limits. There is no live success signal; call robo.finish(status='success', summary='...')
when the painting is ready to be graded. Completed actions are never replayed."""

_CLEAN_ROTATION_GUIDANCE = """TCP orientation convention and 3D rotation rules:
- Public quaternion_xyzw=[x,y,z,w] is an absolute WORLD-from-TCP unit quaternion. On gripper robots, TCP +Z points
  toward the fingertips (approach direction) and the gripper jaws open/close along TCP +/-Y (for standard top-down
  tabletop arms, [0, 1, 0, 0] points TCP +Z straight down along world -Z with jaws opening along world +/-Y).
- Always inspect data.state()['robot']['eef_quaternion_xyzw'] (or data.state()['robot']['arms'][arm]['eef_quaternion_xyzw']
  on dual-arm robots) to read each arm's reachable starting orientation before commanding an absolute quaternion!
- Omit quaternion_xyzw in move_pose to preserve the current reachable orientation; omit target to rotate in place.
- On 6-DoF arms (especially tilted side-mounted dual arms), forcing an arbitrary vertical quaternion such as [0, 1, 0, 0]
  can violate 6-DoF IK and return status='execution_failed' (reason='ik_not_solved', steps_used=0). Prefer holding the
  measured starting orientation (omit quaternion_xyzw) or applying bounded world-frame adjustments via
  robo.move_delta(dxyz=[...], rotation_vector_world=[rx, ry, rz], gripper=0), where R_goal = Exp(vector) @ R_start
  (axis times angle in radians, right-hand rule). If an action returns status='execution_failed', check
  r['result']['execution'] and adjust the orientation or waypoint rather than assuming the arm moved."""

_CLEAN_GROUNDING = """In Molmo mode, do not supply move_pose.xyz: absolute position targets MUST use
move_pose.target with query, camera and optional offset_xyz. A previous ground result does not
authorize direct xyz; use its descriptive target again. Orientation-only move_pose and relative
move_delta remain available.
Treat Molmo as your spatial pointing eyes. Request a particular visible point by describing it
precisely, not just an object name: identify the object by color/shape/markings, its position
relative to visible landmarks, the exact part (handle midpoint, rim corner, exposed edge, interior
floor), and nearby look-alikes to exclude. Name one of the active cameras ({cams}) whose current
image you are describing. For example:
target={{"query": "midpoint of the exposed red block on the left side of the table", "camera": "{primary_cam}", "offset_xyz": [0, 0, 0.05]}}.
Offsets are relative world meter adjustments from the measured surface, selected for gripper
clearance. Inspect the returned pixel/XYZ and current images; a surface measurement is not a full
grasp pose. Approach with move_pose, refine with move_delta, close with set_gripper, and lift
while holding."""

_CLEAN_FEEDBACK = """Inspect r['result']['status'] after every action: 'completed' means the target pose/gripper command
settled; 'execution_failed' means the arm failed to reach the target (e.g. IK rejection, stall, or step limit—inspect
r['result']['execution'] for reason, final_dist_m, orientation_error_rad, and steps_used); 'localization_failed'
means Molmo or depth lookup failed. Judge possession from images and finger gap yourself; a completed motion or closed
gripper alone does not prove holding. On live-verdict tasks, finish(status='success') returns status='task_not_complete'
unless native task_success is true—continue recovering while task budget remains."""

ROBOPAINT_UNITY_GUIDE = """Robot backend: Unity AgentArk RoboPaint (fixed Franka Panda + paintbrush, no gripper, no depth channel, no practice sheet).
All marks go directly onto the scored main canvas paper; there is no separate practice sheet and no live success signal.
- Live visual views: two live RGB cameras (overhead and side) are sent at 512x512, followed by target (the fixed reference image at original size). data.read(ref) provides original-resolution RGB arrays for target, overhead, and side.
- Coordinate frame: arm base origin; +X forward across table, +Y to arm left, +Z up; xyz is absolute wrist flange position in metres (tool +Z runs along the brush toward its tip). Keep tip-down orientation by omitting quaternion_xyzw.
- Canvas paper spans X in [0.297, 0.637] m (0.340 m deep; top of overhead/target image = X=0.637, bottom = X=0.297) and Y in [-0.331, 0.149] m (0.480 m wide; left of overhead/target image = Y=0.149, right = Y=-0.331). Center = (0.467, -0.091).
  For target/overhead RGB arrays of shape (H, W, 3): row 0 (top) is X=0.637 m decreasing down to row H-1 at X=0.297 m; col 0 (left) is Y=+0.149 m decreasing right to col W-1 at Y=-0.331 m.
  Exact pixel-to-world mapping for pixel (row, col): x = 0.637 - (row / (H - 1)) * 0.340, y = 0.149 - (col / (W - 1)) * 0.480.
- Quarter anchors: X = [0.637, 0.552, 0.467, 0.382, 0.297]; Y = [0.149, 0.029, -0.091, -0.211, -0.331].
- Pigment bowls (travel at Z=0.160, dip to listed Z, lift back to Z=0.160):
  black: (0.405, 0.519, 0.088), purple: (0.469, 0.443, 0.078), red: (0.355, 0.432, 0.088),
  dark-grey: (0.511, 0.347, 0.078), white: (0.419, 0.347, 0.078), orange: (0.316, 0.360, 0.088),
  vermilion: (0.550, 0.250, 0.078), green: (0.466, 0.254, 0.078), blue: (0.355, 0.271, 0.088),
  light-blue: (0.278, 0.254, 0.078).
- Painting heights: travel Z>=0.160; fine lines Z=0.084..0.090; medium lines Z=0.075..0.080; wide fills Z=0.064..0.070. Z<=0.060 triggers contact_protection. If contact_protection stops a move, keep X and Y fixed and slowly lift the flange straight up by +0.020 m (duration_s=2.0) to Z>=0.160 before resuming.
- Timing (duration_s): budget 1.0..2.0 s for long travel legs (e.g. bowl <-> canvas or across canvas) and 0.2..0.5 s for short strokes (keep total batch duration within 20 s). Omitting duration_s on single moves auto-scales by distance.
- Budget & batching: 96 native actions total. Prefer robo.move_trajectory(waypoints=[{"xyz": [x,y,z], "duration_s": 0.4}, ...]) with up to 16 waypoints per call (costs only 1 native action per batch—e.g. travel to bowl, dip, lift, move to stroke start, draw multi-point stroke, lift to Z=0.160 in one call). Single-waypoint robo.move_pose(xyz=[x,y,z], duration_s=...) and robo.move_delta(dxyz=[dx,dy,dz], duration_s=...) are also available for fine adjustments.
- End the cell after completing a stroke group to inspect the updated overhead/side canvas images before planning the next strokes, and call robo.finish(status="success", summary="...") when the painting is ready to be graded."""


def _encode_png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _save_robopaint_artifacts(
    out_dir: Path,
    query_id: str,
    ref_png: bytes | None,
    canvas_png: bytes | None,
    score: float | None,
    gallery_root: Path | None = None,
) -> None:
    safe_qid = query_id.replace(":", "__").replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    if gallery_root is not None:
        gallery_root.mkdir(parents=True, exist_ok=True)
    ref_im = None
    can_im = None
    if ref_png:
        (out_dir / "reference.png").write_bytes(ref_png)
        with Image.open(io.BytesIO(ref_png)) as im:
            ref_im = im.convert("RGB")
    if canvas_png:
        (out_dir / "canvas_final.png").write_bytes(canvas_png)
        if gallery_root is not None:
            shutil.copyfile(
                out_dir / "canvas_final.png", gallery_root / f"{safe_qid}_canvas.png"
            )
        with Image.open(io.BytesIO(canvas_png)) as im:
            can_im = im.convert("RGB")
    if ref_im is not None and can_im is not None:
        h = max(ref_im.height, can_im.height)
        w1 = int(round(ref_im.width * h / ref_im.height))
        w2 = int(round(can_im.width * h / can_im.height))
        r1 = ref_im.resize((w1, h), Image.Resampling.LANCZOS)
        r2 = can_im.resize((w2, h), Image.Resampling.LANCZOS)
        pad = 16
        banner = 44
        comp = Image.new(
            "RGB", (w1 + w2 + pad * 3, h + banner + pad * 2), (245, 245, 245)
        )
        comp.paste(r1, (pad, banner + pad))
        comp.paste(r2, (w1 + pad * 2, banner + pad))
        draw = ImageDraw.Draw(comp)
        sc_txt = (
            f"{score:.4f} ({score * 100:.1f}/100)"
            if isinstance(score, (int, float))
            else "N/A"
        )
        draw.text(
            (pad, 12),
            f"Lento-1.0 | {query_id} | Left: Reference | Right: Painted | Score={sc_txt}",
            fill=(20, 20, 20),
        )
        comp.save(out_dir / "comparison.png")
        if gallery_root is not None:
            shutil.copyfile(
                out_dir / "comparison.png", gallery_root / f"{safe_qid}_compare.png"
            )


def _sample_world_xyz(
    wxyz: np.ndarray, u: float, v: float, radius: int = 3
) -> np.ndarray | None:
    h, w = wxyz.shape[:2]
    ui = int(round(max(0.0, min(w - 1.0, u))))
    vi = int(round(max(0.0, min(h - 1.0, v))))
    for r in (radius, radius * 2, radius * 4):
        patch = wxyz[
            max(0, vi - r) : min(h, vi + r + 1),
            max(0, ui - r) : min(w, ui + r + 1),
        ]
        pts = patch.reshape(-1, 3)
        valid = np.isfinite(pts).all(axis=1)
        if valid.any():
            return np.median(pts[valid], axis=0).astype(np.float64)
    return None


def _lento_gripper_to_opening(grip: Any) -> float | None:
    if grip is None:
        return None
    if isinstance(grip, str):
        s = grip.strip().lower()
        if s in {"hold", "keep", "none", ""}:
            return None
        if s in {"open", "opened", "release"}:
            return 1.0
        if s in {"close", "closed", "grasp"}:
            return 0.0
    val = float(grip)
    if abs(val) < 1e-6:
        return None
    return 1.0 if val < 0 else 0.0


class LentoBridgeToolkit(Toolkit):
    """Lento-native Toolkit backed by ``worker.py``, Molmo2-8B, and FastSAM-x/SigLIP2."""

    def __init__(
        self,
        bridge: SimBridgeClient,
        opened: dict[str, Any],
        *,
        molmo: MolmoClient | None,
        fast_perception: FastPerceptionClient | None,
        output_dir: Path,
        query_id: str,
        gallery_root: Path | None = None,
    ) -> None:
        self._bridge = bridge
        self._query_id = query_id
        self._output_dir = output_dir
        env_gallery = os.environ.get("RPENT_ROBOPAINT_GALLERY_DIR", "").strip()
        self._gallery_root = gallery_root or (
            Path(env_gallery) if env_gallery else None
        )
        self._facts = dict(opened["facts"])
        self._env_name: str = str(self._facts["env"])
        self._task_language: str = str(self._facts["instruction"])
        self._cameras: list[str] = list(self._facts["cameras"])
        self._arms: list[str] = list(self._facts["arms"])
        self._dual_arm: bool = len(self._arms) == 2
        self._has_depth: bool = bool(self._facts["has_depth"])
        self._has_gripper: bool = bool(self._facts["has_gripper"])
        self._has_orientation: bool = bool(self._facts["has_orientation"])
        self._reference_png: bytes | None = self._facts.get("reference_png")
        self._reference_rgb: np.ndarray | None = None
        if self._reference_png:
            with Image.open(io.BytesIO(self._reference_png)) as im:
                self._reference_rgb = np.ascontiguousarray(
                    im.convert("RGB"), dtype=np.uint8
                )
        self._pointing_mode: str = (
            "molmo" if (molmo is not None and self._has_depth) else "none"
        )
        self._molmo = molmo if self._pointing_mode == "molmo" else None
        self._semantic_map = (
            SemanticMap(fast_perception)
            if (fast_perception is not None and self._has_depth)
            else None
        )
        self._map_error: str | None = None

        self._state_lock = threading.RLock()
        self._episode_id = f"{self._env_name}_{int(time.time() * 1000)}"
        self._step_counter = 0
        self._actions_executed = 0
        self._measurements: list[dict[str, Any]] = []
        self._finished = False
        self._verdict: dict[str, Any] | None = None
        self._last_state: dict[str, Any] = opened["state"]
        self._last_status: dict[str, Any] = opened["status"]
        self._last_obs: dict[str, Any] = opened["obs"]
        self._obs_id: str = "obs_0000"
        self._images_cache: tuple[list[dict[str, Any]], list[bytes]] | None = None
        self._refs: dict[str, np.ndarray] = {}
        self._ref_rows: list[dict[str, Any]] = []

        super().__init__(
            dashboard_events=None,
            state=EnvState(output_dir / "env_state"),
            memory=None,
            action_model_available=False,
        )
        self._commit_observation(opened["state"], opened["status"], opened["obs"])
        exposed = self._build_exposed_tools()
        self._exposed_prim_names = sorted(
            (
                "move_pose"
                if getattr(t, "__name__", "")
                in {"_move_pose_molmo", "_move_pose_numeric"}
                else t.name
            )
            for t in exposed
            if getattr(t, "name", getattr(t, "__name__", ""))
            not in {"data_state", "data_read", "observe"}
        )
        self.add_tools(exposed)

    def _register_common_tools(self) -> None:
        return

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        """Pass the ACT receipt and state snapshot directly without re-wrapping."""
        del command, elapsed_s
        return ToolResult(data=result)

    @property
    def max_data_bytes(self) -> int:
        """Maximum observation reference retention budget per cell in bytes."""
        return 64 * 1024 * 1024

    @property
    def verdict(self) -> dict[str, Any] | None:
        """Final episode grading verdict once finalized."""
        return self._verdict

    def _build_exposed_tools(self) -> list[Any]:
        tools = []
        for t in iter_tools(self):
            if t.name in {"move_pose", "move_delta"}:
                continue
            if t.name == "ground" and self._pointing_mode != "molmo":
                continue
            if t.name == "set_gripper" and not self._has_gripper:
                continue
            if t.name == "parallel" and not self._dual_arm:
                continue
            if t.name == "move_trajectory" and self._env_name != "robopaint":
                continue
            tools.append(t)
        if self._env_name == "robopaint":
            tools.insert(0, self._move_delta_robopaint)
        else:
            tools.insert(0, self.move_delta)
        if self._pointing_mode == "molmo":
            tools.insert(0, self._move_pose_molmo)
        else:
            tools.insert(0, self._move_pose_numeric)
        return tools

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Reject direct ``xyz`` in Molmo mode and normalize RoboPaint arg errors."""
        if (
            name == "move_pose"
            and self._pointing_mode == "molmo"
            and "xyz" in input_dict
        ):
            return ToolResult(
                data={
                    "result": {
                        "status": "argument_error",
                        "error": sf.MOLMO_DIRECT_XYZ_ERROR,
                        "motion_attempted": False,
                    },
                    "state": self._snapshot_state(),
                }
            )
        res = super().execute_tool(name, input_dict)
        if (
            self._env_name == "robopaint"
            and name in {"move_pose", "move_trajectory", "move_delta", "finish"}
            and isinstance(res.data, dict)
            and res.data.get("error") == f"bad arguments for {name}"
            and "errors" in res.data
        ):
            return ToolResult(
                data={
                    "result": {
                        "status": "argument_error",
                        "error": f"bad arguments for {name}: {res.data['errors']}",
                        "motion_attempted": False,
                    },
                    "state": self._snapshot_state(),
                }
            )
        return res

    def _commit_observation(
        self,
        st: dict[str, Any],
        status: dict[str, Any],
        obs: dict[str, Any],
    ) -> None:
        self._step_counter += 1
        self._obs_id = f"obs_{self._step_counter:04d}"
        self._last_state = st
        self._last_status = status
        self._last_obs = obs
        self._images_cache = None
        self._refs = {}
        self._ref_rows = []
        if self._reference_rgb is not None:
            tgt_tok = "robopaint:target"
            self._refs["robopaint:target"] = self._reference_rgb
            self._refs["robopaint:target:target:rgb"] = self._reference_rgb
            self._refs["target"] = self._reference_rgb
            self._ref_rows.append(
                {
                    "ref": tgt_tok,
                    "episode_id": self._episode_id,
                    "observation_id": "robopaint:target",
                    "camera": "target",
                    "kind": "rgb",
                    "shape": list(self._reference_rgb.shape),
                    "dtype": str(self._reference_rgb.dtype),
                    "units": None,
                }
            )
        for cam in self._cameras:
            if cam in obs["images"]:
                items: list[tuple[str, str | None, np.ndarray]] = [
                    ("rgb", None, obs["images"][cam])
                ]
                if obs["world_xyz"].get(cam) is not None:
                    items.append(("world_xyz", "meter", obs["world_xyz"][cam]))
                if obs["depths"].get(cam) is not None:
                    items.append(("depth", "meter", obs["depths"][cam]))
                if obs["Ks"].get(cam) is not None:
                    items.append(("intrinsics", "pixel", obs["Ks"][cam]))
                if obs["c2w_cv"].get(cam) is not None:
                    items.append(("world_from_camera", "meter", obs["c2w_cv"][cam]))
                row_obs_id = (
                    f"{self._obs_id}:{cam}"
                    if self._env_name == "robopaint"
                    else self._obs_id
                )
                for kind, units, arr in items:
                    tok = f"{self._obs_id}:{cam}:{kind}"
                    a = np.ascontiguousarray(arr)
                    self._refs[tok] = a
                    if kind == "rgb":
                        self._refs[f"{self._obs_id}:{cam}"] = a
                        self._refs[cam] = a
                        if self._cameras and cam == self._cameras[0]:
                            self._refs.setdefault(self._obs_id, a)
                    self._ref_rows.append(
                        {
                            "ref": tok,
                            "episode_id": self._episode_id,
                            "observation_id": row_obs_id,
                            "camera": cam,
                            "kind": kind,
                            "shape": list(a.shape),
                            "dtype": str(a.dtype),
                            "units": units,
                        }
                    )
        self._refresh_semantic_map()

    def _refresh_semantic_map(self) -> None:
        if self._semantic_map is None or not self._has_depth:
            return
        frames = []
        for cam in self._cameras:
            rgb = self._last_obs["images"].get(cam)
            wxyz = self._last_obs["world_xyz"].get(cam)
            if rgb is not None and wxyz is not None:
                frames.append(
                    SimpleNamespace(
                        observation_id=self._obs_id,
                        episode_id=self._episode_id,
                        camera=cam,
                        rgb=rgb,
                        world_xyz=wxyz,
                    )
                )
        if not frames:
            return
        try:
            obs_bundle = SimpleNamespace(
                observation_id=self._obs_id,
                episode_id=self._episode_id,
                frames=frames,
            )
            self._semantic_map.refresh(obs_bundle)
            self._map_error = None
        except Exception as exc:
            self._map_error = f"{type(exc).__name__}: {exc}"

    def _format_single_arm_pose(
        self, arm_state: dict[str, Any]
    ) -> tuple[list[float], list[float]]:
        rot_lento = _ours_rotmat_to_lento(arm_state["rot_mat"], self._has_gripper)
        q_lento = [round(float(v), 4) for v in rot_lento.as_quat()]
        rpy_lento = [round(float(v), 4) for v in rot_lento.as_euler("xyz")]
        return q_lento, rpy_lento

    def _format_robot_state(self) -> dict[str, Any]:
        arms_raw = self._last_state["arms"]
        if not self._dual_arm:
            a = arms_raw["single"]
            q_lento, rpy_lento = self._format_single_arm_pose(a)
            if not self._has_gripper:
                return {
                    "eef_position_world_m": [round(float(v), 4) for v in a["xyz"]],
                    "eef_quaternion_xyzw": q_lento,
                    "eef_rpy_rad": rpy_lento,
                    "gripper_available": False,
                    "control_steps": int(self._last_state["env_steps"]),
                }
            return {
                "eef_position_world_m": [round(float(v), 4) for v in a["xyz"]],
                "eef_quaternion_xyzw": q_lento,
                "eef_rpy_rad": rpy_lento,
                "gripper_opening_01": round(float(a["opening"]), 3),
                "finger_gap_m": round(float(a["finger_gap_m"]), 4),
                "control_steps": int(self._last_state["env_steps"]),
            }
        formatted = {}
        for side in ("left", "right"):
            a = arms_raw[side]
            q_lento, rpy_lento = self._format_single_arm_pose(a)
            formatted[side] = {
                "eef_position_world_m": [round(float(v), 4) for v in a["xyz"]],
                "eef_quaternion_xyzw": q_lento,
                "eef_rpy_rad": rpy_lento,
                "gripper_opening_01": round(float(a["opening"]), 3),
                "finger_gap_m": round(float(a["finger_gap_m"]), 4),
            }
        return {
            "selected_arm": "right",
            "arms": formatted,
            "eef_position_world_m": formatted["right"]["eef_position_world_m"],
            "eef_quaternion_xyzw": formatted["right"]["eef_quaternion_xyzw"],
            "control_steps": int(self._last_state["env_steps"]),
        }

    def _snapshot_state(self) -> dict[str, Any]:
        st = self._last_status
        smap = (
            format_semantic_map_view(self._semantic_map, self._obs_id, self._map_error)
            if self._semantic_map is not None
            else None
        )
        coords = deepcopy(self._facts.get("coordinates", {}))
        if isinstance(coords, dict) and self._has_gripper:
            coords["orientation"] = (
                "WORLD-from-TCP unit quaternion [x,y,z,w]; TCP +Z points toward the "
                "fingertips (approach) and jaws open/close along TCP +/-Y"
            )
        return {
            "schema": sf.STATE_SCHEMA,
            "task": self._task_language,
            "environment": self._env_name,
            "available_primitives": list(getattr(self, "_exposed_prim_names", [])),
            "cameras": list(self._cameras),
            "arms": list(self._arms),
            "pointing_mode": "molmo" if self._pointing_mode == "molmo" else "astra",
            "observation_id": self._obs_id,
            "robot": self._format_robot_state(),
            "coordinates": coords,
            "episode_status": {
                "step": int(st["step"]),
                "step_limit": int(st["step_limit"]),
                "remaining_steps": max(0, int(st["step_limit"]) - int(st["step"])),
                "ended": bool(st["ended"]),
            },
            "semantic_map": smap,
            "measurements": deepcopy(self._measurements[-20:]),
            "actions_executed": self._actions_executed,
            "task_success": (
                None
                if self._env_name in {"robopaint", "robouniverse"} and not st["ended"]
                else bool(st["success"])
            ),
            "observation_refs": deepcopy(getattr(self, "_ref_rows", [])),
            "environment_terminal": bool(st["ended"]),
        }

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Encode current live RGB camera frames and fixed target image (if any)."""
        with self._state_lock:
            if self._images_cache is None:
                metas, pngs = [], []
                if self._env_name == "robopaint":
                    sz = (ROBOPAINT_MODEL_IMAGE_SIZE, ROBOPAINT_MODEL_IMAGE_SIZE)
                    for cam in self._cameras:
                        rgb = self._last_obs["images"].get(cam)
                        if rgb is None:
                            continue
                        resized = np.asarray(
                            Image.fromarray(rgb).resize(sz, Image.Resampling.LANCZOS),
                            dtype=np.uint8,
                        )
                        metas.append(
                            {
                                "camera": cam,
                                "label": (
                                    "RoboPaint overhead camera; current top-down view of the canvas."
                                    if cam == "overhead"
                                    else f"Current camera: {cam}"
                                ),
                                "observation_id": self._obs_id,
                                "width": ROBOPAINT_MODEL_IMAGE_SIZE,
                                "height": ROBOPAINT_MODEL_IMAGE_SIZE,
                                "native_width": int(rgb.shape[1]),
                                "native_height": int(rgb.shape[0]),
                            }
                        )
                        pngs.append(_encode_png(resized))
                    if self._reference_png is not None:
                        with Image.open(io.BytesIO(self._reference_png)) as im:
                            rw, rh = im.size
                        metas.append(
                            {
                                "camera": "target",
                                "label": (
                                    "RoboPaint target reference image; "
                                    "not a current simulator camera."
                                ),
                                "observation_id": "robopaint:target",
                                "width": rw,
                                "height": rh,
                            }
                        )
                        pngs.append(self._reference_png)
                else:
                    if self._reference_png is not None:
                        with Image.open(io.BytesIO(self._reference_png)) as im:
                            rw, rh = im.size
                        metas.append(
                            {
                                "camera": "target",
                                "label": (
                                    "Target reference painting to reproduce "
                                    "(not a live camera)"
                                ),
                                "observation_id": "robopaint:target",
                                "width": rw,
                                "height": rh,
                            }
                        )
                        pngs.append(self._reference_png)
                    for cam in self._cameras:
                        rgb = self._last_obs["images"].get(cam)
                        if rgb is None:
                            continue
                        metas.append(
                            {
                                "camera": cam,
                                "label": f"Current camera: {cam}",
                                "observation_id": self._obs_id,
                                "width": int(rgb.shape[1]),
                                "height": int(rgb.shape[0]),
                            }
                        )
                        pngs.append(_encode_png(rgb))
                self._images_cache = (metas, pngs)
            return deepcopy(self._images_cache)

    def _resolve_ground(self, query: str, camera: str | None) -> dict[str, Any]:
        cam = camera if (camera in self._cameras) else self._cameras[0]
        rgb = self._last_obs["images"][cam]
        if self._molmo is None:
            return {"found": False, "error": "grounder unavailable", "camera": cam}
        t0 = time.perf_counter()
        gr = (
            self._molmo.ground_surface(rgb, query)
            if hasattr(self._molmo, "ground_surface")
            else self._molmo.ground(rgb, query)
        )
        molmo_s = round(time.perf_counter() - t0, 4)
        if not gr.found or gr.point_xy is None:
            return {
                "found": False,
                "query": query,
                "camera": cam,
                "observation_id": self._obs_id,
                "molmo_s": molmo_s,
            }
        u, v = float(gr.point_xy[0]), float(gr.point_xy[1])
        wxyz = self._last_obs["world_xyz"].get(cam)
        pt = _sample_world_xyz(wxyz, u, v) if wxyz is not None else None
        if pt is None:
            return {
                "found": False,
                "query": query,
                "camera": cam,
                "point_xy": [round(u, 1), round(v, 1)],
                "pixel_xy": [int(round(u)), int(round(v))],
                "observation_id": self._obs_id,
                "error": "invalid depth at grounded pixel",
                "molmo_s": molmo_s,
            }
        xyz = [round(float(x), 4) for x in pt]
        rec = {
            "found": True,
            "query": query,
            "camera": cam,
            "pixel_xy": [int(round(u)), int(round(v))],
            "world_xyz": xyz,
            "xyz": xyz,
            "frame": "world",
            "units": "meter",
            "scope": "visible surface measurement, not a gripper pose",
            "observation_id": self._obs_id,
            "molmo_s": molmo_s,
        }
        self._measurements.append(rec)
        return rec

    def _resolve_arm(self, arm: str | None) -> str:
        if not self._dual_arm:
            return "single"
        return arm if arm in {"left", "right"} else "right"

    def _finalize_internal(self) -> dict[str, Any]:
        if self._verdict is None:
            v = dict(self._bridge.call("finalize")["verdict"])
            canvas_png = v.pop("canvas_png", None)
            if self._env_name == "robopaint":
                _save_robopaint_artifacts(
                    self._output_dir,
                    self._query_id,
                    self._reference_png,
                    canvas_png,
                    v.get("score"),
                    self._gallery_root,
                )
            self._verdict = v
            self._last_status = {
                **self._last_status,
                "ended": True,
                "success": bool(v.get("success", False)),
                "score": v.get("score"),
                "progress": v.get("progress"),
            }
        return self._verdict

    @tool(name="move_pose")
    def _move_pose_molmo(
        self,
        target: MolmoTarget | None = None,
        quaternion_xyzw: Quat4 | None = None,
        gripper: float | str = 0.0,
        arm: str | None = None,
    ) -> ToolResult:
        """Absolute native pose servo using Molmo surface grounding."""
        with self._state_lock:
            if self._finished or self._last_status["ended"]:
                return ToolResult(
                    data={
                        "result": {
                            "status": "interrupted",
                            "stop_reason": "environment_terminal",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )
            use_arm = self._resolve_arm(arm)
            if target is None and quaternion_xyzw is None:
                return ToolResult(
                    data={
                        "result": {
                            "status": "argument_error",
                            "error": "provide target or quaternion_xyzw",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )
            ours_quat = None
            if quaternion_xyzw is not None:
                try:
                    ours_quat = _lento_quat_to_ours(quaternion_xyzw, self._has_gripper)
                except ValueError as exc:
                    return ToolResult(
                        data={
                            "result": {
                                "status": "argument_error",
                                "error": str(exc),
                                "motion_attempted": False,
                            },
                            "state": self._snapshot_state(),
                        }
                    )

            goal_xyz = None
            grounded = None
            if target is not None:
                q = str(target.query).strip()
                cam = target.camera or self._cameras[0]
                off = target.offset_xyz or (0.0, 0.0, 0.0)
                grounded = self._resolve_ground(q, cam)
                if not grounded.get("found"):
                    return ToolResult(
                        data={
                            "result": {
                                "status": "localization_failed",
                                "motion_attempted": False,
                                "grounding": grounded,
                                "ground": grounded,
                            },
                            "state": self._snapshot_state(),
                        }
                    )
                goal_xyz = [
                    float(grounded["world_xyz"][i]) + float(off[i]) for i in range(3)
                ]

            opening = _lento_gripper_to_opening(gripper)
            if goal_xyz is None:
                goal_xyz = list(self._last_state["arms"][use_arm]["xyz"])
            resp = self._bridge.call(
                "move_to",
                arm=use_arm,
                xyz=goal_xyz,
                quat_xyzw=ours_quat,
                gripper=opening,
            )
            obs_r = self._bridge.call("observe")
            self._actions_executed += 1
            self._commit_observation(obs_r["state"], obs_r["status"], obs_r["obs"])
            raw_act = resp["result"]
            exec_info = _enrich_execution(raw_act)
            ok = _is_motion_ok(raw_act) and (
                "gripper_result" not in raw_act
                or _is_gripper_ok(raw_act["gripper_result"])
            )
            out: dict[str, Any] = {
                "status": "completed" if ok else "execution_failed",
                "motion_attempted": True,
                "execution": exec_info,
                "action": exec_info,
                "commanded_xyz": [round(v, 4) for v in goal_xyz],
                "arm": use_arm,
            }
            if not ok and exec_info.get("stop_reason"):
                out["stop_reason"] = exec_info["stop_reason"]
            if grounded is not None:
                out["grounding"] = grounded
                out["grounded"] = grounded
            return ToolResult(data={"result": out, "state": self._snapshot_state()})

    @tool(name="move_pose")
    def _move_pose_numeric(
        self,
        xyz: Vec3 | None = None,
        quaternion_xyzw: Quat4 | None = None,
        duration_s: float | None = None,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Move brush flange to an absolute calibrated world pose xyz=[x,y,z] (metres)."""
        del explanation
        with self._state_lock:
            if self._finished or self._last_status["ended"]:
                return ToolResult(
                    data={
                        "result": {
                            "status": "interrupted",
                            "stop_reason": "environment_terminal",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )
            use_arm = self._resolve_arm(None)
            if xyz is None and quaternion_xyzw is None:
                return ToolResult(
                    data={
                        "result": {
                            "status": "argument_error",
                            "error": "provide xyz or quaternion_xyzw",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )
            ours_quat = None
            if quaternion_xyzw is not None:
                try:
                    ours_quat = _lento_quat_to_ours(quaternion_xyzw, self._has_gripper)
                except ValueError as exc:
                    return ToolResult(
                        data={
                            "result": {
                                "status": "argument_error",
                                "error": str(exc),
                                "motion_attempted": False,
                            },
                            "state": self._snapshot_state(),
                        }
                    )
            goal_xyz = (
                [float(v) for v in xyz]
                if xyz is not None
                else list(self._last_state["arms"][use_arm]["xyz"])
            )
            resp = self._bridge.call(
                "move_to",
                arm=use_arm,
                xyz=goal_xyz,
                quat_xyzw=ours_quat,
                duration_s=float(duration_s) if duration_s is not None else None,
            )
            obs_r = self._bridge.call("observe")
            self._actions_executed += 1
            self._commit_observation(obs_r["state"], obs_r["status"], obs_r["obs"])
            raw_act = resp["result"]
            exec_info = _enrich_execution(raw_act)
            ok = _is_motion_ok(raw_act)
            out: dict[str, Any] = {
                "status": "completed" if ok else "execution_failed",
                "motion_attempted": True,
                "execution": exec_info,
                "action": exec_info,
                "commanded_xyz": [round(v, 4) for v in goal_xyz],
            }
            if not ok and exec_info.get("stop_reason"):
                out["stop_reason"] = exec_info["stop_reason"]
            return ToolResult(data={"result": out, "state": self._snapshot_state()})

    @tool()
    def move_trajectory(
        self,
        waypoints: list[dict[str, Any]],
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Execute up to 16 ordered brush flange waypoints [{'xyz': [x,y,z], 'duration_s': 0.4}, ...] in 1 native action."""
        del explanation
        with self._state_lock:
            if self._finished or self._last_status["ended"]:
                return ToolResult(
                    data={
                        "result": {
                            "status": "interrupted",
                            "stop_reason": "environment_terminal",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )
            if not isinstance(waypoints, list) or not (1 <= len(waypoints) <= 16):
                return ToolResult(
                    data={
                        "result": {
                            "status": "argument_error",
                            "error": "waypoints must be a list of 1 to 16 waypoint dicts",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )
            prev_xyz = list(self._last_state["arms"]["single"]["xyz"])
            normalized: list[dict[str, Any]] = []
            for idx, wp in enumerate(waypoints):
                if not isinstance(wp, dict) or "xyz" not in wp:
                    return ToolResult(
                        data={
                            "result": {
                                "status": "argument_error",
                                "error": f"waypoint[{idx}] must be a dict with 'xyz'",
                                "motion_attempted": False,
                            },
                            "state": self._snapshot_state(),
                        }
                    )
                try:
                    wxyz = [float(v) for v in wp["xyz"]]
                except (TypeError, ValueError):
                    wxyz = []
                if len(wxyz) != 3 or not all(np.isfinite(wxyz)):
                    return ToolResult(
                        data={
                            "result": {
                                "status": "argument_error",
                                "error": f"waypoint[{idx}]['xyz'] must be 3 finite floats",
                                "motion_attempted": False,
                            },
                            "state": self._snapshot_state(),
                        }
                    )
                dur = wp.get("duration_s")
                if dur is None:
                    dist = float(
                        np.linalg.norm(
                            np.asarray(wxyz, dtype=float)
                            - np.asarray(prev_xyz, dtype=float)
                        )
                    )
                    dur = max(0.25, min(2.0, dist / 0.22))
                else:
                    dur = max(0.15, min(10.0, float(dur)))
                rpy = None
                if wp.get("quaternion_xyzw") is not None:
                    q_ours = _lento_quat_to_ours(wp["quaternion_xyzw"], False)
                    rpy = Rotation.from_quat(q_ours).as_euler("xyz").tolist()
                normalized.append({"xyz": wxyz, "rpy": rpy, "duration_s": float(dur)})
                prev_xyz = wxyz
            resp = self._bridge.call("move_trajectory", waypoints=normalized)
            obs_r = self._bridge.call("observe")
            self._actions_executed += 1
            self._commit_observation(obs_r["state"], obs_r["status"], obs_r["obs"])
            raw_act = resp["result"]
            exec_info = _enrich_execution(raw_act)
            ok = _is_motion_ok(raw_act)
            out: dict[str, Any] = {
                "status": "completed" if ok else "execution_failed",
                "motion_attempted": True,
                "execution": exec_info,
                "action": exec_info,
                "waypoint_count": len(normalized),
                "commanded_xyz": [round(v, 4) for v in normalized[-1]["xyz"]],
            }
            if not ok and exec_info.get("stop_reason"):
                out["stop_reason"] = exec_info["stop_reason"]
            return ToolResult(data={"result": out, "state": self._snapshot_state()})

    @tool(name="move_delta")
    def _move_delta_robopaint(
        self,
        dxyz: Vec3 | None = None,
        rotation_vector_world: Vec3 | None = None,
        duration_s: float | None = None,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Relative world-frame brush flange displacement dxyz (metres) and/or rotation_vector_world (rad)."""
        del explanation
        return self.move_delta(
            dxyz=dxyz,
            rotation_vector_world=rotation_vector_world,
            gripper=0.0,
            arm=None,
            duration_s=duration_s,
        )

    @tool()
    def move_delta(
        self,
        dxyz: Vec3 | None = None,
        rotation_vector_world: Vec3 | None = None,
        gripper: float | str = 0.0,
        arm: str | None = None,
        duration_s: float | None = None,
    ) -> ToolResult:
        """Relative world translation dxyz (metres) and/or world-axis rotation_vector_world (rad)."""
        with self._state_lock:
            if self._finished or self._last_status["ended"]:
                return ToolResult(
                    data={
                        "result": {
                            "status": "interrupted",
                            "stop_reason": "environment_terminal",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )
            use_arm = self._resolve_arm(arm)
            cur = self._last_state["arms"][use_arm]
            dx = [float(v) for v in (dxyz or (0.0, 0.0, 0.0))]
            goal_xyz = [cur["xyz"][i] + dx[i] for i in range(3)]
            goal_quat_ours = None
            if rotation_vector_world is not None and any(
                abs(float(v)) > 1e-6 for v in rotation_vector_world
            ):
                # Left-multiplying in world frame commutes with right-multiplying
                # constant local TCP offset:
                # (Exp(rv) @ R_cur_lento) @ _R_OURS_TO_LENTO.T == Exp(rv) @ R_cur_ours
                r_cur_ours = np.asarray(cur["rot_mat"], dtype=np.float64)
                r_goal_ours = (
                    Rotation.from_rotvec(
                        np.asarray(rotation_vector_world, dtype=np.float64)
                    ).as_matrix()
                    @ r_cur_ours
                )
                goal_quat_ours = Rotation.from_matrix(r_goal_ours).as_quat().tolist()
            opening = _lento_gripper_to_opening(gripper)
            resp = self._bridge.call(
                "move_to",
                arm=use_arm,
                xyz=goal_xyz,
                quat_xyzw=goal_quat_ours,
                gripper=opening,
                duration_s=(float(duration_s) if duration_s is not None else None),
            )
            obs_r = self._bridge.call("observe")
            self._actions_executed += 1
            self._commit_observation(obs_r["state"], obs_r["status"], obs_r["obs"])
            raw_act = resp["result"]
            exec_info = _enrich_execution(raw_act)
            ok = _is_motion_ok(raw_act) and (
                "gripper_result" not in raw_act
                or _is_gripper_ok(raw_act["gripper_result"])
            )
            out: dict[str, Any] = {
                "status": "completed" if ok else "execution_failed",
                "motion_attempted": True,
                "execution": exec_info,
                "action": exec_info,
                "commanded_xyz": [round(v, 4) for v in goal_xyz],
                "arm": use_arm,
            }
            if not ok and exec_info.get("stop_reason"):
                out["stop_reason"] = exec_info["stop_reason"]
            return ToolResult(data={"result": out, "state": self._snapshot_state()})

    @tool()
    def set_gripper(
        self,
        gripper: float | str,
        steps: int = 20,
        arm: str | None = None,
    ) -> ToolResult:
        """Hold end-effector pose and drive fingers (-1 opens, +1 closes, 0 holds)."""
        del steps
        with self._state_lock:
            if self._finished or self._last_status["ended"]:
                return ToolResult(
                    data={
                        "result": {
                            "status": "interrupted",
                            "stop_reason": "environment_terminal",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )
            use_arm = self._resolve_arm(arm)
            op_alias = _lento_gripper_to_opening(gripper)
            if isinstance(gripper, str) and op_alias is not None:
                opening = op_alias
            else:
                val = float(gripper)
                if abs(val) < 1e-6:
                    opening = float(self._last_state["arms"][use_arm]["opening"])
                else:
                    opening = max(0.0, min(1.0, (1.0 - val) / 2.0))
            resp = self._bridge.call("set_gripper", arm=use_arm, opening=opening)
            obs_r = self._bridge.call("observe")
            self._actions_executed += 1
            self._commit_observation(obs_r["state"], obs_r["status"], obs_r["obs"])
            raw_act = resp["result"]
            exec_info = _enrich_execution(raw_act)
            ok = _is_gripper_ok(raw_act)
            return ToolResult(
                data={
                    "result": {
                        "status": "completed" if ok else "execution_failed",
                        "motion_attempted": True,
                        "execution": exec_info,
                        "action": exec_info,
                        "opening": opening,
                        "arm": use_arm,
                    },
                    "state": self._snapshot_state(),
                }
            )

    @tool()
    def ground(
        self,
        query: Annotated[str, Field(min_length=1)],
        camera: str | None = None,
    ) -> ToolResult:
        """Locate one visible surface point matching query via Molmo2-8B + RGB-D."""
        with self._state_lock:
            rec = self._resolve_ground(query, camera)
            return ToolResult(data={"result": rec, "state": self._snapshot_state()})

    @tool()
    def parallel(self, actions: list[dict[str, Any]]) -> ToolResult:
        """Execute one explicit action per arm from the same starting observation."""
        with self._state_lock:
            if self._finished or self._last_status["ended"]:
                return ToolResult(
                    data={
                        "result": {
                            "status": "interrupted",
                            "stop_reason": "environment_terminal",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )
            if not isinstance(actions, list) or not actions:
                return ToolResult(
                    data={
                        "result": {
                            "status": "argument_error",
                            "error": "actions must be a non-empty list",
                            "motion_attempted": False,
                        },
                        "state": self._snapshot_state(),
                    }
                )

            start_arms = deepcopy(self._last_state["arms"])
            resolved = []
            for raw_act in actions:
                a = dict(raw_act)
                prim_name = str(a.get("primitive", "move_pose"))
                if prim_name not in {"move_pose", "move_delta", "set_gripper"}:
                    return ToolResult(
                        data={
                            "result": {
                                "status": "argument_error",
                                "error": f"unsupported parallel primitive {prim_name!r}",
                                "motion_attempted": False,
                            },
                            "state": self._snapshot_state(),
                        }
                    )
                if (
                    prim_name == "move_pose"
                    and "xyz" in a
                    and self._pointing_mode == "molmo"
                ):
                    return ToolResult(
                        data={
                            "result": {
                                "status": "argument_error",
                                "error": sf.MOLMO_DIRECT_XYZ_ERROR,
                                "motion_attempted": False,
                            },
                            "state": self._snapshot_state(),
                        }
                    )
                if a.get("quaternion_xyzw") is not None:
                    try:
                        a["_ours_quat"] = _lento_quat_to_ours(
                            a["quaternion_xyzw"], self._has_gripper
                        )
                    except ValueError as exc:
                        return ToolResult(
                            data={
                                "result": {
                                    "status": "argument_error",
                                    "error": str(exc),
                                    "motion_attempted": False,
                                },
                                "state": self._snapshot_state(),
                            }
                        )
                if prim_name == "move_pose" and a.get("target") is not None:
                    t = a["target"]
                    gr = self._resolve_ground(str(t.get("query", "")), t.get("camera"))
                    if not gr.get("found"):
                        return ToolResult(
                            data={
                                "result": {
                                    "status": "localization_failed",
                                    "motion_attempted": False,
                                    "grounding": gr,
                                    "ground": gr,
                                },
                                "state": self._snapshot_state(),
                            }
                        )
                    off = t.get("offset_xyz") or [0.0, 0.0, 0.0]
                    a["_xyz"] = [
                        float(gr["world_xyz"][i]) + float(off[i]) for i in range(3)
                    ]
                    a["_grounding"] = gr
                resolved.append((deepcopy(raw_act), a))

            children = []
            for raw_child, a in resolved:
                if self._last_status["ended"]:
                    break
                prim_name = str(a.get("primitive", "move_pose"))
                use_arm = self._resolve_arm(a.get("arm"))
                cur_start = start_arms[use_arm]
                if prim_name == "set_gripper":
                    grip_arg = a.get("gripper", 0.0)
                    op_alias = _lento_gripper_to_opening(grip_arg)
                    if isinstance(grip_arg, str) and op_alias is not None:
                        op = op_alias
                    else:
                        gv = float(grip_arg)
                        op = (
                            float(cur_start["opening"])
                            if abs(gv) < 1e-6
                            else max(0.0, min(1.0, (1.0 - gv) / 2.0))
                        )
                    r = self._bridge.call("set_gripper", arm=use_arm, opening=op)
                    child_ok = _is_gripper_ok(r["result"])
                elif prim_name == "move_delta":
                    dx = [float(v) for v in (a.get("dxyz") or [0.0, 0.0, 0.0])]
                    gxyz = [cur_start["xyz"][i] + dx[i] for i in range(3)]
                    gquat = None
                    rv = a.get("rotation_vector_world")
                    if rv is not None and any(abs(float(v)) > 1e-6 for v in rv):
                        r_goal_ours = Rotation.from_rotvec(
                            np.asarray(rv, dtype=float)
                        ).as_matrix() @ np.asarray(cur_start["rot_mat"], dtype=float)
                        gquat = Rotation.from_matrix(r_goal_ours).as_quat().tolist()
                    r = self._bridge.call(
                        "move_to",
                        arm=use_arm,
                        xyz=gxyz,
                        quat_xyzw=gquat,
                        gripper=_lento_gripper_to_opening(a.get("gripper")),
                    )
                    child_ok = _is_motion_ok(r["result"]) and (
                        "gripper_result" not in r["result"]
                        or _is_gripper_ok(r["result"]["gripper_result"])
                    )
                else:
                    gxyz = a.get("_xyz") or a.get("xyz") or list(cur_start["xyz"])
                    r = self._bridge.call(
                        "move_to",
                        arm=use_arm,
                        xyz=gxyz,
                        quat_xyzw=a.get("_ours_quat"),
                        gripper=_lento_gripper_to_opening(a.get("gripper")),
                    )
                    child_ok = _is_motion_ok(r["result"]) and (
                        "gripper_result" not in r["result"]
                        or _is_gripper_ok(r["result"]["gripper_result"])
                    )
                self._last_state = r["state"]
                self._last_status = r["status"]
                exec_info = _enrich_execution(r["result"])
                entry: dict[str, Any] = {
                    "act": raw_child,
                    "arm": use_arm,
                    "primitive": prim_name,
                    "status": "completed" if child_ok else "execution_failed",
                    "execution": exec_info,
                    "action": exec_info,
                    "reached": bool(child_ok),
                    "final_dist_m": exec_info.get("final_dist_m"),
                    "orientation_error_rad": exec_info.get("orientation_error_rad"),
                }
                if "_grounding" in a:
                    entry["grounding"] = a["_grounding"]
                    entry["grounded"] = a["_grounding"]
                children.append(entry)

            obs_r = self._bridge.call("observe")
            self._actions_executed += max(1, len(children))
            self._commit_observation(obs_r["state"], obs_r["status"], obs_r["obs"])
            all_ok = bool(children) and all(
                c["status"] == "completed" for c in children
            )
            return ToolResult(
                data={
                    "result": {
                        "status": "completed" if all_ok else "execution_failed",
                        "motion_attempted": True,
                        "children": children,
                        "receipts": children,
                    },
                    "state": self._snapshot_state(),
                }
            )

    @tool()
    def finish(
        self,
        status: Literal["success", "stuck"] = "success",
        summary: str = "",
    ) -> ToolResult:
        """Finish the episode, submit/evaluate the final state, and stop."""
        with self._state_lock:
            if (
                self._env_name in {"metaworld", "maniskill"}
                and status == "success"
                and not self._finished
                and not self._last_status["ended"]
            ):
                st_r = self._bridge.call("state")
                self._last_state = st_r["state"]
                self._last_status = st_r["status"]
                if not bool(self._last_status.get("success", False)) and not bool(
                    self._last_status.get("ended", False)
                ):
                    self._actions_executed += 1
                    return ToolResult(
                        data={
                            "result": {
                                "status": "task_not_complete",
                                "task_success": False,
                                "finish_requested": status,
                                "summary": summary,
                                "motion_attempted": False,
                                "observation_id": self._obs_id,
                            },
                            "state": self._snapshot_state(),
                        }
                    )
            if not self._finished:
                self._finished = True
                self._finalize_internal()
            return ToolResult(
                data={
                    "_finish": True,
                    "status": status,
                    "summary": summary,
                    "stop_reason": "finish",
                    "verdict": self._verdict,
                    "result": {
                        "status": "completed",
                        "task_success": bool(
                            (self._verdict or {}).get("success", False)
                        ),
                        "finish_requested": status,
                        "summary": summary,
                    },
                    "state": self._snapshot_state(),
                }
            )

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Return current cached Lento state dict without stepping the simulator."""
        with self._state_lock:
            return ToolResult(data=self._snapshot_state())

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised array from state['observation_refs']."""
        with self._state_lock:
            if isinstance(ref, dict):
                tok = ref.get("ref") or ref.get("observation_id") or ref.get("camera")
            else:
                tok = ref
            key = str(tok) if tok is not None else ""
            arr = self._refs.get(key)
            if arr is None and key:
                rgb_matches = [
                    r
                    for r in self._ref_rows
                    if r.get("kind") == "rgb"
                    and key in {r.get("ref"), r.get("observation_id"), r.get("camera")}
                ]
                if len(rgb_matches) == 1:
                    arr = self._refs.get(str(rgb_matches[0].get("ref", "")))
            if arr is None:
                raise ValueError(f"unknown or expired observation ref: {ref!r}")
            return ToolResult(data=sf.encode_ndarray_wire(arr))

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Return committed observation state and current RGB camera images."""
        with self._state_lock:
            if self._last_status["ended"] and not self._finished:
                self._finished = True
                self._finalize_internal()
                return ToolResult(
                    data={
                        "_finish": True,
                        "stop_reason": "env_terminal",
                        "verdict": self._verdict,
                        "state": self._snapshot_state(),
                    }
                )
            metas, pngs = self.snapshot_observation_images()
            return ToolResult(
                data={"state": self._snapshot_state(), "images": metas}, images=pngs
            )


def _clean_tool_presentations(
    has_gripper: bool,
) -> dict[str, StatelessToolPresentation]:
    quat_desc = (
        "Absolute WORLD-from-TCP unit quaternion [x,y,z,w]; TCP +Z points toward "
        "fingertips (approach) and jaws open/close along TCP +/-Y."
        if has_gripper
        else "Absolute WORLD-from-tool-tip unit quaternion [x,y,z,w]; tool +Z points toward the tip."
    )
    return {
        "move_pose": StatelessToolPresentation(
            title="Move",
            description=(
                "Absolute native pose servo using Molmo surface grounding. "
                "Omit quaternion_xyzw to hold orientation; omit target to rotate in place."
            ),
            clear_unspecified_property_descriptions=True,
            property_descriptions={
                "quaternion_xyzw": quat_desc,
                "gripper": "-1 opens, +1 closes, 0 or 'hold' preserves current gripper target.",
            },
            def_renames={"MolmoTarget": "Surface"},
            def_defaults={"Surface": {"offset_xyz": [0.0, 0.0, 0.0]}},
            def_property_descriptions={"Surface": {"query": None}},
            strip_def_descriptions=True,
        ),
        "move_delta": StatelessToolPresentation(
            title="Delta",
            description=(
                "Relative world XYZ translation and/or world-axis "
                "rotation_vector_world (radians). Omit dxyz for pure rotation."
            ),
            clear_unspecified_property_descriptions=True,
            property_descriptions={
                "rotation_vector_world": (
                    "World-axis rotation vector in radians: R_goal = Exp(vector) @ R_start."
                ),
                "gripper": "-1 opens, +1 closes, 0 or 'hold' preserves current gripper target.",
            },
        ),
        "set_gripper": StatelessToolPresentation(
            title="Gripper",
            description=(
                "Hold end-effector pose and drive fingers: -1 opens, +1 closes, "
                "0 preserves current gripper target."
            ),
            clear_unspecified_property_descriptions=True,
        ),
        "ground": StatelessToolPresentation(
            title="Ground",
            omit_description=True,
            clear_unspecified_property_descriptions=True,
        ),
        "finish": StatelessToolPresentation(
            title="Finish",
            omit_description=True,
            clear_unspecified_property_descriptions=True,
            property_descriptions={
                "status": (
                    "success requires native task success (or submits final episode on "
                    "grading-on-finish tasks); stuck is reserved for explicitly exhausted "
                    "task budget or host terminal state."
                ),
            },
        ),
    }


def build_lento_system_prompt(
    toolkit: LentoBridgeToolkit,
    policy: CodePolicyTools,
    *,
    max_cells: int = DEFAULT_MAX_CELLS,
    max_act_calls: int = DEFAULT_STATELESS_CODE_MAX_CALLS,
) -> str:
    """Build a schema-matched Lento stateless Python system prompt for ``toolkit``."""
    limits = StatelessLimits(
        timeout_s=180.0,
        max_act_calls=max_act_calls,
        max_cells=max_cells,
        max_data_bytes=toolkit.max_data_bytes,
    )
    cams_str = ", ".join(toolkit._cameras)
    primary_cam = toolkit._cameras[0] if toolkit._cameras else "head"

    # Case 1: Unity AgentArk RoboPaint (calibrated 2-camera RGB-only, numeric pose API)
    if toolkit._env_name == "robopaint":
        returns = {
            **STATELESS_RETURN_CONTRACT,
            "motion": (
                "result.status is 'completed' or 'execution_failed'; "
                "result.execution reports remaining_actions_in_attempt, "
                "feedback.action_status, and measured flange state."
            ),
        }
        returns.pop("ground", None)
        rp_presentations = {
            "move_pose": StatelessToolPresentation(
                title="RoboPaintMove",
                omit_description=True,
                strip_def_descriptions=True,
            ),
            "move_trajectory": StatelessToolPresentation(
                title="RoboPaintTrajectory",
                omit_description=False,
                strip_def_descriptions=True,
            ),
            "move_delta": StatelessToolPresentation(
                title="RoboPaintDelta",
                omit_description=True,
                property_descriptions={"dxyz": None},
            ),
            "finish": StatelessToolPresentation(
                title="Finish",
                omit_description=True,
                property_descriptions={"summary": None},
            ),
        }
        api_ref = stateless_code_json_api_reference(
            policy.robot_tools(),
            policy.data_tools(),
            data_prefix="data_",
            pointing_mode="astra",
            include_explanation=False,
            tool_presentations=rp_presentations,
            return_contract=returns,
        )
        body = (
            ROBOPAINT_UNITY_GUIDE
            + "\n\n"
            + HISTORY_FIRST_INPUT_GUIDANCE
            + "\n\n"
            + STRUCTURED_SUBMISSION_PROTOCOL.replace(
                "tools.mcp__rpent__python(code=...)", "python(code=...)"
            )
            + "\n\n"
            + _ROBOPAINT_RUNTIME_RULES
        )
        return (
            f"{body}\n\nTask: {toolkit._task_language}\n"
            f"API: {api_ref}\n"
            f"{json.dumps(limits.to_dict(), ensure_ascii=False, separators=(',', ':'))}"
            + QWEN_PYTHON_FORMAT
        )

    grounding_text = _CLEAN_GROUNDING.format(cams=cams_str, primary_cam=primary_cam)
    sem_block = (
        (
            SEMANTIC_MAP_ENABLED_GUIDANCE
            if toolkit._semantic_map is not None
            else SEMANTIC_MAP_DISABLED_GUIDANCE
        )
        + "\n"
        + MAP_INPUT_GUIDANCE
    )

    # Case 2: Dual-arm external simulator (ManiSkill dual-arm / RoboUniverse AgileX)
    if toolkit._dual_arm:
        names = {
            "move_pose": "BenchMove",
            "move_delta": "BenchDelta",
            "set_gripper": "BenchGripper",
            "ground": "BenchGround",
            "finish": "Finish",
        }
        presentations = {
            name: StatelessToolPresentation(
                title=title, omit_description=True, strip_def_descriptions=True
            )
            for name, title in names.items()
        }
        raw_api = stateless_code_json_api_reference(
            (t for t in policy.robot_tools() if t.name != "parallel"),
            policy.data_tools(),
            data_prefix="data_",
            pointing_mode="molmo",
            include_explanation=False,
            tool_presentations=presentations,
        )
        api_ref = inject_parallel_composition_schema(raw_api)
        dual_comp = (
            "Every motion/gripper call selects arm='left' or arm='right' (default 'right'). "
            "Read data.state()['robot']['arms'][arm] for arm-specific pose and starting orientation, "
            "not the top-level alias.\n"
            "TCP frame convention: quaternion_xyzw=[x,y,z,w] is an absolute WORLD-from-TCP unit "
            "quaternion where TCP +Z points toward the fingertips (approach) and the gripper jaws "
            "open/close along TCP +/-Y. "
            "IMPORTANT for 6-DoF dual arms: inspect data.state()['robot']['arms'][arm]['eef_quaternion_xyzw'] "
            "before commanding an absolute quaternion; omit quaternion_xyzw to hold the current reachable "
            "orientation, or apply bounded world-frame adjustments via "
            "move_delta(dxyz=[...], rotation_vector_world=[rx,ry,rz]).\n"
            "Use robo.parallel(actions=[...]) to move both arms from the same starting observation: "
            "pass at most one explicit dict per arm ('primitive': 'move_pose'|'move_delta'|'set_gripper', "
            "'arm': 'left'|'right', plus that primitive's fields). Check r['result']['status'] and each "
            "child entry in r['result']['children'] (status='completed' or 'execution_failed')."
        )
        sections = {
            "Summary": (
                f"Control a {toolkit._env_name} dual-arm manipulation setup through persistent Python cells. "
                f"The task and API below are fixed; each observation supplies current state and RGB images "
                f"from cameras: {cams_str}."
            ),
            "Protocol": (
                STRUCTURED_SUBMISSION_PROTOCOL.replace(
                    "tools.mcp__rpent__python(code=...)", "python(code=...)"
                )
                + "\n\n"
                + _CLEAN_RUNTIME_RULES
                + "\n\n"
                + STRUCTURED_PERSISTENCE_AND_BUDGET
            ),
            "Motion": grounding_text + "\n\n" + _CLEAN_FEEDBACK,
            "Composition": dual_comp,
            "History": STRUCTURED_FULL_FEEDBACK_HISTORY
            + "\n"
            + LEGACY_HISTORY_INPUT_GUIDANCE,
            "Semantic map": sem_block,
            "Capabilities": "Enabled ACT primitives: "
            + ", ".join(sorted(t.name for t in policy.robot_tools())),
            "Access boundaries": (
                "Do not use shell, filesystem, hidden simulator object state or expert scripts."
            ),
            "Task": "{{task}}",
            "API reference": "{{api_reference}}",
            "Execution limits": "{{limits}}",
            "Coordinate frame": sf.move_delta_guidance(primary_cam),
        }
        return (
            format_prompt(
                sections,
                variables={
                    "task": toolkit._task_language,
                    "api_reference": api_ref,
                    "limits": json.dumps(limits.to_dict(), separators=(",", ":")),
                },
            )
            + QWEN_PYTHON_FORMAT
        )

    # Case 3: Single-arm external simulator (MetaWorld / ManiSkill / Franka RoboUniverse)
    if toolkit._has_orientation:
        if toolkit._has_gripper:
            orient_clause = (
                "Full three-axis orientation is supported via move_pose(quaternion_xyzw=[x,y,z,w]) or "
                "move_delta(rotation_vector_world=[rx,ry,rz]). TCP +Z points toward the fingertips (approach) "
                "and gripper jaws open/close along TCP +/-Y; omit quaternion_xyzw to keep the current orientation."
            )
        else:
            orient_clause = (
                "Full three-axis orientation is supported via move_pose(quaternion_xyzw=[x,y,z,w]) or "
                "move_delta(rotation_vector_world=[rx,ry,rz]); tool +Z points along the tool toward its tip."
            )
    else:
        orient_clause = (
            "Orientation is fixed on this robot; specify translation via "
            "move_pose(target=...) or move_delta(dxyz=...)."
        )

    grip_clause = (
        "Gripper convention: -1 opens fully, +1 closes fully, 0 or 'hold' preserves current grasp."
        if toolkit._has_gripper
        else "This robot has no gripper jaws."
    )
    general = (
        f"Control this {toolkit._env_name} single-arm robot through persistent Python cells. "
        f"The task and the Python API reference below are fixed; each observation update supplies the current state "
        f"and current RGB images from cameras {cams_str}. Use measured world XYZ (+X forward, +Y left, +Z up) and radians.\n"
        f"{orient_clause} {grip_clause}\n\n" + grounding_text + "\n\n" + _CLEAN_FEEDBACK
    )
    sections = {
        "GENERAL": general,
        "NATIVE_MOTION_DETAILS": sf.move_delta_guidance(primary_cam, python=False),
        "SEMANTIC_MAP": sem_block,
        "CAPABILITIES": "Enabled ACT primitives: "
        + ", ".join(sorted(t.name for t in policy.robot_tools())),
    }
    prompt_obj = StatelessCodePrompt(
        leading_guidance=sf.move_delta_guidance(primary_cam, python=True),
        runtime_rules=_CLEAN_RUNTIME_RULES,
        persistence_and_budget=STRUCTURED_PERSISTENCE_AND_BUDGET,
        post_budget_guidance=(
            _CLEAN_ROTATION_GUIDANCE if toolkit._has_orientation else None
        ),
        sections=sections,
        task=toolkit._task_language,
        include_history_section=True,
        history_after="NATIVE_MOTION_DETAILS",
        api_reference_format="json_contract",
        compact_execution_limits=True,
        tool_presentations=_clean_tool_presentations(toolkit._has_gripper),
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
    )
    rendered = render_stateless_code_prompt(
        prompt_obj,
        variables={
            "task_language": toolkit._task_language,
            "pointing_mode": "molmo",
            "code_explanation": False,
            "_stateless_robot_tools": policy.robot_tools(),
            "_stateless_data_tools": policy.data_tools(),
            "_stateless_data_prefix": "data_",
            "_stateless_limits": limits.to_dict(),
        },
    )
    rendered = rendered.replace(
        "tools.mcp__rpent__python(code=...)", "python(code=...)"
    )
    return rendered + QWEN_PYTHON_FORMAT


def run_lento_episode(
    *,
    bridge: SimBridgeClient,
    task_row: dict[str, Any],
    env_name: str,
    out_dir: Path,
    sgl_base_url: str,
    model_name: str,
    molmo_url: str,
    fast_perception_url: str | None,
    max_cells: int = DEFAULT_MAX_CELLS,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = -1,
    gallery_root: Path | None = None,
) -> dict[str, Any]:
    """Execute one single-pass Lento episode over ``bridge`` and save full artifacts."""
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    init_output_dir(out_dir)
    qid = str(task_row["query_id"])
    prompt_text = str(task_row.get("prompt") or "")
    task_dict = (
        json.loads(task_row["answer"])
        if isinstance(task_row["answer"], str)
        else dict(task_row["answer"])
    )

    molmo = (
        MolmoClient(molmo_url, timeout_s=180.0, point_mode="surface")
        if (molmo_url and env_name != "robopaint")
        else None
    )
    fast_p = (
        FastPerceptionClient(fast_perception_url, timeout_s=180.0)
        if (fast_perception_url and env_name != "robopaint")
        else None
    )
    errors: list[str] = []
    verdict: dict[str, Any] | None = None
    planner_result = None
    tk: LentoBridgeToolkit | None = None
    policy: CodePolicyTools | None = None
    backend: ApiStatelessBackend | None = None
    max_act_calls = (
        ROBOPAINT_PER_CELL_MAX_CALLS
        if env_name == "robopaint"
        else DEFAULT_STATELESS_CODE_MAX_CALLS
    )

    try:
        opened = bridge.call(
            "open",
            task=task_dict,
            prompt=prompt_text,
            max_episode_steps=25000,
            robopaint_max_steps=96,
            output_dir=str(out_dir),
        )
        tk = LentoBridgeToolkit(
            bridge,
            opened,
            molmo=molmo,
            fast_perception=fast_p,
            output_dir=out_dir,
            query_id=qid,
            gallery_root=gallery_root,
        )
        policy = CodePolicyTools(
            tk,
            output_dir=out_dir / "code_policy",
            timeout_s=180.0,
            max_calls=max_act_calls,
            include_images=True,
            exclude_tools=("observe",),
            data_tool_prefix="data_",
            finish_any_tool=True,
        )
        sys_prompt = build_lento_system_prompt(
            tk, policy, max_cells=max_cells, max_act_calls=max_act_calls
        )
        (out_dir / "system_prompt.txt").write_text(sys_prompt, encoding="utf-8")
        user_prompt = f"Task: {tk._task_language}"

        provider = OpenAIProvider(base_url=sgl_base_url, api_key="EMPTY")
        oa_model = OpenAIChatModel(model_name, provider=provider)
        overrides = ModelRequestOverrides(
            temperature=float(temperature),
            top_p=float(top_p),
            extra_body={
                **({"top_k": int(top_k)} if int(top_k) > 0 else {}),
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        backend = ApiStatelessBackend(
            model=oa_model,
            max_tokens=8192,
            max_input_tokens=115000,
            reasoning_effort="none",
            tool_choice="auto",
            model_overrides=overrides,
            timeout_s=300.0,
            output_dir=out_dir / "stateless",
        )
        loop = StatelessCodeLoop(
            backend=backend,
            output_dir=out_dir / "stateless",
            max_cells=max_cells,
            max_input_tokens=115000,
            turn_timeout_s=300.0,
            wall_timeout_s=3600.0,
            no_images=False,
            full_feedback_layout=FULL_FEEDBACK_LAYOUT,
        )
        planner_result = loop.solve(
            system_prompt=sys_prompt,
            user_message=user_prompt,
            toolkit=policy,
            max_turns=max_cells,
        )
        if planner_result.error:
            errors.append(str(planner_result.error))
        verdict = tk._finalize_internal()
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        try:
            if tk is not None:
                verdict = tk._finalize_internal()
            else:
                v = dict(bridge.call("finalize")["verdict"])
                v.pop("canvas_png", None)
                verdict = v
        except Exception:
            verdict = {
                "success": False,
                "score": None,
                "progress": None,
                "step": 0,
                "step_limit": 0,
                "ended": True,
            }
    finally:
        if backend is not None:
            with contextlib.suppress(Exception):
                backend.close()
        if policy is not None:
            with contextlib.suppress(Exception):
                policy.close()
        with contextlib.suppress(Exception):
            bridge.call("close_episode")
        if molmo is not None:
            molmo.close()
        if fast_p is not None:
            fast_p.close()

    stats = planner_result.stats if planner_result is not None else {}
    per_turn_tokens = []
    stateless_dir = out_dir / "stateless"
    if stateless_dir.exists():
        for tf in sorted(stateless_dir.rglob("turn_*.json")):
            with contextlib.suppress(Exception):
                td = json.loads(tf.read_text(encoding="utf-8"))
                per_turn_tokens.append(
                    {
                        "turn": td.get("planner_turn"),
                        "usage": td.get("usage", {}),
                        "elapsed_s": td.get("elapsed_s"),
                        "stop_reason": td.get("stop_reason"),
                    }
                )

    transcript_payload = {
        "query_id": qid,
        "eval_env": env_name,
        "model": model_name,
        "messages": planner_result.messages if planner_result is not None else [],
        "per_turn_tokens": per_turn_tokens,
    }
    (out_dir / "transcript.json").write_text(
        json.dumps(transcript_payload, ensure_ascii=False, indent=2, default=str)
        + "\n",
        encoding="utf-8",
    )

    v = verdict or {}
    pt_sum = int(stats.get("total_input_tokens", 0) or 0) or sum(
        int((pt.get("usage") or {}).get("input_tokens", 0) or 0)
        for pt in per_turn_tokens
    )
    ct_sum = int(stats.get("total_output_tokens", 0) or 0) or sum(
        int((pt.get("usage") or {}).get("output_tokens", 0) or 0)
        for pt in per_turn_tokens
    )
    cached_sum = int(stats.get("total_cached_input_tokens", 0) or 0) or sum(
        int((pt.get("usage") or {}).get("cached_input_tokens", 0) or 0)
        for pt in per_turn_tokens
    )
    result = {
        "query_id": qid,
        "eval_env": env_name,
        "model": model_name,
        "harness": "lento_1.0_stateless_native_prompt_v6",
        "task": task_dict.get("task_name") or task_dict.get("case") or "",
        "instruction": prompt_text,
        "success": bool(v.get("success", False)),
        "score": v.get("score"),
        "progress": v.get("progress"),
        "step": v.get("step"),
        "step_limit": v.get("step_limit"),
        "verdict": v,
        "turns": int(stats.get("turns_used", 0)),
        "cells": int(stats.get("cells_executed", 0)),
        "stop_reason": (
            planner_result.stop_reason if planner_result is not None else "error"
        ),
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": (int(top_k) if int(top_k) > 0 else None),
            "max_cells": max_cells,
            "max_act_calls_per_cell": max_act_calls,
        },
        "tokens": {
            "prompt": pt_sum,
            "completion": ct_sum,
            "total": pt_sum + ct_sum,
            "cached": cached_sum,
            "per_turn": [
                pt
                for pt in per_turn_tokens
                if pt.get("turn") is not None or pt.get("usage")
            ],
        },
        "seconds": round(time.time() - t0, 1),
        "errors": errors,
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return result
