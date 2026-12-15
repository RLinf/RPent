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

"""Harness conventions for LIBERO skills: SKILL.md loader, binding, motion helpers, and frame checks."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from components.tools.rgbd.geometry.common import GripperGeometry, extract_mask_body
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero.tools import recorded_rgbd_frame
from rpent.tools import Tool, ToolResult
from rpent.utils.rpc import RpcError

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from components.models.sam3.client import Sam3Client
    from components.tools.rgbd.geometry.local_point_agent import VisualGrounder
    from robots.libero.tools import LiberoPrimitives
    from rpent.session import EnvState, StepRecord


class RobotSpec(GripperGeometry):
    """Physical morphology and controller tolerances for the Panda manipulator."""

    carry_hop_m: float = 0.20
    carry_lift_m: float = 0.08
    pos_tol_fine_m: float = 0.008
    pos_tol_coarse_m: float = 0.018
    ori_tol_rad: float = 0.10
    step_clip_fine_m: float = 0.012
    step_clip_fast_m: float = 0.025
    max_linear_reach_m: float = 0.30
    rim_obstacle_tilt_deg: float = 15.0


PANDA_SPEC = RobotSpec()


def is_top_down(quat: Sequence[float] | None, *, max_tilt_rad: float = 0.25) -> bool:
    """Return True if ``quat`` keeps tool Z pointing downward within ``max_tilt_rad``."""
    if quat is None:
        return True
    return bool(float(Rotation.from_quat(quat).as_matrix()[:, 2][2]) < -float(np.cos(max_tilt_rad)))


def top_down_quat(yaw: float, current_quat: Sequence[float] | None = None) -> list[float]:
    """Build a top-down wrist quaternion aligned with ``yaw`` closest to ``current_quat``."""
    cands = [Rotation.from_euler("z", c) * Rotation.from_euler("x", np.pi) for c in (yaw, yaw + np.pi)]
    if current_quat is None:
        return cands[0].as_quat().tolist()
    cur = Rotation.from_quat(current_quat)
    return min(cands, key=lambda r: (r * cur.inv()).magnitude()).as_quat().tolist()


def carry_hops(
    primitives: LiberoPrimitives,
    cur_eef: Sequence[float],
    target_xy: Sequence[float],
    carry_z: float,
    gripper: float,
    moves: list[dict[str, Any]] | None = None,
    *,
    hop_m: float = PANDA_SPEC.carry_hop_m,
) -> bool:
    """Lift to ``carry_z`` if below and hop toward ``target_xy`` in bounded steps."""
    env, cur, tgt = primitives.env, np.asarray(cur_eef, dtype=float), np.asarray(target_xy, dtype=float)

    def _rec(stage: str, res: dict[str, Any]) -> bool:
        if moves is not None:
            moves.append({"stage": stage, **res})
        return bool(env.terminated or env.truncated)

    if cur[2] < carry_z - PANDA_SPEC.pos_tol_coarse_m:
        res = primitives.move_to(
            xyz=[float(cur[0]), float(cur[1]), float(carry_z)],
            gripper=gripper, tol=PANDA_SPEC.pos_tol_coarse_m, step_clip=PANDA_SPEC.step_clip_fast_m, max_steps=45,
        ).data
        if _rec("lift", res):
            return True
    xy_delta = tgt - cur[:2]
    xy_dist = float(np.linalg.norm(xy_delta))
    if xy_dist <= hop_m:
        return False
    hops = int(np.ceil(xy_dist / hop_m))
    for idx in range(1, hops):
        wp = [float(cur[0] + (idx / hops) * xy_delta[0]), float(cur[1] + (idx / hops) * xy_delta[1]), float(carry_z)]
        res = primitives.move_to(xyz=wp, gripper=gripper, tol=0.022, step_clip=PANDA_SPEC.step_clip_fast_m, max_steps=45).data
        if _rec("carry", res):
            return True
    return False


def move_pose_clear(
    primitives: LiberoPrimitives,
    xyz: Sequence[float],
    yaw: float,
    *,
    gripper: float,
    tol: float = PANDA_SPEC.pos_tol_fine_m,
    ori_tol: float = 0.08,
    step_clip: float = 0.020,
    max_steps: int = 100,
) -> dict[str, Any]:
    """Servo to ``xyz`` with a top-down wrist aligned to ``yaw``."""
    quat = top_down_quat(yaw, primitives.env.raw_obs().get("robot0_eef_quat"))
    return primitives.move_pose(
        xyz=[float(v) for v in xyz], target_quat=quat, gripper=gripper, tol=tol, ori_tol=ori_tol, step_clip=step_clip, max_steps=max_steps,
    ).data


@dataclass(frozen=True)
class SkillContext:
    """Services, robot morphology, and state adapters passed when binding a skill."""

    state: EnvState
    primitives: LiberoPrimitives
    sam3_client: Sam3Client | None = None
    grounder: VisualGrounder | None = None
    check_cancelled: Callable[[], None] = lambda: None
    robot_spec: Any = None

    @property
    def spec(self) -> Any:
        """Physical morphology and tolerances for the active robot."""
        return self.robot_spec or getattr(self.primitives, "spec", None) or PANDA_SPEC

    def eef_pose(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return current end-effector xyz and optional orientation quaternion."""
        for src in (getattr(self.primitives, "eef_pose", None),):
            if callable(src):
                try:
                    pos, quat = src()
                    return (
                        np.asarray(pos, dtype=float) if pos is not None else None,
                        np.asarray(quat, dtype=float) if quat is not None else None,
                    )
                except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
                    _logger.debug("Adapter eef_pose skipped: %s", exc)
        try:
            raw = self.primitives.env.raw_obs()
            pos, quat = raw.get("robot0_eef_pos"), raw.get("robot0_eef_quat")
            return (
                np.asarray(pos, dtype=float) if pos is not None else None,
                np.asarray(quat, dtype=float) if quat is not None else None,
            )
        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
            _logger.debug("Fallback eef_pose lookup skipped: %s", exc)
            return None, None

    def gripper_aperture(self) -> float | None:
        """Return total jaw aperture in metres when measurable."""
        getter = getattr(self.primitives, "gripper_aperture", None)
        if callable(getter):
            try:
                val = getter()
                return None if val is None else float(val)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                _logger.debug("Adapter gripper_aperture skipped: %s", exc)
        try:
            if (qpos := self.primitives.env.raw_obs().get("robot0_gripper_qpos")) is not None:
                return float(np.abs(np.asarray(qpos, dtype=float)).sum())
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            _logger.debug("Fallback gripper_aperture skipped: %s", exc)
        return None

    def camera_pos(
        self, camera: str, *, step: int | None = None, fallback: Sequence[float] | None = None
    ) -> np.ndarray:
        """Return camera world xyz from recorded metadata, or fallback EEF xyz."""
        try:
            idx = self.state.latest_step if step is None else step
            return np.asarray(self.state.load(f"{camera}_metadata.json", step=idx)["extrinsic_cam2world"], dtype=float)[:3, 3]
        except (FileNotFoundError, KeyError, IndexError, OSError, TypeError, ValueError) as exc:
            _logger.debug("Camera pose lookup skipped: %s", exc)
        if fallback is not None:
            return np.asarray(fallback[:3], dtype=float)
        eef, _ = self.eef_pose()
        return np.asarray(eef[:3], dtype=float) if eef is not None else np.zeros(3, dtype=float)

    def home_eef_pose(self) -> tuple[list[float] | None, list[float] | None]:
        """Return step-0 end-effector position and quaternion if recorded."""
        try:
            s0 = self.state.get(0).state
            if isinstance(s0, dict):
                return s0.get("robot0_eef_pos"), s0.get("robot0_eef_quat")
        except (FileNotFoundError, KeyError, IndexError, OSError, TypeError, ValueError) as exc:
            _logger.debug("Step 0 EEF lookup skipped: %s", exc)
        return None, None

    def capture_rgbd(self, camera: str, size: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Capture an upright RGB image, calibrated world map, and camera metadata."""
        if callable(capture_fn := getattr(self.primitives, "capture_rgbd", None)):
            return capture_fn(camera, size)
        rgb = self.primitives.env.render_camera(camera, height=size, width=size)
        world, cal = self.primitives.camera_world_map(camera, size)
        return np.asarray(rgb, dtype=np.uint8), world, cal


@dataclass(frozen=True)
class SkillBinding:
    """Registered skill tool and its planner-visible overview summary."""

    tool: Tool
    summary: str


@dataclass(frozen=True)
class SkillSpec:
    """Declarative Harness skill specification parsed from a skill's ``SKILL.md``."""

    name: str
    tools: tuple[str, ...]
    description: str
    when_to_use: str
    pixel_input: str
    semantic_input: str
    body: str
    path: Path
    tool_guides: dict[str, dict[str, str]] = field(default_factory=dict)
    required_services: tuple[str, ...] = ()

    def guide_for(self, tool_name: str | None = None, *, semantic: bool = False) -> tuple[str, str, str]:
        """Return ``(summary, input_hint, full_description)`` for one bound tool."""
        entry = self.tool_guides.get(tool_name or "", {})
        summary = entry.get("description", self.description)
        input_hint = entry.get("semantic_input", self.semantic_input) if semantic else entry.get("pixel_input", self.pixel_input)
        full_desc = entry.get("semantic_body", self.body) if semantic else entry.get("body", self.body)
        return summary.strip(), input_hint.strip(), full_desc.strip()


def parse_skill_markdown(path: Path) -> SkillSpec:
    """Parse YAML frontmatter and body sections from one ``SKILL.md`` file."""
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"{path}: SKILL.md must start with '---' YAML frontmatter")
    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"{path}: unterminated YAML frontmatter")
    meta = yaml.safe_load(parts[1]) or {}
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: SKILL.md frontmatter must be a mapping")
    for req in ("name", "tools", "description", "when_to_use"):
        if req not in meta:
            raise ValueError(f"{path}: SKILL.md missing required key {req!r}")
    return SkillSpec(
        name=str(meta["name"]),
        tools=tuple(str(item) for item in meta["tools"]),
        description=str(meta["description"]).strip(),
        when_to_use=str(meta["when_to_use"]).strip(),
        pixel_input=str(meta.get("pixel_input", "")).strip(),
        semantic_input=str(meta.get("semantic_input", "")).strip(),
        body=parts[2].strip(),
        path=path,
        tool_guides={str(k): {str(sk): str(sv) for sk, sv in v.items()} for k, v in (meta.get("tool_guides") or {}).items()},
        required_services=tuple(str(item) for item in meta.get("required_services", ())),
    )


def load_skill_specs(skills_root: Path | None = None) -> dict[str, SkillSpec]:
    """Load every ``*/SKILL.md`` under ``skills_root`` keyed by directory name."""
    root = skills_root or Path(__file__).resolve().parent
    return {md.parent.name: parse_skill_markdown(md) for md in sorted(root.glob("*/SKILL.md"))}


def bind_skill_tool(
    spec: SkillSpec, tool_obj: Tool, context: SkillContext, *, tool_name: str | None = None
) -> SkillBinding:
    """Attach Harness ``SKILL.md`` description and overview summary to a bound tool."""
    summary, input_hint, body = spec.guide_for(tool_name or tool_obj.name, semantic=context.grounder is not None)
    overview = f"{summary} {input_hint}".strip()
    description = f"{input_hint}\n{body}" if input_hint and body else (body or input_hint)
    return SkillBinding(tool=replace(tool_obj, description=description), summary=overview)


def error_result(phase: str, message: str, *, capture_observation: bool = False) -> ToolResult:
    """Build a structured failure result in ``phase`` without spurious step captures."""
    return ToolResult(data={"phase": phase, "error": message}, capture_observation=capture_observation)


def skill_result(
    env: Any, phase: str, *, error: str | None = None, moves: list[dict[str, Any]] | None = None, **extra: Any
) -> ToolResult:
    """Format a normalized skill result payload with status, moves, and recovery metadata."""
    terminated, truncated = bool(env.terminated), bool(env.truncated)
    data: dict[str, Any] = {
        "status": "succeeded" if terminated else "needs_continuation",
        "phase": phase,
        "terminated": terminated,
        "truncated": truncated,
        **extra,
    }
    if error is not None:
        data["error"] = error
        data["status"] = "succeeded" if terminated else "failed"
    elif truncated:
        data["status"] = "truncated"
    if moves is not None:
        data["moves"] = moves
    capture = bool(moves) or (error is None) or terminated or truncated
    return ToolResult(data=data, capture_observation=capture)


def validate_active_frame(
    state: EnvState, env: Any, observation: RGBDFrameRef, *, cameras: tuple[str, ...] | None = None
) -> tuple[StepRecord, np.ndarray] | str:
    """Validate an active episode frame reference and return its record and world map."""
    record = state.latest_record()
    if record is None or observation.step != record.step_idx or observation.episode != record.extras.get("episode_id"):
        return f"Scene step {observation.step} is stale; latest is {state.latest_step}"
    if (cameras is not None and observation.camera not in cameras) or observation.resolution not in ("high", "low"):
        return "Unsupported RGB-D frame reference"
    if recorded_rgbd_frame(state, record, observation.camera, observation.resolution) != observation:
        return "Referenced RGB-D frame is unavailable"
    if env.terminated or env.truncated:
        return "Episode ended before action"
    suffix = "_high" if observation.resolution == "high" else ""
    return record, state.load(f"{observation.camera}_world{suffix}.npz", step=observation.step)


def resolve_pixel_or_ground(
    context: SkillContext,
    observation: RGBDFrameRef,
    world_shape: tuple[int, int],
    *,
    query: str | None,
    point: list[int] | None,
    role: str,
    image_bytes: bytes | None = None,
) -> list[int] | str:
    """Resolve a target ``[row, col]`` either from explicit pixels or Molmo grounding."""
    if context.grounder is not None and query is not None:
        if image_bytes is None:
            suffix = "_high" if observation.resolution == "high" else ""
            image_bytes = context.state.load_bytes(f"{observation.camera}{suffix}.png", step=observation.step)
        try:
            grounded = context.grounder.ground(image_bytes, query)
        except (RpcError, TimeoutError) as exc:
            return f"{role} localization failed: {exc}"
        context.check_cancelled()
        h, w = world_shape
        if not grounded.found or grounded.point_xy is None or grounded.image_size != (w, h) or not np.isfinite(grounded.point_xy).all():
            return f"Confirm {role}_point=[row, col] on this frame and retry"
        col, row = map(round, grounded.point_xy)
        return [row, col]
    if point is not None:
        return [int(point[0]), int(point[1])]
    return f"Provide {role}_point=[row, col]" if context.grounder is None else f"Provide {role} description or {role}_point=[row, col]"


def segment_body(
    sam3_client: Sam3Client,
    state: EnvState,
    observation: RGBDFrameRef,
    world: np.ndarray,
    *,
    point: list[int] | None = None,
    prompt: str | None = None,
    min_score: float = 0.2,
    image_bytes: bytes | None = None,
    check_cancelled: Callable[[], None] = lambda: None,
) -> dict[str, Any] | str:
    """Segment a target body and extract inset depth samples, center, rim, and table height."""
    if image_bytes is None:
        suffix = "_high" if observation.resolution == "high" else ""
        image_bytes = state.load_bytes(f"{observation.camera}{suffix}.png", step=observation.step)
    try:
        result = sam3_client.segment(image_bytes, text_prompt=prompt if point is None else None, point=point, min_score=min_score)
    except (RpcError, TimeoutError) as exc:
        return f"Body segmentation failed: {exc}"
    check_cancelled()
    mask = result.mask
    if not result.found or mask is None or mask.shape != world.shape[:2] or (point is not None and not mask[tuple(point)]):
        return "Mark a visible interior pixel on the moving body"
    body = extract_mask_body(mask, world)
    return body if body is not None else "The selected body has no valid depth samples"
