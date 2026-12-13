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

"""RoboPaint system prompts, API contract presentations, and PromptBundle."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from components.tools.lento.state_format import move_delta_guidance
from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    HISTORY_FIRST_INPUT_GUIDANCE,
    STATELESS_RETURN_CONTRACT,
    StatelessToolPresentation,
    stateless_code_json_api_reference,
)
from rpent.prompt.utils import PromptNode
from rpent.robots.prompt_bundle import PromptBundle

_BASE_BODY = (
    move_delta_guidance("canvas_cam for strokes and scene_cam for scene landmarks")
    + "\n\n"
    + """Robot backend: RoboPaint Franka Panda with a fixed brush/pen tool.
Use move_pose/move_delta to stream brush-tip poses through eai-standard /submit ee_pose at 20 Hz. Positions are world meters and rotations are xyzw in ACTs; the standard service receives wxyz. Each motion is linearly interpolated in position and spherically interpolated in orientation for max_steps, capped at 200 targets (10 s). The robot has no gripper, grasping, native success signal, or collision-checked planner. Contact with the paper and brush depth determine marks; use the target image and current camera image. finish ends the agent phase so the standard service can score the live episode.
Use small pose chunks to learn contact and brush response on the unscored practice sheet first. The main sheet is irreversible. Avoid moving the brush while pressed except for intentional strokes; lift above the sheet between strokes. Do not fill by hatching or contouring: the suite scores both the picture and how it was drawn. There is no live success signal; call finish when the episode is ready to be graded.


Four public live RGB cameras are sent at 512×512: canvas_cam shows the main sheet, scene_cam shows the scene and ink wells, side_cam shows brush height, and practice_cam shows the practice sheet. target is the fixed target reference image at its original size. data.read() also provides the original target RGB.

Each decision uses fresh context and current images. Historical ACT receipts omit redundant robot snapshots.
"""
    + HISTORY_FIRST_INPUT_GUIDANCE
    + "\n\n"
    + """Submit exactly one complete cell using tools.mcp__rpent__python(code=...).
The tool acknowledges the source. The host executes it only after the model turn ends.
robo and data are injected into every cell; use them directly without importing them.
Use robo methods with keyword arguments. data.state() reads current state; data.read(ref)
returns advertised native RGB, depth and calibration arrays.
Each method returns a dictionary with result and state. Inspect actual status, pose
and executed rows before continuing. The namespace survives ordinary cell failures.
stdout and stderr are local archives. Structured receipts and exceptions are feedback.
Use finite loops. End the cell to see a fresh canvas image. Respect the task cell
budget and the per-cell ACT and execution-time limits. An uncertain execution or
terminal service state stops further actions. Completed actions are never replayed.
"""
)

_MOLMO_GUIDANCE = (
    "Use Molmo for absolute scene targets such as the ink well, palette or paper. "
    "Describe the point in move_pose(target={query, camera, offset_xyz}) or "
    "inspect it with ground(query=..., camera=...). Do not choose absolute scene "
    "pixels yourself or reconstruct a world target from them. Use offset_xyz for "
    "local clearance above the grounded surface and move_delta for incremental "
    "strokes relative to the measured brush tip."
)


def robopaint_tool_presentations(mode: str) -> dict[str, StatelessToolPresentation]:
    """Stateless-only JSON Schema presentation overrides for RoboPaint."""
    molmo = mode == "molmo"
    return {
        "move_pose": StatelessToolPresentation(
            title="RoboPaintMove",
            omit_description=not molmo,
            property_descriptions={"target": None} if molmo else None,
            strip_def_descriptions=True,
            def_renames={"RoboPaintMolmoTarget": "RoboPaintSurface"} if molmo else None,
            def_property_descriptions={"RoboPaintSurface": {"query": None}}
            if molmo
            else None,
        ),
        "move_delta": StatelessToolPresentation(
            title="RoboPaintDelta",
            omit_description=True,
            property_descriptions={"dxyz": None},
        ),
        "ground": StatelessToolPresentation(
            title="RoboPaintGround",
            omit_description=True,
            clear_unspecified_property_descriptions=True,
        ),
        "finish": StatelessToolPresentation(
            title="Finish",
            omit_description=True,
            property_descriptions={"summary": None},
        ),
    }


def _task_text(v: Mapping[str, object]) -> str:
    for key in ("task_instruction", "task_language", "task"):
        if isinstance(val := v.get(key), str) and val.strip():
            return val.strip()
    return "RoboPaint"


def _render_body(v: Mapping[str, object]) -> tuple[str, str]:
    mode = str(v.get("pointing_mode", "molmo"))
    if mode not in {"molmo", "none"}:
        raise ValueError(f"unsupported RoboPaint pointing_mode: {mode!r}")
    parts = [_BASE_BODY]
    if mode == "molmo":
        parts.append(_MOLMO_GUIDANCE)
    return "\n\n".join(parts), mode


def _fallback_system(variables: Mapping[str, object] | None = None) -> PromptNode:
    v = variables or {}
    return {
        "RoboPaint operating guidance": _render_body(v)[0],
        "Task": _task_text(v),
    }


@dataclass(frozen=True)
class RoboPaintPromptBundle(PromptBundle):
    """PromptBundle preserving RoboPaint stateless layout and JSON API contract."""

    def stateless_full_feedback_layout(
        self, variables: Mapping[str, object] | None = None
    ) -> str | None:
        v = variables or {}
        if v.get("policy_mode") == "code" and v.get("planner") == "stateless":
            return FULL_FEEDBACK_LAYOUT
        return None

    def render(
        self, variant: str, *, variables: Mapping[str, object] | None = None
    ) -> str:
        v = variables or {}
        if variant != "system" or self.stateless_full_feedback_layout(v) is None:
            return super().render(variant, variables=variables)
        body, mode = _render_body(v)
        if v.get("stateless_backend") == "api" or v.get("transport") in {"api", "chat"}:
            body = body.replace(
                "tools.mcp__rpent__python(code=...)", "python(code=...)"
            )
        rt = v.get("_stateless_robot_tools")
        if isinstance(rt, Iterable) and not isinstance(rt, (str, bytes)):
            dt = v.get("_stateless_data_tools")
            # Frozen for training parity: keep "astra" label, STATELESS_RETURN_CONTRACT,
            # include_explanation=False, and the Task:/API:/limits tail format.
            returns = {
                **STATELESS_RETURN_CONTRACT,
                "motion": "execution reports requested and executed rows, tracking errors and service stop status.",
            }
            if mode != "molmo":
                del returns["ground"]
            api_ref = stateless_code_json_api_reference(
                rt,
                dt
                if isinstance(dt, Iterable) and not isinstance(dt, (str, bytes))
                else (),
                data_prefix=str(v.get("_stateless_data_prefix") or "data_"),
                pointing_mode="molmo" if mode == "molmo" else "astra",
                include_explanation=False,
                tool_presentations=robopaint_tool_presentations(mode),
                return_contract=returns,
            )
        else:
            api_ref = str(v.get("code_policy_api") or "")
        raw_limits = v.get("_stateless_limits")
        limits = (
            json.dumps(raw_limits, ensure_ascii=False, separators=(",", ":"))
            if isinstance(raw_limits, Mapping)
            else str(v.get("execution_limits") or "")
        )
        return f"{body}\n\nTask: {_task_text(v)}\nAPI: {api_ref}\n{limits}"


def build_robopaint_prompt_bundle() -> RoboPaintPromptBundle:
    """Build the ``PromptBundle`` registered by ``robots.robopaint``."""
    return RoboPaintPromptBundle(
        system=_fallback_system,
        user=lambda v=None: _task_text(v or {}),
        code_system=_fallback_system,
    )
