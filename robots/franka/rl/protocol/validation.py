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

"""Pure-stdlib tool argument relational validation and actionable feedback hints."""

from __future__ import annotations

from typing import Any

PAINT_MAX_WAYPOINTS = 32


# Environment -> action_kind used to route execute_actions argument hints without
# importing simulator or pydantic dependencies.
_ENV_ACTION_KIND: dict[str, str] = {
    "libero": "single_arm",
    "robolab": "single_arm",
    "robocasa": "mobile",
    "metaworld": "position_only",
    "robotwin": "dual_arm",
    "robodojo": "dual_arm",
    "maniskill": "dynamic",
    "robouniverse": "dynamic",
    "real_arx": "single_arm",
    "real_dual_arx": "dual_arm",
    "real_franka": "single_arm",
    "real_dual_franka": "dual_arm",
}


def register_env_action_kind(environment: str, action_kind: str) -> None:
    """Register or update the action_kind used for ``argument_hint``."""
    _ENV_ACTION_KIND[environment] = action_kind


def validate_relations(name: str, arguments: dict[str, Any]) -> None:
    """Validate cross-field box/z-range invariants not expressible in JSON Schema."""
    del name
    box = arguments.get("box")
    if box is not None:
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("box must be [row_min, col_min, row_max, col_max]")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("box must have row_min < row_max and col_min < col_max")
    z_key = "z_range_cm" if "z_range_cm" in arguments else "z_range_m"
    z = arguments.get(z_key)
    if z is not None:
        if not isinstance(z, list) or len(z) != 2:
            raise ValueError(f"{z_key} must have 2 elements [low, high]")
        if z[0] > z[1]:
            raise ValueError(f"{z_key} must be [low,high] with low <= high")


def argument_hint(
    name: str, environment: str = "libero", *, max_actions_per_call: int | None = None
) -> str:
    """Short actionable model feedback on invalid tool arguments."""
    if environment == "robopaint":
        if name == "execute_actions":
            limit = max_actions_per_call or PAINT_MAX_WAYPOINTS
            return (
                f"Supply 1..{limit} move_to waypoints in actions. Each xyz must be three "
                "finite numbers in centimetres within the reachable workspace. "
                "Optional orientation_rpy must be three finite numbers in radians. "
                "Optional duration_s must be 0.08..20 s per waypoint and <=20 s in total. "
                "Set observe to none, side, overhead, or all."
            )
        if name == "submit_painting":
            return "Call submit_painting alone with empty arguments ({})."
        if name == "view_env":
            return "Supply optional camera ('all', 'overhead', or 'side')."
    if name == "execute_actions":
        kind = _ENV_ACTION_KIND.get(environment, "single_arm")
        if kind == "dynamic":
            return (
                "Use the declared actions for this robot. "
                "Set observe to none, all, or a declared camera."
            )
        if kind == "position_only":
            return (
                "Use move_to with xyz only (fixed wrist orientation) or "
                "set_gripper with opening 0..1 in execute_actions; optional "
                "observe must be none, all, or a declared camera."
            )
        if kind == "dual_arm":
            return (
                "Follow the declared native action fields and orientation "
                "convention; include the selected arm where required and use "
                "none, all, or a declared camera for observe."
            )
        return (
            "Supply a non-empty actions list within K; each item must be "
            "move_to with a target or set_gripper with opening 0..1, and "
            "optional observe must be none, all, or a declared camera."
        )
    return {
        "segment": "Supply exactly one non-empty prompt or point [row,col]; follow the tool's camera/step requirements.",
        "back_project": "Supply exactly one pixel, box or mask_id; pixel/box must match the displayed camera and frame.",
    }.get(name, "Follow the declared required fields and value ranges.")


_TOOL_SYNTAX_MARKERS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
)


def classify_empty_tool_calls(
    raw_text: str,
    *,
    thinking_enabled: bool = True,
    parse_diag: str | None = None,
) -> tuple[str, str, str]:
    """Classify a non-truncated turn with ``len(calls) == 0`` into protocol error subtypes.

    Returns ``(error_kind, subtype_detail, feedback_message)`` where ``error_kind`` is
    either ``"tool_syntax_malformed"`` or ``"plain_text_early_exit"``.
    """
    text = raw_text or ""
    if parse_diag == "missing_think_end" or (
        thinking_enabled and "</think>" not in text
    ):
        return (
            "tool_syntax_malformed",
            "missing_think_end",
            "Malformed response (missing_think_end): close your reasoning with </think> and emit valid <tool_call><function=...>...</function></tool_call> blocks.",
        )

    body = text.split("</think>", 1)[1] if "</think>" in text else text
    if parse_diag:
        return (
            "tool_syntax_malformed",
            parse_diag,
            f"Malformed tool call syntax ({parse_diag}). Emit valid <tool_call><function=...>...</function></tool_call> blocks.",
        )

    if any(marker in body for marker in _TOOL_SYNTAX_MARKERS):
        if "<tool_call>" in body or "</tool_call>" in body:
            if (
                "<function=" in body
                and "</function>" not in body
                and "</tool_call>" in body
            ):
                subtype = "malformed_function_tag"
            elif (
                "<parameter=" in body
                and "</parameter>" not in body
                and "</function>" in body
            ):
                subtype = "malformed_parameter_tag"
            else:
                subtype = "unclosed_tool_call"
        elif "<function=" in body or "</function>" in body:
            subtype = "malformed_function_tag"
        else:
            subtype = "malformed_parameter_tag"
        return (
            "tool_syntax_malformed",
            subtype,
            f"Malformed tool call syntax ({subtype}). Emit valid <tool_call><function=...>...</function></tool_call> blocks.",
        )

    return (
        "plain_text_early_exit",
        "plain_text_early_exit",
        "The episode has not ended natively. Do not reply with plain text; call an appropriate tool to continue or verify.",
    )
