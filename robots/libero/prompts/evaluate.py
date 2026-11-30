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

"""LIBERO Franka robot-specific additions to the shared planner workflow."""

from __future__ import annotations

from collections.abc import Mapping

from rpent.prompt import evaluate as shared_evaluate
from rpent.prompt import workflow
from rpent.prompt.utils import PromptNode

ROLE = (
    "Control the single-arm LIBERO Franka (`state` has proprioception and "
    "`object_names`, no object coordinates) to satisfy `task_language`."
)

RUNTIME = (
    "Read only curated files under `{{memory_dir}}`; never inspect BDDL, init "
    "files, or `_internal/`."
)

INITIALIZATION = """Call `view_env_state(step=0)` (`step=-1` = latest) to inspect `task_language`,
`state.robot0_eef_pos[2]`, and `agentview_high.png`, and read `{{memory_dir}}/MEMORY.md`
plus matching `task-specific/` / `task-family/` / `global/` leaves in parallel
(reuse only target roles and prompt patterns, never coordinates)."""

_PERCEPTION_FRAME = """Identify scene z-frame from `state.robot0_eef_pos[2]` at `step=0` (`table_z` ≈ `eef_home_z - 0.25`):
- `≈ 0.26`: low table (`table_z ≈ 0.0`)
- `≈ 0.68`: mid table (`table_z ≈ 0.43`, OSC stalls `< 0.44`)
- `≈ 1.17`: high counter (`table_z ≈ 0.90`, stalls `< 0.91`; `pre_pos ≈ 1.05`, `carry ≈ 1.10-1.15`, `release ≈ 1.01`)
Egocentric frame: `+y` is robot-LEFT (`agentview` image-RIGHT)."""

_AGENTVIEW = """Cameras: `agentview_high.png` (1024x1024; never `agentview_policy.png`) is
authority for identity, relations (`_1/_2` names are arbitrary), and relocated
target surfaces (stove/cabinet/rack/plate/basket)."""

_WRIST_REFINEMENT = """`wrist_high.png` refines
local `xy/z` only within `~3-5 cm` of the `agentview` anchor, except one wrist
check for `basket`/cavity mouth; cloth liners bias interior depth, so anchor
mouth `xy/rim_z` on rigid outer rim/wall pixels."""

STANDARD_TOOLS = """Sample 3-8 interior top pixels in `agentview_high.png` via
`back_project({"row": ROW, "col": COL, "step": NN})` (`"resolution": "low"` for
256x256) and take median `world_xyz`. For SAM3
`segment({"prompt": "<color shape and relation>", "camera": "agentview"})` (or
`"point": [ROW, COL]`, mutually exclusive), use visual appearance + relation
phrases (never asset names) and check the overlay."""

GENERIC_TOOLS = """Sample 3-8 interior pixels via
`back_project({"camera": "agentview", "step": NN, "selection": {"image_shape": [1024, 1024], "points_rc": [[ROW, COL]]}})`
(or `box_rc` `[top, left, bottom, right]`) and take median `samples_xyz`. For
`segment({"camera": "agentview", "step": NN, "point": [ROW, COL], "image_shape": [1024, 1024]})`
(or visual `"prompt"`), check the overlay."""

GEOMETRY_TOOL = """For `geometry`, use `query` to describe the whole object,
including distinguishing appearance or spatial relations. Give SAM3 a short object_prompt
with a common object name and useful shape or color. Omit "black" from object_prompt.
Use camera="agentview" and the recorded step. Geometry fits use only that frame.
Choose required_geometry and feature using the evidence visible in that frame.
For ring_center, set feature to upper_inner_ring or upper_outer_ring.
For disk_center or rectangle_center, use upper_face.
For base_center, the surface supporting the object must be visible nearby.
Use supported_round_base for an upright cylindrical body (bottle or mug) or a round
bowl or plate with a visible circular rim and concentric surface. Its rotation axis
meets the support at the requested center. A base_contact_occluded warning means the
lowest visible body samples are above the support and contact is inferred.
    `geometry({"query":"blue cup left of the plate","object_prompt":"blue cup","camera":"agentview","step":0,"required_geometry":["ring_center"],"feature":"upper_inner_ring"})`
In the returned overlay, check that the highlighted object matches the full query,
including its appearance and spatial relations. If the match is wrong or unclear,
discard the coordinates and locate the target again. For a confirmed object, use
geometry.<quantity>.value in world coordinates (metres) when fit_accepted=true.
For visible surface positions, use back_project for selected pixels or segment
for the median position of a mask's valid depth samples.
An object-selection warning means SAM3's highest-scoring mask was used without a
unique point match.
On partial or insufficient_evidence, leave each center in missing_geometry unresolved.
Retry a missing center only if a later agentview frame shows new evidence.
Before coordinate-based motion, record a localization table with each target
and destination's visual evidence, measurement source, observation step,
world position, and uncertainty. Include the sampled pixels for manual positions.
For a basket placement, verify that the destination is inside the opening."""

ACTION = """- Gripper: `gripper=+1` closes/holds, `-1` opens. Hold `+1` during every carry;
  `move_to` and `move_pose` default `gripper=-1` when omitted, so always pass `"gripper": 1` while holding.
- Grasp vs carry: use `pi0_pick` only to grasp (short prompt, `max_chunks <= 8-20`,
  `lift_thresh=0.05` or `0.08` for tall bottles). Confirm lift in `wrist_high.png`
  and `robot0_gripper_qpos` (`0.01-0.05` = holding, `~0.0` = air), lock via
  `set_gripper(gripper=1)` (`steps <= 5` cans, `8-12` else), then script carry,
  `release`, and vertical retreat.
- Rim-hollow & offset placement: for bowls/mugs/cups, offset pre-grasp
  `eef_y ≈ object_y + 0.045`. Before tight/cavity placement, measure
  `held_xy - eef_xy` once in `agentview_high.png` (`target_eef_xy = dest_xy - (held_xy - eef_xy)`);
  for lined baskets, descend with `action_scale=0.10-0.15` to `eef_z ≈ rim_z + 0.04-0.06` before `release`.
- Contact, reach & step budget: use `pi0_doubled` for drawers/doors/insertions,
  or `pi0_pick(..., lift_thresh=999, gripper_closed_thresh=0)` for knobs. Cap
  each single `move_to` horizontal displacement from the current EEF at
  `|Δxy| <= 0.30 m` (splitting longer carries into `2-3` mid waypoints at carry
  `z` so OSC IK does not flip; `step_clip <= 0.020`, `0.012-0.015` cans/bottles)
  and keep `move_to`/`move_pose` `max_steps <= 60-80` so stalls do not exhaust
  the episode step horizon (`truncated=true`)."""

WAM_GUIDANCE = """Use `wam_act` (`max_chunks <= 4`, omit `prompt` for native task or pass a short
subtask) and inspect new state/images; `gripper=+1` closes/holds, `-1` opens."""

RECOVERY = """On `move_to` `final_dist_m > 0.02`, retreat before `set_gripper` and switch to
`move_pose` (`xyz + pitch + yaw`) for deep cabinet/drawer/microwave reaches. If
`pi0_pick` misses, walk `"pick up the <object>"` -> `task_language` -> spatial
qualifier -> `~5 cm` re-stage. If placement misses `terminated`, re-check target
relation and surface identity in `agentview_high.png`."""

SUCCESS_SIGNAL = (
    "Only top-level `terminated=true` confirms success (`pi0_pick.success` is "
    "just a lift check)."
)
SUCCESS = (
    SUCCESS_SIGNAL
    + " Stop acting on `terminated=true` or `truncated=true` and call `finish` once."
)

WAM_ACCESS = "Read only local files under `{{memory_dir}}`; never inspect BDDL, init files, or `_internal/`."
WAM_SUCCESS = (
    "Only top-level `terminated=true` confirms task success. Stop acting when the "
    "episode terminates or truncates, and call `finish` once with the observed "
    "outcome."
)


DIRECT_ACTION = (
    "- Direct action: `execute_action` steps one raw 7-value OSC command when "
    "explicitly needed."
)


def action_section(variables: Mapping[str, object] | None = None) -> str:
    """Include `execute_action` guidance only when direct actions are enabled."""
    if (variables or {}).get("enable_direct_action"):
        return f"{ACTION}\n{DIRECT_ACTION}"
    return ACTION


def perception_section(variables: Mapping[str, object] | None = None) -> str:
    """Build the perception section matching the active LIBERO tool schemas."""
    variables = variables or {}
    geometry = bool(variables.get("geometry"))
    generic = geometry or bool(variables.get("generic_tools"))
    cameras = _AGENTVIEW if geometry else f"{_AGENTVIEW} {_WRIST_REFINEMENT}"
    parts = [
        f"{_PERCEPTION_FRAME}\n\n{cameras}",
        GENERIC_TOOLS if generic else STANDARD_TOOLS,
    ]
    if geometry:
        parts.append(GEOMETRY_TOOL)
    return "\n\n".join(parts)


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Build the LIBERO evaluation system prompt."""
    variables = variables or {}
    if variables.get("policy_kind") == "wam":
        action = (
            f"{WAM_GUIDANCE}\n{DIRECT_ACTION}"
            if variables.get("enable_direct_action")
            else WAM_GUIDANCE
        )
        sections: dict[str, PromptNode] = {
            "ROLE AND TASK": (
                f"{ROLE}\n\n{workflow.RUNTIME}\n\n{WAM_ACCESS}\n\n{WAM_SUCCESS}"
            ),
            "ACTION AND VERIFICATION": action,
        }
        geometry = bool(variables.get("geometry"))
        if geometry or variables.get("generic_tools"):
            loc_parts = [GENERIC_TOOLS]
            if geometry:
                loc_parts.append(GEOMETRY_TOOL)
            sections["PERCEPTION AND LOCALIZATION"] = "\n\n".join(loc_parts)
        return sections
    return shared_evaluate.system_prompt(
        role=ROLE,
        runtime=RUNTIME,
        initialization=INITIALIZATION,
        perception=perception_section(variables),
        action=action_section(variables),
        recovery=RECOVERY,
        success=SUCCESS,
    )
