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
from rpent.prompt.utils import PromptNode

ROLE = (
    "Control the single-arm LIBERO Franka Panda in perception-isolated mode "
    "(`state` exposes proprioception and `object_names` without object "
    "coordinates) to satisfy `task_language`."
)

RUNTIME = (
    "Use only curated references under `{{memory_dir}}`; never read BDDL or "
    "init files or `_internal/`."
)

INITIALIZATION = """Start with `view_env_state(step=0)` (`step=-1` selects the latest step) and
inspect `task_language`, `state.robot0_eef_pos[2]`, and `agentview_high.png`.
Consult `{{memory_dir}}/MEMORY.md` and matching entries under `{{memory_dir}}`
(`task-specific/`, `task-family/`, `global/`) when present. Prior recipes may
come from perturbed layouts or include legacy resets: reuse only target roles
and prompt patterns, never coordinates."""

_PERCEPTION_FRAME_AND_CAMERAS = """Check `state.robot0_eef_pos[2]` at `step=0` to identify the scene's table
z-frame before computing any z target (`table_z` sits ~0.25 m below `eef_home_z`):
- `≈ 0.26`: low table (`table_z ≈ 0.0`)
- `≈ 0.68`: mid table (`table_z ≈ 0.43`, OSC stalls below `0.44`)
- `≈ 1.17`: high counter (`table_z ≈ 0.90`, OSC stalls below `0.91`; typical
  `pre_pos_z ≈ 1.05`, `carry_z ≈ 1.10-1.15`, `release_z ≈ 1.01`)
Robot frame is egocentric: `+y` is robot-LEFT (`agentview` image-RIGHT).

Two-camera rule: `agentview_high.png` (1024x1024; never `agentview_policy.png`
for pixels) is semantic authority for identity, spatial relations (`_1/_2` names
do not distinguish duplicates), destination surfaces (plate vs stove burner vs
cabinet/drawer vs basket), and relocated fixtures (fixtures such as stove,
cabinet, or rack may move across episodes — localize placement surfaces
visually). `wrist_high.png` refines local `xy/z` only within `~3-5 cm` of the
`agentview` anchor (reject larger jumps as look-alikes), except for
`basket`/cavity where one wrist check confirms the open mouth; cloth cavity
liners can bias interior depth, so anchor mouth `xy/rim_z` on rigid outer
rim/wall pixels."""

STANDARD_TOOLS = """Sample 3-8 interior top-surface pixels in `agentview_high.png` with
`back_project({"row": ROW, "col": COL, "step": NN})` (1024x1024 default; pass
`"resolution": "low"` only for 256x256) and take the median `world_xyz`.
For SAM3 `segment({"prompt": "<color shape and relation>", "camera": "agentview"})`
(or `"point": [ROW, COL]`; `prompt` and `point` are mutually exclusive), use
plain visual appearance + spatial relation phrases rather than internal asset
identifiers from `object_names`, and verify the returned overlay image before
moving."""

GENERIC_TOOLS = """Sample 3-8 interior pixels on `agentview_high.png` or `wrist_high.png` with
`back_project({"camera": "agentview", "step": NN, "selection": {"image_shape": [1024, 1024], "points_rc": [[ROW, COL]]}})`
(or `box_rc` `[top, left, bottom, right]`) and take the median valid
`samples_xyz`. For SAM3 `segment({"camera": "agentview", "step": NN, "point": [ROW, COL], "image_shape": [1024, 1024]})`
(or `"prompt"` with visual appearance + spatial relation phrases rather than
internal asset identifiers), verify the returned overlay image before moving."""

GEOMETRY_TOOL = """For `geometry`, give `query`, `camera`, and `step`, e.g.
`geometry({"query": "<appearance and relation>", "camera": "agentview", "step": NN, "required_geometry": ["rim_center", "height"]})`.
Use accepted `geometry` measurements (`fit_accepted=true`) for motion and
localize only missing quantities with `back_project` or `segment`; on
`insufficient_evidence`, retry `geometry` only after a task action changes the
view."""

ACTION = """- Gripper sign: in `move_to` and `set_gripper`, `gripper=+1` closes/holds and
  `gripper=-1` opens. Hold `gripper=+1` throughout every carry. `move_pose`
  defaults `gripper` to `-1` (open) when omitted — always pass `"gripper": 1`
  while holding an object.
- Grasp vs transport: `pi0_pick` is for the grasp only (use a short grasp prompt
  and `max_chunks <= 8-20`, `lift_thresh=0.05` or `0.08` for tall bottles; never
  let Pi0 run its trained base-task placement). Confirm lift via `wrist_high.png`
  and `state.robot0_gripper_qpos` (`~0.01-0.05` gap = holding; `~0.0` = air),
  lock grip with `set_gripper(gripper=1)` (`steps <= 5` for cans, `8-12`
  otherwise), then script carry, `release`, and open-gripper vertical retreat.
- Rim-hollow & off-axis grasps: for bowls, mugs, and cups, back-projection/SAM3
  gives the hollow center, so offset pre-position `eef_y ≈ object_y + 0.045` for
  a rim grasp. Before placing any grasped object on a tight target or cavity,
  measure `held_xy - eef_xy` once in `agentview_high.png` and align
  `target_eef_xy = dest_xy - (held_xy - eef_xy)`; for lined baskets, descend
  with `action_scale=0.10-0.15` to `eef_z ≈ rim_z + 0.04-0.06` before `release`.
- Contact skills, workspace & step horizon: use `pi0_doubled` for drawer/door
  open-close and insertions, or `pi0_pick(..., lift_thresh=999, gripper_closed_thresh=0)`
  for knob/contact actuation. Keep every single-step `move_to` within
  `x, y in [-0.30, +0.30]` (split longer carries at safe `carry_z` with
  `step_clip <= 0.020`, `0.012-0.015` for cans/bottles) to avoid OSC IK branch
  flips. Keep `move_to`/`move_pose` `max_steps <= 60-80` so stalled contacts do
  not exhaust the episode step budget (`truncated=true`), batch read-only
  memory/perception calls in parallel, and commit once aligned."""

WAM_GUIDANCE = """Use `wam_act` for one bounded chunk (`max_chunks <= 4`, omit `prompt` for the
native task or pass a short grounded subtask when recovering) and inspect the
new state and images. For scripted moves, localize with `back_project` or
`segment`; `gripper=+1` closes/holds and `-1` opens."""

RECOVERY = """Treat `move_to` `log.result.final_dist_m > 0.02` as a stall: retreat to safe
clearance before issuing `set_gripper`, and switch to `move_pose` (co-varying
`xyz + pitch + yaw`) when `move_to` walls on deep cabinet, drawer, or microwave
reaches. If `pi0_pick` misses, walk the prompt ladder (`"pick up the <object>"`
-> `task_language` -> spatial qualifier -> re-stage pre-position by `~5 cm`)
after re-localizing. If a clean placement does not fire `terminated`, re-check
target relation and destination surface identity in `agentview_high.png`."""

SUCCESS = (
    "Only top-level `terminated=true` in the latest tool result or `view_env_state` "
    "confirms task success (`pi0_pick.success` is only a lift heuristic). Stop "
    "acting on `terminated=true` or `truncated=true`, check the latest state, "
    "and call `finish` once."
)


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
    parts = [
        _PERCEPTION_FRAME_AND_CAMERAS,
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
        return shared_evaluate.system_prompt(
            role=f"{ROLE}\n\n{RUNTIME}\n\n{WAM_SUCCESS}",
            runtime=None,
            initialization=None,
            perception=None,
            action="",
            recovery=None,
            success=None,
            action_model_guidance=WAM_GUIDANCE,
        )
    return shared_evaluate.system_prompt(
        role=ROLE,
        runtime=RUNTIME,
        initialization=INITIALIZATION,
        perception=perception_section(variables),
        action=action_section(variables),
        recovery=RECOVERY,
        success=SUCCESS,
    )
