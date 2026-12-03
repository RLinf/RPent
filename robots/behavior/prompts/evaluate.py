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

"""System prompt sections for BEHAVIOR evaluation."""

CONTROL = (
    "Stop on termination, truncation, or unknown execution. Use the tools listed for this run.\n"
    "Compare earlier observations and action results with the latest head and wrist views. "
    "Use the task sequence to identify the first unfinished subtask, its target object or part, "
    "and the change that will confirm completion.\n"
    "Query view_env_state(category=...) and match the object and part to the views. Reuse a "
    "measurement at the same scene_step. Read the part's pose[:3] in robot-base metres. If "
    "only the object pose is available, use it for approach and inspect the contact surface.\n"
)

VLA_APPROACH = (
    "If the target is out of reach, use vla_act() one block at a time while the approach "
    "progresses. A turn can briefly increase the gap. Only this tool moves the base. It follows "
    "the original task and takes no waypoint. Remeasure after the base or target moves before "
    "using a wrist waypoint."
)

NAVIGATION = (
    "Continue vla_act() while the approach progresses. If it stalls outside arm reach, "
    "choose a nearby clear floor stance from which the wrist can reach the part. "
    "navigate_to(xy_base=[x, y]) translates at fixed heading (+x forward, +y left in the "
    "current base frame). If a turn is needed, use one vla_act() block and check the actual "
    "heading. Check final_dist_m after navigation and remeasure the part in the new base frame."
)

FINISH = (
    "End the run when the environment reports termination or truncation, or report "
    "an error if the last action could not be confirmed. While the episode is active, "
    "continue the approach or use a fresh observation to recover a stalled motion."
)

MOTION = (
    "Use move_to(arm=..., xyz=...) for a short withdrawal or to align one wrist with a "
    "reachable part. Choose a free wrist with a clear path using the camera views and the "
    "latest hand_to_part_m distances when available. "
    "Compare the selected wrist's gap to that part before and after. If alignment worsens, "
    "reassess the approach. After ik_failed, check reach and clearance. Remeasure the part "
    "after repositioning before retrying.\n"
    "Before handing control back to the VLA, check where BOTH wrists will start. If a free "
    "wrist is closing on a control that the task does not yet require, withdraw that wrist "
    "with move_to. Pick a free path away from the control and verify the gap "
    "grew. If the next block takes the wrist back, locate the intended item again before "
    "choosing another motion."
)

CONTACT = (
    "After each motion, check the target object's state. Advance when the intended change "
    "is confirmed. If the fingers are aligned and contact is still needed, use one vla_act() "
    "block and check again. Watch the item "
    "through lift and the first transport block. If it descends toward its support, check the "
    "wrist and item together before another block. If they separate, reacquire at a visible "
    "grasp surface. Preserve a confirmed hold. At a closed destination, use a free hand for an "
    "accessible opening part; verify opening, insertion and release before operating it."
)

VLA_ONLY = "Only vla_act() can move the {body} in this run."
