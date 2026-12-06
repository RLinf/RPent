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
    "Choose the next unfinished task condition and its bound instance from reset task_objects. "
    "Issue at most one motion call per reply. Read its receipt before choosing the next motion. "
    "Use view_env_state(object_name=...) for measurements and state, including a switch or "
    "handle's world pose. For camera images, use view_env_state() for new views or "
    "view_env_state(step=recorded_image_step) to replay a saved frame. "
    "End on native termination or truncation. If execution_unknown is true, stop issuing "
    "actions and report the uncertainty with finish."
)

VLA_APPROACH = (
    "Use vla_act(instruction=...) for each motion. Give one current skill, bound target and "
    "active hand. Mention any supporting hand. Let VLA walk, lean, reach and manipulate even "
    "if progress is slow. Track consecutive VLA chunks for the same skill, target and active "
    "hand using confirmed action receipts and distinct scene steps. Start with zero stalled "
    "chunks. Count each executed VLA block once. Observation calls and zero-step actions add "
    "nothing. "
    "Review an assist only after 8 consecutive VLA chunks without progress. For an approach, "
    "compare the median hand-to-target distance in the first four and last four chunks when "
    "measured. A dip followed by a rebound to the same gap can count toward a stall. Check "
    "the recent trend and views. A gradually closing gap, better alignment, or "
    "the task-specific state change counts as progress and restarts the count. Use the "
    "phase-specific measure in memory for lifting, pressing or placement. If the evidence is "
    "incomplete, gather a fresh observation and continue VLA. "
    "At eight, inspect the head and active wrist. If a specific obstruction or contact error "
    "remains, name the evidence and one observable improvement before selecting one available "
    "auxiliary motion. Otherwise continue VLA. After that single call, including partial or "
    "zero-step execution, check its effect. The next motion must be vla_act. Start a fresh "
    "count after any assist or a change of skill, target or active hand."
)

NAVIGATION = (
    "After the 8-chunk stall check, use navigate_to once for a clear approach to a named "
    "instance or part, or face_target=true for a stalled visual search. Check the new view or "
    "hand reach from the new stance. Use the receipt to direct the next VLA block, including "
    "when the route is blocked."
)

FINISH = (
    "End the run when the environment reports termination or truncation, or report "
    "an error if the last action could not be confirmed. While the episode is active, "
    "continue the approach or use a fresh observation to recover a stalled motion."
)

MOTION = (
    "After the 8-chunk stall check, use move_to once for a short correction to a stable, "
    "measured contact on a clear path. Use world TCP XYZ and a suitable world RPY and preserve "
    "the supporting hand. Check executed steps and the effect on the hand and object. Give "
    "any IK recovery advice to VLA for its next block. A reached waypoint alone does not "
    "confirm contact or task progress."
)

CONTACT = (
    "After contact, query the same instance for the intended change before advancing. "
    "Track any held object and the wrist through the first transport block."
)

VLA_ONLY = "Only vla_act() can move the {body} in this run."
