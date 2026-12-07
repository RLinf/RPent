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
    "Use the native task instruction as the end goal. Follow task-memory prerequisites when provided "
    "and select the bound instance for the current phase from reset task_objects. "
    "Issue one motion call at a time and read its receipt before choosing another. "
    "Use view_env_state(object_name=...) for live object and part measurements. Use "
    "view_env_state() for new views or view_env_state(step=recorded_image_step) for replay. "
    "End on native termination or truncation. If execution_unknown is true, stop motion and "
    "report it with finish."
)

VLA_APPROACH = (
    "Use vla_act(instruction=...) for the first motion and each new skill. Write one short "
    "command for the current subtask, usually 20 words or fewer. Include the action, target, "
    "and any required hand, support, or contact constraint. Omit reasoning and guessed "
    "offsets. Repeat the same instruction while it makes progress. "
    "Continue VLA while the target becomes clearer, the gap closes, alignment improves, "
    "or the phase advances. If a grasp fails or slips, use VLA to realign and reacquire it. "
    "Use an available post-grasp wrist correction from MEMORY before starting the press skill. "
    "Before other auxiliary motion, identify 8 consecutive executed VLA chunks on the same "
    "skill, target and active hand without progress. Use distinct scene steps and state "
    "the count and evidence. For approach, compare the median gap in the first four and "
    "last four chunks when measured. For contact, lift and placement, check the phase "
    "evidence in MEMORY. Observation calls and zero-step blocks add nothing. Reset the "
    "count on progress or a change of skill, target or hand. With missing evidence, take "
    "a fresh view and continue VLA. "
    "When stalled, choose one eligible assist that addresses the observed cause. Check its "
    "effect once, then use VLA for the next motion. Every assist attempt resets the count, "
    "including zero steps, blocked paths and IK failures. Use recovery hints to direct VLA."
)

NAVIGATION = (
    "For an eligible navigate_to assist, choose one clear stance change toward the current "
    "bound target or face_target=true when stalled while finding it. Check the new view "
    "and reach before continuing VLA. Follow the carrying rules in MEMORY."
)

FINISH = (
    "End the run when the environment reports termination or truncation, or report "
    "an error if the last action could not be confirmed. While the episode is active, "
    "continue the approach or use a fresh observation to recover a stalled motion."
)

MOTION = (
    "For an eligible move_to assist, use gripper=0 for one short world-TCP correction "
    "on a clear path. Default to the free hand. A holding hand can use a small rotation "
    "at its measured TCP position with gripper=0 when MEMORY permits it. Follow MEMORY "
    "for any other gripper command. Contact assists require permission in MEMORY and "
    "a fresh, verified contact point and approach direction. Check executed steps "
    "and the actual effect. A reached waypoint confirms the TCP pose."
)

CONTACT = (
    "After contact, refresh the same instance and verify the intended change before advancing. "
    "Confirm a grasp with fresh wrist imagery and the object following the wrist during "
    "lift or transport. Keep the holding hand's assignment while it carries the object. "
    "If a recent lift or transfer leaves the grasp uncertain, preserve the grip and inspect "
    "the object before using that hand for a different skill."
)

VLA_ONLY = "Only vla_act() can move the {body} in this run."
