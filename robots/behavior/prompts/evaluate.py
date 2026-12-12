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
    "Use view_env_state with object_name for live object and part measurements. Omit its "
    "arguments for a new view or pass a recorded image step for replay. "
    "End on native termination or truncation. If execution_unknown is true, stop motion and "
    "report it with finish."
)

VLA_APPROACH = (
    "Start motion and each new skill with vla_act. Set its instruction to one short "
    "command for the current subtask, usually 20 words or fewer. Include the action, target, "
    "and any required hand, support, or contact constraint. Omit reasoning and guessed "
    "offsets. Repeat the same instruction while it makes progress. "
    "Continue VLA while the target becomes clearer, the gap closes, alignment improves, "
    "or the phase advances. If a grasp fails or slips, use VLA to realign and reacquire it. "
    "Before using an assist for stalled motion, identify 8 consecutive executed VLA chunks on the same "
    "skill, target and active hand without progress. Use distinct scene steps and state "
    "the count and evidence. For approach, compare the median gap in the first four and "
    "last four chunks when measured. For contact, lift and placement, check the phase "
    "evidence in fresh views and object state. Observation calls and zero-step blocks add nothing. Reset the "
    "count on progress or a change of skill, target or hand. With missing evidence, take "
    "a fresh view and continue VLA. "
    "When stalled, choose one eligible assist that addresses the observed cause. Check its "
    "effect once, then use VLA for the next motion. Every assist attempt resets the count, "
    "including zero steps, blocked paths and IK failures. Use recovery hints to direct VLA."
)

NAVIGATION = (
    "Keep the base still while a hand is closing on an object or making contact. "
    "Before a navigate_to assist, verify the object is supported and both hands are empty "
    "and clear. State whether to turn or translate. face_target=true turns in place and "
    "sweeps the hands with the base. face_target=false approaches a computed standoff. "
    "The tool takes no approach-side argument. Check the hand-to-target gap after moving."
)

FINISH = (
    "Continue while the episode is active. Use error if a service fails or execution is unconfirmed. "
    "Once the episode ends, report success only for native success. Otherwise report failure or stuck."
)

MOTION = (
    "For an eligible move_to assist, name the stalled gap or pose and the free hand's "
    "short correction. Use fresh measurements for the world TCP pose and gripper=0. "
    "Check the fingertip offset, wrist orientation and clearance before aiming near a part. "
    "A reached waypoint confirms the TCP pose. Verify fingertip alignment in the wrist view. "
    "After ik_failed or zero steps, observe and resume VLA. Retry only after a measured "
    "change in pose or stance. Use VLA for gripper changes and contact."
)

CONTACT = (
    "After contact, refresh the same instance and verify the intended change before advancing. "
    "Confirm a grasp with fresh wrist imagery and the object following the wrist during "
    "lift or transport. Keep the holding hand's assignment while it carries the object. "
    "If a recent lift or transfer leaves the grasp uncertain, preserve the grip and inspect "
    "the object before using that hand for a different skill."
)

VLA_ONLY = "Only vla_act can move the {body} in this run."
