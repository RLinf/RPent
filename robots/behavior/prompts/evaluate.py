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
    "vla_act controls the base, torso and both hands for one block. Pass instruction for the "
    "current unfinished skill using the target and action in task memory. Omit it for the original task. "
    "Keep the same objective until the latest observation confirms the intended change. "
    "Check the hand-to-target gap or intended state change "
    "before repeating a block. If the target tips or slides, query it again before contact."
)

NAVIGATION = (
    "For a target outside arm reach, call navigate_to with its bound object_name and optional "
    "part_name. To face the target first, set face_target=true to turn in place. Check the latest "
    "head image after turning; geometric in-frame alone cannot confirm visibility. With face_target=false, "
    "reached confirms the base XY. Query the same instance again. Check the "
    "target or part against the measured hand pose, clearance and any grasp candidates "
    "before choosing an arm motion. On partial, inspect progress. On blocked, inspect the "
    "named obstacle and wait for a clear path before using that corridor again. Never drive "
    "closer just to turn."
)

FINISH = (
    "End the run when the environment reports termination or truncation, or report "
    "an error if the last action could not be confirmed. While the episode is active, "
    "continue the approach or use a fresh observation to recover a stalled motion."
)

MOTION = (
    "Use move_to for a short, clear TCP motion in world coordinates. For translation alone, "
    "reuse the selected hand's measured world RPY. A static world target stays fixed after "
    "a base turn. On ik_failed read error.recovery. For change_stance, reposition the "
    "base or torso, or select a reachable hand. For change_grasp, use ik_rpy_world_deg "
    "only if it suits the contact and path. For change_orientation_or_stance, query a new "
    "grasp or reposition if orientation is required. For reobserve, refresh the target "
    "and choose a new approach. If the arm stops short, inspect final_tcp_world and "
    "clearance. If arm_executed_steps is zero, "
    "gripper_executed_steps counts only finger commands. Compare the measured TCP before "
    "and after the action to see whether the hand advanced. "
    "When a grasp candidate is available, open at pregrasp and hold open on approach. Close "
    "at the grasp pose, query the same instance, then lift briefly with gripper=0 and query "
    "it again. Use lift_evidence.status to decide. Carry on followed_lift, reacquire on "
    "did_not_follow_lift, and inspect the reason and gather evidence on unknown."
)

CONTACT = (
    "After contact, query the same instance for the intended change before advancing. "
    "Track any held object and the wrist through the first transport block."
)

VLA_ONLY = "Only vla_act() can move the {body} in this run."
