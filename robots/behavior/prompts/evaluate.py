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
    "Start with the task_objects from reset. Match the next unfinished task condition to a "
    "bound instance name and query view_env_state(object_name=...) for its pose, parts and "
    "the latest head and wrist views. Use a part's world pose when targeting a switch or "
    "handle. Keep the instance name through contact and recheck it before the next action. "
    "Stop on native termination, truncation or unknown execution.\n"
)

VLA_APPROACH = (
    "Approach an out-of-reach target with one vla_act() block at a time. This tool follows "
    "the task instruction. A stationary world target stays valid after a base turn. "
    "Inspect the new hand poses and approach clearance before reaching."
)

NAVIGATION = (
    "If the VLA approach stalls outside arm reach, choose a clear nearby floor stance. "
    "navigate_to(xy_base=[x, y]) uses the current base frame in metres (+x forward, +y left) "
    "and preserves heading. Check final_dist_m and the wrist views after moving."
)

FINISH = (
    "End the run when the environment reports termination or truncation, or report "
    "an error if the last action could not be confirmed. While the episode is active, "
    "continue the approach or use a fresh observation to recover a stalled motion."
)

MOTION = (
    "move_to(arm, xyz_world, rpy_world_deg, gripper) targets the centre between the fingers. "
    "For translation alone, reuse the selected hand's measured world RPY. For an upright "
    "soda can, choose a reachable grasp candidate for one hand. Open at its pregrasp, "
    "approach its grasp pose with fingers open, then request closure at that same pose. "
    "Check arrival and gripper execution separately. If IK failed with zero steps, choose "
    "another approach. For a floor can below arm reach, let vla_act() lower the torso, then "
    "query the same instance for fresh candidates. If the arm stopped short, inspect the "
    "measured TCP and clearance. "
    "After closure, query the same can, lift a short distance with gripper=0 and query it "
    "again. Start transport when the can rises with the TCP and the wrist view supports a hold. "
    "If the can stayed on the support, reopen and reacquire. For other objects, align a free "
    "hand with the observed part and use the task policy when contact is needed."
)

CONTACT = (
    "Check the intended state change in the same object's observation before advancing. "
    "Watch the object and fingers through the first transport block. If they separate, "
    "reacquire the object. At a closed destination use a free hand, verify opening, then "
    "verify insertion and release. The environment reports task completion."
)

VLA_ONLY = "Only vla_act() can move the {body} in this run."
