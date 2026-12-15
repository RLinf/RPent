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

"""RoboTwin action-model instructions for the shared planner prompt."""

from components.models.uniwam import ACTION_CHUNK_SIZE

DEFAULT_WAM_GUIDANCE = """Use wam_act for one chunk and inspect the new state and images.
Omit prompt for the native task or supply a grounded subtask when needed."""

LINGBOT_RGBD = """Decide first whether the next action needs coordinates.
`lingbot_act` sees the scene. Use it directly for a clear target and phase.
Check progress and grip in its returned images and status. Tracking the
object there is enough to continue a productive grasp, handover or tool use.

For a coordinate move, batch the relevant interior pixels in one
`back_project` call on the latest frame. {segmentation}Reuse a verified measurement while the scene is
unchanged. If still uncertain, change the view or use the action model.

Apply a recipe's manual correction only for the same observed problem.
After a failed plan or stalled correction, check grip and clearance. Once
safe, resume `lingbot_act` for contact or re-grasp instead of chaining
speculative waypoints."""

LINGBOT_SEGMENT = "Use `segment` only if ambiguity would change that move. "

GUIDANCE = {
    "fast-wam": DEFAULT_WAM_GUIDANCE,
    "lingbot": """Call `lingbot_act` with the exact complete current `task_language`
and `use_length=50`. VLA chunk cadence: `1` near contact, completion, or
instability; `2` for steady motion; `3` only for a smooth recipe-backed phase.
Use the same-task recipe's chunk cadence as a prior; repeated VLA calls are
allowed when contact and physical state remain recoverable.""",
    "uniwam": (
        "Omit prompt in wam_act for the native task or supply a grounded subtask "
        f"for this call. Each chunk executes {ACTION_CHUNK_SIZE} qpos actions; "
        "max_chunks defaults to 1. History includes analytic actions. Choose "
        "chunks from current progress; recipe counts from other controllers do "
        "not set UniWAM timing."
    ),
}
