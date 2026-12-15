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

"""Task definitions for the SO-101 RPent extension.

Only the two smoke tests live here: they exercise the tools without assuming
a particular table, object set, or container layout. Add your own task to
``SO101_TASKS`` with the same ``SO101Task`` fields; the flags below switch on
the parts of the integration a task needs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SO101Task:
    """One real-robot task presented to the planner."""

    name: str
    instruction: str
    success_criteria: str
    constraints: tuple[str, ...]
    #: Paint the objects the planner lists out of the policy's image, so it
    #: cannot take a neighbour. Requires ``perception.policy_mask``.
    mask_policy_image: bool = False
    #: Whether the task calls vla_grasp and therefore needs an action model.
    requires_action_model: bool = False
    #: Refuse to open the jaws after a staging move until the policy has tried
    #: the release; set_gripper is then only the fallback.
    require_policy_release: bool = False
    #: The planner places objects itself, so it needs the wrist calibration for
    #: remember_container to measure where each container stands.
    measure_containers: bool = False
    #: How far the container reaches away from the arm, in metres, when the
    #: measured near edge is stepped inwards to find its middle. Overrides
    #: ``perception.policy_mask.container_depth_m`` for this task; a round plate
    #: needs its diameter, a rectangular bin its depth.
    container_depth_m: float | None = None
    #: Lowest staging height allowed while the jaws hold something. A shallow
    #: container is what makes this matter: an object hanging below the jaws
    #: would reach the table and press on it.
    carry_height_floor_m: float | None = None
    #: Lowest height the tip may cross the table at while carrying. A shallow
    #: plate can be crossed lower than a tall bin, provided the object is level.
    carry_cross_min_m: float | None = None


SO101_TASKS = {
    0: SO101Task(
        name="primitive_smoke_test",
        instruction=(
            "Inspect the current state, then exercise one small joint motion, "
            "open and partly close the gripper, and return to the rest pose."
        ),
        success_criteria=(
            "Every primitive returns a usable result and the recorded joint state "
            "and wrist image agree with the commanded change."
        ),
        constraints=(
            "Keep each joint change at or below 0.05 rad per call.",
            "Do not call vla_grasp in this task.",
            "Stop immediately if the image or state indicates unsafe motion.",
        ),
    ),
    1: SO101Task(
        name="vla_grasp",
        requires_action_model=True,
        instruction=(
            "Bring one object into the policy's view and pick it up. This task "
            "ends with the object held: it does not carry or place it."
        ),
        success_criteria=(
            "The object follows the jaws upward and stays between them in the "
            "wrist image."
        ),
        constraints=(
            "The policy starts from rest or an aim_pan pose and sees only the "
            "crop the tool returns; anything outside that crop is invisible to "
            "it. Name the object in the crop before calling vla_grasp, and "
            "never grasp blind.",
            "Find the object with one scan_table, call aim_pan with the cell's "
            "pan_rad and elbow_drop_rad, and run "
            "vla_grasp(max_chunks=8, stop_when_holding=True); it stops once the "
            "jaws hold something and the tip has risen. Do not keep running the "
            "policy after the object is up.",
            "Read holding from the result, not the image: false means an empty "
            "hand. On a miss, go_to_rest and try once more from the same cell; "
            "a second miss means leave the object and say why.",
            "Never call go_to_rest, aim_pan or scan_table while holding: they "
            "drive the arm to the rest pose and drag the object with it.",
            "Finish success once the object is held, and failure after two "
            "misses or when no cell frames it.",
        ),
    ),
}


def get_so101_task(task_id: int) -> SO101Task:
    """Return a task by numeric ID with a clear error for unknown IDs."""
    try:
        return SO101_TASKS[int(task_id)]
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"unknown SO-101 task {task_id!r}; choices are {sorted(SO101_TASKS)}"
        ) from exc
