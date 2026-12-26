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

"""Static task definitions and RPC metadata contracts for the R2 robot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

R2_CAMERA_NAMES: tuple[str, ...] = ("head", "wrist_left", "wrist_right")
R2_POSE_SOURCES: tuple[str, ...] = ("foundationpose", "encoder")


@dataclass(frozen=True)
class R2TaskSpec:
    """Task metadata for one R2 Rubik's Cube workflow."""

    name: str
    instruction: str
    initial_mode: str
    requires_solved_cube: bool = True


R2_TASKS: dict[str, R2TaskSpec] = {
    "solve_held": R2TaskSpec(
        name="solve_held",
        instruction=(
            "Inspect the 3x3 Rubik's Cube already held in R2's gripper, deduce a "
            "valid Singmaster move sequence that restores all six faces to solid "
            "colors, execute the moves closed-loop on R2, and verify that the cube "
            "reaches the solved state."
        ),
        initial_mode="already_holding",
        requires_solved_cube=True,
    ),
    "handoff_and_solve": R2TaskSpec(
        name="handoff_and_solve",
        instruction=(
            "Move R2's dual arms to the collision-free start pose, clamp the 3x3 "
            "Rubik's Cube placed in the holding gripper, localize its 6D pose, and "
            "execute Singmaster moves until all six faces are solved."
        ),
        initial_mode="handoff",
        requires_solved_cube=True,
    ),
    "pickup_and_solve": R2TaskSpec(
        name="pickup_and_solve",
        instruction=(
            "Autonomously pick up the 3x3 Rubik's Cube from the tabletop using "
            "R2's four-stage multi-camera RGB-D + FoundationPose pickup, transfer "
            "it to the standard midair hold, and restore all six faces."
        ),
        initial_mode="table",
        requires_solved_cube=True,
    ),
    "primitive_check": R2TaskSpec(
        name="primitive_check",
        instruction=(
            "Diagnose R2 controller health, dual-arm forward kinematics, 6D cube "
            "pose estimation, and closed-loop manipulation primitives without "
            "claiming cube-solve benchmark completion."
        ),
        initial_mode="already_holding",
        requires_solved_cube=False,
    ),
}


def resolve_r2_task(task: str) -> R2TaskSpec:
    """Return the validated :class:`R2TaskSpec` for ``task``."""
    key = str(task).strip().lower()
    spec = R2_TASKS.get(key)
    if spec is None:
        raise ValueError(
            f"Unsupported R2 task {task!r}; expected one of {tuple(R2_TASKS)}."
        )
    return spec


def env_runtime_contract(
    *,
    task: str,
    seed: int,
    scramble_steps: int,
    pose_source: str,
    dummy: bool = False,
) -> dict[str, Any]:
    """Build the canonical ``env.get_env_meta`` dictionary for R2."""
    spec = resolve_r2_task(task)
    if pose_source not in R2_POSE_SOURCES:
        raise ValueError(
            f"Unsupported pose_source {pose_source!r}; expected one of {R2_POSE_SOURCES}."
        )
    return {
        "runtime": "rpent_r2_cube_env",
        "robot": "r2",
        "task": spec.name,
        "initial_mode": spec.initial_mode,
        "requires_solved_cube": spec.requires_solved_cube,
        "seed": int(seed),
        "scramble_steps": int(scramble_steps),
        "pose_source": pose_source,
        "dummy": bool(dummy),
        "arms": ["left", "right"],
        "cameras": list(R2_CAMERA_NAMES),
        "explicit_reset_only": True,
    }
