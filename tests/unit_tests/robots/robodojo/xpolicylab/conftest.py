# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared observation helpers for RoboDojo XPolicyLab unit tests."""

from __future__ import annotations

import numpy as np


def make_observation() -> dict:
    return {
        "instruction": "Test public feedback",
        "episode_status": {
            "step": 0,
            "step_limit": 100,
            "terminated": False,
            "truncated": False,
        },
        "vision": {
            c: {"color": np.zeros((2, 2, 3), dtype=np.uint8)}
            for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        },
        "state": {
            **{f"{a}_arm_joint_state": [0.0] * 6 for a in ("left", "right")},
            **{f"{a}_ee_joint_state": [1.0] for a in ("left", "right")},
            **{
                f"{a}_ee_pose": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
                for a in ("left", "right")
            },
        },
    }


def make_episode_observation(step: int = 0, layout: int = 0) -> dict:
    obs = make_observation()
    obs["episode_status"]["step"] = step
    obs["rpent_episode"] = {"task": "stack_blocks", "seed": 1, "layout": layout}
    obs["extra_info"] = {"detailed_instruction": "Official public task details."}
    return obs
