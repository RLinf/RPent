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

"""Offline tests for the hand-run SO-101 hardware diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from tests.e2e_tests.so101 import camera_soak
from tests.e2e_tests.so101.sam3_probe import crop_to_policy, keep_only
from tests.e2e_tests.so101.vla_eval import (
    go_to_start,
    run_trial,
    summarize,
    wilson_interval,
)


def _record(outcome: str, anchor: float = 0.0) -> dict:
    return {"outcome": outcome, "anchor_pan": anchor}


def test_wilson_interval_stays_inside_the_unit_range_at_small_counts():
    low, high = wilson_interval(0, 3)
    assert low == 0.0
    assert 0.0 < high < 1.0

    low, high = wilson_interval(3, 3)
    assert 0.0 < low < 1.0
    assert high == 1.0


def test_wilson_interval_is_wider_for_fewer_trials():
    few = wilson_interval(5, 10)
    many = wilson_interval(50, 100)
    assert many[1] - many[0] < few[1] - few[0]


def test_summarize_groups_by_anchor_and_excludes_invalid_trials():
    records = [
        _record("success", 0.0),
        _record("grasp_failed", 0.0),
        _record("success", 0.45),
        _record("invalid", 0.45),
    ]

    summary = summarize(records)

    assert summary["overall"]["trials"] == 3
    assert summary["overall"]["success"] == 2
    assert summary["invalid"] == 1
    assert summary["by_anchor"]["+0.00"]["trials"] == 2
    assert summary["by_anchor"]["+0.00"]["grasp_failed"] == 1
    assert summary["by_anchor"]["+0.45"]["trials"] == 1


def test_summarize_reports_no_rate_for_an_anchor_without_trials():
    summary = summarize([_record("invalid", 0.0)])

    assert summary["overall"]["rate"] is None
    assert summary["by_anchor"] == {}


def test_crop_to_policy_takes_the_centred_square():
    frame = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)

    cropped = crop_to_policy(frame)

    assert cropped.shape == (4, 4, 3)
    assert np.array_equal(cropped, frame[:, 1:5])


def test_keep_only_keeps_the_masks_and_fills_the_rest_with_the_table_colour():
    frame = np.full((2, 4, 3), 200, dtype=np.uint8)
    frame[0, 0] = (255, 0, 0)
    mask = np.zeros((2, 4), dtype=bool)
    mask[0, 0] = True

    kept = keep_only(frame, [mask], fill=None)

    assert np.array_equal(kept[0, 0], (255, 0, 0))
    # The removed pixels take the median of their own colours, not a fixed grey.
    assert np.array_equal(kept[1, 1], (200, 200, 200))


def test_keep_only_honours_an_explicit_fill():
    frame = np.full((2, 2, 3), 200, dtype=np.uint8)
    mask = np.zeros((2, 2), dtype=bool)
    mask[0, 0] = True

    kept = keep_only(frame, [mask], fill=7)

    assert kept[0, 0].tolist() == [200, 200, 200]
    assert kept[1, 1].tolist() == [7, 7, 7]


def test_go_to_start_sets_the_zero_anchor_from_a_nonzero_rest_pan():
    class Env:
        def __init__(self):
            self.gotos = []

        def get_robot_state(self):
            return {"gripper_position": 0.0}

        def go_to_rest(self):
            return {
                "ok": True,
                "robot_state": {
                    "joint_position": [0.05, -1.7, 1.6, 1.1, 0.0],
                    "gripper_position": 0.0,
                },
            }

        def goto_joints(self, joints):
            self.gotos.append(list(joints))
            return {"ok": True}

    env = Env()
    go_to_start(env, 0.0)

    assert env.gotos == [[0.0, -1.7, 1.6, 1.1, 0.0]]


def test_go_to_start_reports_a_refused_rest_move():
    class Env:
        def get_robot_state(self):
            return {"gripper_position": 0.0}

        def go_to_rest(self):
            return {"ok": False, "refused": "servo fault"}

    with pytest.raises(RuntimeError, match="go_to_rest failed"):
        go_to_start(Env(), 0.0)


def test_run_trial_refuses_a_diverged_policy_chunk_before_stepping():
    class Env:
        def __init__(self):
            self.chunk_calls = 0

        def get_observation(self):
            return {"states": np.zeros(6, dtype=np.float32)}

        def get_robot_state(self):
            return {
                "joint_limits": {
                    "low": [-1.91, -1.75, -1.69, -1.66, -2.79],
                    "high": [1.91, 1.75, 1.69, 1.66, 2.79],
                }
            }

        def chunk_step(self, actions):
            self.chunk_calls += 1
            return {
                "observation": self.get_observation(),
                "steps_executed": 1,
                "terminated": False,
                "truncated": False,
            }

    class Model:
        def predict(self, observation, options=None):
            actions = np.zeros((2, 6), dtype=np.float32)
            actions[0, 2] = 5.0
            return actions

    env = Env()
    with pytest.raises(ValueError, match="out of distribution"):
        run_trial(env, Model(), "pick", max_chunks=1)

    assert env.chunk_calls == 0


def test_camera_soak_report_writes_motion_errors_to_its_directory(tmp_path):
    code = camera_soak._report(
        "sweep",
        [1.0, 2.0],
        [],
        directory=tmp_path,
        errors=["env.goto_joints refused: limit"],
    )

    assert code == 1
    text = (tmp_path / "report.txt").read_text()
    assert "motion error: env.goto_joints refused: limit" in text
