# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoboDojo XPolicyLab bridge and gripper primitives."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import pytest

from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.primitives import RoboDojoPrimitives
from robots.robodojo.xpolicylab.bridge import Bridge, ExternalEnvironment
from robots.robodojo.xpolicylab.toolkit import set_gripper_target

from .conftest import make_episode_observation, make_observation


def _make_primitives(bridge: Bridge) -> RoboDojoPrimitives:
    return RoboDojoPrimitives(
        env=RoboDojoEnvClient(
            ExternalEnvironment(bridge, lambda *_: {}),
            expected_meta={"mode": "xpolicylab"},
        ),
        check_cancelled=bridge.check,
    )


def _feedback(bridge: Bridge, action: dict, step: int) -> None:
    obs = deepcopy(bridge.obs)
    for arm in ("left", "right"):
        obs["state"][f"{arm}_ee_joint_state"] = action[f"{arm}_ee_joint_state"]
        if f"{arm}_arm_joint_state" in action:
            # Simulate joint tracking error.
            obs["state"][f"{arm}_arm_joint_state"] = (
                np.asarray(action[f"{arm}_arm_joint_state"]) * 0.8
            ).tolist()
    obs["episode_status"]["step"] = step
    bridge.observe(obs)


def test_gripper_target_is_not_reported_as_measured_opening():
    b = Bridge()
    b.observe(make_observation())
    p = _make_primitives(b)
    with ThreadPoolExecutor(1) as pool:
        try:
            f = pool.submit(set_gripper_target, p, arm="right", val=0.0, steps=3)
            targets = []
            for i in range(3):
                action = b.actions.get(timeout=3)
                targets.append(action["right_ee_joint_state"][0])
                _feedback(b, action, i + 1)
            result = f.result(timeout=3).data
            assert result["completed"]
            assert result["executed_steps"] == p.env.history_step == 3
            assert result["gripper_target"] == 0
            assert "gripper_val" not in result
            assert np.allclose(targets, [2 / 3, 1 / 3, 0])
        finally:
            b.stop()


def test_hold_commanded_joints_then_relatch_actual_after_ee_action():
    b = Bridge()
    b.observe(make_observation())
    p = _make_primitives(b)
    with ThreadPoolExecutor(1) as pool:
        try:
            f = pool.submit(
                p.env.step_joint_update, arm="left", arm_qpos=[0.1] * 6, capture=True
            )
            a = b.actions.get(timeout=3)
            before = b.obs
            _feedback(b, a, 1)
            receipt = f.result(timeout=3)
            assert receipt["before_observation"] is before
            assert receipt["action"] == a
            assert receipt["action_type"] == "joint"
            assert receipt["step_result"][3]["executed_actions"] == 1
            f = pool.submit(set_gripper_target, p, arm="right", val=0.0, steps=1)
            a = b.actions.get(timeout=3)
            assert np.allclose(a["left_arm_joint_state"], 0.1)
            _feedback(b, a, 2)
            f.result(timeout=3)
            ee = {
                f"{arm}_{field}": b.obs["state"][f"{arm}_{field}"]
                for arm in ("left", "right")
                for field in ("ee_pose", "ee_joint_state")
            }
            f = pool.submit(p.env.step, ee, capture=True)
            a = b.actions.get(timeout=3)
            before = b.obs
            _feedback(b, a, 3)
            receipt = f.result(timeout=3)
            assert receipt["before_observation"] is before
            assert receipt["action"] == ee
            assert receipt["action_type"] == "ee"
            assert receipt["step_result"][3]["executed_actions"] == 1
            f = pool.submit(set_gripper_target, p, arm="right", val=1.0, steps=1)
            a = b.actions.get(timeout=3)
            assert np.allclose(a["left_arm_joint_state"], 0.08)
            _feedback(b, a, 4)
            f.result(timeout=3)
            assert p.env.history_step == 4
        finally:
            b.stop()


def test_unacknowledged_action_does_not_enter_history():
    b = Bridge()
    b.observe(make_observation())
    p = _make_primitives(b)
    with ThreadPoolExecutor(1) as pool:
        f = pool.submit(set_gripper_target, p, arm="left", val=0.0, steps=1)
        b.actions.get(timeout=3)
        b.stop()
        outcome = f.result(timeout=3)
    assert outcome.execution_uncertain
    result = outcome.data
    assert not result["completed"]
    assert result["executed_steps"] == 0
    assert p.env.history_step == 0
    with pytest.raises(RuntimeError):
        p.env.policy_observation()


def test_public_status_never_exposes_partial_score():
    b = Bridge()
    obs = make_episode_observation()
    obs["episode_status"].update(terminated=True, success=True, score=75)
    b.observe(obs)
    assert b.status == {"step": 0, "step_limit": 100, "success": True}


def test_set_gripper_target_clips_initial_state_and_rejects_nonfinite():
    sent = []

    class FakeEnv:
        def __init__(self, initial):
            self.initial = initial

        def get_motion_state(self):
            return {"left_gripper_target": self.initial}

    class FakePrimitives(RoboDojoPrimitives):
        def __init__(self, initial):
            self.env = FakeEnv(initial)

        def _check_cancelled(self):
            pass

        def _execute(self, actions):
            sent.extend(a["gripper"] for a in actions)
            return {"steps": len(actions)}

    set_gripper_target(FakePrimitives(1.2), arm="left", val=0.0, steps=2)
    assert sent == [pytest.approx(0.5), pytest.approx(0.0)]

    with pytest.raises(ValueError, match="Non-finite"):
        set_gripper_target(FakePrimitives(float("nan")), arm="left", val=0.0, steps=2)
