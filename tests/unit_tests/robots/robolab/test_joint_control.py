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

"""DROID TCP calibration and joint-limit handling on CPU."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.robolab.joint_control import RoboLabJointControl, resolve_ik_candidate
from robots.robolab.tcp_calibration import (
    ASSET_SHA256,
    native_from_tcp,
    tcp_from_native,
    validate_asset,
)

LIMITS = np.tile([-1.0, 1.0], (7, 1))
JAC = np.eye(6, 7)


def test_nominal_tcp_round_trip_and_asset_identity(tmp_path):
    assert (
        ASSET_SHA256
        == "f555695465687548a1bd31b5e3f30385182d476a67c17080b7820ad0ef747e41"
    )
    asset = tmp_path / "other.usd"
    asset.write_bytes(b"uncalibrated")
    with pytest.raises(ValueError, match="asset"):
        validate_asset(asset)
    goal = [0, 1, 0, 0]
    pos, q = native_from_tcp([0, 0, 0.2], goal)
    np.testing.assert_allclose(pos, [0, 0, 0.336878], atol=1e-10)
    tcp, orientation = tcp_from_native(pos, q)
    np.testing.assert_allclose(tcp, [0, 0, 0.2], atol=1e-10)
    np.testing.assert_allclose(
        Rotation.from_quat(orientation).apply([0, 0, 1]), [0, 0, -1], atol=1e-10
    )


def test_asymmetric_tcp_round_trip():
    rotation = Rotation.from_rotvec([0.3, -0.7, 1.2])
    position = [0.3, 0.2, 0.1]
    xyz, quat = tcp_from_native(*native_from_tcp(position, rotation.as_quat()))
    np.testing.assert_allclose(xyz, position)
    np.testing.assert_allclose(
        Rotation.from_quat(quat).as_matrix(), rotation.as_matrix()
    )


@pytest.mark.parametrize(
    ("target", "mode"), [(0.99, "proactive_nullspace"), (1.05, "nullspace_escape_s1.0")]
)
def test_nullspace_preserves_first_order_displacement(target, mode):
    q = np.zeros(7)
    q[6] = 0.97
    candidate = q.copy()
    candidate[0], candidate[6] = 0.05, target
    resolved, info = resolve_ik_candidate(q, candidate, JAC, LIMITS)
    assert info["mode"] == mode and resolved[6] < target
    np.testing.assert_allclose(JAC @ (resolved - q), JAC @ (candidate - q))


def test_recover_inward_but_report_outward_drift():
    q = np.zeros(7)
    q[1] = -1.02
    target = q.copy()
    target[1] = -1.01
    recovered, info = resolve_ik_candidate(q, target, JAC, LIMITS)
    assert info["mode"] == "inward_recovery" and recovered[1] == -1
    target[1] = -1.05
    rejected, info = resolve_ik_candidate(q, target, JAC, LIMITS)
    assert rejected is None
    assert info["violated_joints"] == [
        {
            "joint": "panda_joint2",
            "bound": "lower",
            "limit_rad": [-1.0, 1.0],
            "current_rad": -1.02,
            "candidate_rad": -1.05,
            "excess_rad": pytest.approx(0.05),
        }
    ]


@pytest.mark.parametrize(
    ("margin", "mode"), [(0.0, "weighted_dls_s1.0"), (0.01, "box_projected_progress")]
)
def test_limit_sliding_requires_cartesian_progress(margin, mode):
    q = np.zeros(7)
    q[5] = 1.0 - margin
    candidate = q.copy()
    candidate[0] = 0.1 if not margin else 0
    candidate[5] += 0.05
    resolved, info = resolve_ik_candidate(q, candidate, JAC, LIMITS)
    assert info["mode"] == mode and resolved[5] <= 1
    assert np.linalg.norm(JAC @ (candidate - resolved)) < np.linalg.norm(
        JAC @ (candidate - q)
    )


def test_actor_context_requires_reset_before_reading_or_solving():
    context = {"episode_id": None, "control_steps": 0, "task_status": {}}
    motion = object.__new__(RoboLabJointControl)
    with pytest.raises(RuntimeError, match="reset RoboLab"):
        motion.state(context=context)
    with pytest.raises(RuntimeError, match="reset RoboLab"):
        motion.solve(
            context=context,
            xyz=[0, 0, 0],
            quaternion_xyzw=[0, 1, 0, 0],
            expected_state_id="old",
        )


def test_measured_tcp_joint_order_and_control_identity():
    torch = pytest.importorskip("torch")
    motion = object.__new__(RoboLabJointControl)
    motion.env = SimpleNamespace(sim=SimpleNamespace(current_time=0.5))
    motion.joints = [1, 2, 3, 4, 5, 6, 7]
    motion.body, motion.finger = 0, 0
    data = SimpleNamespace(
        joint_pos=torch.arange(8).reshape(1, 8).float(),
        joint_pos_target=torch.zeros(1, 8),
        body_pos_w=torch.zeros(1, 1, 3),
        body_quat_w=torch.tensor([[[1.0, 0, 0, 0]]]),
        soft_joint_pos_limits=torch.tensor([[[-1.0, 1.0]] * 8]),
    )
    motion.robot = SimpleNamespace(data=data)
    context = {
        "episode_id": "a",
        "control_steps": 3,
        "task_status": {"terminated": False, "truncated": False},
    }
    data.joint_pos_target[0, 0] = np.pi / 4
    state = motion.state(context=context)
    assert state["gripper_target_native"] == 1
    assert state["robot"]["gripper_joint_positions_rad"] == [0.0]
    assert state["robot"]["arm_joint_positions_rad"] == list(range(1, 8))
    np.testing.assert_allclose(state["robot"]["eef_position_world_m"], [0.136878, 0, 0])
    new_context = {**context, "episode_id": "b"}
    stale = motion.solve(
        xyz=[0, 0, 0],
        quaternion_xyzw=[0, 0, 0, 1],
        expected_state_id=state["state_id"],
        context=new_context,
    )
    assert not stale["ok"] and stale["reason"] == "stale_state"
