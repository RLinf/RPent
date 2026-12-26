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
    native_from_tcp,
    tcp_from_native,
    validate_asset,
)

LIMITS = np.tile([-1.0, 1.0], (7, 1))
JAC = np.eye(6, 7)


def test_reject_uncalibrated_asset(tmp_path):
    asset = tmp_path / "other.usd"
    asset.write_bytes(b"uncalibrated")
    with pytest.raises(ValueError, match="asset"):
        validate_asset(asset)


@pytest.mark.parametrize("convert", [tcp_from_native, native_from_tcp])
def test_tcp_rejects_non_unit_quaternions(convert):
    with pytest.raises(ValueError, match="unit xyzw quaternion"):
        convert([0, 0, 0], [0, 0, 0, 2])


@pytest.mark.parametrize("sign", [1, -1])
def test_asymmetric_tcp_round_trip(sign):
    rotation = Rotation.from_rotvec([0.3, -0.7, 1.2])
    position = [0.3, 0.2, 0.1]
    source = sign * rotation.as_quat()
    base_xyz, base_quat = native_from_tcp(position, source)
    expected = rotation * Rotation.from_euler("y", -np.pi / 2)
    np.testing.assert_allclose(base_quat, sign * expected.as_quat(), atol=1e-12)
    xyz, quat = tcp_from_native(base_xyz, base_quat)
    np.testing.assert_allclose(quat, source, atol=1e-12)
    np.testing.assert_allclose(xyz, position)
    np.testing.assert_allclose(
        Rotation.from_quat(quat).as_matrix(), rotation.as_matrix()
    )


@pytest.mark.parametrize("target", [0.99, 1.05])
def test_nullspace_preserves_first_order_displacement(target):
    q = np.zeros(7)
    q[6] = 0.97
    candidate = q.copy()
    candidate[0], candidate[6] = 0.05, target
    resolved, _ = resolve_ik_candidate(q, candidate, JAC, LIMITS)
    assert abs(resolved[6]) < min(target, LIMITS[6, 1])
    np.testing.assert_allclose(JAC @ (resolved - q), JAC @ (candidate - q))


def test_recover_inward_but_report_outward_drift():
    q = np.zeros(7)
    q[1] = -1.02
    target = q.copy()
    target[1] = -1.01
    recovered, _ = resolve_ik_candidate(q, target, JAC, LIMITS)
    assert recovered[1] == -1
    target[1] = -1.05
    rejected, info = resolve_ik_candidate(q, target, JAC, LIMITS)
    assert rejected is None
    (violation,) = info["violated_joints"]
    assert violation["joint"] == "panda_joint2" and violation["bound"] == "lower"


@pytest.mark.parametrize(("start", "lateral"), [(1.0, 0.1), (0.99, 0.0)])
def test_limit_sliding_requires_cartesian_progress(start, lateral):
    q = np.zeros(7)
    q[5] = start
    candidate = q.copy()
    candidate[0] = lateral
    candidate[5] += 0.05
    resolved, _ = resolve_ik_candidate(q, candidate, JAC, LIMITS)
    assert resolved[5] <= 1
    assert np.linalg.norm(JAC @ (candidate - resolved)) < np.linalg.norm(
        JAC @ (candidate - q)
    )


def test_motion_requires_reset():
    motion = object.__new__(RoboLabJointControl)
    with pytest.raises(RuntimeError, match="reset RoboLab"):
        motion.state(context={"episode_id": None})


def test_measured_tcp_joint_order_and_control_identity():
    torch = pytest.importorskip("torch")
    motion = object.__new__(RoboLabJointControl)
    motion.env = SimpleNamespace(sim=SimpleNamespace(current_time=0.5))
    motion.joints = list(range(1, 8))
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
    stale = motion.solve(
        xyz=[0, 0, 0],
        quaternion_xyzw=[0, 0, 0, 1],
        expected_state_id=state["state_id"],
        context={**context, "episode_id": "b"},
    )
    assert not stale["ok"] and stale["reason"] == "stale_state"
