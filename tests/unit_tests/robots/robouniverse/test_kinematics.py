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

"""Contracts for the optional RoboUniverse Cartesian controller."""

import json

import numpy as np
import pytest

from robots.robouniverse.kinematics import RoboUniverseKinematics


def _fixture(tmp_path, robot="agilex"):
    axes = ("0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "1 0 0", "0 0 1")
    origins = ("0 0 .3", "0 0 0", ".26 0 0", ".22 0 0", ".08 0 0", ".08 0 0", ".04 0 0")
    count = 7 if robot == "franka" else 6
    links = "\n".join(f'<link name="link{i}"/>' for i in range(count + 1))
    chain = "\n".join(
        f'''<joint name="j{i}" type="revolute"><parent link="link{i}"/>
        <child link="link{i + 1}"/><origin xyz="{origins[i]}"/><axis xyz="{axis}"/>
        </joint>'''
        for i, axis in enumerate(axes[:count])
    )
    urdf = tmp_path / "model.urdf"
    urdf.write_text(f'<robot name="fixture">{links}{chain}</robot>')
    arms = {}
    names, units, lower, upper = [], [], [], []
    for i, arm in enumerate(("arm",) if robot == "franka" else ("left", "right")):
        joints = [f"{arm}_{j}" for j in range(count + 2)]
        closed = [0.0, 0.0]
        open_target = [0.04, 0.04] if robot == "franka" else [0.05, -0.05]
        arms[arm] = {
            "urdf": urdf.name,
            "base_link": "link0",
            "tip_link": f"link{count}",
            "mount_xyz_m": [0, 0, 0]
            if robot == "franka"
            else [-0.25 + 0.5 * i, 0, 0.3 + 0.2 * i],
            "mount_quat_wxyz": [1, 0, 0, 0]
            if robot == "franka"
            else [2**-0.5, 0, 0, -(2**-0.5)],
            "tcp_xyz_m": [0.05, 0, 0],
            "tcp_quat_wxyz": [1, 0, 0, 0],
            "joint_names": joints[:count],
            "gripper": {
                "joint_names": joints[count:],
                "closed": closed,
                "open": open_target,
            },
        }
        names.extend(joints)
        units.extend(["rad"] * count + ["m", "m"])
        lower.extend([-2.5] * count + [min(0.0, value) for value in open_target])
        upper.extend([2.5] * count + [max(0.0, value) for value in open_target])
    cfg = {"case": "caseA", "arms": arms}
    path = tmp_path / "caseA.json"
    path.write_text(json.dumps(cfg))
    meta = {
        "case": "caseA",
        "robot": robot,
        "joint_names": names,
        "joint_units": units,
        "action_lower": lower,
        "action_upper": upper,
    }
    return path, cfg, meta


def test_franka_solves_pose_and_preserves_measured_finger_positions(tmp_path):
    path, _, meta = _fixture(tmp_path, "franka")
    model = RoboUniverseKinematics.from_config(path, meta)
    assert model.arms == ("arm",)
    assert model.arm_indices() == list(range(7))
    current = np.array([0.2, -0.5, 0.6, 0.2, 0.35, -0.2, 0.2, 0.011, 0.013])
    known = current + [0.08, 0.11, -0.05, 0.03, 0.1, -0.1, -0.09, 0, 0]
    xyz, rpy = model.pose(known)
    target = model.move(current, None, xyz, rpy)
    new_xyz, new_rpy = model.pose(target)
    np.testing.assert_allclose(new_xyz, xyz, atol=0.002)
    np.testing.assert_allclose(new_rpy, rpy, atol=0.02)
    np.testing.assert_array_equal(target[-2:], current[-2:])


def test_agilex_shares_mount_midpoint_and_preserves_other_arm(tmp_path):
    path, _, meta = _fixture(tmp_path)
    model = RoboUniverseKinematics.from_config(path, meta)
    assert model.arms == ("left", "right")
    assert model.arm_indices("right") == list(range(8, 14))
    np.testing.assert_allclose(model.frame.origin, [0, 0, 0.4])
    current = np.zeros(16)
    np.testing.assert_allclose(model.pose(current, "left")[0], [0.69, -0.25, 0.2])
    np.testing.assert_allclose(model.pose(current, "right")[0], [0.69, 0.25, 0.4])
    current[:6] = [0.2, -0.5, 0.6, 0.2, 0.35, -0.2]
    known = current.copy()
    known[1:3] += [0.11, -0.05]
    xyz, rpy = model.pose(known, "left")
    target = model.move(current, "left", xyz, rpy)
    np.testing.assert_allclose(model.pose(target, "left")[0], xyz, atol=0.002)
    np.testing.assert_array_equal(target[6:], current[6:])
    opened = model.gripper(target, "right", 0.25)
    np.testing.assert_array_equal(opened[:14], target[:14])
    np.testing.assert_allclose(opened[14:], [0.0125, -0.0125])
    assert model.opening(opened, "right") == pytest.approx(0.25)


def test_calibration_cannot_apply_to_different_case(tmp_path):
    path, _, meta = _fixture(tmp_path)
    meta["case"] = "caseB"
    with pytest.raises(ValueError, match="case"):
        RoboUniverseKinematics.from_config(path, meta)


def test_only_unmapped_auxiliary_joints_can_have_fixed_limits(tmp_path):
    path, _, meta = _fixture(tmp_path)
    meta["joint_names"].append("fixed_sensor")
    meta["joint_units"].append("rad")
    meta["action_lower"].append(0)
    meta["action_upper"].append(0)
    RoboUniverseKinematics.from_config(path, meta, allow_auxiliary_joints=True)
    meta["action_upper"][0] = meta["action_lower"][0]
    with pytest.raises(ValueError, match="increasing"):
        RoboUniverseKinematics.from_config(path, meta, allow_auxiliary_joints=True)


def test_native_joint_units_must_match_calibrated_joint_types(tmp_path):
    path, _, meta = _fixture(tmp_path, "franka")
    meta["joint_units"][2] = "m"
    with pytest.raises(ValueError, match="unit"):
        RoboUniverseKinematics.from_config(path, meta)


def test_unreachable_pose_raises_without_returning_partial_joint_target(tmp_path):
    path, _, meta = _fixture(tmp_path)
    model = RoboUniverseKinematics.from_config(path, meta)
    current = np.zeros(16)
    with pytest.raises(ValueError, match="unreachable"):
        model.move(current, "right", [3.0, 1.0, 1.0])


def test_position_within_execution_tolerance_is_accepted_at_workspace_limit(tmp_path):
    path, _, meta = _fixture(tmp_path)
    model = RoboUniverseKinematics.from_config(path, meta)
    goal_xyz = np.array([0.6935, 0.25, 0.4])
    target = model.move(np.zeros(16), "right", goal_xyz, [0.0, 0.0, 0.0])
    xyz, _ = model.pose(target, "right")
    assert np.linalg.norm(xyz - goal_xyz) <= 0.005


def test_reachable_pose_recovers_from_a_local_minimum(tmp_path):
    path, _, meta = _fixture(tmp_path)
    model = RoboUniverseKinematics.from_config(path, meta)
    current = np.r_[np.zeros(8), [-2.0, 1.0, -1.0, 1.0, -1.0, -2.0, 0.02, -0.02]]
    known = current.copy()
    known[8:14] = [0.2, -0.5, 0.6, 0.2, 0.35, -0.2]
    xyz, rpy = model.pose(known, "right")

    target = model.move(current, "right", xyz, rpy)
    actual_xyz, actual_rpy = model.pose(target, "right")
    assert np.linalg.norm(actual_xyz - xyz) <= 0.005
    assert np.linalg.norm(actual_rpy - rpy) <= 0.05
    np.testing.assert_array_equal(target[:8], current[:8])
    np.testing.assert_array_equal(target[-2:], current[-2:])


def test_long_cartesian_move_plans_continuous_waypoints(tmp_path):
    path, _, meta = _fixture(tmp_path, "franka")
    model = RoboUniverseKinematics.from_config(path, meta)
    current = np.array([0.2, -0.5, 0.6, 0.2, 0.35, -0.2, 0.2, 0.011, 0.013])
    known = current.copy()
    known[0] += 0.31
    xyz, rpy = model.pose(known)
    waypoints = model.waypoints(current, None, xyz, rpy)
    assert len(waypoints) > 1
    previous = model.pose(current)[0]
    joints = current
    for position, orientation, target in waypoints:
        assert np.linalg.norm(position - previous) <= 0.04 + 1e-9
        assert np.max(np.abs(target[:7] - joints[:7])) <= 0.65
        np.testing.assert_array_equal(target[-2:], current[-2:])
        actual_xyz, actual_rpy = model.pose(target)
        np.testing.assert_allclose(actual_xyz, position, atol=0.003)
        np.testing.assert_allclose(actual_rpy, orientation, atol=0.02)
        previous, joints = position, target
    np.testing.assert_allclose(previous, xyz, atol=1e-9)


@pytest.mark.parametrize(
    ("case", "digest", "origin"),
    [
        (
            "agx8000__ep_0141f9b64562e6cdbfae",
            "51a267470319febd63b2c2a0f6f4392b6e0e142ce0a62ae470a64d8e2ac2bce9",
            [0.0, 0.35, 0.0],
        ),
        (
            "agx8000__ep_1a73ebb50dbc1711ed03",
            "afa18743565668046d5304270f544efb6818e05165d0839a965293f8d4ed6598",
            [0.0, -0.05, 0.5],
        ),
    ],
)
def test_default_piper_uses_shared_mounting_frame(tmp_path, case, digest, origin):
    path, _, meta = _fixture(tmp_path)
    urdf = path.with_name("model.urdf")
    urdf.write_text(urdf.read_text().replace('"link0"', '"arm_base"'))
    meta["joint_names"] = [
        f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 9)
    ]
    meta.update(case=case, archive_sha256=digest, piper_urdf=str(urdf))
    model = RoboUniverseKinematics.from_default(meta, np.zeros(16))
    assert model is not None
    np.testing.assert_allclose(model.frame.origin, origin)
    np.testing.assert_allclose(model.frame.rotation[:, 0], [0, -1, 0], atol=1e-9)
    np.testing.assert_allclose(model.frame.rotation[:, 1], [1, 0, 0], atol=1e-9)


def test_mounting_frame_requires_forward_for_opposed_arms(tmp_path):
    path, cfg, meta = _fixture(tmp_path)
    cfg["arms"]["left"]["mount_quat_wxyz"] = [1, 0, 0, 0]
    cfg["arms"]["right"]["mount_quat_wxyz"] = [0, 0, 0, 1]
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Nonparallel arm mounts"):
        RoboUniverseKinematics.from_config(path, meta)

    cfg["forward_in_world"] = [0, -1, 0]
    path.write_text(json.dumps(cfg))
    model = RoboUniverseKinematics.from_config(path, meta)
    np.testing.assert_allclose(model.frame.origin, [0, 0, 0.4])
    np.testing.assert_allclose(model.frame.rotation[:, 0], [0, -1, 0])
    np.testing.assert_allclose(model.frame.rotation[:, 1], [1, 0, 0])


def test_waypoint_plan_rejects_a_joint_branch_jump(tmp_path, monkeypatch):
    path, _, meta = _fixture(tmp_path, "franka")
    model = RoboUniverseKinematics.from_config(path, meta)
    current = np.zeros(9)

    def jump(self, q, arm, xyz, rpy):
        target = q.copy()
        target[4] += 1.6
        return target

    monkeypatch.setattr(RoboUniverseKinematics, "move", jump)
    xyz, rpy = model.pose(current)
    with pytest.raises(ValueError, match="discontinuous joint change"):
        model.waypoints(current, None, xyz + [0.03, 0, 0], rpy)


def test_from_default_auto_infers_forward_for_opposed_agilex_mounts_and_jaw_mm(
    tmp_path,
):
    path, _, meta = _fixture(tmp_path)
    urdf = path.with_name("model.urdf")
    urdf.write_text(urdf.read_text().replace('"link0"', '"arm_base"'))
    meta["joint_names"] = [
        f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 9)
    ]
    meta["case"] = "agx8000__unpinned_opposed_case"
    meta["piper_urdf"] = str(urdf)
    # Build live measured mounts with opposed yaws (0 and pi) at x=-0.45 and x=+0.45:
    # At q=0, link6 tip in fixture chain has local offset 0.3 z + (0.26+0.22+0.08+0.08) x = [0.64, 0, 0.3]
    meta["robot_mounts"] = {
        "left": {
            "mount_xyz_m": [-0.45, -0.10, 0.72],
            "mount_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "tip_xyz_m": [-0.45 + 0.64, -0.10, 0.72 + 0.30],
            "tip_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "right": {
            "mount_xyz_m": [0.45, -0.10, 0.72],
            "mount_quat_wxyz": [0.0, 0.0, 0.0, 1.0],
            "tip_xyz_m": [0.45 - 0.64, -0.10, 0.72 + 0.30],
            "tip_quat_wxyz": [0.0, 0.0, 0.0, 1.0],
        },
    }
    q = np.zeros(16)
    q[6:8] = [0.02, -0.02]
    q[14:16] = [0.035, -0.035]
    model = RoboUniverseKinematics.from_default(meta, q)
    assert model is not None
    np.testing.assert_allclose(model.frame.origin, [0.0, -0.10, 0.72])
    # +X points forward (+Y_world), +Y points toward left arm (-X_world), +Z points up (+Z_world)
    np.testing.assert_allclose(model.frame.rotation[:, 0], [0.0, 1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(model.frame.rotation[:, 1], [-1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(model.frame.rotation[:, 2], [0.0, 0.0, 1.0], atol=1e-9)
    assert model.jaw_mm(q, "left") == pytest.approx(40.0)
    assert model.jaw_mm(q, "right") == pytest.approx(70.0)


def test_from_default_disambiguates_workspace_for_rear_opposed_and_baseline_parallel_mounts(
    tmp_path,
):
    path, _, meta = _fixture(tmp_path)
    urdf = path.with_name("model.urdf")
    urdf.write_text(urdf.read_text().replace('"link0"', '"arm_base"'))
    meta["joint_names"] = [
        f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 9)
    ]
    meta["piper_urdf"] = str(urdf)
    q = np.zeros(16)

    # 1. Rear-mounted opposed arms at y=+0.20 facing inward across a workspace at y=-0.05:
    # +X must point toward the workspace ([0, -1, 0]), not backwards ([0, +1, 0]).
    meta_rear = {
        **meta,
        "case": "agx8000__rear_opposed_case",
        "robot_mounts": {
            "left": {
                "mount_xyz_m": [-0.45, 0.20, 0.72],
                "mount_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "tip_xyz_m": [-0.45 + 0.64, 0.20, 0.72 + 0.30],
                "tip_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "workspace_xyz_m": [0.0, -0.05, 0.72],
            },
            "right": {
                "mount_xyz_m": [0.45, 0.20, 0.72],
                "mount_quat_wxyz": [0.0, 0.0, 0.0, 1.0],
                "tip_xyz_m": [0.45 - 0.64, 0.20, 0.72 + 0.30],
                "tip_quat_wxyz": [0.0, 0.0, 0.0, 1.0],
                "workspace_xyz_m": [0.0, -0.05, 0.72],
            },
        },
    }
    rear_model = RoboUniverseKinematics.from_default(meta_rear, q)
    assert rear_model is not None
    np.testing.assert_allclose(
        rear_model.frame.rotation[:, 0], [0.0, -1.0, 0.0], atol=1e-9
    )
    assert rear_model.frame.points(np.array([0.0, -0.05, 0.72]))[0] == pytest.approx(
        0.25
    )

    # 2. Parallel identity arm_base mounts aligned along the X baseline with workspace at +Y:
    # +X must point toward the +Y workspace ([0, +1, 0]) instead of sideways along X ([1, 0, 0]).
    meta_collinear = {
        **meta,
        "case": "agx8000__collinear_parallel_case",
        "robot_mounts": {
            "left": {
                "mount_xyz_m": [-0.31, -0.30, 0.0],
                "mount_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "tip_xyz_m": [-0.31 + 0.64, -0.30, 0.30],
                "tip_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "workspace_xyz_m": [0.0, 0.0, 0.0],
            },
            "right": {
                "mount_xyz_m": [0.31, -0.30, 0.0],
                "mount_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "tip_xyz_m": [0.31 + 0.64, -0.30, 0.30],
                "tip_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "workspace_xyz_m": [0.0, 0.0, 0.0],
            },
        },
    }
    col_model = RoboUniverseKinematics.from_default(meta_collinear, q)
    assert col_model is not None
    np.testing.assert_allclose(
        col_model.frame.rotation[:, 0], [0.0, 1.0, 0.0], atol=1e-9
    )
    np.testing.assert_allclose(
        col_model.frame.rotation[:, 1], [-1.0, 0.0, 0.0], atol=1e-9
    )


def test_from_default_supports_piper_x_dual_arm_mounts(tmp_path):
    _, _, meta = _fixture(tmp_path)
    meta["joint_names"] = [
        f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 9)
    ]
    meta["action_lower"] = [
        -2.618,
        0.0,
        -2.9671,
        -1.57,
        -1.57,
        -3.14,
        0.0,
        -0.05,
    ] * 2
    meta["action_upper"] = [
        2.618,
        3.14,
        0.0,
        1.57,
        1.57,
        3.14,
        0.05,
        0.0,
    ] * 2
    meta["case"] = "agx8000__piper_x_case"
    # Build expected Link6 pose from built-in piper_x_arm.urdf at q=0 with yaw=+pi/2 mounts
    yaw_quat = [2**-0.5, 0.0, 0.0, 2**-0.5]
    seed_mounts = {
        "left": {
            "base_link": "base_link",
            "tip_link": "Link6",
            "mount_xyz_m": [-0.36, -0.20, 0.725],
            "mount_quat_wxyz": yaw_quat,
        },
        "right": {
            "base_link": "base_link",
            "tip_link": "Link6",
            "mount_xyz_m": [0.40, -0.20, 0.725],
            "mount_quat_wxyz": yaw_quat,
        },
    }
    from robots.robouniverse.kinematics import _default_config

    ref = RoboUniverseKinematics.from_config(_default_config(meta, seed_mounts), meta)
    q = np.zeros(16)
    q[6:8] = [0.045, -0.045]
    q[14:16] = [0.045, -0.045]
    for side in ("left", "right"):
        arm_model = ref._models[side]
        tcp, grasp_rot = arm_model.fk(np.zeros(6))
        tip_rot = grasp_rot * arm_model.tcp_rotation.inv()
        tip_pos = tcp - tip_rot.apply(arm_model.tcp_offset)
        xyzw = tip_rot.as_quat()
        seed_mounts[side]["tip_xyz_m"] = tip_pos.tolist()
        seed_mounts[side]["tip_quat_wxyz"] = [
            float(xyzw[3]),
            float(xyzw[0]),
            float(xyzw[1]),
            float(xyzw[2]),
        ]
    # The USD stage may expose a different case than the shipped URDF.
    seed_mounts["right"]["tip_link"] = "link6"
    meta["robot_mounts"] = seed_mounts
    model = RoboUniverseKinematics.from_default(meta, q)
    assert model is not None
    np.testing.assert_allclose(model.frame.rotation[:, 0], [0.0, 1.0, 0.0], atol=1e-6)
    assert model.jaw_mm(q, "left") == pytest.approx(90.0)
    assert model.jaw_mm(q, "right") == pytest.approx(90.0)
