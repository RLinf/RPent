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

"""Offline tests for the SO-101 Cartesian move_delta and rotate_delta tools."""

from __future__ import annotations

import numpy as np
import pytest

from robots.so101.kinematics import SO101Kinematics
from robots.so101.tools import SO101Primitives

REST = np.array([-0.00872665, -1.66329878, 1.58475896, 1.01927228, -0.01396263])
#: The start headings of the author's checkpoint, declared in its config.
TRAINED_PANS = (-0.9, -0.45, 0.0, 0.45, 0.9)


class PoseEnv:
    """A fake arm whose joints follow goto_joints, so FK sees the command."""

    def __init__(self, joints: np.ndarray) -> None:
        self.joints = np.asarray(joints, dtype=np.float64)
        self.moves: list[np.ndarray] = []

    def get_robot_state(self) -> dict:
        return {"joint_position": self.joints.tolist(), "gripper_position": 0.5}

    def goto_joints(self, value) -> dict:
        self.joints = np.asarray(value, dtype=np.float64)
        self.moves.append(self.joints.copy())
        return {"ok": True, "observation": {}}


def _primitives(env: PoseEnv) -> SO101Primitives:
    return SO101Primitives(
        env=env, model=None, vla_instruction=None, check_cancelled=lambda: None
    )


def test_move_delta_shifts_the_tip_and_keeps_its_pitch():
    env = PoseEnv(REST)
    kinematics = SO101Kinematics()
    start = kinematics.forward(REST)

    result = _primitives(env).move_delta([0.02, 0.0, 0.01], frame="base").data

    reached = kinematics.forward(env.joints)
    np.testing.assert_allclose(
        reached["position"],
        start["position"] + np.array([0.02, 0.0, 0.01]),
        atol=1e-3,
    )
    assert reached["pitch"] == pytest.approx(start["pitch"], abs=1e-4)
    assert result["tool"]["target_xyz_m"] == pytest.approx(
        result["tool"]["reached_xyz_m"], abs=2e-3
    )
    assert result["tool"]["distance_from_rest_m"] == pytest.approx(0.022, abs=2e-3)


def test_gripper_frame_follows_the_turned_heading():
    """At pan 0.6, gripper-frame +x is the arm's heading, not base +x."""
    turned = REST.copy()
    turned[0] = 0.6
    env = PoseEnv(turned)
    kinematics = SO101Kinematics()
    start = kinematics.forward(turned)

    _primitives(env).move_delta([0.02, 0.0, 0.0])

    moved = kinematics.forward(env.joints)["position"] - start["position"]
    heading = np.array([np.cos(start["yaw"]), np.sin(start["yaw"]), 0.0])
    np.testing.assert_allclose(moved, 0.02 * heading, atol=1e-3)


def test_a_step_larger_than_the_limit_is_clamped_and_reported():
    """A big step is a direction and a distance; moving as far as allowed answers it."""
    env = PoseEnv(REST)
    start = SO101Kinematics().forward(REST)["position"]

    data = _primitives(env).move_delta([0.1, 0.0, 0.0]).data

    moved = SO101Kinematics().forward(env.joints)["position"] - start
    np.testing.assert_allclose(moved, [0.05, 0.0, 0.0], atol=2e-3)
    assert data["clipped"]["asked_m"] == pytest.approx([0.1, 0.0, 0.0])
    assert data["clipped"]["moved_m"] == pytest.approx([0.05, 0.0, 0.0])


def test_a_clipped_gripper_frame_step_reports_the_requested_frame():
    turned = REST.copy()
    turned[0] = 0.6
    env = PoseEnv(turned)
    start = SO101Kinematics().forward(turned)["position"]

    data = _primitives(env).move_delta([0.1, 0.0, 0.0]).data

    moved = SO101Kinematics().forward(env.joints)["position"] - start
    np.testing.assert_allclose(np.linalg.norm(moved), 0.05, atol=2e-3)
    assert data["clipped"]["asked_m"] == pytest.approx([0.1, 0.0, 0.0])
    assert data["clipped"]["moved_m"] == pytest.approx([0.05, 0.0, 0.0])


def test_wrist_roll_rotates_the_default_gripper_move_frame():
    rolled = REST.copy()
    rolled[4] += 1.5
    env = PoseEnv(rolled)
    start = SO101Kinematics().forward(rolled)["position"]

    _primitives(env).move_delta([0.02, 0.0, 0.0])

    rolled_move = SO101Kinematics().forward(env.joints)["position"] - start
    plain_env = PoseEnv(REST)
    plain_start = SO101Kinematics().forward(REST)["position"]
    _primitives(plain_env).move_delta([0.02, 0.0, 0.0])
    plain_move = SO101Kinematics().forward(plain_env.joints)["position"] - plain_start
    cosine = float(
        np.dot(rolled_move[:2], plain_move[:2])
        / (np.linalg.norm(rolled_move[:2]) * np.linalg.norm(plain_move[:2]))
    )
    assert np.linalg.norm(rolled_move[:2]) == pytest.approx(0.02, abs=2e-3)
    assert cosine < 0.5


def test_move_delta_refuses_a_target_below_the_table():
    start_height = SO101Kinematics().forward(REST)["position"][2]
    joints = REST.copy()
    env = PoseEnv(joints)
    primitives = _primitives(env)
    with pytest.raises(ValueError):
        for _ in range(int(start_height / 0.05) + 2):
            primitives.move_delta([0.0, 0.0, -0.05])


def test_rotate_delta_tilts_and_spins_about_a_fixed_tip():
    # Rest folds the arm tight, so start from a pose reaching over the table.
    working = REST + np.array([0.0, 0.4, -0.6, 0.0, 0.0])
    env = PoseEnv(working)
    kinematics = SO101Kinematics()
    start = kinematics.forward(working)

    _primitives(env).rotate_delta(delta_pitch=0.2, delta_roll=0.1)

    reached = kinematics.forward(env.joints)
    np.testing.assert_allclose(reached["position"], start["position"], atol=1e-3)
    assert reached["pitch"] == pytest.approx(start["pitch"] + 0.2, abs=1e-4)
    assert env.joints[4] == pytest.approx(working[4] + 0.1)


def test_unreachable_cartesian_move_leaves_the_arm_still():
    env = PoseEnv(REST)
    with pytest.raises(ValueError, match="this pose has no solution"):
        _primitives(env).rotate_delta(delta_pitch=0.3)
    assert env.moves == []


class StuckEnv(PoseEnv):
    """A servo that accepts every command and stays where it was."""

    def goto_joints(self, value) -> dict:
        self.moves.append(np.asarray(value, dtype=np.float64))
        return {"ok": True, "observation": {}}


def test_move_delta_fails_when_the_servo_cannot_follow():
    """A servo that does not move at all must not read as success."""
    env = StuckEnv(REST)
    start = SO101Kinematics().forward(REST)["position"]

    # 5 cm is the largest step per axis; a completely stuck arm misses it all.
    with pytest.raises(ValueError, match="cannot follow"):
        _primitives(env).move_delta([0.0, 0.0, 0.05], frame="base")

    reached = SO101Kinematics().forward(env.joints)["position"]
    np.testing.assert_allclose(reached, start, atol=1e-9)


def test_a_stuck_servo_stops_after_two_fruitless_passes():
    """The loop now allows eight passes, but must not spend them on a stuck arm."""
    from robots.so101 import tools as so101_tools

    env = StuckEnv(REST)
    with pytest.raises(ValueError, match="cannot follow"):
        _primitives(env).move_delta([0.0, 0.0, 0.05], frame="base")

    assert len(env.moves) <= 1 + so101_tools.STALLED_PASSES


class FakeChunkEnv(PoseEnv):
    """Enough of the env for one policy chunk."""

    def get_observation(self) -> dict:
        return {
            "states": [*self.joints.tolist(), 0.5],
            "main_images": np.zeros((128, 128, 3), np.uint8),
        }

    def chunk_step(self, actions) -> dict:
        del actions
        return {"observation": self.get_observation()}


class FakeModel:
    def predict(self, observation, options=None):
        del observation, options
        return [[0.0] * 6] * 20


def _chunk_primitives(joints: np.ndarray, policy_start_pans=None) -> SO101Primitives:
    return SO101Primitives(
        env=FakeChunkEnv(joints),
        model=FakeModel(),
        vla_instruction="Pick up the object and place it in the box.",
        policy_start_pans=policy_start_pans,
        check_cancelled=lambda: None,
    )


def test_vla_grasp_refuses_a_staged_start_pose():
    """A checkpoint trained from rest replays its motion from any other pose."""
    staged = np.array([0.3107, 0.0276, 0.1772, 1.2236, -0.0069])
    with pytest.raises(ValueError, match="off the rest configuration"):
        _chunk_primitives(staged, TRAINED_PANS).vla_grasp(max_chunks=1)


def test_vla_grasp_accepts_a_staged_pose_when_the_policy_declares_no_headings():
    """Start-pose rules belong to the checkpoint, so a general policy has none."""
    staged = np.array([0.3107, 0.0276, 0.1772, 1.2236, -0.0069])

    result = _chunk_primitives(staged).vla_grasp(max_chunks=1)

    assert result.data["stop_reason"] == "max_chunks"
    assert "start_pan_off_trained_rad" not in result.data


def test_vla_grasp_runs_from_an_aimed_rest_pose():
    aimed = REST.copy()
    aimed[0] = 0.6
    aimed[2] -= 0.3

    result = _chunk_primitives(aimed).vla_grasp(max_chunks=1)

    assert result.data["stop_reason"] == "max_chunks"


def test_approach_goes_to_the_same_side_as_the_heading():
    """pan +0.6 points the arm toward -y, so the target must be on -y too."""
    import math

    from robots.so101.tools import OVERVIEW_JOINTS_RAD

    env = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))
    result = _primitives(env).approach(pan_rad=0.6, reach_m=0.22).data

    x, y, _ = result["tool"]["reached_xyz_m"]
    assert y < 0.0, f"approach went to the mirrored side: y={y}"
    assert math.hypot(x, y) == pytest.approx(0.22, abs=0.02)


def test_approach_stages_beyond_the_policy_pan_range():
    """Staging is bounded by the arm, not by a policy's trained headings."""
    from robots.so101.tools import MAX_LOOK_PAN_RAD, OVERVIEW_JOINTS_RAD

    env = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))
    heading = 1.2
    assert abs(heading) <= MAX_LOOK_PAN_RAD

    result = _primitives(env).approach(pan_rad=heading, reach_m=0.22).data["tool"]

    assert result["error_m"] <= 0.01
    assert env.joints[0] == pytest.approx(heading, abs=0.1)


def _arm_at(x: float) -> PoseEnv:
    solution = SO101Kinematics().solve(
        [x, 0.0, 0.06], -0.8, roll=REST[4], reference=REST, allow_relax=True
    )
    return PoseEnv(solution.joints)


def test_move_delta_goes_to_the_nearest_reachable_point_past_the_edge():
    env = _arm_at(0.46)

    result = _primitives(env).move_delta([0.03, 0.0, 0.0], frame="base").data["tool"]

    reached = SO101Kinematics().forward(env.joints)["position"]
    assert 0.0 < result["position_shift_m"] <= 0.03
    assert result["requested_target_xyz_m"][0] == pytest.approx(0.49, abs=2e-3)
    # The loop closed on the shifted point, short of the request but on target.
    assert result["target_xyz_m"] == pytest.approx(result["reached_xyz_m"], abs=2e-3)
    assert float(np.linalg.norm(reached - np.array([0.49, 0.0, 0.06]))) <= 0.03 + 2e-3


def test_move_delta_still_refuses_a_target_far_beyond_reach():
    env = _arm_at(0.46)

    with pytest.raises(ValueError, match="could not reach"):
        _primitives(env).move_delta([0.05, 0.0, 0.0], frame="base")

    assert env.moves == []


class SagEnv(PoseEnv):
    """A servo report that fails its own tolerance although the tip arrives."""

    def goto_joints(self, value) -> dict:
        result = super().goto_joints(value)
        return {**result, "ok": False, "joint_error_rad": 0.07}


def test_move_reports_ok_from_the_verified_tip_not_the_servo_tolerance():
    env = SagEnv(REST)

    data = _primitives(env).move_delta([0.02, 0.0, 0.0], frame="base").data

    assert data["tool"]["error_m"] <= 0.002
    assert data["ok"] is True
    assert data["servo_ok"] is False
    assert data["joint_error_rad"] == 0.07


def test_a_roll_only_rotation_actually_turns_the_wrist():
    """With tip and pitch unchanged, the move still has to be sent."""
    env = PoseEnv(REST)

    data = _primitives(env).rotate_delta(delta_roll=0.3).data

    assert len(env.moves) >= 1
    assert env.joints[4] == pytest.approx(REST[4] + 0.3, abs=0.03)
    assert data["tool"]["roll_rad"] == pytest.approx(REST[4] + 0.3, abs=0.03)


class StuckWristEnv(PoseEnv):
    """A wrist that ignores every roll command."""

    def goto_joints(self, value) -> dict:
        held = np.asarray(value, dtype=np.float64).copy()
        held[4] = self.joints[4]
        return super().goto_joints(held)


def test_a_wrist_that_does_not_turn_is_reported_not_called_ok():
    env = StuckWristEnv(REST)

    with pytest.raises(ValueError, match="cannot roll"):
        _primitives(env).rotate_delta(delta_roll=0.3)


def test_a_lateral_correction_may_end_a_couple_of_centimetres_short():
    """A loaded arm settles short; 1.5 cm is not a failure of the move."""

    class Sagging(PoseEnv):
        """Moves its joints, then reports a fixed elbow sag."""

        OFFSET = 0.09

        def goto_joints(self, value) -> dict:
            truth = np.asarray(value, dtype=np.float64)
            result = super().goto_joints(truth)
            reported = truth.copy()
            reported[2] += self.OFFSET  # the elbow settles 0.09 rad short
            self.joints = reported
            return {
                **result,
                "ok": False,
                "joint_error_rad": self.OFFSET,
                "target_joint_position": truth.tolist(),
                "robot_state": {
                    "joint_position": reported.tolist(),
                    "gripper_position": 0.5,
                },
            }

    result = _primitives(Sagging(REST)).move_delta([0.02, 0.0, 0.0], frame="base")

    assert result.data["ok"] is True
    assert result.data["servo_ok"] is False
    assert result.data["joint_error_rad"] == pytest.approx(0.09, abs=0.02)
    assert result.data["tool"]["error_m"] <= 0.03


def test_approach_can_arrive_level_for_a_carry():
    """Carrying at the default pitch leaves the object 40 degrees off vertical."""
    from robots.so101.tools import OVERVIEW_JOINTS_RAD

    env = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))

    result = (
        _primitives(env)
        .approach(pan_rad=0.0, reach_m=0.22, height_m=0.18, pitch_deg=-10.0)
        .data["tool"]
    )

    assert result["pitch_rad"] > -0.5, result["pitch_rad"]
    assert result["error_m"] <= 0.04


def test_approach_keeps_the_point_when_only_a_flat_hand_reaches():
    """Far points relax the hand angle instead of moving the target point.

    A steep hand cannot reach the middle of a far bin; shifting the point
    instead of the angle would stage the object on the near rim.
    """
    start = np.array([0.1127, -0.2314, -0.6496, 1.6149, 1.8385])
    env = PoseEnv(start)
    primitives = _primitives(env)
    primitives._gripper_history = [0.03, 0.28, 0.16]  # holding

    tool = primitives.approach(
        pan_rad=-0.772, reach_m=0.463, height_m=0.18, pitch_deg=-45.0
    ).data["tool"]

    assert tool["stage_moved_m"] == pytest.approx(0.0, abs=1e-3)
    reached = SO101Kinematics().forward(env.joints)["position"]
    assert reached[2] == pytest.approx(0.18, abs=0.02)
    assert float(np.hypot(reached[0], reached[1])) == pytest.approx(0.463, abs=0.02)


def test_approach_past_the_arm_reach_settles_quickly_at_the_nearest_point():
    """An unreachable point once cost 927 IK solves and minutes of standing still."""
    import time

    from robots.so101.tools import APPROACH_SEARCH_BUDGET_S, OVERVIEW_JOINTS_RAD

    env = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))

    started = time.monotonic()
    tool = (
        _primitives(env)
        .approach(pan_rad=-0.8, reach_m=0.53, height_m=0.18)
        .data["tool"]
    )
    elapsed = time.monotonic() - started

    assert elapsed < 3 * APPROACH_SEARCH_BUDGET_S + 2.0, elapsed
    assert 0.0 < tool["stage_moved_m"] <= 0.15
    assert tool["error_m"] <= 0.04


def test_a_shallow_container_task_refuses_to_stage_below_its_floor():
    """A plate is 3.5 cm tall; an object under the jaws would reach the table."""
    from robots.so101.tools import OVERVIEW_JOINTS_RAD

    env = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))
    primitives = SO101Primitives(
        env=env,
        model=None,
        vla_instruction=None,
        check_cancelled=lambda: None,
        carry_height_floor_m=0.06,
    )
    primitives._gripper_history = [0.03, 0.28, 0.16]  # holding

    with pytest.raises(ValueError, match="below the 0.06 m this task allows"):
        primitives.approach(pan_rad=0.0, reach_m=0.3, height_m=0.04)

    # Without an object the same point is an ordinary inspection pose.
    primitives._gripper_history = []
    primitives.approach(pan_rad=0.0, reach_m=0.3, height_m=0.04)


def test_a_quarter_turn_of_the_wrist_fits_in_one_call():
    """Leveling a long object meant six 0.3 rad calls, so the planner gave up."""
    from robots.so101.tools import OVERVIEW_JOINTS_RAD

    env = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))
    kinematics = SO101Kinematics()
    start = kinematics.forward(env.joints)["position"]

    result = _primitives(env).rotate_delta(delta_roll=1.5).data["tool"]

    assert env.joints[4] == pytest.approx(1.5, abs=0.05)
    assert kinematics.forward(env.joints)["position"] == pytest.approx(start, abs=1e-3)
    assert result["roll_rad"] == pytest.approx(1.5, abs=0.05)


def test_a_carry_crosses_the_table_high_and_descends_last():
    """A held object hangs below the tip; crossing at release height rams bins."""
    from robots.so101.tools import CARRY_CLEARANCE_M, OVERVIEW_JOINTS_RAD

    env = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))
    primitives = _primitives(env)
    # Jaws opened, closed on the object and staying there: holding.
    primitives._gripper_history = [0.02, 0.25, 0.15]

    result = primitives.approach(
        pan_rad=-0.6, reach_m=0.3, height_m=0.18, pitch_deg=-10.0
    ).data["tool"]

    kinematics = SO101Kinematics()
    heights = [kinematics.forward(move)["position"][2] for move in env.moves]
    assert max(heights) >= CARRY_CLEARANCE_M - 0.02, heights
    # The last move is the descent, so the crossing came before it.
    final = kinematics.forward(env.joints)["position"]
    assert final[2] == pytest.approx(0.18, abs=0.04)
    assert result["carried_at_m"] is not None


class _Remembered:
    """A masker that has recorded one container, as remember_container does."""

    def __init__(self, label="pink", point=(0.30, -0.10, -0.031)):
        self._point = np.array(point, dtype=float)
        self._label = label

    def container_world(self, label):
        return self._point if label == self._label else None

    def stage_world(self, label):
        return self._point if label == self._label else None

    def container_labels(self):
        return [self._label]


def test_approach_aims_at_a_remembered_container_and_reports_the_offset():
    """Naming the container saves the planner the pan/reach arithmetic."""
    from robots.so101.tools import OVERVIEW_JOINTS_RAD

    env = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))
    primitives = _primitives(env)
    primitives._policy_masker = _Remembered()

    data = primitives.approach(container="pink", height_m=0.10, pitch_deg=-80.0).data

    assert data["container"]["label"] == "pink"
    assert data["container"]["centred"] is True
    assert data["container"]["distance_m"] <= 0.03
    assert "holding" in data
    assert data["holding"] is None  # no gripper reading has been taken yet


def test_approach_refuses_a_container_that_was_never_measured():
    from robots.so101.tools import OVERVIEW_JOINTS_RAD

    primitives = _primitives(PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD)))
    primitives._policy_masker = _Remembered(label="blue")

    with pytest.raises(ValueError, match="recorded: \\['blue'\\]"):
        primitives.approach(container="pink", height_m=0.10)


def test_approach_uses_the_remembered_stage_point_not_the_middle():
    from robots.so101.tools import OVERVIEW_JOINTS_RAD

    class Staged(_Remembered):
        def container_world(self, label):
            return np.array([0.80, 0.0, -0.031]) if label == self._label else None

        def stage_world(self, label):
            return np.array([0.30, -0.10, -0.031]) if label == self._label else None

    environmental = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))
    primitives = _primitives(environmental)
    primitives._policy_masker = Staged()

    data = primitives.approach(container="pink", height_m=0.10, pitch_deg=-80.0).data

    assert data["container"]["label"] == "pink"
    assert data["container"]["centred"] is True


def test_a_carrying_move_reports_whether_the_object_is_still_held():
    env = PoseEnv(REST)
    primitives = _primitives(env)
    primitives._gripper_history = [0.03, 0.28, 0.16]  # holding

    data = primitives.move_delta([0.0, 0.0, 0.02]).data

    assert data["holding"] is True
    assert data["grip_reason"] == "jaws stopped on something"


def test_a_turn_the_arm_cannot_finish_is_made_as_far_as_it_can():
    """At some reaches a steep hand has no solution; half a turn beats refusing."""
    import math

    start = np.array([0.816, -0.172, -0.314, 1.273, 0.734])
    env = PoseEnv(start)
    primitives = _primitives(env)
    primitives._gripper_history = [0.03, 0.28, 0.16]  # holding
    before = math.degrees(SO101Kinematics().forward(start)["pitch"])

    data = primitives.rotate_delta(delta_pitch=-0.3).data

    after = math.degrees(SO101Kinematics().forward(env.joints)["pitch"])
    assert after < before - 3.0, (before, after)
    assert data["partial_turn"]["requested_rad"] == pytest.approx(-0.3)
    assert data["partial_turn"]["achieved_rad"] < 0
    assert data["holding"] is True


def test_a_tape_roll_close_is_reported_as_uncertain_not_empty():
    """One finger inside the ring stops the jaws where an empty close does."""
    from robots.so101.tools import _grip_state

    state = _grip_state([0.026, 0.074, 0.235, 0.244, 0.252, 0.109, 0.064])

    assert state["holding"] is True
    assert state["grip_uncertain"] is True
    assert "check the image" in state["grip_reason"]


def test_a_downward_move_past_the_task_floor_is_refused_while_holding():
    from robots.so101.tools import OVERVIEW_JOINTS_RAD

    env = PoseEnv(np.asarray(OVERVIEW_JOINTS_RAD))
    primitives = SO101Primitives(
        env=env,
        model=None,
        vla_instruction=None,
        check_cancelled=lambda: None,
        carry_height_floor_m=0.20,
    )
    primitives._gripper_history = [0.03, 0.28, 0.16]  # holding

    with pytest.raises(ValueError, match="below the 0.20 m this task allows"):
        primitives.move_delta([0.0, 0.0, -0.05], frame="base")


class _NarrowEnv(PoseEnv):
    """A pose env that reports the tighter limits the RLinf model enforces."""

    def get_robot_state(self):
        return {
            "joint_position": self.joints.tolist(),
            "gripper_position": 0.5,
            "joint_limits": {
                "low": [-1.91, -1.75, -1.69, -1.66, -2.79],
                "high": [1.91, 1.75, 1.69, 1.66, 2.79],
            },
        }


def test_a_roll_is_clipped_to_the_limits_the_environment_enforces():
    """The URDF allows 2.84 on wrist_roll; the arm refuses more than 2.79."""
    working = np.array([0.0, -1.2, 0.9, 0.8, 2.6])
    env = _NarrowEnv(working)

    data = _primitives(env).rotate_delta(delta_roll=1.5).data

    assert env.joints[4] <= 2.79 + 1e-6, env.joints[4]
    assert data["roll_clipped"]["requested_rad"] == pytest.approx(1.5)
    assert data["roll_clipped"]["achieved_rad"] == pytest.approx(2.79 - 2.6, abs=0.02)


def test_a_carry_that_would_cross_at_table_height_is_refused():
    """A point the arm cannot hold high enough is refused, not dragged through."""
    from robots.so101.tools import CARRY_MIN_HEIGHT_M, OVERVIEW_JOINTS_RAD

    start = np.asarray(OVERVIEW_JOINTS_RAD, dtype=float)
    env = PoseEnv(start)
    primitives = _primitives(env)
    primitives._gripper_history = [0.03, 0.28, 0.16]  # holding
    pose = SO101Kinematics().forward(start)

    with pytest.raises(ValueError, match="this task allows"):
        primitives._carry_onto(
            np.array([0.42, 0.24, 0.14]), 0.0, float(start[4]), pose, start
        )

    assert CARRY_MIN_HEIGHT_M == pytest.approx(0.15)
