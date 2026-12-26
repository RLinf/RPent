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

"""Comprehensive unit tests for real-R2 visual Rubik's cube solving."""

import json
import math
import os
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.r2.cube import (
    _LAYER_GRASP_OFFSET,
    _TCP_IN_GRIPPER,
    CUBE_EDGE,
    R2CubeFault,
    R2CubeReal,
    R2CubeRealConfig,
)
from robots.r2.cube_state import (
    ALL_MOVES,
    CubeState,
    invert_moves,
    parse_moves,
)
from robots.r2.hardware.r2 import (
    R2_LEFT_ARM_LIMITS_HIGH,
    R2_LEFT_ARM_LIMITS_LOW,
    R2_LEFT_READY_QPOS,
    R2_RIGHT_ARM_LIMITS_HIGH,
    R2_RIGHT_ARM_LIMITS_LOW,
    R2_RIGHT_READY_QPOS,
    R2KinematicsAdapter,
)
from robots.r2.llm_planner import (
    CloudLLMConfig,
    LLMCubePlanner,
    build_cube_prompt,
    parse_llm_moves,
    render_cube_prompt_png_base64,
    resolve_chat_completions_url,
)
from robots.r2.move_compiler import MoveToArmCompiler, _rot90_mat
from robots.r2.vision import (
    NECK_PITCH_MODEL,
    R2URDFSelfFilterModel,
    align_head_to_model,
    build_chiral_cube_symmetries,
    build_rubiks_cube_trimesh,
    canonicalize_cube_rotation,
    export_rubiks_cube_obj,
    fit_rgbd,
    gripper_opening_to_joint,
)

_PARK_LIMITS = {
    "left": (R2_LEFT_ARM_LIMITS_LOW, R2_LEFT_ARM_LIMITS_HIGH, R2_LEFT_READY_QPOS),
    "right": (R2_RIGHT_ARM_LIMITS_LOW, R2_RIGHT_ARM_LIMITS_HIGH, R2_RIGHT_READY_QPOS),
}

_FAKE_JOINTS = {
    "left": np.full(7, 0.10),
    "right": np.full(7, -0.10),
}

_BUNDLE_URDF = os.environ.get(
    "R2_TEST_URDF_PATH",
    str(
        Path.home()
        / "r2_mujoco_rubiks_foundationpose_bundle"
        / "r2_assets"
        / "pvt"
        / "urdf"
        / "R2_PVT1_with_dual_gripper_v2_local.urdf"
    ),
)


def _fake_ik(side, _target, _seed):
    return _FAKE_JOINTS[side].copy()


class _FakeConnection:
    """Stand-in for :class:`R2Connection` that records streamed targets."""

    def __init__(self):
        self.joints = {side: q.copy() for side, q in _FAKE_JOINTS.items()}
        self.gripper = {"left": 1.0, "right": 1.0}
        self.calls = []
        self.fail = False
        self.unhealthy = False
        self.cube_opening = 0.42
        self.neck = np.zeros(2)
        self.tcp = {
            "left": np.array([0.48, 0.03, 1.09]),
            "right": np.array([0.50, -0.10, 1.20]),
        }

    def get_state(self):
        return types.SimpleNamespace(
            left_tcp_pose=np.concatenate([self.tcp["left"], np.zeros(3)]),
            right_tcp_pose=np.concatenate([self.tcp["right"], np.zeros(3)]),
            left_joint_positions=self.joints["left"].copy(),
            right_joint_positions=self.joints["right"].copy(),
            waist_positions=np.zeros(5),
            neck_positions=self.neck.copy(),
            left_gripper_position=np.array([self.gripper["left"]], dtype=np.float32),
            right_gripper_position=np.array([self.gripper["right"]], dtype=np.float32),
        )

    def move_body_smooth(self, **command):
        self.calls.append(dict(command))
        if self.fail:
            return False
        for side in ("left", "right"):
            if f"{side}_arm" in command:
                self.joints[side] = np.asarray(command[f"{side}_arm"], dtype=np.float64)
            if f"{side}_gripper" in command:
                target = float(command[f"{side}_gripper"])
                if target < self.gripper[side]:
                    self.gripper[side] = max(target, self.cube_opening)
                else:
                    self.gripper[side] = target
        if "neck" in command:
            self.neck = np.asarray(command["neck"], dtype=np.float64).reshape(-1)
        return True

    def diagnose(self):
        level = types.SimpleNamespace(
            name="OK" if not self.unhealthy else "RECOVERABLE_FAULT"
        )
        return types.SimpleNamespace(
            healthy=not self.unhealthy,
            level=level,
            error_message="" if not self.unhealthy else "latched error_code=201",
        )


def _cube(connection=None, **config):
    connection = connection if connection is not None else _FakeConnection()
    settings = R2CubeRealConfig(ik_restarts=0, settle_s=0.001, **config)
    return R2CubeReal(connection, settings, ik=_fake_ik), connection


def _yaw(deg: float) -> np.ndarray:
    return Rotation.from_euler("z", deg, degrees=True).as_matrix()


# ---------------------------------------------------------------------------
# Cube state, LLM planner, and DP move compiler tests
# ---------------------------------------------------------------------------


def test_cube_state_moves_and_random_scramble_inverses():
    solved = CubeState()
    assert solved.is_solved()
    assert (
        solved.to_facelet_string()
        == "W" * 9 + "R" * 9 + "G" * 9 + "Y" * 9 + "O" * 9 + "B" * 9
    )

    for move in ALL_MOVES:
        s = CubeState()
        s.apply_move(move)
        assert not s.is_solved()
        s.apply_moves(invert_moves([move]))
        assert s.is_solved()

    for seed in range(5):
        scrambled, moves = CubeState.random_scramble(8, seed=seed)
        assert len(moves) == 8
        scrambled.apply_moves(invert_moves(moves))
        assert scrambled.is_solved()


def test_move_compiler_covers_all_six_faces():
    compiler = MoveToArmCompiler()
    sexy_ops = compiler.compile_moves(["R", "U", "R'", "U'"])
    assert [op.kind for op in sexy_ops] == [
        "twist_side",
        "twist_top",
        "twist_side",
        "twist_top",
    ]

    ops = compiler.compile_moves(
        ["U", "R'", "F2", "D", "L'", "B"], allow_opposite_commute=False
    )
    twists = [op for op in ops if op.kind in ("twist_top", "twist_side")]
    assert [op.source_move for op in twists] == ["U", "R'", "F2", "D", "L'", "B"]

    from robots.r2.cube_state import SINGMASTER_FACE_NORMALS

    r = np.eye(3, dtype=np.int64)
    holder = "left"
    for op in ops:
        if op.kind == "switch_holder":
            holder = "right" if holder == "left" else "left"
        elif op.kind == "reorient_handoff":
            r = _rot90_mat(op.axis, op.quarter_turns) @ r
            holder = "right" if holder == "left" else "left"
        elif op.kind == "twist_top":
            face = op.source_move[0]
            n = np.array(SINGMASTER_FACE_NORMALS[face], dtype=np.int64)
            assert (r @ n).tolist() == [0, 0, 1]
        elif op.kind == "twist_side":
            face = op.source_move[0]
            n = np.array(SINGMASTER_FACE_NORMALS[face], dtype=np.int64)
            expected = [0, -1, 0] if holder == "left" else [0, 1, 0]
            assert (r @ n).tolist() == expected


def test_llm_planner_stepwise_and_four_phase():
    assert (
        resolve_chat_completions_url("https://cloud.infini-ai.com/maas/v1")
        == "https://cloud.infini-ai.com/maas/v1/chat/completions"
    )
    scrambled, scramble = CubeState.random_scramble(3, seed=7)
    inv = invert_moves(scramble)
    assert "URFDLB" in build_cube_prompt(scrambled)
    assert len(render_cube_prompt_png_base64(scrambled)) > 100
    assert parse_llm_moves(
        '```json\n{"reasoning": "ok", "moves": ["U\'", "R2"]}\n```'
    ) == (
        "ok",
        ["U'", "R2"],
    )

    calls = []

    def mock_transport(messages, cfg):
        calls.append(messages)
        if len(calls) == 1:
            return json.dumps({"reasoning": "wrong", "moves": ["U"]})
        return json.dumps({"reasoning": "fixed", "moves": inv})

    res = LLMCubePlanner(
        CloudLLMConfig(api_key="dummy", max_retries=2), transport=mock_transport
    ).plan(scrambled)
    assert res.solved and res.attempts == 2 and res.moves == inv
    assert parse_moves("u' r2") == ["U'", "R2"]


# ---------------------------------------------------------------------------
# Real-R2 kinematics, twist sign, parks, handoffs, and recentering tests
# ---------------------------------------------------------------------------


def test_tool_frame_and_tcp_targets():
    for side in ("left", "right"):
        np.testing.assert_allclose(
            _TCP_IN_GRIPPER[side],
            Rotation.from_euler("z", -1.57).as_matrix(),
            atol=1e-6,
        )
    cube, _ = _cube(cube_yaw_deg=90.0)
    position, rotation = cube.tcp_target(
        "left",
        np.array([0.01, 0.0, 0.0]),
        ((0, 0, 1), (-1, 0, 0), (0, -1, 0)),
    )
    pad = position + cube.config.pad_depth * rotation[:, 2]
    np.testing.assert_allclose(pad, [0.42, 0.01, 1.15], atol=1e-9)


def test_twist_top_and_side_commit_exact_cw_and_ccw_directions():
    """Regression: quarter_turns=-1 must commit CW (U/R/L) and +1 must commit CCW (U'/R'/L')."""
    cube, _ = _cube()
    cube.twist_top(-1)  # U (CW)
    expected = CubeState()
    expected.apply_move("U")
    assert cube.cube.to_facelet_string() == expected.to_facelet_string()

    cube.twist_top(+1)  # U' (CCW) -> cancels U back to solved!
    assert cube.cube.is_solved()

    cube.twist_side(-1)  # R (CW)
    expected = CubeState()
    expected.apply_move("R")
    assert cube.cube.to_facelet_string() == expected.to_facelet_string()

    cube.twist_side(+1)  # R' (CCW) -> cancels R back to solved!
    assert cube.cube.is_solved()


def test_full_scramble_and_solve_roundtrip_via_compiler():
    """Verify full 6-face scramble + inverse solve leaves cube.cube solved."""
    cube, _ = _cube()
    compiler = MoveToArmCompiler()
    scramble = ["B", "U2", "D", "F", "L'", "R"]
    solution = invert_moves(scramble)

    compiler.execute_moves(cube, scramble)
    assert not cube.cube.is_solved()
    compiler.execute_moves(cube, solution)
    assert cube.cube.is_solved()


def test_park_pose_stays_anchored_to_nominal_even_when_vision_is_tilted():
    """Regression for switch.md IK fault: parks must stay upright at nominal_position."""
    cube, _ = _cube()
    cube.cube_position = np.array([0.44, 0.03, 1.12])
    cube.cube_rotation = Rotation.from_euler(
        "xyz", [12.0, -8.0, 25.0], degrees=True
    ).as_matrix()

    for side in ("left", "right"):
        for which in ("top", "clear", "side_hover", "side"):
            pos, rot = cube._park_pose(side, which)
            # Compare against a fresh nominal cube
            fresh, _ = _cube()
            ref_pos, ref_rot = fresh._park_pose(side, which)
            np.testing.assert_allclose(pos, ref_pos, atol=1e-9)
            np.testing.assert_allclose(rot, ref_rot, atol=1e-9)


def test_every_park_and_body_grasp_is_reachable_on_both_arms():
    cube = R2CubeReal(_FakeConnection(), R2CubeRealConfig(ik_restarts=0))
    targets = cube.start_targets()
    for side, (low, high, ready) in _PARK_LIMITS.items():
        # Start poses
        for label, (pos, rot) in [
            ("start", targets[side]),
            ("body", cube._relative_grasp(side, cube._body_grasp(side))),
            *[
                (w, cube._park_pose(side, w))
                for w in ("top", "clear", "side_hover", "side")
            ],
        ]:
            joints = cube._solve(
                side,
                pos,
                rot,
                np.asarray(ready, dtype=np.float64),
                restarts=48,
                max_delta=math.inf,
            )
            assert joints is not None, f"{side} {label} unreachable"
            margin = float(
                np.min(
                    np.minimum(
                        joints - np.asarray(low, dtype=np.float64),
                        np.asarray(high, dtype=np.float64) - joints,
                    )
                )
            )
            assert margin > math.radians(3.0), (
                f"{side} {label} margin too small: {margin:.3f}"
            )


def test_switch_holder_and_reorient_sense_and_reset_tracker():
    stages: list[str] = []
    resets: list[int] = []

    def provider(stage: str):
        stages.append(stage)
        return np.array([0.42, 0.0, 1.15]), np.eye(3)

    cube, _ = _cube()
    cube.pose_provider = provider
    cube.on_discrete_reorient = lambda: resets.append(1)

    cube.switch_holder()
    assert "switch_pre" in stages and "switch_grab" in stages
    assert cube.holder == "right"

    cube.reorient_handoff("y", 1)
    assert "reorient_pre" in stages and "reorient_grab" in stages
    assert resets == [1]
    assert cube.holder == "left"
    assert cube.free_park == "top"
    assert cube.stats.vision_queries == len(stages)


def test_recenter_applies_negative_feedback_and_caps_error():
    connection = _FakeConnection()
    seen: list[np.ndarray] = []

    def provider(_stage: str):
        return np.array([0.42, 0.05, 1.15]), np.eye(3)

    def record(side, target, _seed):
        seen.append(np.asarray(target, dtype=np.float64).copy())
        return _FAKE_JOINTS[side].copy()

    cube = R2CubeReal(
        connection, R2CubeRealConfig(ik_restarts=0, settle_s=0.001), ik=record
    )
    cube.pose_provider = provider
    held = R2KinematicsAdapter("left", waist_qpos=np.zeros(5)).fk(_FAKE_JOINTS["left"])
    cube._recenter_cube_to_nominal_hold()

    np.testing.assert_allclose(
        seen[0][:3, 3],
        held[:3, 3] + np.array([0.0, -cube.config.recenter_limit, 0.0]),
        atol=1e-9,
    )


def test_table_pickup_four_stage_vision_flow():
    table = np.array([0.45, 0.04, 0.928])
    air = np.array([0.42, 0.0, 1.15])
    stages: list[str] = []

    def provider(stage: str):
        stages.append(stage)
        if stage in ("table_survey", "table_closeup_verify"):
            return table.copy(), _yaw(18.0)
        return air.copy(), np.eye(3)

    cube, _ = _cube()
    cube.pose_provider = provider
    report = cube.pickup_from_table()

    assert stages[:3] == ["table_survey", "table_closeup_verify", "midair_handoff"]
    assert "pickup_complete" in stages
    assert cube.holder == "left"
    assert cube.free_park == "top"
    assert cube.stats.pickups_executed == 1
    assert report["survey_yaw_deg"] == pytest.approx(18.0, abs=1e-6)
    np.testing.assert_allclose(report["ready_pos"], air, atol=1e-9)


def test_grip_safety_and_fault_handling():
    # Default mode (verify_grip=False, hold_opening=0.0): closing on a gripper
    # that reports 0.006 stays clamped at 0.0 and NEVER auto-releases.
    cube, connection = _cube()
    connection.cube_opening = 0.006
    assert cube.grip_cube() == pytest.approx(0.006)
    assert cube.active_hold_command("left") == pytest.approx(0.0)
    assert connection.gripper["left"] == pytest.approx(0.006)

    # Opt-in verify_grip=True still catches empty closures.
    connection = _FakeConnection()
    connection.cube_opening = 0.006
    cube, _ = _cube(connection, verify_grip=True)
    with pytest.raises(R2CubeFault, match="without meeting the cube"):
        cube.grip_cube()

    # Narrower cube (0.16) closes continuously to 0.0 and clamps at 0.16.
    connection = _FakeConnection()
    connection.cube_opening = 0.16
    cube, _ = _cube(connection)
    assert cube.grip_cube() == pytest.approx(0.16)
    assert cube.active_hold_command("left") == pytest.approx(0.0)

    # --already-holding starting loose (measured 0.34, cube at 0.18) commands 0.0.
    loose_conn = _FakeConnection()
    loose_conn.gripper["left"] = 0.34
    loose_conn.cube_opening = 0.18
    cube, _ = _cube(loose_conn)
    assert cube.ensure_holder_grip() == pytest.approx(0.18)
    assert cube.active_hold_command("left") == pytest.approx(0.0)

    connection = _FakeConnection()
    connection.unhealthy = True
    cube, _ = _cube(connection)
    with pytest.raises(R2CubeFault, match="RECOVERABLE_FAULT"):
        cube.twist_top(-1)
    assert connection.calls == []


# ---------------------------------------------------------------------------
# Vision module tests (symmetries, 57 mm mesh, crop, neck, full-body URDF FK)
# ---------------------------------------------------------------------------


def test_chiral_cube_symmetries():
    syms = build_chiral_cube_symmetries()
    assert syms.shape == (24, 4, 4)
    gt_rot = Rotation.from_euler("xyz", [2.5, -1.8, 17.4], degrees=True).as_matrix()
    for tf in syms:
        flipped = gt_rot @ tf[:3, :3].astype(np.float64)
        canon, ang_deg = canonicalize_cube_rotation(flipped, np.eye(3), syms)
        err_deg = math.degrees(
            float(np.linalg.norm(Rotation.from_matrix(canon.T @ gt_rot).as_rotvec()))
        )
        assert err_deg < 1e-4 and ang_deg < 20.0


def test_57mm_cube_trimesh_and_obj_export(tmp_path):
    pytest.importorskip("trimesh")
    mesh = build_rubiks_cube_trimesh()
    extents = mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)
    assert np.allclose(extents, [CUBE_EDGE, CUBE_EDGE, CUBE_EDGE], atol=1e-4)
    obj_file = export_rubiks_cube_obj(tmp_path / "rubiks_57mm.obj")
    assert os.path.isfile(obj_file)


def test_fit_rgbd_and_neck_alignment():
    pytest.importorskip("cv2")
    rgb = np.zeros((800, 1280, 3), dtype=np.uint8)
    rgb[:, :100] = 255
    depth = np.ones((800, 1280), dtype=np.float32)
    f_rgb, f_depth = fit_rgbd(rgb, depth, 640, 480)
    assert f_rgb.shape == (480, 640, 3) and f_depth.shape == (480, 640)
    assert int(f_rgb[:, 0, 0].max()) == 0
    assert gripper_opening_to_joint(1.0, 0.0, 1.376) == pytest.approx(0.0)
    assert gripper_opening_to_joint(0.0, 0.0, 1.376) == pytest.approx(1.376)

    conn = _FakeConnection()
    conn.neck = np.array([0.0, 0.0])
    before, after = align_head_to_model(conn, NECK_PITCH_MODEL, duration=0.5)
    assert before == pytest.approx(0.0)
    assert after == pytest.approx(NECK_PITCH_MODEL)

    from robots.r2.vision import R2EnvFoundationPose, R2VisionConfig

    class _CameraOnlyConn:
        def get_camera(self, name: str) -> np.ndarray:
            assert name == "head"
            return np.full((800, 1280, 3), 64, dtype=np.uint8)

        def get_camera_depth(self, name: str) -> np.ndarray:
            assert name == "head"
            return np.full((800, 1280), 0.5, dtype=np.float32)

    fake_v = R2EnvFoundationPose.__new__(R2EnvFoundationPose)
    fake_v.env = _CameraOnlyConn()
    fake_v.config = R2VisionConfig(width=640, height=480)
    r_img, d_img = fake_v._read_real_frame("head_camera")
    assert r_img.shape == (480, 640, 3) and d_img.shape == (480, 640)


def test_full_body_urdf_self_filter_tracks_live_waist_and_neck():
    """Verify real-robot FK model updates head/wrist extrinsics when waist or neck moves."""
    if not os.path.isfile(_BUNDLE_URDF):
        pytest.skip("R2 bundle URDF not present on this host.")
    pytest.importorskip("mujoco")
    model = R2URDFSelfFilterModel(_BUNDLE_URDF, width=320, height=240)
    try:
        model.sync_state(
            left_arm=np.zeros(7),
            right_arm=np.zeros(7),
            waist=np.zeros(5),
            neck=np.array([0.0, 0.0]),
        )
        T_head_0 = model.camera_extrinsics_cv("head_camera")

        model.sync_state(
            left_arm=np.zeros(7),
            right_arm=np.zeros(7),
            waist=np.array([0.05, 0.10, 0.0, 0.0, 0.0]),
            neck=np.array([0.0, NECK_PITCH_MODEL]),
        )
        T_head_1 = model.camera_extrinsics_cv("head_camera")
        assert np.linalg.norm(T_head_1[:3, 3] - T_head_0[:3, 3]) > 0.01
        rot_diff_deg = math.degrees(
            Rotation.from_matrix(T_head_1[:3, :3] @ T_head_0[:3, :3].T).magnitude()
        )
        assert rot_diff_deg > 25.0

        r_depth = model.render_robot_depth("left_wrist_camera")
        assert r_depth.shape == (240, 320)
        assert r_depth.dtype == np.float32
    finally:
        model.close()


def test_cli_handoff_start_uses_sft_hover():
    """Handoff and its pose checks share one right-arm pregrasp target."""
    from robots.r2.cli import _parse_args

    for argv in (
        [],
        ["--stage", "handoff"],
        ["--stage", "start"],
        ["--stage", "check"],
        ["--action", "grip"],
    ):
        args = _parse_args(argv)
        cube, _ = _cube(park_hover=args.park_hover)
        poses = cube.pose_report()
        np.testing.assert_allclose(
            poses["right"]["start_pad"] - cube.nominal_position,
            [0.0, 0.0, _LAYER_GRASP_OFFSET + 0.055],
            atol=1e-9,
        )
        np.testing.assert_allclose(
            poses["left"]["start_pad"] - cube.nominal_position,
            [0.0, cube.config.body_grasp_offset_y, 0.0],
            atol=1e-9,
        )

    assert (
        _parse_args(["--stage", "handoff", "--park-hover", "0.10"]).park_hover == 0.10
    )
    default_hover = R2CubeRealConfig().park_hover
    for skip in ("--already-holding", "--skip-start"):
        assert _parse_args(["--stage", "handoff", skip]).park_hover == default_hover
    for stage in ("twist_top", "switch_holder", "solve"):
        assert _parse_args(["--stage", stage]).park_hover == default_hover


def test_atomic_action_eval_harness_all_actions(tmp_path):
    """Verify unified CLI human handoff + every atomic action evaluation + report export."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "r2_cube_cli",
        str(Path(__file__).resolve().parents[4] / "robots" / "r2" / "cli.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    # Verify stage alias normalization covers every stage and hyphenated legacy name
    assert mod.normalize_stage("full") == "solve"
    assert mod.normalize_stage("twist-top") == "twist_top"
    assert mod.normalize_stage("switch") == "switch_holder"
    assert mod.normalize_stage("vision-check") == "vision_static"
    assert mod.normalize_stage("gripper") == "gripper"
    assert mod.normalize_stage("recover") == "recover"
    assert mod.normalize_stage("start") == "start"

    for action in (
        "handoff",
        "recenter",
        "twist_top",
        "twist_side",
        "switch_holder",
        "reorient_y",
        "reorient_x",
    ):
        cube, _ = _cube()
        cube.pose_provider = lambda _stage: (
            np.array([0.422, -0.001, 1.151]),
            np.eye(3),
        )
        out_dir = tmp_path / action
        handoff = mod.perform_human_handoff(
            cube, vision=None, no_prompt=True, out_dir=out_dir
        )
        assert handoff["holder"] == "left"
        assert handoff["grip_opening"] == pytest.approx(0.42)
        assert cube.config.hold_opening == pytest.approx(0.0)
        assert cube.config.verify_grip is False
        assert cube.active_hold_command("left") == pytest.approx(0.0)

        report = mod.evaluate_atomic_action(
            action,
            cube,
            vision=None,
            trials=1,
            direction="cw",
            roundtrip=(
                action in ("twist_top", "twist_side", "switch_holder", "reorient_x")
            ),
            out_dir=out_dir,
        )
        assert report["trials_succeeded"] == 1
        assert report["success_rate"] == 1.0
        if action in ("twist_top", "twist_side", "switch_holder", "reorient_x"):
            assert cube.cube.is_solved()
        md_p, js_p = mod.write_eval_report(out_dir, report, handoff_info=handoff)
        assert os.path.isfile(md_p) and os.path.isfile(js_p)


def test_clamped_cube_rotation_bounds_visual_tilt_outliers():
    cube, _ = _cube(max_twist_tilt_deg=5.0)
    small = Rotation.from_euler("xyz", [2.0, -1.5, 1.0], degrees=True).as_matrix()
    np.testing.assert_allclose(cube._clamped_cube_rotation(small), small, atol=1e-9)

    noisy = Rotation.from_euler("xyz", [-18.6, -1.45, 0.0], degrees=True).as_matrix()
    clamped = cube._clamped_cube_rotation(noisy)
    ang_deg = math.degrees(
        float(
            np.linalg.norm(
                Rotation.from_matrix(cube._nominal_frame.T @ clamped).as_rotvec()
            )
        )
    )
    assert ang_deg == pytest.approx(5.0, abs=1e-4)


def test_real_ik_twist_top_and_side_both_arms_and_directions_with_tilted_vision():
    """Regression for real R2 twist_top CW IK fault with live waist and tilted FoundationPose."""

    class _RealWaistFakeConn(_FakeConnection):
        def __init__(self):
            super().__init__()
            self.joints = {
                "left": np.array([-0.719, 0.607, 0.268, -0.968, -0.242, 0.672, -1.296]),
                "right": np.array([-1.10, -0.65, 0.15, 0.90, -1.20, 0.30, 0.75]),
            }
            self.waist = np.array([0.0097, 0.0287, -0.0010, 0.0056, 0.0007])

        def get_state(self):
            st = super().get_state()
            st.waist_positions = self.waist.copy()
            return st

    noisy_pos = np.array([0.418, 0.003, 1.1593])
    noisy_rot = Rotation.from_euler(
        "xyz", [-18.6, -1.45, 0.0], degrees=True
    ).as_matrix()

    for holder in ("left", "right"):
        conn = _RealWaistFakeConn()
        cfg = R2CubeRealConfig(ik_restarts=24, settle_s=0.001, verify_grip=False)
        cube = R2CubeReal(
            conn,
            cfg,
            pose_provider=lambda _stage: (noisy_pos.copy(), noisy_rot.copy()),
        )
        cube.holder = holder
        cube.free_park = "top"
        conn.gripper[holder] = 0.43
        conn.gripper[cube.free_side] = 1.0

        # Full roundtrip on real R2KinematicsAdapter: U, U', side CW, side CCW
        cube.twist_top(-1)
        cube.twist_top(+1)
        assert cube.cube.is_solved()

        cube.twist_side(-1)
        cube.twist_side(+1)
        assert cube.cube.is_solved()

    # Also verify switch_holder and all 3 single-handoff reorientations with real IK + tilted vision
    conn = _RealWaistFakeConn()
    cfg = R2CubeRealConfig(ik_restarts=24, settle_s=0.001, verify_grip=False)
    cube = R2CubeReal(
        conn,
        cfg,
        pose_provider=lambda _stage: (noisy_pos.copy(), noisy_rot.copy()),
    )
    starts = cube.start_targets()
    conn.joints["left"] = cube._solve(
        "left",
        starts["left"][0],
        starts["left"][1],
        conn.joints["left"],
        restarts=24,
        max_delta=math.inf,
    )
    conn.joints["right"] = cube._solve(
        "right",
        starts["right"][0],
        starts["right"][1],
        conn.joints["right"],
        restarts=24,
        max_delta=math.inf,
    )
    conn.gripper["left"] = 0.43
    conn.gripper["right"] = 1.0
    cube.switch_holder()
    assert cube.holder == "right"
    cube.reorient_handoff("y", 1)
    assert cube.holder == "left"
    cube.reorient_handoff("x", 1)
    assert cube.holder == "right"
    cube.reorient_handoff("x", -1)
    assert cube.holder == "left"
    cube.reorient_handoff("y", 1)
    assert cube.holder == "right"
    cube.switch_holder()
    assert cube.holder == "left"


def test_move_to_start_verifies_physical_arrival_and_rejects_stalled_arms():
    """Regression: move_to_start must never proceed to handoff if arms stall partway."""

    class _StallingConn(_FakeConnection):
        def move_body_smooth(self, **command):
            # Simulate controller silently ignoring / dropping ServoJ while returning True
            self.calls.append(dict(command))
            return True

    conn = _StallingConn()
    conn.joints["left"] = np.array([-0.15, 0.20, 0.0, -0.30, 0.0, -0.15, 0.0])
    conn.joints["right"] = np.array([-0.15, -0.20, 0.0, 0.30, 0.0, -0.15, 0.0])
    cube = R2CubeReal(
        conn, R2CubeRealConfig(ik_restarts=16, settle_s=0.001, start_duration=0.5)
    )
    # Monkeypatch _wait_arm_reached timeout to keep test fast
    orig_wait = cube._wait_arm_reached
    cube._wait_arm_reached = lambda side, target, **kw: orig_wait(
        side, target, tol_rad=0.06, timeout_s=0.05
    )
    with pytest.raises(R2CubeFault, match="did not physically reach"):
        cube.move_to_start()

    # Now with a working connection that physically moves to commanded joints,
    # verify lift from HOME succeeds: right moves directly (1 call), low left
    # clears outboard then moves to start (2 calls), total 3 calls.
    ok_conn = _FakeConnection()
    ok_conn.joints["left"] = np.array([-0.15, 0.20, 0.0, -0.30, 0.0, -0.15, 0.0])
    ok_conn.joints["right"] = np.array([-0.15, -0.20, 0.0, 0.30, 0.0, -0.15, 0.0])
    ok_cube = R2CubeReal(
        ok_conn, R2CubeRealConfig(ik_restarts=16, settle_s=0.001, start_duration=0.5)
    )
    ok_cube.move_to_start()
    assert len(ok_conn.calls) == 3
    report = ok_cube.pose_report()
    for side in ("left", "right"):
        err_m = float(
            np.linalg.norm(report[side]["fk_position"] - report[side]["start_target"])
        )
        assert err_m < 5e-3, f"{side} start TCP error too large: {err_m:.4f} m"

    # Regression: when right arm is at side park and left arm is holding, move_to_start
    # must move BOTH arms directly (1 call each, 2 total) with ZERO downward dip on right!
    ws_conn = _FakeConnection()
    ws_cube = R2CubeReal(
        ws_conn, R2CubeRealConfig(ik_restarts=32, settle_s=0.001, start_duration=0.5)
    )
    ws_targets = ws_cube.start_targets()
    ws_conn.joints["left"] = ws_cube._solve(
        "left",
        *ws_targets["left"],
        ok_conn.joints["left"],
        restarts=16,
        max_delta=math.pi,
    )
    q_r_side = ws_cube._solve(
        "right",
        *ws_cube._park_pose("right", "side"),
        ok_conn.joints["right"],
        restarts=32,
        max_delta=math.pi,
    )
    ws_conn.joints["right"] = q_r_side.copy()
    ws_conn.calls.clear()
    ws_cube.move_to_start()
    assert len(ws_conn.calls) == 2
    assert "right_arm" in ws_conn.calls[0]
    q_r_end = np.asarray(ws_conn.calls[0]["right_arm"], dtype=np.float64)
    ad_r = R2KinematicsAdapter("right", waist_qpos=np.zeros(5))
    z_start = float(ad_r.fk(q_r_side)[2, 3])
    for alpha in np.linspace(0.0, 1.0, 21):
        z_mid = float(ad_r.fk((1.0 - alpha) * q_r_side + alpha * q_r_end)[2, 3])
        assert z_mid >= z_start - 1e-3, (
            f"Right arm dipped downward: {z_mid:.3f} < {z_start:.3f}"
        )


def test_ensure_dual_gripper_urdf_xml_mirrors_left_sucker():
    """Verify sucker-left /robot_description gets right_gripper mirrored onto left arm."""
    from robots.r2.vision import _ensure_dual_gripper_urdf_xml

    sucker_urdf = "/opt/robby/r-model-assets/r2/pvt/urdf/R2_PVT1_with_sucker_gripper_v2_local.urdf"
    if not os.path.isfile(sucker_urdf):
        pytest.skip("Sucker URDF not present.")
    with open(sucker_urdf, encoding="utf-8") as f:
        raw_xml = f.read()
    assert "left_finger_a_1_joint" not in raw_xml
    patched = _ensure_dual_gripper_urdf_xml(raw_xml)
    assert "left_finger_a_1_joint" in patched
    assert "left_gripper_base_link" in patched
    assert "left_sucker_base_link" not in patched
    pytest.importorskip("mujoco")
    model = R2URDFSelfFilterModel(urdf_xml=patched, width=320, height=240)
    try:
        assert model._grip_qadr[0] is not None and model._grip_qadr[1] is not None
        model.sync_state(
            left_arm=np.zeros(7),
            right_arm=np.zeros(7),
            left_gripper_opening=0.35,
            right_gripper_opening=0.85,
        )
        d = model.render_robot_depth("left_wrist_camera")
        assert d.shape == (240, 320)
    finally:
        model.close()


def test_in_hand_segmentation_rejects_close_leaked_right_finger_blob():
    """Regression for twist_side side-park HUD: a closer/larger leaked right-finger
    blob must NEVER steal the mask or fusion from the Rubik's cube at [0.42, 0.0, 1.15].
    """
    pytest.importorskip("cv2")
    from robots.r2.vision import R2EnvFoundationPose, R2VisionConfig

    cfg = R2VisionConfig()
    tracker = object.__new__(R2EnvFoundationPose)
    tracker.config = cfg
    H, W = cfg.height, cfg.width
    u, v = np.meshgrid(
        np.arange(W, dtype=np.float64) + 0.5,
        np.arange(H, dtype=np.float64) + 0.5,
    )
    tracker._grid_u = u
    tracker._grid_v = v

    K = np.array([[433.0, 0.0, 320.0], [0.0, 433.0, 240.0], [0.0, 0.0, 1.0]])
    T_w_c = np.eye(4, dtype=np.float64)
    # Camera at [0.42, -0.25, 1.15], optical +Z along +Y, +X along +X, +Y along -Z
    T_w_c[:3, 0] = [1.0, 0.0, 0.0]
    T_w_c[:3, 1] = [0.0, 0.0, -1.0]
    T_w_c[:3, 2] = [0.0, 1.0, 0.0]
    T_w_c[:3, 3] = [0.42, -0.25, 1.15]

    depth = np.zeros((H, W), dtype=np.float32)
    robot_depth = np.zeros((H, W), dtype=np.float32)
    # Real cube at center (z_cam=0.25m -> world [0.42, 0.0, 1.15], 60x60=3600 px)
    depth[210:270, 290:350] = 0.25
    # Case 1: Leaked right-finger blob at side park (~145mm away, 90x90=8100 px)
    depth[280:370, 500:590] = 0.14
    # Case 2: Stray edge blob EVEN inside 85mm ROI (~72mm away, 70x70=4900 px > cube 3600 px)
    depth[210:280, 415:485] = 0.25

    mask = tracker._segment_cube_mask(
        depth,
        robot_depth,
        K,
        T_w_c,
        roi_center=np.array([0.42, 0.0, 1.15]),
        roi_radius_m=cfg.in_hand_roi_radius_m,
    )
    assert int(mask[210:270, 290:350].sum()) > 2500
    assert int(mask[280:370, 500:590].sum()) == 0
    assert int(mask[210:280, 415:485].sum()) == 0


def test_cli_full_solve_already_holding_tracks_reorients_across_scramble_and_solve(
    tmp_path, monkeypatch
):
    """Regression: --stage solve --already-holding must execute scramble + solution
    via MoveToArmCompiler.execute_moves (preserving 3D cube reorientation r_cube
    across phases) and end with cube.is_solved() == True.
    """
    import importlib.util

    import robots.r2.hardware.r2 as r2_mod

    spec = importlib.util.spec_from_file_location(
        "r2_cube_cli_solve",
        str(Path(__file__).resolve().parents[4] / "robots" / "r2" / "cli.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    fake_conn = _FakeConnection()
    probe = R2CubeReal(fake_conn, R2CubeRealConfig(ik_restarts=16, settle_s=0.001))
    starts = probe.start_targets()
    fake_conn.joints["left"] = probe._solve(
        "left", *starts["left"], _FAKE_JOINTS["left"], restarts=16, max_delta=math.inf
    )
    # Start right arm at side park (just like right after twist_side!)
    fake_conn.joints["right"] = probe._solve(
        "right",
        *probe._park_pose("right", "side"),
        _FAKE_JOINTS["right"],
        restarts=16,
        max_delta=math.inf,
    )
    fake_conn.gripper["left"] = 0.006
    fake_conn.gripper["right"] = 0.85
    fake_conn.connect = lambda: None
    fake_conn.disconnect = lambda: None
    fake_conn.hold = lambda: None

    monkeypatch.setattr(r2_mod, "R2Connection", lambda **_kw: fake_conn)

    prompt_events: list[tuple[str, int]] = []

    def _fake_input(prompt: str = "") -> str:
        prompt_events.append((prompt, len(fake_conn.calls)))
        return ""

    monkeypatch.setattr("builtins.input", _fake_input)
    out_dir = tmp_path / "solve_already_holding"
    mod.main(
        [
            "--stage",
            "solve",
            "--already-holding",
            "--pose-source",
            "encoder",
            "--scramble-steps",
            "4",
            "--seed",
            "42",
            "--ik-restarts",
            "16",
            "--settle-s",
            "0.001",
            "--out-dir",
            str(out_dir),
        ]
    )
    trace_js = json.loads((out_dir / "solve_trace.json").read_text(encoding="utf-8"))
    assert trace_js["summary"]["solved"] is True
    assert trace_js["summary"]["ops_executed"] > 0
    assert os.path.isfile(out_dir / "solve_trace.md")
    # Default interactive solve must pause for confirmation right between scramble and solve
    assert len(prompt_events) == 1
    assert "开始还原" in prompt_events[0][0]
    assert 0 < prompt_events[0][1] < len(fake_conn.calls)

    # With --no-prompt, solve proceeds without waiting for input()
    prompt_events.clear()
    out_dir_np = tmp_path / "solve_already_holding_no_prompt"
    mod.main(
        [
            "--stage",
            "solve",
            "--already-holding",
            "--no-prompt",
            "--pose-source",
            "encoder",
            "--scramble-steps",
            "1",
            "--seed",
            "42",
            "--ik-restarts",
            "16",
            "--settle-s",
            "0.001",
            "--out-dir",
            str(out_dir_np),
        ]
    )
    trace_np = json.loads((out_dir_np / "solve_trace.json").read_text(encoding="utf-8"))
    assert trace_np["summary"]["solved"] is True
    assert prompt_events == []


def test_fit_intrinsics_and_factory_calib_loading():
    """Verify factory Orbbec intrinsics scale accurately across fit_rgbd crop+resize."""
    from robots.r2.vision import fit_intrinsics, load_r2_factory_intrinsics

    # 1280x800 Head camera -> center-cropped 1067x800 (x0=106) -> resized 640x480
    K_head = np.array([[610.9, 0.0, 643.5], [0.0, 610.6, 400.3], [0.0, 0.0, 1.0]])
    K_fit = fit_intrinsics(K_head, 1280, 800, 640, 480)
    assert K_fit[0, 0] == pytest.approx(610.9 * (640.0 / 1067.0), rel=1e-5)
    assert K_fit[1, 1] == pytest.approx(610.6 * (480.0 / 800.0), rel=1e-5)
    assert K_fit[0, 2] == pytest.approx((643.5 - 106.0) * (640.0 / 1067.0), rel=1e-5)
    assert K_fit[1, 2] == pytest.approx(400.3 * (480.0 / 800.0), rel=1e-5)

    if os.path.isdir("/mnt/ssd/calib"):
        cal = load_r2_factory_intrinsics("/mnt/ssd/calib", 640, 480)
        assert set(cal) == {"head_camera", "left_wrist_camera", "right_wrist_camera"}
        for cname, K in cal.items():
            # Orbbec Gemini 305 / 335L at 640x480 has fx, fy ~ 365..380 px (vs old 433 px)
            assert 350.0 < K[0, 0] < 395.0, f"{cname} unexpected fx={K[0, 0]}"
            assert 350.0 < K[1, 1] < 395.0, f"{cname} unexpected fy={K[1, 1]}"


def test_unlock_r2_robot_sequence_and_fault_persistence(monkeypatch):
    """Verify unlock_r2_robot follows test_r2_env.py: power -> clear -> poll state!=4 -> enable 21 axes."""
    import sys

    from robots.r2.hardware.r2 import R2_BODY_SLAVE_ADDRS, unlock_r2_robot

    calls: list[tuple[str, Any, float]] = []
    state_queue: list[tuple[int, int]] = []

    class _DummySrv:
        class Request:
            CMD_ENABLE_DRV_PWR = 4

            def __init__(self):
                self.cmd = 0
                self.slave_addrs = []
                self.enable = False
                self.mode = 0

    class _FakeFuture:
        def __init__(self, result):
            self._result = result

        def done(self):
            return True

        def result(self):
            return self._result

    class _FakeClient:
        def __init__(self, srv_cls, name):
            self.srv_cls = srv_cls
            self.name = name
            self.last_wait = 0.0

        def wait_for_service(self, timeout_sec=0.0):
            self.last_wait = float(timeout_sec)
            return True

        def call_async(self, req):
            calls.append((self.name, req, self.last_wait))
            if self.name == "/robotic/get_system_state_cmd":
                st, ec = state_queue.pop(0) if len(state_queue) > 1 else state_queue[0]
                return _FakeFuture(
                    types.SimpleNamespace(
                        state=st,
                        message="FAULT" if st == 4 else "READY",
                        error_code=types.SimpleNamespace(
                            error_code=ec, message="SLAVE_NOT_READY" if ec else "OK"
                        ),
                    )
                )
            return _FakeFuture(types.SimpleNamespace(success=True, message="ok"))

    destroyed = []

    class _FakeNode:
        def create_client(self, srv_cls, name):
            return _FakeClient(srv_cls, name)

        def destroy_node(self):
            destroyed.append(True)

    fake_rclpy = types.ModuleNamespace = types.SimpleNamespace(
        ok=lambda: True,
        init=lambda: None,
        create_node=lambda _name: _FakeNode(),
        spin_until_future_complete=lambda _node, _fut, timeout_sec=0.0: None,
    )
    monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
    monkeypatch.setitem(
        sys.modules,
        "r2_motion_msgs.srv",
        types.SimpleNamespace(
            GetSystemState=_DummySrv,
            SetAxisEnable=_DummySrv,
            SwitchMode=_DummySrv,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "rdiagnostic_msgs.srv",
        types.SimpleNamespace(ClearFaults=_DummySrv),
    )
    monkeypatch.setitem(
        sys.modules,
        "system_msgs.srv",
        types.SimpleNamespace(PowerCtrl=_DummySrv),
    )

    # 1) Normal fault unlock: state transitions 4 -> 4 -> 2 after ClearFaults
    state_queue[:] = [(4, 501), (4, 501), (2, 501)]
    assert unlock_r2_robot(timeout=0.2, poll_interval=0.005) is True
    names = [c[0] for c in calls]
    assert names == [
        "/robotic/get_system_state_cmd",
        "/power_ctrl",
        "/clear_faults",
        "/robotic/get_system_state_cmd",
        "/robotic/get_system_state_cmd",
        "/robotic/set_axis_enable_cmd",
    ]
    assert calls[1][1].cmd == 4
    assert calls[2][2] == pytest.approx(10.0)
    assert calls[5][1].slave_addrs == list(R2_BODY_SLAVE_ADDRS)
    assert calls[5][1].enable is True
    assert calls[5][2] == pytest.approx(25.0)
    assert len(destroyed) == 1

    # 2) Persistent FAULT (state stays 4) aborts before SetAxisEnable
    calls.clear()
    state_queue[:] = [(4, 401)]
    assert unlock_r2_robot(timeout=0.02, poll_interval=0.005) is False
    assert "/robotic/set_axis_enable_cmd" not in [c[0] for c in calls]

    # 3) Automatic recovery mode refuses active E-stop (401) immediately
    calls.clear()
    state_queue[:] = [(4, 401)]
    assert (
        unlock_r2_robot(timeout=0.05, poll_interval=0.005, allow_estop_clear=False)
        is False
    )
    assert [c[0] for c in calls] == ["/robotic/get_system_state_cmd"]


def test_r2_connection_clear_errors_polls_fault_state_and_rejects_persistent_fault(
    monkeypatch,
):
    """Verify R2Connection.clear_errors polls state != 4 and never falsely clears persistent FAULT."""
    from robots.r2.hardware.r2 import R2Connection

    conn = R2Connection(cameras=(), enable_base=False)
    conn._session = object()
    conn._services = {
        name: (object(), object)
        for name in (
            "/robotic/switch_mode_cmd",
            "/power_ctrl",
            "/clear_faults",
            "/robotic/get_system_state_cmd",
            "/robotic/set_axis_enable_cmd",
            "/robotic/release_stop",
        )
    }
    monkeypatch.setattr(conn, "_sync_cmd_to_actual", lambda state=None: None)
    monkeypatch.setattr(conn, "_configure_grippers", lambda: None)
    monkeypatch.setattr(conn, "_reset_head_led", lambda: None)
    monkeypatch.setattr(conn, "switch_controller", lambda mode: True)

    called: list[tuple[str, float]] = []
    states: list[int] = [4]

    def _fake_call(service_name, configure_request, timeout=5.0):
        called.append((service_name, float(timeout)))
        req = types.SimpleNamespace(CMD_ENABLE_DRV_PWR=4)
        configure_request(req)
        if service_name == "/robotic/get_system_state_cmd":
            st = states.pop(0) if len(states) > 1 else states[0]
            return types.SimpleNamespace(state=st, run_mode=0)
        return types.SimpleNamespace(success=True)

    monkeypatch.setattr(conn, "_call_service", _fake_call)

    # Persistent state=4 -> returns False and preserves _system_state_code == 4
    conn._last_error_code = 501
    conn._system_state_code = 4
    assert conn.clear_errors(fault_clear_timeout=0.02, poll_interval=0.005) is False
    assert conn._system_state_code == 4
    assert "/robotic/set_axis_enable_cmd" not in [c[0] for c in called]

    # Fault clears 4 -> 2 -> enables 21 axes with 25s timeout and marks healthy
    called.clear()
    states[:] = [4, 2]
    assert conn.clear_errors(fault_clear_timeout=0.1, poll_interval=0.005) is True
    assert conn._system_state_code == 2
    assert conn._last_error_code == 0
    timeout_by_srv = dict(called)
    assert timeout_by_srv["/power_ctrl"] == pytest.approx(5.0)
    assert timeout_by_srv["/clear_faults"] == pytest.approx(10.0)
    assert timeout_by_srv["/robotic/set_axis_enable_cmd"] == pytest.approx(25.0)
    assert timeout_by_srv["/robotic/release_stop"] == pytest.approx(2.5)


def test_cube_runtime_auto_recovery_and_holder_reclamp():
    """Verify R2CubeReal auto-recovers recoverable faults and re-asserts holder clamping."""

    class _RecoverableConn(_FakeConnection):
        def __init__(self):
            super().__init__()
            self.recover_triggers: list[str] = []
            self.holds: int = 0

        def move_body_smooth(self, **command):
            if self.fail:
                self.calls.append(dict(command))
                self.unhealthy = True
                return False
            return super().move_body_smooth(**command)

        def hold(self):
            self.holds += 1

        def recover(self, trigger="manual"):
            self.recover_triggers.append(trigger)
            self.unhealthy = False
            # Simulate _sync_cmd_to_actual resetting gripper target to measured opening
            self.gripper["left"] = self.cube_opening
            return self.diagnose()

    conn = _RecoverableConn()
    conn.cube_opening = 0.18
    cube, _ = _cube(conn)
    cube.grip_cube()

    # 1) Pre-primitive recoverable fault auto-clears and re-clamps left holder
    calls_before = len(conn.calls)
    conn.unhealthy = True
    cube.twist_top(-1)
    assert "cube_health_check" in conn.recover_triggers
    assert cube.active_hold_command("left") == pytest.approx(0.0)
    assert conn.calls[calls_before].get("left_gripper") == pytest.approx(0.0)

    # 2) Aborted move triggers hold + recover + holder reclamp and raises R2CubeFault cleanly
    before_facelets = cube.cube.to_facelet_string()
    conn.fail = True
    with pytest.raises(R2CubeFault, match="did not complete"):
        cube.twist_top(+1)
    assert conn.holds >= 1
    assert any(t.endswith("_move_fault") for t in conn.recover_triggers)
    assert cube.cube.to_facelet_string() == before_facelets


def test_deferred_interrupts_and_cli_unlock_flag(monkeypatch):
    """Verify deferred_interrupts masks SIGINT during teardown and CLI wires --unlock."""
    import importlib.util
    import signal

    import robots.r2.hardware.r2 as r2_mod
    from robots.r2.hardware.r2 import deferred_interrupts

    prev_handler = signal.getsignal(signal.SIGINT)
    with deferred_interrupts():
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    assert signal.getsignal(signal.SIGINT) == prev_handler

    spec = importlib.util.spec_from_file_location(
        "r2_cube_cli_unlock",
        str(Path(__file__).resolve().parents[4] / "robots" / "r2" / "cli.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    unlocked: list[Any] = []
    fake_conn = _FakeConnection()
    fake_conn.connect = lambda: None
    fake_conn.disconnect = lambda: None
    fake_conn.hold = lambda: None
    monkeypatch.setattr(
        r2_mod,
        "unlock_r2_robot",
        lambda **kw: (unlocked.append(kw), True)[1],
    )
    monkeypatch.setattr(r2_mod, "R2Connection", lambda **_kw: fake_conn)

    mod.main(["--unlock", "--stage", "check", "--pose-source", "encoder"])
    assert len(unlocked) == 1


def test_continuous_arc_streaming_and_grip_dedup():
    """Verify continuous JointStream arc tracking and ensure_holder_grip deduplication."""

    class _StreamableConn(_FakeConnection):
        def __init__(self):
            super().__init__()
            self.streamed: list[tuple[str, np.ndarray]] = []

        def move_left_arm_joint(self, q):
            q64 = np.asarray(q, dtype=np.float64).reshape(7)
            self.joints["left"] = q64.copy()
            self.streamed.append(("left", q64.copy()))

        def move_right_arm_joint(self, q):
            q64 = np.asarray(q, dtype=np.float64).reshape(7)
            self.joints["right"] = q64.copy()
            self.streamed.append(("right", q64.copy()))

    conn = _StreamableConn()
    cube, _ = _cube(conn, speed_scale=2.0, stream_arcs=True)

    # 1) ensure_holder_grip asserts once, skips redundant call, re-asserts on force=True
    calls_before = len(conn.calls)
    cube.ensure_holder_grip()
    assert len(conn.calls) == calls_before + 1
    cube.ensure_holder_grip()
    assert len(conn.calls) == calls_before + 1
    cube.ensure_holder_grip(force=True)
    assert len(conn.calls) == calls_before + 2

    # 2) _execute_joint_plan streams N-1 waypoints via move_right_arm_joint and checks final arrival
    plan = [np.full(7, -0.10 + 0.02 * i) for i in range(1, 11)]
    calls_before = len(conn.calls)
    cube._execute_joint_plan("right", plan)
    assert len(conn.streamed) == 9
    assert len(conn.calls) == calls_before + 1
    assert conn.calls[-1]["duration"] >= 0.36


def test_double_twist_inplace_and_no_retract_vision():
    """Verify U2/R2 execute in-place without mid-turn recenter or twist_retract vision."""
    stages: list[str] = []

    def provider(stage: str):
        stages.append(stage)
        return np.array([0.42, 0.0, 1.15]), np.eye(3)

    cube, _ = _cube()
    cube.pose_provider = provider
    cube.twist_top(2)
    assert "twist_retract" not in stages
    assert stages.count("twist_pregrasp") == 1
    assert stages.count("recenter") == 1
    assert cube.stats.top_twists_executed == 2

    expected = CubeState()
    expected.apply_moves(["U2"])
    assert cube.cube.to_facelet_string() == expected.to_facelet_string()

    stages.clear()
    cube.twist_side(-2)
    assert "twist_retract" not in stages
    assert stages.count("twist_pregrasp") == 1
    assert stages.count("recenter") == 1
    assert cube.stats.side_twists_executed == 2


def test_ik_early_exit_and_fast_close_camera_skip(monkeypatch):
    """Verify IK exits early on good current-joint seed and vision skips head_camera when wrist suffices."""
    from robots.r2.vision import (
        CameraObservation,
        CameraPoseEstimate,
        R2EnvFoundationPose,
        R2VisionConfig,
    )

    conn = _FakeConnection()
    cube = R2CubeReal(conn, R2CubeRealConfig(ik_restarts=64, settle_s=0.001))
    starts = cube.start_targets()
    q_start = cube._solve(
        "left", *starts["left"], _FAKE_JOINTS["left"], restarts=32, max_delta=math.inf
    )
    assert q_start is not None

    # Solving right next to q_start should early-exit on candidate #0 (1 call instead of 66!)
    seg_calls = [0]
    orig_seg = cube._solve_segments

    def _counting_seg(adapter, target, candidate):
        seg_calls[0] += 1
        return orig_seg(adapter, target, candidate)

    monkeypatch.setattr(cube, "_solve_segments", _counting_seg)
    pos_near, rot_near = starts["left"]
    q_near = cube._solve(
        "left", pos_near + np.array([0.005, 0.0, 0.0]), rot_near, q_start, restarts=64
    )
    assert q_near is not None
    assert seg_calls[0] == 1

    # Vision close-range wrist short-circuit test (no GPU/FoundationPose required)
    fake_v = R2EnvFoundationPose.__new__(R2EnvFoundationPose)
    fake_v.config = R2VisionConfig(fast_close_camera_skip=True)
    fake_v.roi_center_hint = np.array([0.42, 0.0, 1.15])
    fake_v._last_fused = None
    fake_v._last_observations = {}
    fake_v._prior_rot_world = np.eye(3)
    fake_v.history = []
    fake_v.hud_frames = []
    fake_v.record_hud = False

    dummy_obs = {
        c: CameraObservation(
            camera_name=c,
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            depth=np.zeros((4, 4), dtype=np.float32),
            K=np.eye(3),
            T_world_from_cam=np.eye(4),
            robot_depth=np.zeros((4, 4), dtype=np.float32),
            cube_mask=np.ones((4, 4), dtype=bool),
        )
        for c in ("head_camera", "left_wrist_camera", "right_wrist_camera")
    }
    fake_v.capture = lambda **_kw: dummy_obs
    evaluated: list[str] = []

    def _fake_est(obs, allow_track):
        evaluated.append(obs.camera_name)
        if obs.camera_name == "left_wrist_camera":
            return None
        px = 13500 if obs.camera_name == "right_wrist_camera" else 220
        return CameraPoseEstimate(
            camera_name=obs.camera_name,
            mode="track",
            mask_pixels=px,
            score=9.0,
            depth_residual_mm=1.8,
            range_m=0.24 if px > 1000 else 0.54,
            weight=11.0 if px > 1000 else 0.8,
            pos_world=np.array([0.419, 0.0, 1.149]),
            rot_world=np.eye(3),
            T_cam_from_obj=np.eye(4),
        )

    fake_v._estimate_single_camera = _fake_est

    # Operational stage ("twist_pregrasp") skips head_camera after strong wrist fit
    evaluated.clear()
    fused_op = fake_v.estimate_pose(stage="twist_pregrasp")
    assert "head_camera" not in evaluated
    assert fused_op.active_cameras == ["right_wrist_camera"]

    # Diagnostic stage ("vision_check") still runs all cameras including head_camera
    evaluated.clear()
    fused_diag = fake_v.estimate_pose(stage="vision_check", force_register=True)
    assert "head_camera" in evaluated
    assert "head_camera" in fused_diag.active_cameras
