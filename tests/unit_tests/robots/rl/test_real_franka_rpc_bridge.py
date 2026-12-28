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

"""End-to-end unit tests for the real single/dual Franka RPC bridge & F_T_EE kinematics."""

from __future__ import annotations

import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from robots.dual_franka.env_server import DualFrankaEnvFacade
from robots.rl.envs import real_franka_rpc
from robots.rl.envs.real_franka_common import (
    RobotiqGeometryConfig,
    infer_handeye_effector_frame,
    o_t_ee_to_flange_matrix,
    o_t_ee_to_tcp_pose,
    pose_xyzw_to_matrix,
    resolve_eye_on_hand_parent_matrix,
    resolve_parallel_jaw_orientation,
    tcp_to_o_t_ee_pose,
)
from robots.rl.envs.real_franka_rpc import resolve_rl_franka_config
from robots.rl.perception import CameraCapture
from robots.rl.real_robot.run_real_franka import (
    build_toolkit_from_config,
    parse_inline_tool_calls,
)
from robots.rl.real_robot.verify_real_franka_calib import verify_config
from robots.rl.sim2real import filter_robust_points
from rpent.utils.rpc.http_rpc import HttpRpcServer


class _FakeDualFrankaRpcServerBackend:
    """Simulates uav001's DualFrankaEnvWorker over real HTTP RPC (right_base world frame)."""

    def __init__(self, *, legacy_only: bool = False) -> None:
        self.legacy_only = legacy_only
        self.t_right_from_left = np.eye(4, dtype=np.float64)
        self.t_right_from_left[:3, 3] = [0.0, 0.575, 0.0]
        # Recorded uav001 reset O_T_EE poses in right_base:
        self.left_pose_rb = np.array(
            [0.550422, 0.586529, 0.219148, 0.412742, 0.910723, -0.014960, -0.001785],
            dtype=np.float64,
        )
        self.right_pose_rb = np.array(
            [0.569400, -0.048000, 0.225400, 0.909400, -0.415900, 0.001700, -0.002700],
            dtype=np.float64,
        )
        self.left_width_m = 0.084
        self.right_width_m = 0.084
        self.obs_calls = 0
        self.left_moves = 0
        self.right_moves = 0
        self.intrinsic = [
            [600.0, 0.0, 320.0],
            [0.0, 600.0, 240.0],
            [0.0, 0.0, 1.0],
        ]

    def get_env_meta(self) -> dict[str, Any]:
        return {
            "ok": True,
            "action_dim": 20,
            "per_arm_dim": 10,
            "action_scale": [1.0, 1.0, 1.0],
            "arms": ["left", "right"],
            "explicit_reset_only": True,
            "supports_set_gripper_width": not self.legacy_only,
            "supports_move_pose": not self.legacy_only,
        }

    def reset(self) -> dict[str, Any]:
        return {
            "ok": True,
            "robot_state": self.get_robot_state(),
            "states": np.zeros(20),
        }

    def get_robot_state(self) -> dict[str, Any]:
        left_local = self.left_pose_rb.copy()
        left_local[:3] -= self.t_right_from_left[:3, 3]
        return {
            "coordinate_frame": "right_base",
            "left_arm": {
                "tcp_pose": self.left_pose_rb.astype(np.float32),
                "tcp_pose_frame": "right_base",
                "raw_tcp_pose": left_local.astype(np.float32),
                "raw_tcp_pose_frame": "left_base",
                "gripper_position": self.left_width_m,
                "gripper_max_width": 0.085,
                "gripper_open": self.left_width_m >= 0.042,
                "tcp_force": np.zeros(3, dtype=np.float32),
                "tcp_torque": np.zeros(3, dtype=np.float32),
            },
            "right_arm": {
                "tcp_pose": self.right_pose_rb.astype(np.float32),
                "tcp_pose_frame": "right_base",
                "raw_tcp_pose": self.right_pose_rb.astype(np.float32),
                "raw_tcp_pose_frame": "right_base",
                "gripper_position": self.right_width_m,
                "gripper_max_width": 0.085,
                "gripper_open": self.right_width_m >= 0.042,
                "tcp_force": np.zeros(3, dtype=np.float32),
                "tcp_torque": np.zeros(3, dtype=np.float32),
            },
        }

    def get_observation(self) -> dict[str, Any]:
        self.obs_calls += 1
        rgb = np.full((480, 640, 3), 128, dtype=np.uint8)
        depth = np.full((480, 640), 0.75, dtype=np.float32)
        rw_depth = depth.copy()
        # Simulate RealSense D435i 0xFFFF sentinel already scaled to 65.535 m:
        rw_depth[0, 0] = 65.535
        return {
            "states": np.zeros(20, dtype=np.float32),
            "raw_camera_frames": {
                "base_0_rgb": rgb,
                "left_wrist_0_rgb": rgb.copy(),
                "right_wrist_0_rgb": rgb.copy(),
            },
            "raw_camera_depths": {
                "base_0_rgb": depth,
                "left_wrist_0_rgb": depth.copy(),
                "right_wrist_0_rgb": rw_depth,
            },
        }

    def get_camera_meta(self) -> dict[str, Any]:
        entry = {"intrinsic_K": self.intrinsic, "depth_scale": 0.001, "depth_unit": "m"}
        return {
            "base_0_rgb": dict(entry),
            "left_wrist_0_rgb": dict(entry),
            "right_wrist_0_rgb": dict(entry),
        }

    def move_delta(self, arm: str, delta_xyz: Any) -> dict[str, Any]:
        d = np.asarray(delta_xyz, dtype=np.float64)
        if arm == "left":
            self.left_pose_rb[:3] += d
            self.left_moves += 1
        else:
            self.right_pose_rb[:3] += d
            self.right_moves += 1
        return {"ok": True, "steps_used": 1, "states": np.zeros(20, dtype=np.float32)}

    def rotate_delta(self, arm: str, delta_rpy: Any) -> dict[str, Any]:
        dr = Rotation.from_euler("xyz", np.asarray(delta_rpy, dtype=np.float64))
        pose = self.left_pose_rb if arm == "left" else self.right_pose_rb
        pose[3:7] = (dr * Rotation.from_quat(pose[3:7])).as_quat()
        if arm == "left":
            self.left_moves += 1
        else:
            self.right_moves += 1
        return {"ok": True, "steps_used": 1, "states": np.zeros(20, dtype=np.float32)}

    def set_gripper(self, arm: str, *, open: bool) -> dict[str, Any]:
        w = 0.085 if open else 0.0
        if arm == "left":
            self.left_width_m = w
        else:
            self.right_width_m = w
        return {
            "ok": True,
            "robot_state": self.get_robot_state(),
            "states": np.zeros(20, dtype=np.float32),
        }

    def chunk_step(
        self, actions: Any, *, return_all_frames: bool = False
    ) -> dict[str, Any]:
        del actions, return_all_frames
        return {"observation": {"states": np.zeros(20, dtype=np.float32)}}

    def recover_joint_posture(
        self, *, reason: str = "", return_to_start: bool = True
    ) -> dict[str, Any]:
        return {"ok": True, "reason": reason, "return_to_start": return_to_start}


def _write_handeye_yaml(path: Path, mat: np.ndarray, effector_frame: str) -> None:
    q = Rotation.from_matrix(mat[:3, :3]).as_quat()
    payload = {
        "parameters": {
            "eye_on_hand": "ee" in effector_frame.lower()
            or "link8" in effector_frame.lower(),
            "robot_base_frame": "right_base",
            "robot_effector_frame": effector_frame,
        },
        "transformation": {
            "x": float(mat[0, 3]),
            "y": float(mat[1, 3]),
            "z": float(mat[2, 3]),
            "qx": float(q[0]),
            "qy": float(q[1]),
            "qz": float(q[2]),
            "qw": float(q[3]),
        },
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")


def test_uav001_f_t_ee_and_eye_on_hand_kinematics():
    cfg = RobotiqGeometryConfig.from_mapping(
        {
            "f_t_ee_preset": "franka_default",
            "closing_axis_in_flange": [1.0, 0.0, 0.0],
            "approach_axis_in_flange": [0.0, 0.0, 1.0],
            "pad_offset_open_m": [0.0, 0.0, 0.145],
            "pad_offset_closed_m": [0.0, 0.0, 0.165],
        }
    )
    # Recorded step=1 left arm O_T_EE from uav001:
    o_t_ee = pose_xyzw_to_matrix(
        [0.550422, 0.011529, 0.219148, 0.412742, 0.910723, -0.014960, -0.001785]
    )
    flange = o_t_ee_to_flange_matrix(o_t_ee, cfg)
    # Flange Z must be ~10.34 cm ABOVE O_T_EE (0.21915 + 0.10335 = 0.3225 m):
    assert flange[2, 3] == pytest.approx(0.3225, abs=5e-4)

    tcp_xyz, tool_rot = o_t_ee_to_tcp_pose(o_t_ee, 1.0, cfg)
    # Pad TCP when open (0.145 m below flange) is ~4.16 cm BELOW O_T_EE (~0.1775 m):
    assert tcp_xyz[2] == pytest.approx(0.1775, abs=1e-3)
    # Jaw closing axis (+X of tool_rot) aligns with +Y_world ([0, +1, 0]) in base_s01.png!
    assert tool_rot[1, 0] > 0.99

    # Exact invertibility back to O_T_EE
    recovered_o_t_ee = tcp_to_o_t_ee_pose(tcp_xyz, tool_rot, 1.0, cfg)
    np.testing.assert_allclose(recovered_o_t_ee, o_t_ee, atol=1e-7)

    # Eye-on-hand parent selection
    assert (
        infer_handeye_effector_frame(
            {"parameters": {"robot_effector_frame": "left_ee_O_T_EE"}}
        )
        == "o_t_ee"
    )
    assert (
        infer_handeye_effector_frame(
            {"parameters": {"robot_effector_frame": "panda_link8"}}
        )
        == "flange"
    )
    np.testing.assert_allclose(
        resolve_eye_on_hand_parent_matrix(o_t_ee, 1.0, cfg, "o_t_ee"),
        o_t_ee,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        resolve_eye_on_hand_parent_matrix(o_t_ee, 1.0, cfg, "flange"),
        flange,
        atol=1e-7,
    )


def test_dual_and_single_arm_on_dual_rpc_bridge_over_http(tmp_path: Path):
    # Top camera sits at [0.50, 0.2875, 0.69] in right_base looking straight down (-Z):
    # Optical +Z = [0, 0, -1], +X = [0, -1, 0], +Y = [-1, 0, 0].
    # At depth=0.75 m on principal point (row=240, col=320), world point in right_base is
    # [0.50, 0.2875, 0.69 - 0.75 = -0.06] (right at the midpoint X=0.50, Y=0.2875, Z=-0.06!).
    t_base_cam = np.eye(4, dtype=np.float64)
    t_base_cam[:3, :3] = np.array(
        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    )
    t_base_cam[:3, 3] = [0.50, 0.2875, 0.69]

    t_wrist = np.eye(4, dtype=np.float64)
    t_wrist[:3, 3] = [0.05, 0.0, -0.08]

    base_yaml = tmp_path / "top_to_right.yaml"
    lw_yaml = tmp_path / "lw_eoh.yaml"
    rw_yaml = tmp_path / "rw_eoh.yaml"
    _write_handeye_yaml(base_yaml, t_base_cam, "right_ee_O_T_EE")
    _write_handeye_yaml(lw_yaml, t_wrist, "left_ee_O_T_EE")
    _write_handeye_yaml(rw_yaml, t_wrist, "right_ee_O_T_EE")

    rig_yaml = tmp_path / "rig.yaml"
    rig_yaml.write_text(
        yaml.safe_dump(
            {
                "robot": {
                    "single_node": True,
                    "realtime_config": "ignore",
                    "arms": {
                        "left": {"ip": "172.16.0.2", "gripper": {"type": "robotiq"}},
                        "right": {"ip": "172.16.0.3", "gripper": {"type": "robotiq"}},
                    },
                },
                "cameras": {
                    "main": "left_wrist_0_rgb",
                    "observation_depth": True,
                    "observation": {
                        "base": [{"serial": "111", "type": "realsense"}],
                        "left_wrist": [{"serial": "222", "type": "realsense"}],
                        "right_wrist": [{"serial": "333", "type": "realsense"}],
                    },
                },
                "perception": {
                    "calibration": {
                        "base_camera": str(base_yaml),
                        "left_wrist_camera": str(lw_yaml),
                        "right_wrist_camera": str(rw_yaml),
                    },
                    "projection_views": {
                        "base": {
                            "raw_key": "base_0_rgb",
                            "calibration_key": "base_camera",
                        },
                        "left_wrist": {
                            "raw_key": "left_wrist_0_rgb",
                            "calibration_key": "left_wrist_camera",
                        },
                        "right_wrist": {
                            "raw_key": "right_wrist_0_rgb",
                            "calibration_key": "right_wrist_camera",
                        },
                    },
                    "base_frames": {
                        "T_right_base_left_base": {
                            "matrix": [
                                [1.0, 0.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0, 0.575],
                                [0.0, 0.0, 1.0, 0.0],
                                [0.0, 0.0, 0.0, 1.0],
                            ]
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    backend = _FakeDualFrankaRpcServerBackend(legacy_only=True)
    facade = DualFrankaEnvFacade(backend)
    server = HttpRpcServer(("127.0.0.1", 0), facade._dispatch)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    endpoint = f"http://{host}:{port}"

    try:
        raw_rig = yaml.safe_load(rig_yaml.read_text(encoding="utf-8"))
        # 1) Live calibration check in dual-arm midpoint frame
        rep = verify_config(
            raw_rig,
            config_path=rig_yaml,
            mode_override="dual",
            env_endpoint_override=endpoint,
            live_check=True,
        )
        assert rep["ok"] is True

        # 2) Dual-arm RLToolkit over RPC: verify midpoint coordinates (NO double T_right_from_left!)
        dual_cfg = resolve_rl_franka_config(
            raw_rig,
            config_path=rig_yaml,
            mode_override="dual",
            env_endpoint_override=endpoint,
        )
        obs_before = backend.obs_calls
        tk_dual = build_toolkit_from_config(
            dual_cfg, task="pick cube", dry_run=False, confirm_override=False
        )
        init_dual = tk_dual.initial_observation()
        # Warmup + initial_observation across all 3 cameras must batch into <=2 get_observation() calls!
        assert 1 <= backend.obs_calls - obs_before <= 2

        st_dual = init_dual.data["state"]
        # Left arm (Y_rb ≈ +58.65 cm) in midpoint frame (origin Y_rb = +28.75 cm) MUST be ~ +29.9 cm (NOT +87.4 cm!)
        assert 28.0 < st_dual["left"]["pose"]["xyz"][1] < 32.0
        # Right arm (Y_rb = -4.80 cm) in midpoint frame MUST be ~ -33.55 cm
        assert -35.5 < st_dual["right"]["pose"]["xyz"][1] < -31.5
        # Gripper 0.084m / 0.085m MUST normalize to opening ~0.988, jaw_mm ~84.0 (NOT 0.084!)
        assert st_dual["left"]["opening"] > 0.95
        assert st_dual["left"]["jaw_mm"] == pytest.approx(84.0, abs=0.5)

        # Principal point of overview camera projects to [50.0, 0.0, -6.0] cm in midpoint General Frame!
        bp_dual = tk_dual.execute_tool(
            "back_project", {"camera": "overview", "step": 0, "pixel": [192, 256]}
        )
        np.testing.assert_allclose(
            bp_dual.data["world_xyz"], [50.0, 0.0, -6.0], atol=0.3
        )

        # Move left arm to [50.0, 10.0, 15.0] cm in midpoint frame -> Y_rb should become 28.75 + 10.0 = 38.75 cm!
        obs_before_move = backend.obs_calls
        mv_res = tk_dual.execute_tool(
            "execute_actions",
            {
                "actions": [
                    {"action": "move_to", "arm": "left", "xyz": [50.0, 10.0, 15.0]},
                    {"action": "set_gripper", "arm": "left", "opening": 0.0},
                ],
                "observe": "all",
            },
        )
        assert mv_res.data["results"][0]["status"] == "reached"
        # Post-batch observe="all" across all 3 cameras must fetch fresh frames in exactly 1 batched RPC call!
        assert backend.obs_calls - obs_before_move == 1
        assert backend.left_pose_rb[1] == pytest.approx(0.3875, abs=0.01)
        assert backend.right_moves == 0  # Right arm untouched!
        tk_dual.close()

        # 3) Single-arm mode on the SAME dual-arm RPC server with active_arm="left"!
        single_left_cfg = resolve_rl_franka_config(
            raw_rig,
            config_path=rig_yaml,
            mode_override="single",
            active_arm_override="left",
            env_endpoint_override=endpoint,
        )
        tk_left = build_toolkit_from_config(
            single_left_cfg,
            task="single left test",
            dry_run=False,
            confirm_override=False,
        )
        _ = tk_left.initial_observation()
        # In left_base General Frame (origin at Y_rb = +57.5 cm), the table point at Y_rb = +28.75 cm
        # MUST project to Y_left = 28.75 - 57.5 = -28.75 cm!
        bp_left = tk_left.execute_tool(
            "back_project", {"camera": "third_person", "step": 0, "pixel": [192, 256]}
        )
        np.testing.assert_allclose(
            bp_left.data["world_xyz"], [50.0, -28.75, -6.0], atol=0.3
        )
        # Moving single-arm left to [50.0, -15.0, 12.0] cm in left_base -> Y_rb = 57.5 - 15.0 = 42.5 cm,
        # still zero right-arm motion!
        mv_left = tk_left.execute_tool(
            "execute_actions",
            {"actions": [{"action": "move_to", "xyz": [50.0, -15.0, 12.0]}]},
        )
        assert mv_left.data["results"][0]["status"] == "reached"
        assert backend.left_pose_rb[1] == pytest.approx(0.425, abs=0.01)
        assert backend.right_moves == 0
        tk_left.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_parse_inline_qwen35_and_json_tool_calls():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_actions",
                "parameters": {
                    "type": "object",
                    "properties": {"actions": {"type": "array"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "segment",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "camera": {"type": "string"},
                        "step": {"type": "integer"},
                        "prompt": {"type": "string"},
                    },
                },
            },
        },
    ]

    xml_reply = (
        "<tool_call>\n"
        "<function=segment>\n"
        "<parameter=camera>\noverview\n</parameter>\n"
        "<parameter=step>\n0\n</parameter>\n"
        "<parameter=prompt>\norange cube\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    rem, calls, err = parse_inline_tool_calls(xml_reply, tools=tools)
    assert err is None
    assert rem == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "segment"
    assert '"step": 0' in calls[0]["function"]["arguments"]
    assert '"prompt": "orange cube"' in calls[0]["function"]["arguments"]

    # Unclosed tag must report syntax error
    _, bad_calls, bad_err = parse_inline_tool_calls(
        "<tool_call><function=segment>", tools=tools
    )
    assert bad_calls == []
    assert bad_err == "unclosed_tool_call"


@pytest.mark.parametrize("mode", ["single", "dual"])
def test_sloped_surface_uses_full_extent_for_masks_and_boxes(mode):
    # The high end is far from the middle. The last column contains depth outliers.
    row, col = np.indices((21, 41))
    world = np.stack(
        [0.35 + 0.005 * col, 0.15 + 0.005 * row, 0.10 + 0.002 * col], axis=-1
    )
    world[:, -1] = [2.0, 2.0, 2.0]
    rgb = np.zeros((*row.shape, 3), dtype=np.uint8)
    detection = SimpleNamespace(found=True, mask=np.ones(row.shape, bool), box=None)
    sam = SimpleNamespace(segment=lambda *a, **kw: detection)
    cfg = {
        "mode": mode,
        "t_right_from_left": {"xyz": [0, 0.6, 0], "quat_xyzw": [0, 0, 0, 1]},
    }
    with closing(
        build_toolkit_from_config(cfg, task="offline", dry_run=True, sam3_client=sam)
    ) as tk:
        camera = "overview" if mode == "dual" else "third_person"
        tk._primitives.latest_snapshot.cameras[camera] = CameraCapture(rgb, rgb, world)
        seg = tk.execute_tool("segment", {"camera": camera, "prompt": "ramp"})
        mask = tk.execute_tool("back_project", {"mask_id": seg.data["mask_id"]})
        box = tk.execute_tool(
            "back_project", {"camera": camera, "step": 0, "box": [0, 0, 21, 41]}
        )

        # Mask lookups reuse columns 1..39. Boxes and explicit height bands
        # still query the raw region, where MAD retains columns 0..39.
        band = tk.execute_tool(
            "back_project", {"mask_id": seg.data["mask_id"], "z_range_cm": [0, 20]}
        )
        assert mask.data["world_xyz"] == seg.data["world_xyz"]
        batched = tk.execute_readonly_batch(
            [("back_project", {"mask_id": seg.data["mask_id"]})]
        )
        assert batched[0].data["world_xyz"] == seg.data["world_xyz"]
        y_cm = -10 if mode == "dual" else 20
        np.testing.assert_allclose(seg.data["world_xyz"], [45, y_cm, 14], atol=0.01)
        assert seg.data["top_z_cm"] > 17
        for result in (band, box):
            np.testing.assert_allclose(
                result.data["world_xyz"], [44.75, y_cm, 13.9], atol=0.01
            )


@pytest.mark.parametrize("sign", [-1, 1])
def test_separated_background_on_either_side_of_a_slope(sign):
    # Five of 46 columns are background (10.87%). One pixel of erosion
    # changes the fraction to 4/44 (9.09%). Both straddle the old P10 cutoff.
    row, col = np.indices((32, 46))
    world = np.stack(
        [0.30 + sign * 0.001 * col, 0.10 + 0.001 * row, 0.05 + 0.001 * col], axis=-1
    )
    world[:, 41:, 0] += sign * 0.15
    rgb = np.zeros((*row.shape, 3), np.uint8)
    detection = SimpleNamespace(found=True, mask=np.ones(row.shape, bool), box=None)
    sam = SimpleNamespace(segment=lambda *a, **kw: detection)
    with closing(
        build_toolkit_from_config(
            {"mode": "single"}, task="offline", dry_run=True, sam3_client=sam
        )
    ) as tk:
        tk._primitives.latest_snapshot.cameras["third_person"] = CameraCapture(
            rgb, rgb, world
        )
        seg = tk.execute_tool("segment", {"prompt": "sloped surface"})
        mask = tk.execute_tool("back_project", {"mask_id": seg.data["mask_id"]})
        box = tk.execute_tool("back_project", {"step": 0, "box": [0, 0, 32, 46]})
        assert mask.data["world_xyz"] == seg.data["world_xyz"]
        for result in (seg, box):
            np.testing.assert_allclose(
                result.data["world_xyz"][:2], [30 + sign * 2, 11.55], atol=0.06
            )


@pytest.mark.parametrize("mode", ["single", "dual"])
def test_oblique_cube_uses_full_extent_and_flat_plate_keeps_median(mode):
    # Simulate a 5cm orange cube [X in 0.44..0.49, Y in 0.05..0.10, Z in -0.06..-0.01]
    # viewed obliquely from X < 0 so 1600 points lie on the front X=0.441 vertical wall
    # and 1400 points lie across the top Z=-0.011 horizontal face.
    rng = np.random.default_rng(42)
    front_wall = np.column_stack(
        [
            rng.normal(0.441, 0.0015, 1600),
            rng.uniform(0.050, 0.100, 1600),
            rng.uniform(-0.058, -0.012, 1600),
        ]
    )
    top_face = np.column_stack(
        [
            rng.uniform(0.440, 0.490, 1400),
            rng.uniform(0.050, 0.100, 1400),
            rng.normal(-0.011, 0.0015, 1400),
        ]
    )
    cube_pts = np.vstack([front_wall, top_face])
    cube_median = np.median(filter_robust_points(cube_pts), axis=0)
    assert cube_median[0] < 0.446
    assert -0.040 < cube_median[2] < -0.015

    # Flat white plate (1cm tall on -0.06m table) must keep median unchanged
    plate_pts = np.column_stack(
        [
            rng.uniform(0.41, 0.55, 800),
            rng.uniform(-0.20, -0.06, 800),
            rng.uniform(-0.059, -0.050, 800),
        ]
    )
    cfg = {
        "mode": mode,
        "table_height_above_base_m": -0.060,
        "table_height_in_right_base_m": -0.060,
        "t_right_from_left": {"xyz": [0, 0.6, 0.04], "quat_xyzw": [0, 0, 0, 1]},
    }
    cube_xy = np.percentile(cube_pts[:, :2], [5, 95], axis=0).mean(axis=0)
    assert abs(cube_xy[0] - 0.465) < 0.005
    with closing(build_toolkit_from_config(cfg, task="offline", dry_run=True)) as tk:
        cameras = tk._primitives.latest_snapshot.cameras
        camera = "overview" if mode == "dual" else "third_person"
        for points, expected in (
            (cube_pts, np.r_[cube_xy, cube_median[2]]),
            (plate_pts, np.median(plate_pts, axis=0)),
        ):
            world = points.reshape(-1, 40, 3)
            cameras[camera] = CameraCapture(None, None, world)
            result = tk.execute_tool(
                "back_project",
                {"camera": camera, "step": 0, "box": [0, 0, *world.shape[:2]]},
            )
            if mode == "dual":
                expected = expected - [0, 0.30, 0.02]
            np.testing.assert_allclose(
                result.data["world_xyz"], expected * 100, atol=0.01
            )


def test_soft_impedance_pitch_hold(tmp_path: Path):
    class _SoftImpedanceBackend(_FakeDualFrankaRpcServerBackend):
        def __init__(self) -> None:
            super().__init__(legacy_only=False)
            self.commanded_right_quats: list[np.ndarray] = []

        def move_pose(
            self,
            arm: str,
            target_pose_xyzw: Any,
            *,
            pos_tolerance_m: float | None = None,
            rot_tolerance_rad: float | None = None,
            timeout_s: float | None = None,
        ) -> dict[str, Any]:
            del pos_tolerance_m, rot_tolerance_rad, timeout_s
            tgt = np.asarray(target_pose_xyzw, dtype=np.float64).reshape(7)
            if arm == "right":
                self.commanded_right_quats.append(tgt[3:7].copy())
                self.right_moves += 1
                # Simulate FR3 K_r=40 Nm/rad steady-state +0.075 rad (4.3 deg) pitch sag & 5mm pos lag:
                sag = Rotation.from_euler("xyz", [0.0, 0.075, 0.0])
                actual_rot = sag * Rotation.from_quat(tgt[3:7])
                self.right_pose_rb[:3] = tgt[:3] + np.array([-0.005, 0.0, 0.0])
                self.right_pose_rb[3:7] = actual_rot.as_quat()
            return {
                "ok": True,
                "steps_used": 1,
                "robot_state": self.get_robot_state(),
            }

    t_base_cam = np.eye(4, dtype=np.float64)
    t_wrist = np.eye(4, dtype=np.float64)
    base_yaml = tmp_path / "b.yaml"
    lw_yaml = tmp_path / "lw.yaml"
    rw_yaml = tmp_path / "rw.yaml"
    _write_handeye_yaml(base_yaml, t_base_cam, "right_ee_O_T_EE")
    _write_handeye_yaml(lw_yaml, t_wrist, "left_ee_O_T_EE")
    _write_handeye_yaml(rw_yaml, t_wrist, "right_ee_O_T_EE")
    rig_yaml = tmp_path / "rig_soft.yaml"
    rig_yaml.write_text(
        yaml.safe_dump(
            {
                "robot": {
                    "single_node": True,
                    "arms": {
                        "left": {"ip": "172.16.0.2", "gripper": {"type": "robotiq"}},
                        "right": {"ip": "172.16.0.3", "gripper": {"type": "robotiq"}},
                    },
                },
                "cameras": {
                    "main": "right_wrist_0_rgb",
                    "observation": {
                        "base": [{"serial": "111"}],
                        "left_wrist": [{"serial": "222"}],
                        "right_wrist": [{"serial": "333"}],
                    },
                },
                "perception": {
                    "calibration": {
                        "base_camera": str(base_yaml),
                        "left_wrist_camera": str(lw_yaml),
                        "right_wrist_camera": str(rw_yaml),
                    },
                    "projection_views": {
                        "base": {
                            "raw_key": "base_0_rgb",
                            "calibration_key": "base_camera",
                        },
                        "left_wrist": {
                            "raw_key": "left_wrist_0_rgb",
                            "calibration_key": "left_wrist_camera",
                        },
                        "right_wrist": {
                            "raw_key": "right_wrist_0_rgb",
                            "calibration_key": "right_wrist_camera",
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    soft_backend = _SoftImpedanceBackend()
    facade = DualFrankaEnvFacade(soft_backend)
    server = HttpRpcServer(("127.0.0.1", 0), facade._dispatch)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        cfg = resolve_rl_franka_config(
            yaml.safe_load(rig_yaml.read_text(encoding="utf-8")),
            config_path=rig_yaml,
            mode_override="single",
            active_arm_override="right",
            env_endpoint_override=f"http://{host}:{port}",
        )
        tk = build_toolkit_from_config(
            cfg, task="soft impedance test", dry_run=False, confirm_override=False
        )
        _ = tk.initial_observation()
        # Batch with hover (explicit rpy) -> descend (omitted rpy!):
        # Must NOT stall for 16 steps on 0.075 rad sag, AND descend must send the SAME
        # commanded orientation quaternion instead of ratcheting +0.075 -> +0.150 rad!
        res = tk.execute_tool(
            "execute_actions",
            {
                "actions": [
                    {
                        "action": "move_to",
                        "xyz": [46.5, 7.5, 15.0],
                        "orientation_rpy": [3.1416, 0.0, 0.0],
                    },
                    {"action": "move_to", "xyz": [46.5, 7.5, -1.5]},
                ]
            },
        )
        assert res.data["executed_count"] == 2
        assert res.data["results"][0]["status"] == "reached"
        assert res.data["results"][1]["status"] == "reached"
        assert soft_backend.right_moves == 2  # Exactly 1 RPC move_pose per waypoint!
        q0, q1 = soft_backend.commanded_right_quats
        assert abs(float(np.dot(q0, q1))) > 0.999999  # Zero pitch droop accumulation!
        tk.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_resolve_parallel_jaw_orientation_avoids_fr3_q7_hard_stop() -> None:
    # Exact physical right-FR3 home pose: yaw=-94.2 deg with q7=+1.557 rad (+89.2 deg).
    # Commanding yaw=+90 deg directly would twist q7 to ~+4.63 rad past FR3 +-2.8973 limit.
    # Parallel-jaw 180-deg symmetry around +Z_tool MUST fold to yaw=-90 deg (q7 ~ +1.48 rad).
    current_rot = Rotation.from_euler(
        "xyz", [np.pi, 0.0, np.deg2rad(-94.2)]
    ).as_matrix()
    target_rot = Rotation.from_euler("xyz", [np.pi, 0.0, np.pi / 2.0]).as_matrix()

    resolved = resolve_parallel_jaw_orientation(current_rot, target_rot, q7_rad=1.557)
    rot_err_rad = float(
        np.linalg.norm(Rotation.from_matrix(current_rot.T @ resolved).as_rotvec())
    )
    assert rot_err_rad < np.deg2rad(10.0)
    # Approach axis (+Z_tool) unchanged; jaw closing axis (+X_tool) flipped 180 deg.
    np.testing.assert_allclose(resolved[:, 2], target_rot[:, 2], atol=1e-6)
    np.testing.assert_allclose(resolved[:, 0], -target_rot[:, 0], atol=1e-6)

    # Without q7 feedback, shortest rotational path also selects the 4.2-deg fold.
    resolved_no_q7 = resolve_parallel_jaw_orientation(
        current_rot, target_rot, q7_rad=None
    )
    np.testing.assert_allclose(resolved_no_q7, resolved, atol=1e-6)

    # Near negative q7 limit (-2.4 rad): commanding a -1.0 rad twist would hit -3.4 rad,
    # so solver MUST fold +180 deg to stay inside [-2.8973, +2.8973].
    cur_neg = Rotation.from_euler("xyz", [np.pi, 0.0, 0.0]).as_matrix()
    # +yaw_world decreases q7 (rv_tool[2] < 0 when +Z_tool points down).
    tgt_neg = Rotation.from_euler("xyz", [np.pi, 0.0, 1.0]).as_matrix()
    resolved_neg = resolve_parallel_jaw_orientation(cur_neg, tgt_neg, q7_rad=-2.4)
    delta_rv = Rotation.from_matrix(cur_neg.T @ resolved_neg).as_rotvec()
    pred_q7 = -2.4 + float(delta_rv[2])
    assert abs(pred_q7) < 2.75


@pytest.mark.parametrize("mode", ["single", "dual"])
@pytest.mark.parametrize(
    ("position", "rotation", "reached"),
    [(0.007, 0.08, True), (0.008, 0.08, False), (0.007, 0.09, False)],
)
def test_waypoint_uses_episode_tolerances(
    mode, position, rotation, reached, monkeypatch
):
    cfg = {
        "mode": mode,
        "hardware": {"controller": "waypoint"},
        "safety": {"position_tolerance_m": 0.007, "rotation_tolerance_rad": 0.08},
        "t_right_from_left": {"xyz": [0, 0.575, 0], "quat_xyzw": [0, 0, 0, 1]},
    }
    toolkit = build_toolkit_from_config(cfg, task="move", dry_run=True)
    primitives = toolkit._primitives

    def move(request, *, arm=None):
        return {
            "ok": True,
            "target_reached": not reached,
            "final_error_m": position,
            "final_error_rad": rotation,
        }

    monkeypatch.setattr(primitives.env, "move_native_pose", move)
    try:
        kwargs = {"arm": "left"} if mode == "dual" else {}
        result = primitives.move_to(xyz=[0.4, 0.1, 0.2], **kwargs)
        assert result.data["status"] == ("reached" if reached else "partial")
        if not reached:
            assert result.data["reason"] == "tracking_error"
    finally:
        toolkit.close()


@pytest.mark.parametrize("ready", [True, False])
def test_local_franka_daemon_lifecycle(monkeypatch, tmp_path, ready):
    backend = _FakeDualFrankaRpcServerBackend()
    if not ready:
        monkeypatch.setattr(backend, "get_env_meta", lambda: {"ok": False})
    facade = DualFrankaEnvFacade(backend)
    server = HttpRpcServer(("127.0.0.1", 0), facade._dispatch)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    started, stopped = [], []
    monkeypatch.setattr(
        real_franka_rpc, "pick_free_port", lambda: server.server_address[1]
    )
    monkeypatch.setattr(
        real_franka_rpc.ProcessDaemon, "start", lambda self: started.append(self)
    )
    monkeypatch.setattr(
        real_franka_rpc.ProcessDaemon, "stop", lambda self: stopped.append(self)
    )
    cfg = {
        "mode": "dual",
        "hardware": {
            "robot_config": str(tmp_path / "rig.yaml"),
            "startup_timeout_s": 2,
        },
    }
    try:
        if ready:
            env = real_franka_rpc.build_rpc_franka_backend(cfg, task="move")
            assert not stopped
            env.close()
            env.close()
        else:
            with pytest.raises(RuntimeError, match="Expected ready Franka hardware"):
                real_franka_rpc.build_rpc_franka_backend(cfg, task="move")
        assert len(started) == 1
        assert "--parent-watch" in started[0].cmd
        assert stopped == started
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_local_franka_exited_before_ready(monkeypatch, tmp_path):
    stopped = []
    monkeypatch.setattr(real_franka_rpc.ProcessDaemon, "start", lambda self: None)
    monkeypatch.setattr(real_franka_rpc.ProcessDaemon, "poll", lambda self: 17)
    monkeypatch.setattr(
        real_franka_rpc.ProcessDaemon, "stop", lambda self: stopped.append(self.name)
    )
    cfg = {"hardware": {"robot_config": str(tmp_path / "rig.yaml")}}
    with pytest.raises(RuntimeError, match="exited with code 17"):
        real_franka_rpc.build_rpc_franka_backend(cfg, task="move")
    assert stopped == ["robots.franka.env_server"]
