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

"""Offline CPU unit tests for ``components.tools.lento.sim_bridge``."""

from __future__ import annotations

import io
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from components.tools.lento import state_format as sf
from components.tools.lento.sim_bridge.client import (
    SimBridgeClient,
    pack_obj,
    recv_msg,
    send_msg,
    unpack_obj,
)
from components.tools.lento.sim_bridge.toolkit import (
    LentoBridgeToolkit,
    _lento_gripper_to_opening,
    _lento_quat_to_ours,
    _ours_rotmat_to_lento,
    build_lento_system_prompt,
)
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.utils.logging import init_output_dir


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (32, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeMolmo:
    def __init__(
        self, found: bool = True, xy: tuple[float, float] = (10.0, 8.0)
    ) -> None:
        self._found = found
        self._xy = xy

    def ground_surface(self, rgb: np.ndarray, query: str) -> Any:
        del rgb, query
        return SimpleNamespace(
            found=self._found, point_xy=self._xy if self._found else None
        )


class _FakeBridge:
    """In-memory simulator bridge double recording calls across benchmark modes."""

    def __init__(
        self,
        *,
        env: str,
        dual_arm: bool = False,
        has_depth: bool = True,
        has_gripper: bool = True,
        has_orientation: bool = True,
        cameras: list[str] | None = None,
        reference_png: bytes | None = None,
    ) -> None:
        self.env = env
        self.dual_arm = dual_arm
        self.has_depth = has_depth
        self.has_gripper = has_gripper
        self.has_orientation = has_orientation
        self.cameras = cameras or (
            ["overhead", "side"] if env == "robopaint" else ["head", "wrist"]
        )
        self.reference_png = reference_png
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.next_motion_status = "reached"
        self.next_motion_reason = "reached"
        self.native_task_success = False
        self.step = 0
        self.step_limit = 96 if env == "robopaint" else 25000

        # Top-down external frame where R_ours @ R_OURS_TO_LENTO == diag(1, -1, -1) -> quat [0, 1, 0, 0]
        r_lento_topdown = Rotation.from_quat([0.0, 1.0, 0.0, 0.0]).as_matrix()
        r_ours_topdown = (
            r_lento_topdown
            @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            if has_gripper
            else r_lento_topdown
        )
        q_ours = Rotation.from_matrix(r_ours_topdown).as_quat().tolist()
        rpy_ours = Rotation.from_matrix(r_ours_topdown).as_euler("xyz").tolist()

        def _arm_entry(x: float, y: float) -> dict[str, Any]:
            return {
                "xyz": [x, y, 0.25],
                "rpy": rpy_ours,
                "quat_xyzw": q_ours,
                "rot_mat": r_ours_topdown.tolist(),
                "opening": 1.0 if has_gripper else 0.0,
                "finger_gap_m": 0.08 if has_gripper else 0.0,
            }

        self.arms_state = (
            {"left": _arm_entry(0.2, 0.2), "right": _arm_entry(0.2, -0.2)}
            if dual_arm
            else {"single": _arm_entry(0.3, 0.0)}
        )

    def opened_payload(
        self, instruction: str = "Pick up the red block."
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "facts": {
                "env": self.env,
                "task_name": "demo_task",
                "instruction": instruction,
                "cameras": list(self.cameras),
                "arms": ["left", "right"] if self.dual_arm else ["single"],
                "has_depth": self.has_depth,
                "has_gripper": self.has_gripper,
                "has_orientation": self.has_orientation,
                "step_limit": self.step_limit,
                "coordinates": {"frame": "arm_base"},
                "table_height_m": 0.0,
                "reference_png": self.reference_png,
            },
            "state": self._state(),
            "obs": self._obs(),
            "status": self._status(),
        }

    def _state(self) -> dict[str, Any]:
        return {
            "arms": self.arms_state,
            "raw": {},
            "env_steps": self.step,
            "step_limit": self.step_limit,
        }

    def _status(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "step_limit": self.step_limit,
            "ended": self.step >= self.step_limit,
            "success": self.native_task_success,
            "progress": None,
            "score": 0.42
            if self.env == "robopaint" and self.step >= self.step_limit
            else None,
            "infrastructure_error": None,
        }

    def _obs(self) -> dict[str, Any]:
        images = {}
        depths = {}
        ks = {}
        c2ws = {}
        wxyz = {}
        for idx, cam in enumerate(self.cameras):
            rgb = np.full((24, 32, 3), 40 + idx * 50, dtype=np.uint8)
            images[cam] = rgb
            if self.has_depth:
                depths[cam] = np.full((24, 32), 0.6, dtype=np.float32)
                ks[cam] = np.eye(3, dtype=np.float64)
                c2ws[cam] = np.eye(4, dtype=np.float64)
                grid = np.zeros((24, 32, 3), dtype=np.float32)
                grid[..., 0] = 0.45
                grid[..., 1] = -0.05
                grid[..., 2] = 0.03
                wxyz[cam] = grid
            else:
                depths[cam] = None
                ks[cam] = None
                c2ws[cam] = None
                wxyz[cam] = None
        return {
            "images": images,
            "depths": depths,
            "Ks": ks,
            "c2w_cv": c2ws,
            "world_xyz": wxyz,
        }

    def call(self, op: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((op, kwargs))
        if op == "observe":
            return {
                "ok": True,
                "obs": self._obs(),
                "state": self._state(),
                "status": self._status(),
            }
        if op == "state":
            return {"ok": True, "state": self._state(), "status": self._status()}
        if op == "move_to":
            self.step += 1
            arm = kwargs.get("arm") or ("right" if self.dual_arm else "single")
            if self.next_motion_status == "reached" and kwargs.get("xyz") is not None:
                self.arms_state[arm]["xyz"] = list(kwargs["xyz"])
            if (
                self.next_motion_status == "reached"
                and kwargs.get("quat_xyzw") is not None
            ):
                rot = Rotation.from_quat(kwargs["quat_xyzw"])
                self.arms_state[arm]["quat_xyzw"] = rot.as_quat().tolist()
                self.arms_state[arm]["rot_mat"] = rot.as_matrix().tolist()
            if kwargs.get("gripper") is not None:
                self.arms_state[arm]["opening"] = float(kwargs["gripper"])
            return {
                "ok": True,
                "result": {
                    "status": self.next_motion_status,
                    "reason": self.next_motion_reason,
                    "position_error_m": 0.001
                    if self.next_motion_status == "reached"
                    else 0.14,
                    "rotation_error_rad": 0.01,
                    "env_steps_consumed": 1
                    if self.next_motion_status == "reached"
                    else 0,
                    "remaining_actions_in_attempt": max(0, self.step_limit - self.step),
                },
                "state": self._state(),
                "status": self._status(),
            }
        if op == "move_trajectory":
            self.step += 1
            wps = kwargs.get("waypoints") or []
            if wps:
                self.arms_state["single"]["xyz"] = list(wps[-1]["xyz"])
            return {
                "ok": True,
                "result": {
                    "status": "completed",
                    "remaining_actions_in_attempt": max(0, self.step_limit - self.step),
                },
                "state": self._state(),
                "status": self._status(),
            }
        if op == "set_gripper":
            self.step += 1
            arm = kwargs.get("arm") or ("right" if self.dual_arm else "single")
            self.arms_state[arm]["opening"] = float(kwargs["opening"])
            return {
                "ok": True,
                "result": {"status": "ok", "env_steps": 1},
                "state": self._state(),
                "status": self._status(),
            }
        if op == "finalize":
            verdict = {
                **self._status(),
                "ended": True,
                "success": self.native_task_success,
                "score": 0.35
                if self.env == "robopaint"
                else (1.0 if self.native_task_success else 0.0),
            }
            if self.env == "robopaint":
                verdict["canvas_png"] = _png_bytes((200, 180, 160))
            return {"ok": True, "verdict": verdict}
        if op == "close_episode":
            return {"ok": True}
        raise ValueError(op)


def test_pack_unpack_and_unix_socket_loopback(tmp_path: Path) -> None:
    arr = np.arange(24, dtype=np.uint8).reshape(4, 2, 3)
    payload = {"ok": True, "rgb": arr, "depth": np.float32(0.75), "meta": ("a", 2)}
    unpacked = unpack_obj(pack_obj(payload))
    assert isinstance(unpacked["rgb"], np.ndarray)
    assert np.array_equal(unpacked["rgb"], arr)
    assert unpacked["depth"] == pytest.approx(0.75)

    # Use a short path in /tmp because macOS AF_UNIX sun_path limit is 104 bytes.
    import tempfile

    short_dir = Path(tempfile.mkdtemp(prefix="rpent_sb_"))
    sock_path = str(short_dir / "s.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(sock_path)
    listener.listen(1)

    def _serve() -> None:
        conn, _ = listener.accept()
        with conn:
            req = recv_msg(conn)
            send_msg(conn, {"ok": True, "echo_op": req["op"], "frame": req["frame"]})
        listener.close()

    server_thread = threading.Thread(target=_serve, daemon=True)
    server_thread.start()
    client = SimBridgeClient(sock_path, timeout_s=5.0)
    try:
        resp = client.call("ping", frame=arr)
        assert resp["echo_op"] == "ping"
        assert np.array_equal(resp["frame"], arr)
    finally:
        client.close()
        server_thread.join(timeout=2.0)
        Path(sock_path).unlink(missing_ok=True)
        short_dir.rmdir()


def test_tcp_frame_roundtrip_and_gripper_mapping() -> None:
    rng_rot = Rotation.from_euler("xyz", [2.1, -0.3, 0.7])
    r_lento = _ours_rotmat_to_lento(rng_rot.as_matrix(), has_gripper=True)
    q_ours_back = _lento_quat_to_ours(r_lento.as_quat(), has_gripper=True)
    diff = (Rotation.from_quat(q_ours_back).inv() * rng_rot).magnitude()
    assert diff < 1e-7

    assert _lento_gripper_to_opening(-1.0) == 1.0
    assert _lento_gripper_to_opening(1.0) == 0.0
    assert _lento_gripper_to_opening(0.0) is None
    assert _lento_gripper_to_opening("hold") is None
    assert _lento_gripper_to_opening("open") == 1.0
    assert _lento_gripper_to_opening("close") == 0.0


def test_metaworld_honest_receipts_and_live_verdict_gating(tmp_path: Path) -> None:
    init_output_dir(tmp_path)
    bridge = _FakeBridge(env="metaworld", has_orientation=False)
    tk = LentoBridgeToolkit(
        bridge,  # type: ignore[arg-type]
        bridge.opened_payload("Push the peg into the goal."),
        molmo=_FakeMolmo(found=True),  # type: ignore[arg-type]
        fast_perception=None,
        output_dir=tmp_path,
        query_id="metaworld:push-v3:s0",
    )
    policy = CodePolicyTools(
        tk,
        output_dir=tmp_path / "cp",
        include_images=True,
        exclude_tools=("observe",),
        data_tool_prefix="data_",
    )
    try:
        prompt = build_lento_system_prompt(tk, policy)
        assert "Orientation is fixed on this robot" in prompt
        assert "target_pitch" not in prompt
        assert "curobo_pick" not in prompt

        # Direct xyz in Molmo mode is rejected cleanly
        bad = tk.execute_tool("move_pose", {"xyz": [0.4, 0.0, 0.1]})
        assert bad.data["result"]["status"] == "argument_error"

        # Grounded move_pose succeeds when underlying motion reaches target
        ok_move = tk.execute_tool(
            "move_pose",
            {
                "target": {
                    "query": "red peg",
                    "camera": "head",
                    "offset_xyz": [0.0, 0.0, 0.05],
                }
            },
        )
        assert ok_move.data["result"]["status"] == "completed"
        assert ok_move.data["result"]["commanded_xyz"] == [0.45, -0.05, 0.08]

        # Partial / IK-rejected motion honestly reports execution_failed
        bridge.next_motion_status = "partial"
        bridge.next_motion_reason = "ik_not_solved"
        fail_move = tk.execute_tool("move_delta", {"dxyz": [0.0, 0.0, -0.05]})
        assert fail_move.data["result"]["status"] == "execution_failed"
        assert fail_move.data["result"]["stop_reason"] == "ik_not_solved"
        assert fail_move.data["result"]["execution"]["steps_used"] == 0

        # Premature finish(status='success') on unsolved live-verdict env returns task_not_complete
        premature = tk.execute_tool("finish", {"status": "success", "summary": "done"})
        assert premature.data["result"]["status"] == "task_not_complete"
        assert tk.verdict is None

        # Once native_success is True, finish terminates cleanly
        bridge.native_task_success = True
        done = tk.execute_tool("finish", {"status": "success", "summary": "solved"})
        assert done.data["_finish"] is True
        assert done.data["result"]["task_success"] is True
    finally:
        policy.close()


def test_dual_arm_parallel_and_robouniverse_hidden_verdict(tmp_path: Path) -> None:
    init_output_dir(tmp_path)
    bridge = _FakeBridge(
        env="robouniverse",
        dual_arm=True,
        cameras=["head", "left_wrist", "right_wrist"],
    )
    tk = LentoBridgeToolkit(
        bridge,  # type: ignore[arg-type]
        bridge.opened_payload("Coordinate both arms to lift the tray."),
        molmo=_FakeMolmo(found=True),  # type: ignore[arg-type]
        fast_perception=None,
        output_dir=tmp_path,
        query_id="robouniverse:agilex_tray:s0",
    )
    policy = CodePolicyTools(
        tk,
        output_dir=tmp_path / "cp_dual",
        include_images=True,
        exclude_tools=("observe",),
        data_tool_prefix="data_",
    )
    try:
        prompt = build_lento_system_prompt(tk, policy)
        assert "robo.parallel" in prompt
        assert "left_wrist" in prompt
        st = tk.data_state().data
        assert st["task_success"] is None
        assert st["robot"]["arms"]["right"]["eef_quaternion_xyzw"] == [
            0.0,
            1.0,
            0.0,
            0.0,
        ]

        par = tk.execute_tool(
            "parallel",
            {
                "actions": [
                    {
                        "primitive": "move_delta",
                        "arm": "left",
                        "dxyz": [0.05, 0.0, 0.0],
                    },
                    {"primitive": "set_gripper", "arm": "right", "gripper": 1.0},
                ]
            },
        )
        assert par.data["result"]["status"] == "completed"
        assert len(par.data["result"]["children"]) == 2
        assert bridge.arms_state["right"]["opening"] == 0.0
    finally:
        policy.close()


def test_robopaint_unity_data_read_and_gallery_artifacts(tmp_path: Path) -> None:
    init_output_dir(tmp_path)
    ref_bytes = _png_bytes((250, 40, 20), size=(40, 30))
    gallery_dir = tmp_path / "gallery"
    bridge = _FakeBridge(
        env="robopaint",
        has_depth=False,
        has_gripper=False,
        has_orientation=True,
        cameras=["overhead", "side"],
        reference_png=ref_bytes,
    )
    tk = LentoBridgeToolkit(
        bridge,  # type: ignore[arg-type]
        bridge.opened_payload("Reproduce the target painting."),
        molmo=None,
        fast_perception=None,
        output_dir=tmp_path / "ep",
        query_id="robopaint:stage1_ood_01:seed2026",
        gallery_root=gallery_dir,
    )
    policy = CodePolicyTools(
        tk,
        output_dir=tmp_path / "ep" / "cp",
        include_images=True,
        exclude_tools=("observe",),
        data_tool_prefix="data_",
    )
    try:
        prompt = build_lento_system_prompt(tk, policy, max_act_calls=32)
        assert (
            "row 0 (top) is X=0.637 m decreasing down to row H-1 at X=0.297 m" in prompt
        )
        assert "x = 0.637 - (row / (H - 1)) * 0.340" in prompt
        assert "practice sheet" in prompt  # explicitly states "no practice sheet"
        assert "world_from_camera" not in prompt
        assert "failed grasp" not in prompt
        assert "move_trajectory" in prompt
        # Clean RoboPaint move_delta schema: no gripper/arm leakage
        api_line = next(
            line for line in prompt.splitlines() if line.startswith("API: ")
        )
        import json as _json

        api_obj = _json.loads(api_line[len("API: ") :])
        delta_props = api_obj["methods"]["move_delta"]["properties"]
        assert "gripper" not in delta_props
        assert "arm" not in delta_props
        assert "move_trajectory" in api_obj["methods"]

        # Native RoboPainter image order & 512x512 live camera sizing: live first, target last
        metas, pngs = tk.snapshot_observation_images()
        assert [m["camera"] for m in metas] == ["overhead", "side", "target"]
        assert metas[0]["width"] == 512 and metas[0]["height"] == 512
        assert metas[2]["width"] == 40 and metas[2]["height"] == 30
        assert len(pngs) == 3

        # Robot state has gripper_available=False (no fake gripper_opening_01)
        rob_st = tk.data_state().data["robot"]
        assert rob_st["gripper_available"] is False
        assert "gripper_opening_01" not in rob_st

        # Bad arguments on RoboPaint ACTs normalize into standard argument_error receipts
        bad_mv = tk.execute_tool("move_pose", {"xyz": [0.4, 0.0, 0.1, 0.2]})
        assert bad_mv.data["result"]["status"] == "argument_error"

        refs = tk.data_state().data["observation_refs"]
        tgt_oid = next(r["observation_id"] for r in refs if r["camera"] == "target")
        ovh_oid = next(r["observation_id"] for r in refs if r["camera"] == "overhead")
        side_oid = next(r["observation_id"] for r in refs if r["camera"] == "side")
        assert tgt_oid == "robopaint:target"
        assert ovh_oid != side_oid

        a1 = sf.decode_ndarray_wire(tk.data_read("robopaint:target").data)
        a2 = sf.decode_ndarray_wire(tk.data_read("robopaint:target:target:rgb").data)
        a3 = sf.decode_ndarray_wire(tk.data_read(ovh_oid).data)
        a4 = sf.decode_ndarray_wire(tk.data_read(side_oid).data)
        assert a1.shape == (30, 40, 3) and a1.dtype == np.uint8
        assert np.array_equal(a1, a2)
        assert a3.shape == (24, 32, 3) and not np.array_equal(a3, a4)

        # Unknown ref raises clean ValueError (never TypeError: unexpected keyword argument 'is_error')
        with pytest.raises(ValueError, match="unknown or expired observation ref"):
            tk.data_read("robopaint:nonexistent")

        mv = tk.execute_tool(
            "move_pose",
            {"xyz": [0.467, -0.091, 0.080], "explanation": "touch canvas"},
        )
        assert mv.data["result"]["status"] == "completed"

        traj = tk.execute_tool(
            "move_trajectory",
            {
                "waypoints": [
                    {"xyz": [0.355, 0.271, 0.160], "duration_s": 0.05},
                    {"xyz": [0.355, 0.271, 0.088]},
                ]
            },
        )
        assert traj.data["result"]["status"] == "completed"
        assert traj.data["result"]["waypoint_count"] == 2
        traj_call = [kw for op, kw in bridge.calls if op == "move_trajectory"][-1]
        assert traj_call["waypoints"][0]["duration_s"] == pytest.approx(0.15)

        fin = tk.execute_tool("finish", {"status": "success", "summary": "painted"})
        assert fin.data["_finish"] is True
        assert (gallery_dir / "robopaint__stage1_ood_01__seed2026_canvas.png").is_file()
        assert (
            gallery_dir / "robopaint__stage1_ood_01__seed2026_compare.png"
        ).is_file()
    finally:
        policy.close()
