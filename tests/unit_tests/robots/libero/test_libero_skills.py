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

"""End-to-end offline tests for LIBERO manipulation skills and harness contracts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from components.models.molmo.client import MolmoResult
from components.models.sam3.client import Sam3Result
from components.tools.rgbd.observation import RGBDFrameRef
from robots.libero import toolkit
from robots.libero.skills.base import (
    SkillContext,
    parse_skill_markdown,
    resolve_pixel_or_ground,
    skill_result,
    validate_active_frame,
)
from robots.libero.skills.hinged_door.skill import bind_hinged_door
from robots.libero.skills.linear_pull.skill import LinearPullSkill, bind_close_panel, bind_pull
from robots.libero.skills.push.skill import _plan_stroke, _refresh_body, bind_push
from robots.libero.skills.transfer.skill import TransferSkill, _prefer_text_over_occluded_point, bind_transfer
from robots.libero.skills.turn_knob.skill import bind_turn_knob
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult


def _setup_robot(
    root: Path,
    world: np.ndarray,
    *,
    eef_pos=(0.2, 0.0, 1.15),
    grip_open=0.08,
    grip_closed=0.03,
    cam_pos=(0.65, 0.0, 1.35),
    resolution="high",
    episode="ep-skill",
    sam3=None,
    grounder=None,
    binders=(),
):
    state = EnvState(root)
    suf = "_high" if resolution == "high" else ""
    h, w = world.shape[:2]
    with state.record_step(state={}, extras={"episode_id": episode}):
        state.save(f"agentview{suf}.png", np.zeros((h, w, 3), dtype=np.uint8))
        state.save(f"agentview_world{suf}.npz", world)
        state.save(
            "agentview_metadata.json",
            {
                "extrinsic_cam2world": [[1, 0, 0, cam_pos[0]], [0, 1, 0, cam_pos[1]], [0, 0, 1, cam_pos[2]], [0, 0, 0, 1]],
                "intrinsic_K": [[float(h), 0.0, h / 2.0], [0.0, float(h), h / 2.0], [0.0, 0.0, 1.0]],
            },
        )
    obs = {"episode": episode, "step": 0, "camera": "agentview", "resolution": resolution}
    pos, quat, grip, calls = list(eef_pos), [1.0, 0.0, 0.0, 0.0], [grip_open / 2, -grip_open / 2], []
    env = SimpleNamespace(
        terminated=False,
        truncated=False,
        raw_obs=lambda: {"robot0_eef_pos": list(pos), "robot0_eef_quat": list(quat), "robot0_gripper_qpos": list(grip)},
        render_camera=lambda _cam, height=h, width=w, depth=False: (
            (np.zeros((height, width, 3), np.uint8), np.zeros((height, width), np.float32)) if depth else np.zeros((height, width, 3), np.uint8)
        ),
    )
    robot = object.__new__(toolkit.LiberoToolkit)
    Toolkit.__init__(robot, state=state, memory=None, dashboard_events=NullDashboardEventSink())
    prims = toolkit.libero_tools.LiberoPrimitives(env=env, model=None, sam3_client=sam3, check_cancelled=robot.raise_if_cancelled)
    prims._last_obs, prims._last_obs_eef_pos, prims._last_obs_gripper = env.raw_obs(), np.asarray(pos, np.float32), float(grip_open)

    def move_to(*, xyz, **_kw):
        pos[:] = xyz
        prims._last_obs_eef_pos = np.asarray(xyz, np.float32)
        calls.append(("move_to", list(xyz)))
        return ToolResult(data={"target_xyz": list(xyz), "final_eef_pos": list(xyz), "final_dist_m": 0.002, "final_yaw_error_rad": 0.0, "stalled": False, "terminated": False})

    def move_pose(*, xyz, target_quat, **_kw):
        pos[:], quat[:] = xyz, target_quat
        prims._last_obs_eef_pos = np.asarray(xyz, np.float32)
        calls.append(("move_pose", list(xyz), list(target_quat)))
        return ToolResult(data={"final_eef_pos": list(xyz), "final_dist_m": 0.002, "final_rotation_error_rad": 0.01, "terminated": False})

    def set_gripper(*, gripper=-1.0, **_kw):
        val = (grip_closed if gripper > 0 else grip_open) / 2.0
        grip[:] = [val, -val]
        prims._last_obs_gripper = float(val * 2.0)
        calls.append(("set_gripper", gripper))
        return ToolResult(data={})

    prims.move_to, prims.move_pose, prims.set_gripper = move_to, move_pose, set_gripper
    prims.release = lambda **kw: (calls.append(("release", kw)), set_gripper(gripper=-1.0))[1]
    prims.rotate_wrist = lambda *, delta_yaw=0.0, **_kw: (calls.append(("rotate_wrist", float(delta_yaw))), ToolResult(data={"start_yaw": 0.0, "final_yaw": float(delta_yaw), "final_eef_pos": list(pos)}))[1]
    prims.camera_world_map = lambda cam="agentview", size=h: (world.copy(), state.load("agentview_metadata.json", step=0))
    prims.capture_rgbd = lambda cam="agentview", size=h: (np.zeros((size, size, 3), np.uint8), world.copy(), state.load("agentview_metadata.json", step=0))

    robot._primitives = prims
    ctx = SkillContext(state=state, primitives=prims, sam3_client=sam3, grounder=grounder, check_cancelled=robot.raise_if_cancelled)
    for b in binders:
        if bound := b(ctx):
            robot.add_tool(bound.tool)
    robot.get_env_state = lambda **kw: ToolResult(data=dict(kw["result"]))
    return SimpleNamespace(robot=robot, state=state, env=env, primitives=prims, obs=obs, obs_ref=RGBDFrameRef(**obs), calls=calls, context=ctx)


def test_skill_harness_contracts(tmp_path):
    md = tmp_path / "SKILL.md"
    md.write_text("---\nname: demo\ntools: [demo]\ndescription: Short.\nwhen_to_use: When testing.\n---\nBody.")
    spec = parse_skill_markdown(md)
    assert spec.name == "demo" and spec.guide_for()[2] == "Body."

    rt = _setup_robot(tmp_path / "state", np.ones((16, 16, 3), dtype=np.float32))
    assert "stale" in validate_active_frame(rt.state, rt.env, RGBDFrameRef(**{**rt.obs, "step": 1}))
    assert resolve_pixel_or_ground(rt.context, rt.obs_ref, (16, 16), query="cup", point=[4, 5], role="t") == [4, 5]
    assert not skill_result(rt.env, "localize", error="bad").capture_observation
    assert skill_result(rt.env, "push", moves=[{"stage": "p"}]).capture_observation


@pytest.mark.parametrize("with_shelf", [False, True])
def test_transfer_skill_pixel_semantic_and_horizontal_entry(tmp_path, with_shelf):
    rows, cols = np.indices((96, 96))
    target = (rows >= 12) & (rows < 28) & (cols >= 12) & (cols < 28)
    receiver = (rows >= 55) & (rows < 85) & (cols >= 55) & (cols < 85)
    world = np.stack((cols * 0.004, rows * 0.004, 0.1 + target * 0.018 + receiver * 0.09), -1)
    if with_shelf:
        shelf = (rows >= 40) & (rows < 48) & (cols >= 64) & (cols < 72)
        sx, sy = np.meshgrid(np.linspace(0.258, 0.298, 8), np.linspace(0.258, 0.298, 8))
        world[shelf] = np.stack((sx, sy, np.full_like(sx, 0.35)), axis=-1).reshape(-1, 3)

    def segment(_img, *, text_prompt=None, point=None, **_kw):
        if text_prompt in {"carton next to the cup", "woven container"}:
            return Sam3Result(found=False)
        return Sam3Result(found=True, mask=target if (point == [20, 20] or text_prompt == "carton") else receiver, score=0.9)

    grounder = SimpleNamespace(ground=lambda _img, q: MolmoResult(found=True, point_xy=(20, 20) if "carton" in q else (70, 70), image_size=(96, 96)))
    rt = _setup_robot(tmp_path, world, eef_pos=(0.078, 0.078, 0.35), sam3=SimpleNamespace(segment=segment), grounder=grounder, binders=[bind_transfer])

    stale = rt.robot.execute_tool("transfer", {"observation": {**rt.obs, "episode": "wrong"}, "target": "carton", "destination": "box"})
    assert "stale" in stale.data["error"] and not stale.capture_observation

    args = (
        {"observation": rt.obs, "target_point": [20, 20], "destination_point": [70, 70], "destination": "drawer", "relation": "in"}
        if with_shelf
        else {"observation": rt.obs, "target": "carton next to the cup", "destination": "woven container", "relation": "in"}
    )
    res = rt.robot.execute_tool("transfer", args)
    assert "error" not in res.data, res.data
    phases = [m["phase"] for m in res.data["moves"]]
    if with_shelf:
        assert res.data.get("horizontal_entry") is True and "lower" in phases and "insert" in phases
    else:
        assert res.data["evidence"]["destination"]["source"] == "molmo_point"


def test_transfer_overhang_slide_and_occluded_text_preference(tmp_path):
    rt = _setup_robot(tmp_path, np.ones((8, 8, 3), dtype=np.float32), eef_pos=(-0.15, 0.0, 1.24), grip_closed=0.008, sam3=SimpleNamespace(segment=lambda *a, **kw: Sam3Result(found=False)))
    skill = TransferSkill(state=rt.state, primitives=rt.primitives, sam3_client=SimpleNamespace(), grounder=None, check_cancelled=lambda: None)
    res = skill._execute_pick_place(step=0, pick_xyz=[-0.05, 0.05, 0.93], place_xyz=[0.05, -0.07, 1.16], clearance_z=1.24, target_yaw=-0.9, min_aperture_m=0.0022, tilt_away_xy=[0.0, 1.0])
    assert "error" not in res.data
    assert any(m["phase"] == "lift" and abs(m["final_eef_pos"][2] - (0.93 + 0.065)) < 0.015 and m["final_eef_pos"][1] > 0.13 for m in res.data["moves"])

    pt = ToolResult(data={"world_xyz": [0.1, 0.1, 0.9], "measurement": {"xyz": [0.1, 0.1, 0.92], "span_xy_m": [0.02, 0.02]}})
    txt = ToolResult(data={"score": 0.75, "box": [540, 540, 580, 600], "world_xyz": [0.22, 0.1, 0.9], "measurement": {"xyz": [0.22, 0.1, 0.92], "roofed_cavity": True}})
    assert _prefer_text_over_occluded_point([552, 566], pt, txt) is True


def test_pull_and_close_panel_skills(tmp_path, monkeypatch):
    import robots.libero.skills.linear_pull.skill as lp
    from components.tools.rgbd.geometry.common import PullGeometry

    world = np.broadcast_to(np.array([0.04, 0.0, 1.09], dtype=np.float32), (16, 16, 3)).copy()
    rt = _setup_robot(tmp_path, world, eef_pos=(0.04, 0.12, 1.25), cam_pos=(0.65, 0.0, 1.60), resolution="low", binders=[bind_pull, bind_close_panel])
    missing = rt.robot.execute_tool("pull", {"observation": rt.obs})
    assert "handle_point" in missing.data["error"] and not missing.capture_observation

    geom = PullGeometry(np.array([0.04, 0.01, 1.09]), np.array([0.04, 0.032, 1.09]), np.array([0.0, 1.0, 0.0]), 0.022)
    monkeypatch.setattr(lp, "measure_pull_geometry", lambda *_a, **_kw: geom)
    skill = LinearPullSkill(rt.state, rt.primitives, grounder=None)
    skill._close_from_pixels(world, [8, 8], None, None)
    assert next(xyz for tag, xyz, *_ in rt.calls if tag == "move_pose")[1] > 0.04


@pytest.mark.parametrize("action", ["open", "close"])
def test_hinged_door_and_turn_knob_skills(tmp_path, action):
    rows, cols = np.indices((64, 64))
    world = np.zeros((64, 64, 3), dtype=np.float32)
    world[..., 0], world[..., 1] = 0.0, (cols - 32) * 0.008
    world[..., 2] = 0.85 + np.where(rows < 52, (52 - rows) * 0.008, 0.0)
    world[26:34, 44:50, 0] = 0.03  # protruding handle
    rt = _setup_robot(tmp_path, world, resolution="low", cam_pos=(0.55, 0.0, 1.15), binders=[bind_hinged_door, bind_turn_knob])

    d_res = rt.robot.execute_tool("hinged_door", {"observation": rt.obs, "action": action, "handle_point": [30, 47], "door_point": [30, 20]})
    assert "error" not in d_res.data and d_res.data["phase"] == "release"

    k_world = np.stack(((cols - 32) * 0.002, (rows - 32) * 0.002, np.full((64, 64), 0.90, np.float32)), -1)
    k_world[30:35, 29:36, 2] = 0.935
    rt2 = _setup_robot(tmp_path / "knob", k_world, resolution="low", binders=[bind_turn_knob])
    k_res = rt2.robot.execute_tool("turn_knob", {"observation": rt2.obs, "knob_point": [32, 32], "angle_deg": 45.0})
    assert "error" not in k_res.data and k_res.data["achieved_deg"] == pytest.approx(45.0, abs=1.0)


@pytest.mark.parametrize("semantic", [False, True])
def test_push_closed_loop_escape_and_refresh_rejection(tmp_path, semantic):
    rows, cols = np.indices((24, 24))
    mask = (cols >= 6) & (cols <= 12) & (rows >= 8) & (rows <= 14)
    world = np.stack((0.2 + cols * 0.01, 0.1 + rows * 0.01, np.where(mask, 0.8, 0.78)), axis=2)
    sam3 = SimpleNamespace(segment=lambda *a, **kw: Sam3Result(found=True, mask=mask))
    grounder = SimpleNamespace(ground=lambda _img, q: MolmoResult(found=True, point_xy=(9, 11) if "plate" in q else (20, 11), image_size=(24, 24))) if semantic else None
    rt = _setup_robot(tmp_path, world, eef_pos=(0.2, 0.2, 1.0), resolution="low", episode="push", sam3=sam3, grounder=grounder, binders=[bind_push])
    orig_mt = rt.primitives.move_to

    def win_mt(**kw):
        if kw["xyz"][2] < 0.85 and kw["xyz"][0] > 0.29:
            rt.env.terminated = True
        r = orig_mt(**kw)
        r.data.update(terminated=rt.env.terminated, truncated=False)
        return r

    rt.primitives.move_to = win_mt
    assert rt.robot.execute_tool("push", {"observation": {**rt.obs, "step": 1}, "body_point": [11, 9], "goal_point": [11, 20]}).is_error
    res = rt.robot.execute_tool("push", {"observation": rt.obs, "body": "plate", "goal": "stove"} if semantic else {"observation": rt.obs, "body_point": [11, 9], "goal_point": [11, 20]})
    assert not res.is_error and res.data["terminated"] is True and res.data["body_xyz"] == [0.29, 0.21, 0.8]

    # Tangential escape when rear is blocked + refresh rejects hovering arm mask
    gr, gc = np.mgrid[-80:81, -80:81] * 0.003
    esc_w = np.stack((gc, gr, np.full_like(gr, 0.80)), axis=-1)
    bm = (gc**2 + gr**2) <= 0.03**2
    esc_w[bm, 2] = 0.82
    esc_w[gc < -0.04, 2] = 1.05
    _, _, _, d_xy, _, overlap, is_esc = _plan_stroke(esc_w, bm, {"mask": bm, "samples": esc_w[bm], "body_xyz": np.array([0.0, 0.0, 0.82]), "rim_z": 0.82, "table_z": 0.80}, np.array([0.15, 0.0, 0.80]), [1.0, 0.0, 0.0, 0.0])
    assert is_esc and overlap == 0 and abs(d_xy[1]) > 0.8

    arm_w = np.full((16, 16, 3), np.array([0.1, 0.1, 1.14]), float)
    am = np.zeros((16, 16), bool)
    am[4:12, 4:12] = True
    rt_arm = _setup_robot(tmp_path / "arm", arm_w, resolution="low", sam3=SimpleNamespace(segment=lambda *a, **kw: Sam3Result(found=True, mask=am, score=0.9)))
    assert _refresh_body(rt_arm.context, rt_arm.obs_ref, 16, np.array([0.0, 0.0, 0.91]), np.array([0.0, 0.1, 0.91]), [8, 8], None, 64, 0.90, 0.92) is None
