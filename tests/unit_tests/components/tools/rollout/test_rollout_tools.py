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

"""Offline CPU unit tests for RolloutToolkit, BaseRobotAdapter, schema, and servo."""

from __future__ import annotations

import asyncio
import json as _json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field

from components.models.sam3.client import Sam3Result
from components.tools.rollout.actions import DualArmBatch
from components.tools.rollout.adapter import BaseRobotAdapter, RobotAdapter
from components.tools.rollout.guard import PerceptionToolGuard
from components.tools.rollout.prompts import system_prompt
from components.tools.rollout.schema import Centimeters, publish_tool_schema
from components.tools.rollout.servo import (
    CartesianServoMixin,
    ControlConfig,
    Measurement,
    rpy_of,
)
from components.tools.rollout.toolkit import (
    RolloutToolkit,
    bind_episode,
    resolve_render_quality,
)
from rpent.components.env.scene import SceneCache
from rpent.planner.rollout import RolloutPlanner
from rpent.planner.rollout.planner import _tool_schemas
from rpent.session.env_capture import current_tool_call
from rpent.spatial.calibration import Coordinates
from rpent.spatial.orientation import rotvec_to_rotmat, rpy_to_rotmat
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import Toolkit


class FakeArm(BaseRobotAdapter):
    cameras = ("agentview", "wrist")

    def __init__(self, **kw):
        super().__init__(**kw)
        self.coordinates = Coordinates(np.zeros(3), np.eye(3), table_height_m=0.0)
        self.xyz, self.calls, self.success = [0.1, 0.0, 0.2], [], False
        self._rgb = np.zeros((16, 16, 3), np.uint8)
        self._w = np.zeros((16, 16, 3), np.float32)

    def native_success(self):
        return self.success

    def robot_state(self):
        pose = {"xyz": self.xyz, "orientation_rpy": [3.14, 0, 0]}
        return {"pose": pose, "opening": 0.4, "env_steps": self.env_steps}

    def capture(self, _cam):
        self._rgb.fill(self.env_steps)
        self._w.fill(self.env_steps + 1.0)
        return self._rgb, self._w, {"height": 16, "width": 16}

    def set_gripper(self, opening):
        self.env_steps += 1
        d = {"status": "partial", "reason": "blocked", "env_steps": 1}
        return ToolResult(data=d)

    def move_to(self, xyz=None, orientation_rpy=None):
        self.calls.append(xyz)
        self.env_steps += 1
        self.xyz = xyz or self.xyz
        d = {"status": "reached", "position_error_m": 0.003, "env_steps": 1}
        return ToolResult(data=d)


MOVE = {"action": "move_to", "xyz": [20, 0, 30]}
GRIP = {"action": "set_gripper", "opening": 0.2}


def _kit(cls=FakeArm, *, sam3=True, **kw):
    rt = {"env": NS(get_task_language=lambda: "lift"), "max_episode_steps": 3}
    opts = {
        "instructions": "TCP.",
        "image_size": 16,
        "max_actions_per_call": 2,
        "sam3_client": Mock() if sam3 else None,
        **kw,
    }
    return RolloutToolkit(adapter=cls, runtime_kwargs=rt, **opts)


def test_toolkit_units_perception_batching_and_failures(tmp_path, monkeypatch):
    assert issubclass(RolloutToolkit, Toolkit)
    monkeypatch.delenv("RPENT_RENDER_QUALITY", raising=False)
    assert resolve_render_quality(None) == "fast"
    monkeypatch.setenv("RPENT_RENDER_QUALITY", "high")
    assert resolve_render_quality(None) == "high"
    assert resolve_render_quality("fast") == "fast"
    with pytest.raises(ValueError, match="render_quality"):
        resolve_render_quality("ultra")
    kit = _kit()
    assert kit.parallel_readonly_tools == ("segment", "back_project")
    assert isinstance(kit.adapter, RobotAdapter)
    try:
        tools = _tool_schemas(kit.list_tools())
        by_name = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        assert list(by_name) == [
            "view_env",
            "segment",
            "back_project",
            "execute_actions",
        ]
        for p in by_name.values():
            Draft202012Validator.check_schema(p)
            assert p["additionalProperties"] is False
        bp_keys = {"pixel", "box", "mask_id", "camera", "step", "z_range_cm"}
        assert set(by_name["back_project"]["properties"]) == bp_keys
        act_props = by_name["execute_actions"]["properties"]
        assert act_props["observe"]["enum"] == ["none", "all", "agentview", "wrist"]
        assert act_props["actions"]["maxItems"] == 2

        @tool
        def _leaky(nested: dict[str, float]) -> ToolResult:
            """Return distance."""
            return ToolResult(data=nested)

        bad_schema = {
            "type": "object",
            "properties": {"nested": {"properties": {"gap_m": {"type": "number"}}}},
        }
        with pytest.raises(ValueError, match="leaked metric keys"):
            publish_tool_schema(
                _leaky.wrap(input_schema=bad_schema, args_schema=_leaky.args_schema),
                cameras=(),
                max_actions=1,
            )

        # $defs object docstrings mentioning metres are rewritten to centimetres.
        class _StepAction(BaseModel):
            """Move up to 0.5 metres per step."""

            dx_m: float

        @tool
        def _custom_action(actions: list[_StepAction]) -> ToolResult:
            """Execute steps."""
            return ToolResult(data={"n": len(actions)})

        published_custom = publish_tool_schema(
            _custom_action, cameras=(), max_actions=1
        )
        step_def = published_custom.input_schema["$defs"]["_StepAction"]
        assert "50 cm" in step_def["description"] and "dx_cm" in step_def["properties"]

        # Extra length fields (e.g. mobile vx/vy) opt in explicitly per adapter.
        class _VelAction(BaseModel):
            vx: float = Field(ge=-0.35, le=0.35, description="Speed in m/s.")

        @tool
        def _vel_tool(actions: list[_VelAction]) -> ToolResult:
            """Drive."""
            return ToolResult(data={"n": len(actions)})

        default_cm = Centimeters()
        assert default_cm.payload({"vx": 0.2})["vx"] == 0.2
        mobile_cm = Centimeters(extra_length_fields=("vx",))
        assert mobile_cm.payload({"vx": 0.2})["vx"] == 20.0
        pub_vel = publish_tool_schema(
            _vel_tool, cameras=(), max_actions=1, units=mobile_cm
        )
        vel_prop = pub_vel.input_schema["$defs"]["_VelAction"]["properties"]["vx"]
        assert vel_prop["minimum"] == -35.0 and vel_prop["maximum"] == 35.0

        # Reversed z_range_cm must report z_range_cm (not leak z_range_m).
        rev_err = kit.execute_tool(
            "back_project",
            {"step": 0, "box": [1, 1, 5, 5], "z_range_cm": [10.0, 2.0]},
        )
        assert rev_err.is_error
        rev_text = rev_err.to_text()
        assert "z_range_cm" in rev_text and "z_range_m" not in rev_text
        obs = kit.initial_observation().data
        assert obs["position_unit"] == "cm" and obs["state"]["pose"]["xyz"] == [
            10,
            0,
            20,
        ]
        err = kit.execute_tool("back_project", {"step": 0, "pixel": [100, 100]})
        assert err.is_error and "position_unit" not in err.data

        m1, m2 = np.zeros((16, 16), bool), np.zeros((16, 16), bool)
        m1[2:5, 2:5], m2[9:12, 9:12] = True, True
        s1 = Sam3Result(found=True, score=0.9, mask=m1)
        s2 = Sam3Result(found=True, score=0.8, mask=m2)
        kit.perception._sam3.segment_texts.return_value = [s1, s2]
        qs = [("segment", {"prompt": p, "camera": "wrist"}) for p in ("cup", "bowl")]
        r1, r2 = kit.execute_readonly_batch(qs)
        assert r1.data["mask_id"] != r2.data["mask_id"]
        assert r1.data["box"] == [2, 2, 5, 5] and r2.data["box"] == [9, 9, 12, 12]
        kit.perception._sam3.segment_texts.assert_called_once()
        bp = kit.execute_tool("back_project", {"mask_id": r1.data["mask_id"]})
        assert bp.data["world_xyz"] == [100, 100, 100]
        kit.perception._sam3.segment.side_effect = TimeoutError("timeout")
        assert kit.execute_tool("segment", {"prompt": "x", "camera": "wrist"}).is_error
        assert len(kit.service_errors) == 1
        bad_batch = kit.execute_readonly_batch([("segment", {"unknown": 1})])
        assert bad_batch[0].is_error and "errors" in bad_batch[0].data

        req = {"actions": [MOVE], "observe": "wrist"}
        res = kit.execute_tool("execute_actions", req)
        assert res.data["results"][0]["position_error_cm"] == 0.3
        assert kit.adapter.calls == [[0.2, 0, 0.3]]
        bp0 = kit.execute_tool("back_project", {"mask_id": r1.data["mask_id"]})
        assert bp0.data["world_xyz"] == [100, 100, 100]
        assert kit.store.steps[0].cameras["wrist"].raw_rgb[0, 0, 0] == 0

        # Toolkit.refresh_observation works without KeyError('status').
        refreshed = kit.refresh_observation()
        assert not refreshed.is_error and refreshed.data["status"] == "ok"

        orig = kit.adapter.robot_state
        monkeypatch.setattr(
            kit.adapter, "robot_state", lambda: {**orig(), "truncated": True}
        )
        res2 = kit.execute_tool("execute_actions", {"actions": [MOVE]})
        assert res2.data["stop_reason"] == "truncated" and kit.ended
    finally:
        kit.close()

    # Explicit robot_state()["truncated"] = False must not mask max_episode_steps.
    lim_kit = _kit(sam3=False)
    try:
        lim_kit.initial_observation()
        orig_lim = lim_kit.adapter.robot_state
        monkeypatch.setattr(
            lim_kit.adapter,
            "robot_state",
            lambda: {**orig_lim(), "truncated": False},
        )
        lim_kit.execute_tool("execute_actions", {"actions": [MOVE, MOVE]})
        res_lim = lim_kit.execute_tool("execute_actions", {"actions": [MOVE]})
        assert res_lim.data["stop_reason"] == "truncated"
        assert lim_kit.truncated is True and lim_kit.ended
    finally:
        lim_kit.close()

    # Eager capture setting snapshot.truncated syncs back into final_state.
    eager_kit = _kit(sam3=False)
    try:
        eager_kit.store.capture_every_step = True
        eager_kit.initial_observation()
        orig_cap = eager_kit.adapter.capture

        def _truncating_capture(cam):
            rgb, world, meta = orig_cap(cam)
            eager_kit.store.latest_snapshot.truncated = True
            return rgb, world, meta

        monkeypatch.setattr(eager_kit.adapter, "capture", _truncating_capture)
        res_eager = eager_kit.execute_tool("execute_actions", {"actions": [MOVE]})
        assert res_eager.data["stop_reason"] == "truncated"
        assert res_eager.data["final_state"]["truncated"] is True
    finally:
        eager_kit.close()

    # Case-insensitive Metres/Meters rewriting matches _LEAKED_METRIC_RE.
    cm = Centimeters()
    assert cm.description("Meters from origin; 0.5 Metres max.") == (
        "Centimeters from origin; 50 cm max."
    )

    no_sam = _kit(sam3=False)
    try:
        sc = {
            t["function"]["name"]: t["function"]["parameters"]["properties"]
            for t in _tool_schemas(no_sam.list_tools())
        }
        assert "segment" not in sc and "mask_id" not in sc["back_project"]
        with pytest.raises(ValueError, match="registered read-only"):
            no_sam.execute_readonly_batch([("segment", {"prompt": "cup"})])
    finally:
        no_sam.close()

    class DualArm(FakeArm):
        action_batch, private_state_fields = DualArmBatch, ("finger_gap_m",)

        def jaw_mm(self):
            return {"left": 42.34, "right": 15.67}

        def move_to(self, arm, xyz=None, orientation_rpy=None):
            return super().move_to(xyz, orientation_rpy)

        def robot_state(self):
            p = {"xyz": [0.1, 0.2, 0.3], "orientation_rpy": [0, 0, 0]}
            left, right = {"pose": p, "jaw_mm": 99.0}, {"pose": p}
            return {
                "left": left,
                "right": right,
                "finger_gap_m": 0.04,
                "env_steps": self.env_steps,
            }

    for inc in (False, True):
        dk = _kit(DualArm, sam3=False, include_jaw_mm=inc)
        try:
            st = dk.initial_observation().data["state"]
            assert "finger_gap_cm" not in st and (("jaw_mm" in st["left"]) == inc)
            if inc:
                dm = [{**MOVE, "arm": "left"}, {**MOVE, "arm": "right"}]
                rs = dk.execute_tool("execute_actions", {"actions": dm}).data["results"]
                got = [(r["arm"], r["env_steps"]) for r in rs]
                assert got == [("left", 1), ("right", 2)]
        finally:
            dk.close()
    with pytest.raises(KeyError, match="unknown_var"):
        system_prompt("Use {{unknown_var}}.")

    created = []
    mk = lambda _: (created.append(Mock()), created[-1])[1]  # noqa: E731
    monkeypatch.setattr("rpent.utils.rpc.make_rpc_client", mk)
    rt = {"env": NS(get_task_language=lambda: "lift")}
    kw = {
        "instructions": "x",
        "runtime_kwargs": rt,
        "sam3_endpoint": "http://127.0.0.1:8114",
    }
    RolloutToolkit(adapter=FakeArm, **kw).close()
    created[0].close.assert_called_once_with()

    class BrokenArm(FakeArm):
        def robot_state(self):
            raise ValueError("bad init")

    with pytest.raises(RuntimeError, match="bad init"):
        RolloutToolkit(adapter=BrokenArm, **kw)
    created[1].close.assert_called_once_with()

    class _FakeStream:
        def __init__(self, chunks):
            self._chunks = chunks

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        def __aiter__(self):
            async def _gen():
                for chunk in self._chunks:
                    yield chunk

            return _gen()

    def _planner_for(tool_calls):
        chunk = NS(
            usage=None,
            choices=[
                NS(
                    finish_reason="tool_calls",
                    delta=NS(
                        content=None,
                        reasoning_content=None,
                        tool_calls=[
                            NS(
                                index=i,
                                id=f"c{i}",
                                function=NS(name=name, arguments=args),
                            )
                            for i, (name, args) in enumerate(tool_calls)
                        ],
                    ),
                )
            ],
        )

        async def _create(**_kwargs):
            return _FakeStream([chunk])

        client = NS(
            with_options=lambda **_kw: client,
            chat=NS(completions=NS(create=_create)),
        )
        return RolloutPlanner(client=client, model="m", max_parallel_read_calls=2)

    # Tool budget enforcement on RolloutToolkit preserves code="tool_limit".
    budget_kit = _kit(sam3=False)
    try:
        budget_kit.set_tool_budget(1)
        first = budget_kit.execute_tool("view_env", {"camera": "agentview"})
        assert "error" not in first.data
        second = budget_kit.execute_tool("view_env", {"camera": "agentview"})
        assert second.data.get("code") == "tool_limit"
    finally:
        budget_kit.close()

    # Step-0 capture failures become retryable tool_infrastructure via RolloutPlanner.
    open_fail_kit = _kit(sam3=False)
    try:
        open_fail_kit.adapter.capture = Mock(side_effect=RuntimeError("cam down"))
        open_res = asyncio.run(
            _planner_for([]).asolve(
                system_prompt="S", user_message="U", toolkit=open_fail_kit, max_turns=2
            )
        )
        assert open_res.stop_reason == "tool_infrastructure"
        assert open_res.stop_info is not None
        assert open_res.stop_info["retryable"] is True
        assert open_res.stop_info["discard_scene"] is True
    finally:
        open_fail_kit.close()

    # Post-action capture failures (eager or observe=) mark execution_uncertain=True.
    for eager, obs_arg in ((True, "none"), (False, "wrist")):
        post_cap_kit = _kit(sam3=False)
        try:
            post_cap_kit.store.capture_every_step = eager
            orig_capture = post_cap_kit.adapter.capture

            def _fail_after_init(cam, _orig=orig_capture):
                if post_cap_kit.adapter.env_steps > 0:
                    raise RuntimeError("render lost")
                return _orig(cam)

            post_cap_kit.adapter.capture = _fail_after_init
            post_res = asyncio.run(
                _planner_for(
                    [
                        (
                            "execute_actions",
                            _json.dumps({"actions": [MOVE], "observe": obs_arg}),
                        )
                    ]
                ).asolve(
                    system_prompt="S",
                    user_message="U",
                    toolkit=post_cap_kit,
                    max_turns=2,
                )
            )
            assert post_res.stop_reason == "execution_state_unknown"
            assert post_res.stop_info is not None
            assert post_res.stop_info["execution_certain"] is False
            assert post_res.stop_info["retryable"] is False
            assert post_res.stop_info["discard_scene"] is True
            assert post_cap_kit.infrastructure_error is not None
            assert post_cap_kit.infrastructure_error["execution_uncertain"] is True
        finally:
            post_cap_kit.close()

    # Non-finite feedback records infrastructure_error; TypeError 'got' is not double-scaled.
    nan_open_kit = _kit(sam3=False)
    try:
        nan_open_kit.store.latest_snapshot.state["pose"]["xyz"] = [
            float("nan"),
            0.0,
            0.0,
        ]
        nan_open_res = asyncio.run(
            _planner_for([]).asolve(
                system_prompt="S", user_message="U", toolkit=nan_open_kit, max_turns=2
            )
        )
        assert nan_open_res.stop_reason == "tool_infrastructure"
        assert nan_open_res.stop_info is not None
        assert nan_open_res.stop_info["retryable"] is True
    finally:
        nan_open_kit.close()

    nan_act_kit = _kit(sam3=False)
    try:
        nan_act_kit.initial_observation()
        nan_act_kit.adapter.robot_state = lambda: {
            "pose": {
                "xyz": [0.1, 0.2, 0.3],
                "orientation_rpy": [float("nan"), 0.0, 0.0],
            },
            "gripper": "open",
            "env_steps": 1,
        }
        nan_res = nan_act_kit.execute_tool("execute_actions", {"actions": [MOVE]})
        assert nan_res.execution_uncertain is True
        assert (
            nan_act_kit.infrastructure_error is not None
            and nan_act_kit.infrastructure_error["execution_uncertain"] is True
        )
    finally:
        nan_act_kit.close()

    type_err_kit = _kit(sam3=False)
    try:
        type_err_kit.initial_observation()
        type_err_kit._tools["execute_actions"] = type_err_kit._tools[
            "execute_actions"
        ].with_handler(Mock(side_effect=TypeError("bad kw")))
        te_res = type_err_kit.execute_tool("execute_actions", {"actions": [MOVE]})
        assert te_res.data["got"]["actions"][0]["xyz"] == MOVE["xyz"]
    finally:
        type_err_kit.close()

    bkit = _kit()
    try:
        bkit.initial_observation()
        bkit.execute_tool("execute_actions", {"actions": [GRIP], "observe": "none"})
        bkit.adapter.capture = Mock(side_effect=RuntimeError("lost"))
        c = ("segment", {"prompt": "a", "camera": "wrist"})
        bkit.execute_readonly_batch([c, c])
        assert bkit.infrastructure_error is not None
        assert bkit.infrastructure_error["execution_uncertain"] is False
    finally:
        bkit.close()

    md = tmp_path / "p.md"
    md.write_text("Pick.")
    cache, env = SceneCache(), Mock(get_task_language=lambda: "pick")
    with cache.use("k", lambda: env):
        opts = {"init_state_id": 1, "max_episode_steps": 3, "cache": cache}
        with bind_episode(FakeArm, env, md, **opts) as ep:
            ep.adapter.move_to = Mock(side_effect=TimeoutError("lost"))
            assert ep.execute_tool(
                "execute_actions", {"actions": [MOVE]}
            ).execution_uncertain
    env.close.assert_called_once_with()
    cache.close()


def test_execute_tool_delegates_current_tool_call_capture() -> None:
    events: list[str] = []

    class _FakeCapture:
        started = False

        def start(self, *, action_source):
            self.started = True
            events.append(f"start:{action_source}")

        def result(self, payload):
            events.append(f"result:{payload.format}")

        def finish(self, status, detail):
            events.append(f"finish:{status}")

    kit = _kit(sam3=False)
    try:
        token = current_tool_call.set(_FakeCapture())
        try:
            res = kit.execute_tool("view_env", {"camera": "agentview"})
            assert not res.is_error
        finally:
            current_tool_call.reset(token)
        assert events == [
            "start:tool_computed",
            "result:rpent.tool_result",
            "finish:completed",
        ]
    finally:
        kit.close()


def test_cartesian_servo_pure_numpy():
    class ServoArm(CartesianServoMixin):
        def __init__(self, **limits):
            self._config = ControlConfig(**limits)
            self.coordinates = Coordinates(np.zeros(3), np.eye(3))
            self.tool_rotation = np.eye(3)
            self.pose = Measurement(np.zeros(3), np.eye(3), 0.5)
            self.actions, self.ended = [], False

        def ended_reason(self):
            return "truncated"

        def _measure_native(self):
            return self.pose

        def _pose_action(self, cur, xyz, rot):
            return np.r_[self._bounded_pose_step(cur, xyz, rot)]

        def _step(self, act):
            self.actions.append(act)
            rot = rotvec_to_rotmat(act[3:])
            self.pose = Measurement(
                self.pose.xyz + act[:3], rot @ self.pose.rotation, 0.5
            )

    assert rpy_of(rpy_to_rotmat([0.4, np.pi / 2, 0.2])) == [0.2, 1.571, 0.0]
    for xyz, rpy in (([0.06, 0.08, 0], None), (None, [0.0, 0.0, 0.45])):
        s = ServoArm()
        assert s.move_to(xyz, rpy).data["status"] == "reached" and len(s.actions) == 5

    lim = ServoArm(max_motion_steps=1)
    assert lim.move_to().is_error
    assert lim.move_to([0.1, 0, 0]).data["reason"] == "max_steps"
    lim.ended = True
    p, r = lim.pose.xyz, lim.pose.rotation
    r0 = lim._run_world_pose_servo(p, r, check_ended_first=False)
    r1 = lim._run_world_pose_servo(p, r, check_ended_first=True)
    assert r0.data["status"] == "reached" and r1.data["reason"] == "truncated"
    st = ServoArm(stall_steps=3)
    st._step = st.actions.append
    assert st.move_to([0.1, 0, 0]).data["reason"] == "stalled"
    gcases = ((0.5, None, 2), (0.0, "blocked", 2), (1.0, "max_steps", 4))
    for op, rsn, n in gcases:
        ga = ServoArm(settle_steps=2, max_gripper_steps=4)
        assert (
            ga._run_set_gripper(op).data.get("reason") == rsn and len(ga.actions) == n
        )
    for ended_first, expected in ((False, "reached"), (True, "partial")):
        ge = ServoArm(settle_steps=1, max_gripper_steps=4)
        ge._check_ended_first = ended_first
        ge._step = lambda _a, arm=ge: setattr(arm, "ended", True)
        res_ge = ge._run_set_gripper(0.5)
        assert res_ge.data["status"] == expected
        assert res_ge.data.get("reason") == ("truncated" if ended_first else None)

    class OffsetArm(ServoArm):
        _servo_xyz = staticmethod(lambda m: m.xyz + np.array([0.0, 0.0, -0.1]))

    off = OffsetArm(settle_steps=2, max_gripper_steps=4)
    off.pose = Measurement(np.array([0.0, 0.0, 0.5]), np.eye(3), 0.5)
    assert off._run_set_gripper(0.5).data["status"] == "reached"
    np.testing.assert_allclose(off.actions, 0, atol=1e-12)
    for kw in ({"xyz": [0.05, 0.0, 0.4]}, {"orientation_rpy": [0.0, 0.0, 0.2]}):
        assert off.move_to(**kw).data["status"] == "reached"
        np.testing.assert_allclose(off.pose.xyz, [0.05, 0.0, 0.5], atol=1e-12)
    off._check_cancelled = Mock(side_effect=RuntimeError("stop"))
    for fn in (lambda: off.move_to([0.2, 0.0, 0.4]), lambda: off._run_set_gripper(0.0)):
        with pytest.raises(RuntimeError, match="stop"):
            fn()


def test_readonly_batch_sam3_respects_tool_budget_and_concurrent_writer() -> None:
    mask = np.zeros((16, 16), bool)
    mask[2:6, 2:6] = True

    class _RecordingSam3:
        def __init__(self, *, fail_prompt: str | None = None) -> None:
            self.fail_prompt = fail_prompt
            self.single_calls: list[str | None] = []
            self.batch_calls: list[list[str]] = []

        def segment(
            self, _png, *, text_prompt=None, point=None, min_score=0.2
        ) -> Sam3Result:
            self.single_calls.append(text_prompt)
            if text_prompt == self.fail_prompt:
                raise TimeoutError("sam3 timeout")
            return Sam3Result(found=True, mask=mask, score=0.9, box=[2, 2, 6, 6])

        def segment_texts(self, _png, prompts, *, min_score=0.2) -> list[Sam3Result]:
            self.batch_calls.append(list(prompts))
            if self.fail_prompt in prompts:
                raise TimeoutError("sam3 timeout")
            return [
                Sam3Result(found=True, mask=mask, score=0.9, box=[2, 2, 6, 6])
                for _ in prompts
            ]

    sam1 = _RecordingSam3(fail_prompt="plate")
    kit1 = RolloutToolkit(
        adapter=FakeArm,
        instructions="x",
        sam3_client=sam1,
        runtime_kwargs={"env": NS(get_task_language=lambda: "lift")},
    )
    try:
        kit1.set_tool_budget(1)

        class _FakeStream:
            def __init__(self, chunks):
                self._chunks = chunks

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            def __aiter__(self):
                async def _gen():
                    for chunk in self._chunks:
                        yield chunk

                return _gen()

        chunk = NS(
            usage=None,
            choices=[
                NS(
                    finish_reason="tool_calls",
                    delta=NS(
                        content=None,
                        reasoning_content=None,
                        tool_calls=[
                            NS(
                                index=0,
                                id="c0",
                                function=NS(
                                    name="segment",
                                    arguments=_json.dumps({"prompt": "cup"}),
                                ),
                            ),
                            NS(
                                index=1,
                                id="c1",
                                function=NS(
                                    name="segment",
                                    arguments=_json.dumps({"prompt": "plate"}),
                                ),
                            ),
                        ],
                    ),
                )
            ],
        )

        async def _create(**_kwargs):
            return _FakeStream([chunk])

        client = NS(
            with_options=lambda **_kw: client,
            chat=NS(completions=NS(create=_create)),
        )
        res = asyncio.run(
            RolloutPlanner(client=client, model="m", max_parallel_read_calls=2).asolve(
                system_prompt="S", user_message="U", toolkit=kit1, max_turns=2
            )
        )
        assert res.stop_reason == "tool_limit"
        assert res.stats["tool_calls"] == 1
        assert kit1.tool_calls_used == 1
        assert kit1.service_errors == []
        assert sam1.batch_calls == []
        assert sam1.single_calls == ["cup"]
    finally:
        kit1.close()

    # Case 2b: budget>=2 with failing SAM3 batch propagates timeout to all admitted calls.
    sam_err = _RecordingSam3(fail_prompt="plate")
    kit_err = RolloutToolkit(
        adapter=FakeArm,
        instructions="x",
        sam3_client=sam_err,
        runtime_kwargs={"env": NS(get_task_language=lambda: "lift")},
    )
    try:
        kit_err.set_tool_budget(2)
        err_out = kit_err.execute_readonly_batch(
            [("segment", {"prompt": "cup"}), ("segment", {"prompt": "plate"})]
        )
        assert sam_err.batch_calls == [["cup", "plate"]]
        assert all(
            item.is_error and "sam3" in item.data["error"].lower() for item in err_out
        )
        assert len(kit_err.service_errors) == 2
    finally:
        kit_err.close()

    # Case 2: budget=2 with 3 segment calls -> only the 2 admitted prompts batch.
    sam2 = _RecordingSam3()
    kit2 = RolloutToolkit(
        adapter=FakeArm,
        instructions="x",
        sam3_client=sam2,
        runtime_kwargs={"env": NS(get_task_language=lambda: "lift")},
    )
    try:
        kit2.set_tool_budget(2)
        out = kit2.execute_readonly_batch(
            [
                ("segment", {"prompt": "cup"}),
                ("segment", {"prompt": "plate"}),
                ("segment", {"prompt": "bowl"}),
            ]
        )
        assert len(out) == 3
        assert "error" not in out[0].data and "error" not in out[1].data
        assert out[2].data.get("code") == "tool_limit"
        assert kit2.tool_calls_used == 2
        assert sam2.batch_calls == [["cup", "plate"]]
        assert sam2.single_calls == []
    finally:
        kit2.close()

    # Case 3: concurrent exclusive action during execute_readonly_batch must not deadlock.
    in_sam3 = threading.Event()
    release_sam3 = threading.Event()

    class _BlockingSam3(_RecordingSam3):
        def segment_texts(self, _png, prompts, *, min_score=0.2) -> list[Sam3Result]:
            in_sam3.set()
            assert release_sam3.wait(3)
            return super().segment_texts(_png, prompts, min_score=min_score)

    kit3 = RolloutToolkit(
        adapter=FakeArm,
        instructions="x",
        sam3_client=_BlockingSam3(),
        runtime_kwargs={"env": NS(get_task_language=lambda: "lift")},
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            batch = pool.submit(
                kit3.execute_readonly_batch,
                [("segment", {"prompt": "cup"}), ("segment", {"prompt": "plate"})],
            )
            assert in_sam3.wait(3)
            writer = pool.submit(
                kit3.execute_tool, "execute_actions", {"actions": [MOVE]}
            )
            with kit3._scheduler.condition:
                assert kit3._scheduler.condition.wait_for(
                    lambda: len(kit3._scheduler.pending) == 1, timeout=3
                )
            release_sam3.set()
            b_res = batch.result(timeout=3)
            w_res = writer.result(timeout=3)
            assert all(not r.is_error for r in b_res)
            assert not w_res.is_error
    finally:
        kit3.close()


def test_cartesian_servo_within_tolerance_on_stall_or_cap_counts_as_reached() -> None:
    class _OscillatingArm(CartesianServoMixin):
        def __init__(self, *, max_motion_steps: int) -> None:
            self._config = ControlConfig(
                max_motion_steps=max_motion_steps, stall_steps=3
            )
            self.coordinates = Coordinates(np.zeros(3), np.eye(3))
            self.tool_rotation = np.eye(3)
            self._idx = 0
            self.ended = False

        def ended_reason(self) -> str:
            return "truncated"

        def _measure_native(self) -> Measurement:
            offset = (
                0.02 if self._idx == 0 else (0.001 if self._idx % 2 == 1 else 0.0025)
            )
            return Measurement(
                xyz=np.array([offset, 0.0, 0.0]),
                rotation=np.eye(3),
                opening=1.0,
            )

        def _pose_action(
            self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
        ) -> np.ndarray:
            del current, xyz, rotation
            return np.zeros(7)

        def _step(self, action: np.ndarray) -> None:
            del action
            self._idx += 1

    stalled_within = _OscillatingArm(max_motion_steps=20)._run_world_pose_servo(
        np.zeros(3), np.eye(3)
    )
    assert stalled_within.data["status"] == "reached"
    assert "reason" not in stalled_within.data
    assert stalled_within.data["env_steps"] == 4

    capped_within = _OscillatingArm(max_motion_steps=2)._run_world_pose_servo(
        np.zeros(3), np.eye(3)
    )
    assert capped_within.data["status"] == "reached"
    assert "reason" not in capped_within.data
    assert capped_within.data["env_steps"] == 2


def test_episode_status_short_circuits_after_infrastructure_error() -> None:
    class _CrashingAfterFault(FakeArm):
        def native_success(self) -> bool:
            if self.infrastructure_error is not None:
                raise RuntimeError("simulator already crashed")
            return False

        def progress(self) -> float | None:
            if self.infrastructure_error is not None:
                raise RuntimeError("simulator already crashed")
            return 0.5

    kit = RolloutToolkit(
        runtime_kwargs={"env": NS(get_task_language=lambda: "pick cup")},
        adapter=_CrashingAfterFault,
        instructions="Move carefully.",
    )
    try:
        kit.adapter.record_failure({"action": "move_to", "message": "sim died"})
        status = kit.episode_status()
        assert status["done"] is True
        assert status["success"] is False
        assert status["truncated"] is False
        assert status["progress"] is None
        assert status["completion"] == {
            "status": "error",
            "reason": "infrastructure_error",
        }
        assert status["infrastructure_error"] == {
            "action": "move_to",
            "message": "sim died",
        }
    finally:
        kit.close()


def test_feedback_frame_version_camera_metadata_and_planner_guard_wiring() -> None:
    # F13: tool_cancelled and failed strict-JSON serialization must not advance frame version.
    kit = _kit()
    try:
        kit.cancel_active_and_wait()
        cancelled = kit.execute_tool("view_env", {"camera": "agentview"})
        assert cancelled.data.get("code") == "tool_cancelled"
        assert "coordinates" not in cancelled.data
        assert kit._last_sent_frame_version is None
        kit.resume_calls()

        orig_desc = kit.adapter.coordinate_description
        calls = {"n": 0}

        def _flaky_desc():
            calls["n"] += 1
            if calls["n"] == 1:
                return {**orig_desc(), "non_finite": float("nan")}
            return orig_desc()

        kit.adapter.coordinate_description = _flaky_desc
        bad = kit.execute_tool("view_env", {"camera": "agentview"})
        assert bad.is_error and "non-JSON" in bad.data["error"]
        assert kit._last_sent_frame_version is None

        good = kit.execute_tool("view_env", {"camera": "agentview"})
        assert not good.is_error and "coordinates" in good.data
        assert kit._last_sent_frame_version == 0
    finally:
        kit.close()

    # F15: initial_observation and execute_actions(observe=...) preserve CameraMetadata.
    kit_meta = _kit()
    try:
        init_res = kit_meta.initial_observation()
        init_meta = [meta for _, meta in init_res.iter_images()]
        assert [(m.camera, m.step, m.image_shape) for m in init_meta] == [
            ("agentview", 0, (16, 16)),
            ("wrist", 0, (16, 16)),
        ]
        act_res = kit_meta.execute_tool(
            "execute_actions", {"actions": [MOVE], "observe": "wrist"}
        )
        act_meta = [meta for _, meta in act_res.iter_images()]
        assert [(m.camera, m.step, m.image_shape) for m in act_meta] == [
            ("wrist", 1, (16, 16)),
        ]
    finally:
        kit_meta.close()

    # F17: RolloutPlanner(tool_guard_factory=PerceptionToolGuard) wired to RolloutToolkit.
    sam = Mock()
    kit_guard = _kit(sam3=False, sam3_client=sam)
    try:

        class _Stream:
            def __init__(self, chunk):
                self._chunk = chunk

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

            def __aiter__(self):
                async def _gen():
                    yield self._chunk

                return _gen()

        turn = {"i": 0}
        chunks = [
            NS(
                usage=None,
                choices=[
                    NS(
                        finish_reason="tool_calls",
                        delta=NS(
                            content=None,
                            reasoning_content=None,
                            tool_calls=[
                                NS(
                                    index=0,
                                    id="g0",
                                    function=NS(
                                        name="segment",
                                        arguments=_json.dumps({"prompt": "cup"}),
                                    ),
                                ),
                                NS(
                                    index=1,
                                    id="g1",
                                    function=NS(
                                        name="back_project",
                                        arguments=_json.dumps({"mask_id": "m_guess"}),
                                    ),
                                ),
                            ],
                        ),
                    )
                ],
            ),
            NS(
                usage=None,
                choices=[
                    NS(
                        finish_reason="stop",
                        delta=NS(
                            content="done", reasoning_content=None, tool_calls=None
                        ),
                    )
                ],
            ),
        ]

        async def _create(**_kwargs):
            idx = turn["i"]
            turn["i"] += 1
            return _Stream(chunks[idx])

        client = NS(
            with_options=lambda **_kw: client,
            chat=NS(completions=NS(create=_create)),
        )
        res = asyncio.run(
            RolloutPlanner(
                client=client,
                model="m",
                max_parallel_read_calls=2,
                tool_guard_factory=PerceptionToolGuard,
            ).asolve(
                system_prompt="S", user_message="U", toolkit=kit_guard, max_turns=3
            )
        )
        assert res.stop_reason == "planner_completed"
        assert kit_guard.tool_calls_used == 0
        assert not sam.segment.called and not sam.segment_texts.called
    finally:
        kit_guard.close()


def test_rollout_package_avoids_scipy_and_planner_imports() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, components.tools.rollout.toolkit, components.tools.rollout.servo, "
            "components.tools.rollout.schema, components.tools.rollout.prompts, "
            "components.tools.rollout.perception, components.tools.rollout.adapter, "
            "components.tools.rollout.actions, components.tools.rollout.guard; "
            "bad = [m for m in sys.modules if m == 'scipy' or m.startswith(('scipy.', 'rpent.planner'))]; "
            "assert not bad, bad",
        ],
        check=True,
    )
