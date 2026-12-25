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

"""Unit tests for RPent refactored robots.rl modules."""

from __future__ import annotations

import numpy as np
import pytest

from robots.rl.geometry import (
    encode_png,
    map_box,
    map_pixel,
    surface_geometry,
    world_from_depth,
)
from robots.rl.protocol.conversation import (
    CompactionConfig,
    EpisodeConversation,
    count_image_tokens,
    file_id_for,
)
from robots.rl.toolkit import (
    ActionBatch,
    DualArmBatch,
    MobileBatch,
    PositionActionBatch,
    episode_tools,
    render_prompts,
)
from robots.rl.units import Centimeters, validate_relations


def test_centimeters_roundtrip():
    cm = Centimeters()
    args_m = cm.payload(
        {"xyz": [12.34, -56.78, 90.12], "orientation_rpy": [10.0, -20.0, 30.0]},
        to_model=False,
    )
    assert args_m["xyz"] == pytest.approx([0.1234, -0.5678, 0.9012])
    assert args_m["orientation_rpy"] == pytest.approx([10.0, -20.0, 30.0])
    out = cm.payload({"xyz": [0.1234, -0.5678, 0.9012], "step": 1}, to_model=True)
    assert out["xyz"] == pytest.approx([12.34, -56.78, 90.12])
    assert out["step"] == 1
    exact = cm.payload(
        {
            "xyz": [0.6014, -0.0044, 0.1501],
            "position_error_m": 0.0034,
            "finger_gap_m": 0.10034,
        },
        to_model=True,
    )
    assert exact["xyz"] == [60.14, -0.44, 15.01]
    assert exact["position_error_cm"] == 0.34
    assert exact["finger_gap_cm"] == 10.034
    with pytest.raises(ValueError):
        validate_relations("back_project", {"box": [50, 10, 20, 40]})


def test_geometry_backproject_and_png():
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb[40:80, 50:90] = (200, 100, 50)
    png = encode_png(rgb)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(file_id_for(png)) == 6
    assert count_image_tokens(png) > 0
    resized = encode_png(rgb, size=64)
    assert resized[:8] == b"\x89PNG\r\n\x1a\n"
    assert count_image_tokens(resized) == 64
    assert map_pixel([32, 32], (64, 64), (128, 128)) == [65, 65]
    assert map_box([16, 16, 48, 48], (64, 64), (128, 128)) == [32, 32, 96, 96]

    depth = np.full((64, 64), 1.5, dtype=np.float32)
    meta = {
        "intrinsic_K": [[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]],
        "extrinsic_cam2world": np.eye(4).tolist(),
    }
    pts = world_from_depth(depth, meta)
    assert pts.shape == (64, 64, 3)
    assert pts[32, 32] == pytest.approx([0.0, 0.0, 1.5], abs=1e-5)
    geom = surface_geometry(pts.reshape(-1, 3))
    assert geom is not None
    assert geom["world_xyz"][2] == pytest.approx(1.5, abs=1e-3)


@pytest.mark.parametrize(
    "env",
    ["libero", "robotwin", "robodojo", "metaworld", "robolab", "maniskill"],
)
def test_prompts_all_envs(env: str):
    sys_p, usr_m = render_prompts(env, reasoning=True, max_actions_per_call=3)
    assert sys_p.strip()
    assert usr_m.strip()


def test_action_batch_declarations():
    for cls in (ActionBatch, DualArmBatch, MobileBatch, PositionActionBatch):
        assert hasattr(cls(None), "execute_actions")


def test_metaworld_tool_declarations():
    tools = {t.name: t for t in episode_tools(None, "metaworld")}
    assert tools["view_env"].input_schema["properties"]["camera"]["enum"] == [
        "corner2",
        "gripperPOV",
        "all",
    ]
    desc = tools["execute_actions"].description
    assert "validated before any movement" in desc
    assert "Stop immediately" in desc
    assert "view_env" in desc
    action = {"action": "move_to", "xyz": [1, 2, 3]}
    tools["execute_actions"].validate_arguments({"actions": [action]})
    with pytest.raises(ValueError):
        tools["execute_actions"].validate_arguments(
            {"actions": [{**action, "orientation_rpy": [0, 0, 0]}]}
        )


def test_conversation_validation_retry_and_compaction():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "view_env",
                "description": "Render views",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cameras": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["cameras"],
                },
            },
        }
    ]
    conv = EpisodeConversation(
        system_prompt="SYS",
        user_message="TASK",
        initial_observation_text='{"step": 0}',
        tools=tools,
        environment="libero",
        compaction=CompactionConfig(
            max_messages=6, keep_messages=2, context_window=262144
        ),
    )
    assert conv.wire_messages()[0]["role"] == "system"
    assert conv.wire_messages()[1]["role"] == "user"

    conv.append_assistant(
        content=None,
        reasoning_content="thinking",
        tool_calls=[
            {
                "id": "c0",
                "type": "function",
                "function": {"name": "view_env", "arguments": "{}"},
            }
        ],
    )
    err_kind, err_msg, args, should_retry = conv.validate_or_retry(
        [{"id": "c0", "name": "view_env", "arguments": "{}"}]
    )
    assert err_kind is not None and should_retry is True and args is None
    assert "Fix the errors and try again." in conv.wire_messages()[-1]["content"]

    png = encode_png(np.zeros((32, 32, 3), dtype=np.uint8))
    for i in range(4):
        cid = f"call_{i}"
        conv.append_assistant(
            content=None,
            tool_calls=[
                {
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": "view_env",
                        "arguments": '{"cameras": ["agentview"]}',
                    },
                }
            ],
        )
        conv.append_tool_result(
            tool_name="view_env", tool_call_id=cid, text='{"ok": true}', images=[png]
        )

    assert conv.maybe_compact() is True
    msgs = conv.wire_messages()
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "TASK" in msgs[1]["content"]
    assert len(conv.messages) < 8


def test_binary_execute_framing_and_zero_base64_conversation():
    from robots.rl.protocol.wire import pack_execute_response, unpack_execute_response

    png1 = encode_png(np.full((32, 32, 3), 10, dtype=np.uint8))
    png2 = encode_png(np.full((32, 32, 3), 200, dtype=np.uint8))
    meta = {
        "text": '{"ok": true}',
        "done": False,
        "success": False,
        "truncated": False,
        "infrastructure_error": None,
        "sam3_service_errors": [],
    }
    packed = pack_execute_response(meta, [png1, png2])
    out_meta, out_imgs = unpack_execute_response(packed)
    assert out_meta == meta
    assert out_imgs == [png1, png2]

    # Empty image list roundtrip
    out_meta0, out_imgs0 = unpack_execute_response(pack_execute_response(meta, []))
    assert out_meta0 == meta
    assert out_imgs0 == []

    # EpisodeConversation keeps raw bytes without eager Base64, caches OpenAI wire once
    conv = EpisodeConversation(
        system_prompt="SYS",
        user_message="TASK",
        initial_observation_text="{}",
        tools=[],
        environment="libero",
    )
    conv.append_tool_result(
        tool_name="view_env", tool_call_id="c1", text="{}", images=[png1, png2]
    )
    lightweight = conv.wire_messages(inline_base64=False)
    urls = [
        part["image_url"]["url"]
        for msg in lightweight
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if part.get("type") == "image_url"
    ]
    assert len(urls) == 2
    assert all(u.startswith("rpent-image://") for u in urls)
    assert conv.images() == [png1, png2]

    openai_msgs_a = conv.wire_messages(inline_base64=True)
    openai_msgs_b = conv.wire_messages(inline_base64=True)
    assert openai_msgs_a[-1] is openai_msgs_b[-1]  # cached across turns
    assert openai_msgs_a[-1]["content"][2]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_harness_v2_centimeters_preserves_jaw_mm():
    cm = Centimeters()
    out = cm.payload(
        {
            "opening": 0.45,
            "jaw_mm": 36.2,
            "position_error_m": 0.0025,
            "left": {"opening": 0.5, "jaw_mm": 44.0, "pose": {"xyz": [0.1, -0.2, 0.3]}},
        },
        to_model=True,
    )
    assert out["jaw_mm"] == 36.2
    assert out["position_error_cm"] == 0.25
    assert out["left"]["jaw_mm"] == 44.0
    assert out["left"]["pose"]["xyz"] == [10.0, -20.0, 30.0]


@pytest.mark.parametrize(
    ("env", "expected_observe"),
    [
        ("libero", ["none", "all", "agentview", "wrist"]),
        ("robotwin", ["none", "all", "head", "left_wrist", "right_wrist"]),
        ("robodojo", ["none", "all", "cam_head", "cam_left_wrist", "cam_right_wrist"]),
        ("robolab", ["none", "all", "over_shoulder_left_camera", "wrist_cam"]),
        ("metaworld", ["none", "all", "corner2", "gripperPOV"]),
        ("maniskill", ["none", "all", "base_camera"]),
    ],
)
def test_harness_v2_observe_enum_and_prompts_all_envs(
    env: str, expected_observe: list[str]
):
    from robots.rl.toolkit import openai_tool_schemas

    tools = {t.name: t for t in episode_tools(None, env)}
    assert set(tools) == {"view_env", "segment", "back_project", "execute_actions"}
    observe_schema = tools["execute_actions"].input_schema["properties"]["observe"]
    assert observe_schema["enum"] == expected_observe

    # Schema rejects invalid observe values via EpisodeConversation.validate_or_retry
    sys_p, usr_m = render_prompts(
        env, reasoning=True, max_actions_per_call=3, include_jaw_mm=True
    )
    assert "Images are supplied only through view_env" not in sys_p
    assert "step=0" in sys_p
    assert "observe" in sys_p
    assert "jaw_mm" in sys_p
    sys_no_jaw, _ = render_prompts(env, include_jaw_mm=False)
    assert "jaw_mm" not in sys_no_jaw

    conv = EpisodeConversation(
        system_prompt=sys_p,
        user_message=usr_m,
        initial_observation_text="{}",
        tools=openai_tool_schemas(list(tools.values())),
        environment=env,
    )
    bad_action = (
        {"action": "set_gripper", "arm": "left", "opening": 0}
        if env in {"robotwin", "robodojo"}
        else {"action": "set_gripper", "opening": 0}
    )
    err_kind, _, _, _ = conv.validate_or_retry(
        [
            {
                "id": "c1",
                "name": "execute_actions",
                "arguments": {
                    "actions": [bad_action],
                    "observe": "invalid_camera_name",
                },
            }
        ]
    )
    assert err_kind == "tool_arguments"
    ok_kind, _, parsed, _ = conv.validate_or_retry(
        [
            {
                "id": "c2",
                "name": "execute_actions",
                "arguments": {
                    "actions": [bad_action],
                    "observe": expected_observe[-1],
                },
            }
        ]
    )
    assert ok_kind is None and parsed is not None
    assert parsed["observe"] == expected_observe[-1]


def test_harness_v2_f1_f2_f3_f5_toolkit_across_all_envs(monkeypatch):
    import io
    import json

    from PIL import Image

    from robots.rl.geometry import Coordinates
    from robots.rl.perception import RecordedPerception
    from robots.rl.toolkit import RLToolkit
    from robots.rl.units import CAMERAS
    from rpent.tools import ToolResult

    env_specs = {
        "libero": ((1024, 1024), (512, 512), False, 42.5),
        "metaworld": ((1024, 1024), (512, 512), False, 35.3),
        "maniskill": ((768, 1024), (384, 512), False, 36.0),
        "robolab": ((432, 768), (360, 640), False, 64.2),
        "robotwin": ((480, 640), (384, 512), True, {"left": 22.4, "right": 58.1}),
        "robodojo": ((480, 640), (384, 512), True, {"left": 18.0, "right": 88.0}),
        "real_franka": ((480, 640), (384, 512), False, 52.0),
        "real_dual_franka": (
            (480, 640),
            (384, 512),
            True,
            {"left": 40.0, "right": 60.0},
        ),
    }

    for env_name, (native_hw, expected_hw, is_dual, expected_jaw) in env_specs.items():
        cams = CAMERAS[env_name]

        class _FakeEnv:
            terminated = False
            truncated = False

            def get_task_language(self) -> str:
                return f"Do {env_name} task"

        class _FakePrimitives(RecordedPerception):
            cameras = cams

            def __init__(self, *, env, sam3_client, state, check_cancelled, **kwargs):
                self._init_perception(
                    env=env,
                    sam3_client=sam3_client,
                    state=state,
                    check_cancelled=check_cancelled,
                    max_episode_steps=100,
                )
                self.coordinates = Coordinates(
                    origin=np.zeros(3),
                    rotation=np.eye(3),
                    table_height_m=0.0,
                    version=0,
                )
                self._capture_calls = 0

            def _display_shape(self, native_shape: tuple[int, int]) -> tuple[int, int]:
                if env_name in {
                    "robolab",
                    "robotwin",
                    "robodojo",
                    "real_franka",
                    "real_dual_franka",
                }:
                    return self._aspect_display_shape(native_shape)
                return super()._display_shape(native_shape)

            def _refresh_coordinates(self):
                pass

            def native_success(self) -> bool:
                return bool(self.env.terminated)

            def measure(self):
                class _M:
                    def state(self):
                        return {
                            "pose": {
                                "xyz": [0.1, 0.2, 0.3],
                                "orientation_rpy": [3.142, 0.0, 0.0],
                            },
                            "opening": 0.5,
                        }

                return _M()

            def jaw_mm(self):
                return expected_jaw

            def robot_state(self):
                if is_dual:
                    return {
                        "left": {
                            "pose": {
                                "xyz": [0.1, 0.2, 0.3],
                                "orientation_rpy": [3.142, 0.0, 0.0],
                            },
                            "opening": 0.5,
                        },
                        "right": {
                            "pose": {
                                "xyz": [0.1, -0.2, 0.3],
                                "orientation_rpy": [3.142, 0.0, 0.0],
                            },
                            "opening": 0.8,
                        },
                    }
                return {
                    "pose": {
                        "xyz": [0.1, 0.2, 0.3],
                        "orientation_rpy": [3.142, 0.0, 0.0],
                    },
                    "opening": 0.5,
                    "finger_gap_m": 0.05,
                }

            def capture(self, camera: str):
                self._capture_calls += 1
                h, w = native_hw
                rgb = np.full((h, w, 3), 120, dtype=np.uint8)
                world = np.ones((h, w, 3), dtype=np.float32)
                return rgb, world, {"height": h, "width": w}

            def move_to(self, **kwargs):
                self.env_steps += 5
                return ToolResult(
                    data={
                        "status": "reached",
                        "env_steps": 5,
                        "position_error_m": 0.0012,
                        "rotation_error_rad": 0.004,
                        **({"arm": kwargs["arm"]} if "arm" in kwargs else {}),
                    }
                )

            def set_gripper(self, **kwargs):
                self.env_steps += 2
                return ToolResult(
                    data={
                        "status": "reached",
                        "env_steps": 2,
                        "opening_error": 0.01,
                        **({"arm": kwargs["arm"]} if "arm" in kwargs else {}),
                    }
                )

            def move_base(self, **kwargs):
                self.env_steps += 10
                self.coordinates = Coordinates(
                    origin=np.array([0.1, 0.0, 0.0]),
                    rotation=np.eye(3),
                    table_height_m=0.0,
                    version=self.coordinates.version + 1,
                )
                return ToolResult(
                    data={
                        "status": "commanded",
                        "env_steps": 10,
                        "displacement_initial_base_m": [0.1, 0.0, 0.0],
                        "yaw_change_rad": 0.0,
                        "mount_height_change_m": 0.0,
                        "translation_error_m": 0.002,
                    }
                )

        if env_name == "maniskill":
            from robots.rl.envs.maniskill import ManiSkillRLPrimitives

            _FakePrimitives.tool_profile = staticmethod(
                ManiSkillRLPrimitives.tool_profile
            )
            _FakePrimitives._display_shape = ManiSkillRLPrimitives._display_shape
            _FakePrimitives.tool_capabilities = {
                "gripper": True,
                "dual_arm": False,
                "segment": True,
                "rgb_cameras": cams,
                "depth_cameras": cams,
            }
        monkeypatch.setattr(
            "robots.rl.toolkit.primitive_owner", lambda _: _FakePrimitives
        )

        # 1) Default include_jaw_mm=False and image_size=None (F2 + F3 off + F5 opening)
        tk_off = RLToolkit(
            runtime_kwargs={"env": _FakeEnv(), "sam3_client": None},
            environment=env_name,
        )
        obs_off = tk_off.initial_observation()
        assert "coordinates" in obs_off.data
        assert obs_off.data["position_unit"] == "cm"
        assert len(obs_off.images) == len(cams)
        assert [item["camera"] for item in obs_off.data["images"]] == list(cams)
        for img_bytes, item in zip(obs_off.images, obs_off.data["images"], strict=True):
            assert item["size"] == list(expected_hw)
            with Image.open(io.BytesIO(img_bytes)) as pil:
                assert pil.size == (expected_hw[1], expected_hw[0])
        if is_dual:
            assert "jaw_mm" not in obs_off.data["state"]["left"]
            assert "jaw_mm" not in obs_off.data["state"]["right"]
        else:
            assert "jaw_mm" not in obs_off.data["state"]

        # 2) include_jaw_mm=True (F1 + F3 on + F5 observe)
        tk = RLToolkit(
            runtime_kwargs={"env": _FakeEnv(), "sam3_client": None},
            environment=env_name,
            include_jaw_mm=True,
        )
        obs = tk.initial_observation()
        assert "coordinates" in obs.data
        if is_dual:
            assert obs.data["state"]["left"]["jaw_mm"] == expected_jaw["left"]
            assert obs.data["state"]["right"]["jaw_mm"] == expected_jaw["right"]
        else:
            assert obs.data["state"]["jaw_mm"] == expected_jaw
            assert "finger_gap_cm" not in obs.data["state"]

        # Subsequent view_env omits coordinates and position_unit
        view = tk.execute_tool("view_env", {"camera": cams[0]})
        assert "coordinates" not in view.data
        assert "position_unit" not in view.data

        # K=3 execute_actions with observe="none" is compact (<700 chars) and omits coordinates
        if is_dual:
            actions = [
                {"action": "move_to", "arm": "left", "xyz": [10, 20, 30]},
                {"action": "set_gripper", "arm": "left", "opening": 0},
                {"action": "move_to", "arm": "right", "xyz": [10, -20, 30]},
            ]
        else:
            actions = [
                {"action": "move_to", "xyz": [10, 20, 30]},
                {"action": "set_gripper", "opening": 0},
                {"action": "move_to", "xyz": [10, 20, 35]},
            ]
        res_none = tk.execute_tool("execute_actions", {"actions": actions})
        assert "coordinates" not in res_none.data
        assert res_none.images == []
        assert "observation" not in res_none.data
        assert len(res_none.data["results"]) == 3
        for item in res_none.data["results"]:
            assert "pose" not in item and "terminated" not in item
        assert res_none.data["results"][0]["position_error_cm"] == pytest.approx(0.12)
        serialized = json.dumps(res_none.data, separators=(",", ":"))
        limit = 800 if is_dual else 700
        assert len(serialized) < limit, (
            f"{env_name} payload too large ({len(serialized)}): {serialized}"
        )

        # execute_actions with observe=<single_cam> returns latest step image
        target_cam = cams[-1]
        res_obs = tk.execute_tool(
            "execute_actions",
            {"actions": [actions[0]], "observe": target_cam},
        )
        assert len(res_obs.images) == 1
        assert res_obs.data["observation"]["camera"] == target_cam
        assert (
            res_obs.data["observation"]["step"] == res_obs.data["final_state"]["step"]
        )
        assert res_obs.data["observation"]["images"] == [
            {"camera": target_cam, "size": list(expected_hw)}
        ]

        # Invalid observe rejected cleanly by execute_tool
        bad_obs = tk.execute_tool(
            "execute_actions",
            {"actions": [actions[0]], "observe": "not_a_camera"},
        )
        assert "error" in bad_obs.data

        # Terminated episode skips observe image rendering
        tk._primitives.env.terminated = True
        res_term = tk.execute_tool(
            "execute_actions",
            {"actions": [actions[0]], "observe": target_cam},
        )
        assert res_term.images == []
        assert "observation" not in res_term.data


def test_harness_v2_dynamic_compaction_and_fallback():
    png0 = encode_png(np.full((512, 512, 3), 10, dtype=np.uint8))
    pngs = [
        encode_png(np.full((512, 512, 3), 20 + i * 20, dtype=np.uint8))
        for i in range(6)
    ]
    conv = EpisodeConversation(
        system_prompt="SYS",
        user_message="TASK",
        initial_observation_text='{"step": 0, "images": [{"camera": "agentview", "size": [512, 512]}]}',
        tools=[],
        environment="libero",
        initial_images=[png0],
        initial_image_cameras=["agentview"],
        compaction=CompactionConfig(
            strategy="dynamic",
            max_messages=None,
            max_tokens=1500,
            keep_messages=4,
            keep_recent_images=2,
            keep_recent_thinking=2,
            preserve_opening_images=True,
        ),
    )
    # Opening message carries step=0 image
    assert conv.images() == [png0]
    assert '<observation step="0" camera="agentview"' in str(conv.wire_messages()[1])

    for i, img in enumerate(pngs):
        cid = f"call_{i}"
        conv.append_assistant(
            content=None,
            reasoning_content=f"long reasoning step {i} " + ("x" * 200),
            tool_calls=[
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "view_env", "arguments": "{}"},
                }
            ],
        )
        conv.append_tool_result(
            tool_name="view_env",
            tool_call_id=cid,
            text=f'{{"step": {i + 1}}}',
            images=[img],
        )

    old_wire_snapshot = [dict(m) for m in conv.wire_messages()]
    old_first_tool_user_msg = conv.messages[2].wire[1]
    assert conv.maybe_compact() is True

    # Old wire dicts must NOT have been mutated in place
    assert old_first_tool_user_msg["content"][2]["type"] == "image_url"
    assert len(old_wire_snapshot) > 0

    # All 1 + 12 logical messages preserved (no text dropped)
    assert len(conv.messages) == 13
    # Opening image + last 2 intermediate images preserved (3 total)
    assert conv.images() == [png0, pngs[-2], pngs[-1]]
    image_url_parts = [
        part
        for msg in conv.wire_messages()
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if part.get("type") == "image_url"
    ]
    assert len(image_url_parts) == len(conv.images()) == 3

    # Older intermediate images replaced with [image omitted]
    omitted_count = sum(
        1
        for msg in conv.wire_messages()
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if part == {"type": "text", "text": "[image omitted]"}
    )
    assert omitted_count == 4

    # Only last 2 assistant messages retain reasoning_content
    assistants = [m for m in conv.messages if m.kind == "assistant"]
    assert all("reasoning_content" not in m.wire[0] for m in assistants[:-2])
    assert all("reasoning_content" in m.wire[0] for m in assistants[-2:])

    # Extreme pure-text overflow triggers base fallback cleanly (no infinite loop)
    conv.compaction = CompactionConfig(
        strategy="dynamic",
        max_messages=None,
        max_tokens=10,
        keep_messages=4,
        keep_recent_images=2,
        keep_recent_thinking=2,
        preserve_opening_images=True,
    )
    assert conv.maybe_compact() is True
    assert len(conv.messages) <= 6
    assert conv.messages[0].kind == "opening"
    assert conv.messages[0].images == (png0,)
    # Lossless full_messages retains every turn and image across compaction events
    assert len(conv.full_messages) == 13
    assert len(conv.compaction_events) == 2
    assert len(conv.all_images_by_id()) == 7


def test_worker_open_gates_jaw_mm_prompt_for_gripperless_maniskill(monkeypatch):
    from robots.rl.geometry import Coordinates
    from robots.rl.perception import RecordedPerception
    from robots.rl.pool.worker import _WorkerSessionHost

    class _FakeEnv:
        terminated = False
        truncated = False

        def get_task_language(self) -> str:
            return "Draw an SVG shape"

    def _make_primitives(has_gripper: bool):
        class _FakeManiSkillPrimitives(RecordedPerception):
            cameras = ("base_camera",)
            tool_capabilities = {
                "gripper": has_gripper,
                "dual_arm": False,
                "segment": has_gripper,
                "rgb_cameras": ("base_camera",),
                "depth_cameras": ("base_camera",),
            }

            def __init__(self, *, env, sam3_client, state, check_cancelled, **kwargs):
                self._init_perception(
                    env=env,
                    sam3_client=sam3_client,
                    state=state,
                    check_cancelled=check_cancelled,
                    max_episode_steps=100,
                )
                self.coordinates = Coordinates(
                    origin=np.zeros(3),
                    rotation=np.eye(3),
                    table_height_m=0.0,
                    version=0,
                )

            def native_success(self) -> bool:
                return False

            def robot_state(self):
                return {
                    "pose": {"xyz": [0.1, 0.2, 0.3], "orientation_rpy": [0.0, 0.0, 0.0]}
                }

            def capture(self, camera: str):
                rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
                world = np.ones((64, 64, 3), dtype=np.float32)
                return rgb, world, {"height": 64, "width": 64}

        return _FakeManiSkillPrimitives

    for has_gripper in (False, True):
        monkeypatch.setattr(
            "robots.rl.toolkit.primitive_owner",
            lambda _, g=has_gripper: _make_primitives(g),
        )
        host = _WorkerSessionHost(
            environment="maniskill",
            sam3_endpoint=None,
            sam3_timeout_s=1.0,
            assets_path=None,
            libero_type=None,
            gpu=None,
        )
        monkeypatch.setattr(host, "_build_env", lambda *a, **k: _FakeEnv())
        opened = host.open(
            {"task": {"task_name": "DrawSVG-v1", "seed": 0}, "include_jaw_mm": True}
        )
        assert ("jaw_mm" in opened["system_prompt"]) is has_gripper
        host.close()


def test_no_finish_tool_and_ironclad_completion_prompt_across_all_envs():
    from robots.rl.envs.registry import ENV_SPECS
    from robots.rl.toolkit import episode_tools, openai_tool_schemas, render_prompts

    for env_name, spec in ENV_SPECS.items():
        sys_prompt, _ = render_prompts(env_name, include_jaw_mm=True)
        if spec.action_kind == "painting":
            assert "Call `submit_painting` by itself" in sys_prompt
            painting_names = [
                "view_env",
                "execute_actions",
                "submit_painting",
            ]
            assert [
                tool.name for tool in episode_tools(None, env_name)
            ] == painting_names
            continue
        assert "A final reply ends an unfinished task." not in sys_prompt
        assert "NEVER stop calling tools" in sys_prompt
        assert "has NOT yet met the native success criteria" in sys_prompt
        tool_names = {
            t["function"]["name"]
            for t in openai_tool_schemas(episode_tools(None, env_name))
        }
        assert "finish" not in tool_names
        assert {"view_env", "segment", "back_project", "execute_actions"} <= tool_names


@pytest.mark.parametrize(
    "gripper_reason, should_continue",
    [
        ("blocked", True),
        ("opening_differs", True),
        ("binary_gripper", True),
        ("max_steps", False),
    ],
)
def test_execute_actions_gripper_partial_continuation_policy(
    monkeypatch, gripper_reason, should_continue
):
    from robots.rl.geometry import Coordinates
    from robots.rl.perception import RecordedPerception
    from robots.rl.toolkit import RLToolkit
    from rpent.tools import ToolResult

    class _FakeEnv:
        def get_task_language(self):
            return "pick and lift cube"

    class _FakePrimitives(RecordedPerception):
        cameras = ("agentview",)

        def __init__(self, **kwargs):
            self._init_perception(**kwargs)
            self.coordinates = Coordinates(
                origin=np.zeros(3), rotation=np.eye(3), table_height_m=0.0, version=0
            )
            self.calls = []

        def native_success(self):
            return False

        def robot_state(self):
            return {
                "pose": {"xyz": [0.1, 0.0, 0.2], "orientation_rpy": [3.14, 0.0, 0.0]},
                "opening": 0.4,
                "env_steps": self.env_steps,
            }

        def capture(self, camera):
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            world = np.ones((16, 16, 3), dtype=np.float32)
            return rgb, world, {"height": 16, "width": 16}

        def set_gripper(self, opening: float):
            self.calls.append(("set_gripper", opening))
            self.env_steps += 5
            return ToolResult(
                data={
                    "status": "partial",
                    "reason": gripper_reason,
                    "opening_error": -0.4,
                    "env_steps": 5,
                }
            )

        def move_to(self, xyz=None, orientation_rpy=None):
            self.calls.append(("move_to", xyz))
            self.env_steps += 5
            return ToolResult(
                data={
                    "status": "reached",
                    "env_steps": 5,
                    "position_error_m": 0.001,
                    "rotation_error_rad": 0.0,
                }
            )

    monkeypatch.setattr("robots.rl.toolkit.primitive_owner", lambda _: _FakePrimitives)
    tk = RLToolkit(
        environment="libero",
        runtime_kwargs={
            "env": _FakeEnv(),
            "sam3_client": None,
            "max_episode_steps": 10000,
        },
    )
    res = tk.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "set_gripper", "opening": 0.0},
                {"action": "move_to", "xyz": [10.0, 0.0, 35.0]},
            ]
        },
    ).data
    if should_continue:
        assert res["status"] == "completed"
        assert res["executed_count"] == 2
        assert res["stop_reason"] is None
        assert res["results"][0]["status"] == "partial"
        assert res["results"][0]["reason"] == gripper_reason
        assert res["results"][1]["action"] == "move_to"
        assert res["results"][1]["status"] == "reached"
    else:
        assert res["status"] == "stopped"
        assert res["executed_count"] == 1
        assert res["stop_reason"] == gripper_reason


def test_execute_actions_still_breaks_on_move_partial_and_error(monkeypatch):
    from robots.rl.geometry import Coordinates
    from robots.rl.perception import RecordedPerception
    from robots.rl.toolkit import RLToolkit
    from rpent.tools import ToolResult

    class _FakeEnv:
        def get_task_language(self):
            return "move test"

    class _StallPrimitives(RecordedPerception):
        cameras = ("agentview",)

        def __init__(self, **kwargs):
            self._init_perception(**kwargs)
            self.coordinates = Coordinates(
                origin=np.zeros(3), rotation=np.eye(3), table_height_m=0.0, version=0
            )

        def native_success(self):
            return False

        def robot_state(self):
            return {
                "pose": {"xyz": [0.1, 0.0, 0.2], "orientation_rpy": [3.14, 0.0, 0.0]},
                "opening": 1.0,
                "env_steps": self.env_steps,
            }

        def capture(self, camera):
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            world = np.ones((16, 16, 3), dtype=np.float32)
            return rgb, world, {"height": 16, "width": 16}

        def move_to(self, xyz=None, orientation_rpy=None):
            self.env_steps += 5
            return ToolResult(
                data={"status": "partial", "reason": "stalled", "env_steps": 5}
            )

        def set_gripper(self, opening: float):
            self.env_steps += 1
            return ToolResult(data={"status": "error", "error": "gripper_fault"})

    monkeypatch.setattr("robots.rl.toolkit.primitive_owner", lambda _: _StallPrimitives)
    tk = RLToolkit(
        environment="libero",
        runtime_kwargs={
            "env": _FakeEnv(),
            "sam3_client": None,
            "max_episode_steps": 10000,
        },
    )
    res_move = tk.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "move_to", "xyz": [10.0, 0.0, 35.0]},
                {"action": "set_gripper", "opening": 0.0},
            ]
        },
    ).data
    assert res_move["status"] == "stopped"
    assert res_move["executed_count"] == 1
    assert res_move["stop_reason"] == "stalled"

    res_err = tk.execute_tool(
        "execute_actions",
        {
            "actions": [
                {"action": "set_gripper", "opening": 0.0},
                {"action": "move_to", "xyz": [10.0, 0.0, 35.0]},
            ]
        },
    ).data
    assert res_err["status"] == "stopped"
    assert res_err["executed_count"] == 1
    assert res_err["stop_reason"] == "gripper_fault"


def test_prompt_optimizations_and_deduplication_across_all_envs():
    from robots.rl.envs.registry import ENV_SPECS
    from robots.rl.toolkit import render_prompts

    fixed_base_envs = (
        "libero",
        "robotwin",
        "robodojo",
        "robolab",
        "metaworld",
        "maniskill",
    )

    for env_name, spec in ENV_SPECS.items():
        sys_prompt, _ = render_prompts(env_name, reasoning=True, include_jaw_mm=True)
        # P0: no stale 500-step hardcoding anywhere
        assert "500 native steps" not in sys_prompt
        if spec.action_kind == "painting":
            assert "near the opening pose, +X points upper left" in sys_prompt
            assert "Call `submit_painting` by itself" in sys_prompt
            assert "Keep thinking concise and act-then-observe." in sys_prompt
            no_reasoning, _ = render_prompts(env_name, reasoning=False)
            assert "Call the next tool directly" in no_reasoning
            assert "Action interface:" not in sys_prompt
            continue
        # P0: anti-truncation constraint against lengthy derivations
        assert "Keep thinking concise and act-then-observe." in sys_prompt
        assert (
            "Never spend long derivations proving exact contact geometry or rotation matrices."
            in sys_prompt
        )
        # P1: single-copy compaction & no duplicated Action interface boilerplate
        assert sys_prompt.count("compaction") == 1
        assert "Action interface:" not in sys_prompt
        assert "Perception does not advance physics." in sys_prompt
        # reasoning=False strips reasoning guidance cleanly
        sys_no_reason, _ = render_prompts(
            env_name, reasoning=False, include_jaw_mm=True
        )
        assert "Keep thinking concise and act-then-observe." not in sys_no_reason
        assert (
            "Never spend long derivations proving exact contact geometry or rotation matrices."
            not in sys_no_reason
        )
        assert (
            "Call the next tool directly without reasoning or explanatory text."
            in sys_no_reason
        )

    # P1: mobile-base frame-change prose is omitted on fixed-base environments
    for env_name in fixed_base_envs:
        sys_prompt, _ = render_prompts(env_name, reasoning=True)
        assert "mobile base" not in sys_prompt.lower()
        assert "no base, lift" not in sys_prompt.lower()
        assert "no exposed base or lift" not in sys_prompt.lower()
        assert "no base or lift action" not in sys_prompt.lower()

    # P1: maniskill parity (Robot:, 0.4 cm from 0.004 metres, table_height_above_base_cm, conditional dual-arm)
    ms_prompt, _ = render_prompts("maniskill", reasoning=True)
    assert "Robot:" in ms_prompt
    assert "table_height_above_base_cm" in ms_prompt
    assert "0.4 cm" in ms_prompt
    assert "When two arms are present," in ms_prompt

    # P2: metaworld uniform Robot: prefix and no duplicated general.md axis/opening boilerplate
    mw_prompt, _ = render_prompts("metaworld", reasoning=True)
    assert "You control a fixed-base" not in mw_prompt
    assert "Robot: one fixed-base 4-DoF Sawyer arm" in mw_prompt
    assert "pass xyz only to move_to" in mw_prompt
