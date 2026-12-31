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

"""Tests for PerceptionToolGuard seen-view tracking, mask-ID bindings, and lightweight imports."""

from __future__ import annotations

import subprocess
import sys

import pytest
from jsonschema import Draft202012Validator

from rpent.planner.rollout import PerceptionToolGuard, validate_tool_calls_batch


def _schema(name: str, *required: str) -> dict:
    props = {
        k: {"type": "string"}
        for k in ("prompt", "camera", "mask_id", "point", "box", "step")
    }
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": {k: {} for k in props},
                "required": list(required),
            },
        },
    }


class _GuardHarness:
    def __init__(
        self,
        *,
        tools: list[dict],
        initial_observation: str,
        image_cameras: list[str],
        readonly_tools: list[str],
        tool_guard: PerceptionToolGuard,
        max_parallel_read_calls: int = 1,
    ) -> None:
        self.validators = {
            t["function"]["name"]: Draft202012Validator(t["function"]["parameters"])
            for t in tools
        }
        self.readonly_tools = tuple(readonly_tools)
        self.max_parallel_read_calls = max_parallel_read_calls
        self.guard = tool_guard
        self.guard.on_opening(
            initial_observation,
            image_cameras,
            self.validators,
            self.readonly_tools,
            max_parallel_read_calls=max_parallel_read_calls,
        )

    def validate_or_retry_batch(self, calls: list[dict]):
        return validate_tool_calls_batch(
            calls,
            self.validators,
            readonly_tools=self.readonly_tools,
            max_parallel_read_calls=self.max_parallel_read_calls,
            tool_guard=self.guard,
        )


def _make_conv(
    *,
    tools: list[dict] | None = None,
    initial_observation: str = '{"step":0,"images":[{"camera":"top"}]}',
    image_cameras: list[str] | None = None,
    readonly_tools: list[str] | None = None,
    tool_guard: PerceptionToolGuard,
    max_parallel_read_calls: int = 1,
) -> _GuardHarness:
    return _GuardHarness(
        tools=tools
        or [_schema("segment"), _schema("back_project"), _schema("execute_actions")],
        initial_observation=initial_observation,
        image_cameras=["top"] if image_cameras is None else image_cameras,
        readonly_tools=["segment", "back_project"]
        if readonly_tools is None
        else readonly_tools,
        tool_guard=tool_guard,
        max_parallel_read_calls=max_parallel_read_calls,
    )


def _res(c: _GuardHarness, name: str, cid: str, text: str) -> None:
    del cid
    c.guard.on_tool_result(name, text, is_readonly=name in c.readonly_tools)


def test_perception_tool_guard_mask_view_and_lightweight_import():
    c = _make_conv(
        max_parallel_read_calls=2,
        tool_guard=PerceptionToolGuard(enforce_seen_views=True),
    )
    seg = {"name": "segment", "arguments": {"camera": "top", "point": [5, 4]}}
    bp = {"name": "back_project", "arguments": {"mask_id": "m"}}
    assert c.validate_or_retry_batch([seg, bp])[0] == "tool_unknown_mask_id"
    assert c.validate_or_retry_batch([seg])[0] is None
    _res(c, "segment", "s", '{"mask_id":"m","camera":"top","step":0}')
    assert c.validate_or_retry_batch([seg, bp])[0] is None
    for extra in ({"camera": "front"}, {"step": 1}):
        v = _make_conv(
            max_parallel_read_calls=2,
            tool_guard=PerceptionToolGuard(enforce_seen_views=True),
        )
        _res(v, "segment", "s", '{"mask_id":"m","camera":"top","step":0}')
        assert (
            v.validate_or_retry_batch(
                [{"name": "back_project", "arguments": {"mask_id": "m", **extra}}]
            )[0]
            == "tool_arguments"
        )
    txt_front = {"name": "segment", "arguments": {"prompt": "cup", "camera": "front"}}
    assert c.validate_or_retry_batch([txt_front])[0] is None
    old_txt = {
        "name": "segment",
        "arguments": {"prompt": "cup", "camera": "front", "step": 1},
    }
    assert (
        _make_conv(
            tool_guard=PerceptionToolGuard(enforce_seen_views=True)
        ).validate_or_retry_batch([old_txt])[0]
        == "tool_unseen_view"
    )

    bad = [
        ("segment", {"point": [4, 5], "camera": "front"}, "tool_unseen_view"),
        (
            "segment",
            {"prompt": "cup", "box": [0, 0, 5, 5], "camera": "front"},
            "tool_unseen_view",
        ),
        ("segment", {"mask_id": ["m"]}, "tool_arguments"),
        ("segment", {"step": True, "camera": "top"}, "tool_arguments"),
        ("segment", {"step": [0], "camera": "top"}, "tool_arguments"),
        ("segment", {"camera": ["top"]}, "tool_arguments"),
        ("segment", '{"point":[1,NaN]}', "tool_arguments"),
    ]
    for name, args, err in bad:
        v = _make_conv(tool_guard=PerceptionToolGuard(enforce_seen_views=True))
        assert v.validate_or_retry_batch([{"name": name, "arguments": args}])[0] == err

    # default_camera prefers explicit schema default, then opening_cameras[0], then enum.
    cam_enum_tool = {
        "type": "function",
        "function": {
            "name": "back_project",
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {"type": "string", "enum": ["front", "wrist"]}
                },
            },
        },
    }
    wrist_guard = PerceptionToolGuard(enforce_seen_views=True)
    wrist_conv = _make_conv(
        tools=[cam_enum_tool],
        initial_observation='{"step":0,"images":[{"camera":"wrist"}]}',
        image_cameras=["wrist"],
        readonly_tools=["back_project"],
        tool_guard=wrist_guard,
    )
    assert wrist_guard.default_camera == "wrist"
    assert (
        wrist_conv.validate_or_retry_batch([{"name": "back_project", "arguments": {}}])[
            0
        ]
        is None
    )

    cam_default_tool = {
        "type": "function",
        "function": {
            "name": "back_project",
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {
                        "type": "string",
                        "enum": ["front", "wrist"],
                        "default": "front",
                    }
                },
            },
        },
    }
    def_guard = PerceptionToolGuard()
    _make_conv(
        tools=[cam_default_tool],
        readonly_tools=["back_project"],
        tool_guard=def_guard,
    )
    assert def_guard.default_camera == "front"

    # Historical views and boolean steps must not regress or corrupt latest_step.
    hist_guard = PerceptionToolGuard(enforce_seen_views=True)
    hist_conv = _make_conv(tool_guard=hist_guard)
    _res(
        hist_conv,
        "execute_actions",
        "a1",
        '{"final_state":{"step":3},"observation":{"step":3,"images":[{"camera":"top"}]}}',
    )
    assert hist_guard.latest_step == 3
    _res(
        hist_conv,
        "view_env",
        "v0",
        '{"step":0,"images":[{"camera":"wrist"}]}',
    )
    assert hist_guard.latest_step == 3
    assert (0, "wrist") in hist_guard.seen_views and (3, "top") in hist_guard.seen_views
    assert (
        hist_conv.validate_or_retry_batch(
            [{"name": "segment", "arguments": {"prompt": "cup", "camera": "front"}}]
        )[0]
        is None
    )
    assert (
        hist_conv.validate_or_retry_batch(
            [{"name": "segment", "arguments": {"point": [1, 1], "camera": "top"}}]
        )[0]
        is None
    )
    _res(hist_conv, "execute_actions", "a2", '{"step":true}')
    assert hist_guard.latest_step == 3

    view_all_tool = {
        "type": "function",
        "function": {
            "name": "view_env",
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {
                        "type": "string",
                        "enum": ["front", "all"],
                        "default": "all",
                    }
                },
            },
        },
    }
    with pytest.raises(ValueError, match="View-acquisition tool"):
        _make_conv(
            tools=[view_all_tool],
            readonly_tools=["view_env"],
            tool_guard=PerceptionToolGuard(),
        )

    # Importing PerceptionToolGuard must stay free of heavy simulator/planner/imaging deps.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, rpent.planner.rollout.guard; "
            "forbidden = {'PIL', 'scipy', 'pydantic_ai', 'torch', 'mujoco'}; "
            "loaded = sorted(forbidden & set(sys.modules)); "
            "assert not loaded, loaded",
        ],
        check=True,
    )


def test_perception_tool_guard_defaults_enforce_views_and_masks_at_single_call():
    conv = _make_conv(
        max_parallel_read_calls=1,
        tool_guard=PerceptionToolGuard(),
    )
    assert (
        conv.validate_or_retry_batch(
            [{"name": "back_project", "arguments": {"mask_id": "m_guessed"}}]
        )[0]
        == "tool_unknown_mask_id"
    )
    assert (
        conv.validate_or_retry_batch(
            [
                {
                    "name": "back_project",
                    "arguments": {"camera": "front", "step": 0},
                }
            ]
        )[0]
        == "tool_unseen_view"
    )
    assert (
        conv.validate_or_retry_batch(
            [
                {
                    "name": "segment",
                    "arguments": {"prompt": "cup", "camera": "front"},
                }
            ]
        )[0]
        is None
    )
    # Explicit opt-out remains available for callers without seen-view enforcement.
    relaxed = _make_conv(
        max_parallel_read_calls=1,
        tool_guard=PerceptionToolGuard(enforce_seen_views=False),
    )
    assert (
        relaxed.validate_or_retry_batch(
            [
                {
                    "name": "back_project",
                    "arguments": {"camera": "front", "step": 0},
                }
            ]
        )[0]
        is None
    )


def test_perception_tool_guard_supports_observation_provider_cameras_and_latest_step_minus_one():
    guard = PerceptionToolGuard()
    seg_tool = {
        "type": "function",
        "function": {
            "name": "segment",
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {"type": "string"},
                    "prompt": {"type": "string"},
                    "point": {"type": "array"},
                    "step": {"type": "integer", "default": -1},
                },
            },
        },
    }
    conv = _make_conv(
        tools=[seg_tool],
        readonly_tools=["segment"],
        initial_observation='{"step": 0, "cameras": ["overview", "wrist"]}',
        image_cameras=[],
        tool_guard=guard,
    )
    assert (0, "overview") in guard.seen_views
    assert (0, "wrist") in guard.seen_views
    # step=-1 normalizes to latest_step=0.
    assert (
        conv.validate_or_retry_batch(
            [
                {
                    "name": "segment",
                    "arguments": {"camera": "overview", "point": [5, 5], "step": -1},
                }
            ]
        )[0]
        is None
    )
    # ObservationToolProvider view_env_state / move_to payloads report cameras under data["cameras"].
    guard.on_tool_result(
        "view_env_state",
        '{"step": 1, "cameras": ["overview", "wrist"]}',
        is_readonly=False,
    )
    assert guard.latest_step == 1
    assert (1, "overview") in guard.seen_views
    assert (
        conv.validate_or_retry_batch(
            [
                {
                    "name": "segment",
                    "arguments": {"camera": "overview", "point": [5, 5], "step": 1},
                }
            ]
        )[0]
        is None
    )


def test_perception_tool_guard_uses_per_tool_default_camera_for_depth_subset():
    seg_tool = {
        "type": "function",
        "function": {
            "name": "segment",
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {
                        "type": ["string", "null"],
                        "enum": ["wrist", "overview", None],
                    },
                    "prompt": {"type": ["string", "null"]},
                    "point": {"type": ["array", "null"]},
                    "step": {"type": ["integer", "null"]},
                },
            },
        },
    }
    bp_tool = {
        "type": "function",
        "function": {
            "name": "back_project",
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {"type": ["string", "null"], "enum": ["overview", None]},
                    "pixel": {"type": ["array", "null"]},
                    "step": {"type": ["integer", "null"]},
                },
            },
        },
    }
    # 1) Opening shows only "wrist" (not the depth camera "overview").
    guard = PerceptionToolGuard()
    conv = _make_conv(
        tools=[seg_tool, bp_tool],
        readonly_tools=["segment", "back_project"],
        initial_observation='{"step": 0, "images": [{"camera": "wrist"}]}',
        image_cameras=["wrist"],
        tool_guard=guard,
    )
    assert guard.tool_default_cameras["segment"] == "wrist"
    assert guard.tool_default_cameras["back_project"] == "overview"
    # segment(point=..., camera=None) defaults to "wrist" (seen) -> allowed.
    assert (
        conv.validate_or_retry_batch(
            [{"name": "segment", "arguments": {"point": [4, 4], "step": 0}}]
        )[0]
        is None
    )
    # back_project(camera=None) defaults to "overview" (unseen) -> blocked.
    assert (
        conv.validate_or_retry_batch(
            [{"name": "back_project", "arguments": {"pixel": [4, 4], "step": 0}}]
        )[0]
        == "tool_unseen_view"
    )
    # Once "overview" is revealed, back_project(camera=None) is allowed.
    _res(conv, "view_env", "v0", '{"step": 0, "images": [{"camera": "overview"}]}')
    assert (
        conv.validate_or_retry_batch(
            [{"name": "back_project", "arguments": {"pixel": [4, 4], "step": 0}}]
        )[0]
        is None
    )

    # 2) Opening shows both cameras; after step 1 only observes "wrist",
    # back_project(step=1, camera=None) must still check (1, "overview") -> blocked.
    guard2 = PerceptionToolGuard()
    conv2 = _make_conv(
        tools=[seg_tool, bp_tool],
        readonly_tools=["segment", "back_project"],
        initial_observation=(
            '{"step": 0, "images": [{"camera": "wrist"}, {"camera": "overview"}]}'
        ),
        image_cameras=["wrist", "overview"],
        tool_guard=guard2,
    )
    assert guard2.tool_default_cameras["segment"] == "wrist"
    assert guard2.tool_default_cameras["back_project"] == "overview"
    _res(
        conv2,
        "execute_actions",
        "a1",
        '{"final_state": {"step": 1}, "observation": {"step": 1, "images": [{"camera": "wrist"}]}}',
    )
    assert (
        conv2.validate_or_retry_batch(
            [{"name": "segment", "arguments": {"point": [4, 4], "step": 1}}]
        )[0]
        is None
    )
    assert (
        conv2.validate_or_retry_batch(
            [{"name": "back_project", "arguments": {"pixel": [4, 4], "step": 1}}]
        )[0]
        == "tool_unseen_view"
    )


def test_perception_tool_guard_handles_nested_selection_mask_id_and_latest_step():
    std_bp = {
        "type": "function",
        "function": {
            "name": "back_project",
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {"type": "string"},
                    "step": {"type": "integer"},
                    "selection": {"type": "object"},
                },
            },
        },
    }
    guard = PerceptionToolGuard(enforce_seen_views=True)
    conv = _make_conv(
        tools=[_schema("segment"), std_bp, _schema("move_to")],
        readonly_tools=["segment", "back_project"],
        initial_observation='{"step": 0, "cameras": ["top"]}',
        image_cameras=["top"],
        tool_guard=guard,
    )
    # Guessed nested selection.mask_id must be rejected with tool_unknown_mask_id.
    assert (
        conv.validate_or_retry_batch(
            [
                {
                    "name": "back_project",
                    "arguments": {
                        "camera": "front",
                        "step": -1,
                        "selection": {"mask_id": "m_guessed"},
                    },
                }
            ]
        )[0]
        == "tool_unknown_mask_id"
    )
    # Text-only segment on unseen camera "front" returns mask_id m_front at step 0.
    _res(conv, "segment", "s0", '{"mask_id": "m_front", "camera": "front", "step": 0}')
    # Follow-up standard back_project with nested selection.mask_id and step=-1 passes.
    assert (
        conv.validate_or_retry_batch(
            [
                {
                    "name": "back_project",
                    "arguments": {
                        "camera": "front",
                        "step": -1,
                        "selection": {"mask_id": "m_front"},
                    },
                }
            ]
        )[0]
        is None
    )
    # Mismatched camera or stale step=-1 after moving to step 1 is rejected.
    assert (
        conv.validate_or_retry_batch(
            [
                {
                    "name": "back_project",
                    "arguments": {
                        "camera": "top",
                        "step": -1,
                        "selection": {"mask_id": "m_front"},
                    },
                }
            ]
        )[0]
        == "tool_arguments"
    )
    _res(conv, "move_to", "m1", '{"step": 1, "cameras": ["top"]}')
    assert (
        conv.validate_or_retry_batch(
            [
                {
                    "name": "back_project",
                    "arguments": {
                        "camera": "front",
                        "step": -1,
                        "selection": {"mask_id": "m_front"},
                    },
                }
            ]
        )[0]
        == "tool_arguments"
    )
    assert (
        conv.validate_or_retry_batch(
            [
                {
                    "name": "back_project",
                    "arguments": {
                        "camera": "front",
                        "step": 0,
                        "selection": {"mask_id": "m_front"},
                    },
                }
            ]
        )[0]
        is None
    )
