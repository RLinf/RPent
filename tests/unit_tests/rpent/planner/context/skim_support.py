# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Skim histories, observations and deterministic encoder fixture."""

from __future__ import annotations

import base64
import copy
import io
import json

import numpy as np
import pytest
from PIL import Image

from robots.libero.context import LiberoSkimAdapter
from rpent.planner.context.skim.config import SkimConfig
from rpent.planner.context.skim.features import Features
from rpent.planner.context.skim.strategy import SkimSelectionStrategy
from rpent.tools import ToolResult


def _snapshot(step, **updates):
    return {
        "step": step,
        "terminated": False,
        "truncated": False,
        "state": {
            "robot0_eef_pos": [step / 100, 0, 0.2],
            "robot0_eef_quat": [0, 0, 0, 1],
            "robot0_gripper_qpos": [0.02, -0.02],
        },
        "artifacts": ["agentview_policy.png", "agentview.png", "wrist.png"],
        "task_language": "move the cup",
        "log": {
            "command": {
                "action": "move_to" if step % 2 == 0 else "move_pose",
                "xyz": [step / 100, 0, 0.2],
            },
            "result": {"ok": True},
            "elapsed_s": 0.2,
        },
        **updates,
    }


def _exec_pair(call_id, code, output):
    return [
        {"type": "custom_tool_call", "call_id": call_id, "name": "exec", "input": code},
        {"type": "custom_tool_call_output", "call_id": call_id, "output": output},
    ]


def _projection():
    return {
        "camera": "wrist",
        "step": 0,
        "world_xyz": [1, 2, 3],
        "image_size": [256, 256],
        "source_artifact": "wrist.png",
    }


def _history(kind="function_call"):
    out = io.BytesIO()
    Image.new("RGB", (9, 8), "white").save(out, format="PNG")
    image = {
        "type": "input_image",
        "image_url": "data:image/png;base64,"
        + base64.b64encode(out.getvalue()).decode(),
    }
    items = [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "move the cup; retain these instructions",
                }
            ],
        },
        {
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "opaque",
            "summary": [],
        },
        {
            "type": "function_call",
            "call_id": "memory",
            "name": "mcp__rpent__read_file",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "memory",
            "output": "Experience: grasp then lift. Never edit this memory.",
        },
    ]
    for step in range(8):
        items.extend(
            [
                {
                    "type": "message",
                    "role": "assistant",
                    "id": f"msg_{step}",
                    "content": [
                        {
                            "type": "output_text",
                            "text": f"Stage: moving the cup to the tray. Next: verify the approach at step {step}.",
                        }
                    ],
                },
                {
                    "type": kind,
                    "call_id": str(step),
                    "name": "mcp__rpent__view_env_state",
                    "arguments" if kind == "function_call" else "input": "{}",
                },
                {
                    "type": kind + "_output",
                    "call_id": str(step),
                    "output": [
                        {
                            "type": "input_text",
                            "text": ToolResult(data=_snapshot(step)).to_text(),
                        },
                        *[copy.deepcopy(image) for _ in range(3)],
                    ],
                },
            ]
        )
    return {
        "model": "test-model",
        "input": items,
        "stream": True,
        "tools": [{"type": "function", "name": "native-tool", "parameters": {}}],
        "reasoning": {"effort": "low", "summary": "auto"},
    }


@pytest.fixture
def session(monkeypatch):
    # The learned embedding service is the only substituted feature boundary.
    monkeypatch.setattr(Features, "_encode", lambda self, text: np.array([1.0, 0.0]))
    return SkimSelectionStrategy(SkimConfig(0.1, 0.1, 0.1), LiberoSkimAdapter())


def robot_strategy(robot, **options):
    from rpent.robots import get_robot_spec

    config = SkimConfig(0.1, 0.1, 0.1, **options)
    strategy = SkimSelectionStrategy(config, get_robot_spec(robot).skim_adapter())
    strategy.features.similarity = lambda a, b: float(bool(a and b))
    return strategy


def append_snapshot(items, call, snapshot, images, url):
    output = [{"type": "input_text", "text": json.dumps(snapshot)}]
    output.extend({"type": "input_image", "image_url": url} for _ in range(images))
    items.append(call)
    items.append(
        {"type": call["type"] + "_output", "call_id": call["call_id"], "output": output}
    )


def snapshot_at(request, step):
    return json.loads(request["input"][2 + 2 * step]["output"][0]["text"])


def put_snapshot(request, step, value):
    request["input"][2 + 2 * step]["output"][0]["text"] = json.dumps(value)


def _memory_request(path, body):
    request = _history()
    data = {"path": path, "size": len(body), "content": body}
    request["input"][2]["name"] = "mcp__rpent__read_text_file"
    request["input"][3]["output"] = json.dumps(data)
    return request, data
