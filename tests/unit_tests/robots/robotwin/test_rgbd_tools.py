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

"""RoboTwin's generic RGB-D tools through the runtime and toolkit entry points."""

import io
from argparse import ArgumentParser
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from components.models.lingbot.client import LingBotWebSocketTransport
from components.models.lingbot.contracts import vla_runtime_contract
from components.models.sam3.server import Sam3Facade, Sam3Result, _encode_mask_png
from components.sim.robotwin.contracts import ROBOTWIN_CAMERA_NAMES
from robots.robotwin import robot_spec
from robots.robotwin.robot_spec import get_robot_spec, get_toolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.robots import runtime
from rpent.utils.logging import init_output_dir


class _CameraEnv:
    """Each rendered RGB and camera pose identifies its camera and capture."""

    def __init__(self):
        self.offset = 0
        self.renders = 0
        self.server_meta = {"task_name": "place_object"}
        self.last_reset_info = {"actual_seed": 7}
        self.last_info = {"episode_status": {"eval_success": False}, "robot_state": {}}

    def get_task_language(self):
        return "Place the object."

    def render_camera(self, camera, *, depth):
        assert depth
        self.renders += 1
        value = self.offset + 10 * ROBOTWIN_CAMERA_NAMES.index(camera)
        z = np.full((4, 6), 2.0, dtype=np.float32)
        z[0, 0] = 0
        return np.full((4, 6, 3), value, dtype=np.uint8), z

    def get_camera_meta(self, camera):
        x = self.offset + 10 * ROBOTWIN_CAMERA_NAMES.index(camera)
        return {
            "width": 6,
            "height": 4,
            "intrinsic_K": [[2, 0, 1], [0, 2, 1], [0, 0, 1]],
            "cam2world_gl": [[0, -1, 0, x], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]],
        }


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            ["--sam3-endpoint", "http://127.0.0.1:8114"],
            "--sam3-endpoint requires --rgbd-tools",
        ),
        (
            ["--sam3-cuda-device", "0"],
            "--sam3-cuda-device requires --rgbd-tools",
        ),
        (
            ["--rgbd-tools", "--sam3-cuda-device", "0"],
            "--sam3-cuda-device requires SAM3_CHECKPOINT_PATH",
        ),
        (
            [
                "--rgbd-tools",
                "--sam3-endpoint",
                "http://127.0.0.1:8114",
                "--sam3-cuda-device",
                "0",
            ],
            "--sam3-cuda-device cannot be used with --sam3-endpoint",
        ),
    ],
)
def test_sam3_options_reject_conflicts(options, message, monkeypatch):
    monkeypatch.delenv("SAM3_CHECKPOINT_PATH", raising=False)
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, use_dashboard=True)
    args = parser.parse_args(options)

    with pytest.raises(ValueError, match=message):
        spec.validate_args(args)


def test_dashboard_sam3_failure_precedes_lingbot_connection(tmp_path, monkeypatch):
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, True)
    args = parser.parse_args(
        [
            "--rgbd-tools",
            "--am-endpoint",
            "ws://127.0.0.1:8000",
            "--sam3-endpoint",
            "http://127.0.0.1:8114",
        ]
    )
    spec.validate_args(args)
    shared_components = {
        item["name"]
        for item in spec.resolve_dashboard(args)["runtime_components"]
        if item["scope"] == "shared"
    }
    lingbot_handshake = Mock(return_value=vla_runtime_contract())
    monkeypatch.setattr(robot_spec, "_wait_for_tcp", Mock())
    monkeypatch.setattr(
        LingBotWebSocketTransport, "get_server_metadata", lingbot_handshake
    )
    monkeypatch.setattr(
        runtime, "wait_for_ready", Mock(side_effect=TimeoutError("SAM3 unavailable"))
    )

    with pytest.raises(RuntimeError, match=r"\[sam3\].*SAM3 unavailable"):
        spec.init_runtime(args, tmp_path, NullDashboardEventSink(), shared_components)

    lingbot_handshake.assert_not_called()


def test_rgbd_without_sam3_reads_depth_only(tmp_path, monkeypatch):
    monkeypatch.delenv("SAM3_CHECKPOINT_PATH", raising=False)
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.set_defaults(output_dir=tmp_path, memory_dir=tmp_path / "memory")
    args = parser.parse_args(
        ["--task-name", "place_object", "--seed", "7", "--rgbd-tools"]
    )
    spec.validate_args(args)
    config = spec.parse_config(args)
    assert not config.prompt_vars["sam3_enabled"]
    assert "sam3" not in {
        item["name"] for item in spec.resolve_dashboard(args)["runtime_components"]
    }
    init_output_dir(tmp_path)
    toolkit = get_toolkit(
        config=config,
        dashboard_events=NullDashboardEventSink(),
        runtime_kwargs={"env": _CameraEnv(), "model": Mock(), "seed": 7},
        state_output_dir=tmp_path,
    )
    try:
        names = {definition.name for definition in toolkit.list_tools()}
        assert {"sample_world_xyz", "query_world_map", "segment"}.isdisjoint(names)
        result = toolkit.execute_tool(
            "back_project",
            {
                "camera": "head",
                "selection": {"image_shape": [4, 6], "points_rc": [[3, 5]]},
            },
        )
        assert result.data["samples_xyz"] == [[2, 7, 2]]
    finally:
        toolkit.close()


def test_registered_tools_use_the_recorded_camera_and_step(
    tmp_path, monkeypatch, make_server_and_client
):
    monkeypatch.delenv("SAM3_CHECKPOINT_PATH", raising=False)
    spec = get_robot_spec()
    parser = ArgumentParser()
    spec.add_cli_args(parser, False)
    parser.set_defaults(output_dir=tmp_path, memory_dir=tmp_path / "memory")
    args = parser.parse_args(
        ["--task-name", "place_object", "--seed", "7", "--rgbd-tools"]
    )
    init_output_dir(tmp_path)
    env = _CameraEnv()
    events = NullDashboardEventSink()
    mask = np.zeros((4, 6), dtype=bool)
    mask[:, 3:] = True
    infer = Mock(
        return_value=Sam3Result(
            found=True,
            score=0.9,
            mask_shape=[4, 6],
            mask_png_base64=_encode_mask_png(mask),
        )
    )
    monkeypatch.setattr(Sam3Facade, "_load", lambda self, checkpoint: None)
    monkeypatch.setattr(Sam3Facade, "_segment_bytes", infer)
    with make_server_and_client(Sam3Facade("offline"), "socket") as rpc:
        args.sam3_endpoint = f"socket://{rpc.host}:{rpc.port}"
        spec.validate_args(args)
        config = spec.parse_config(args)
        assert (
            config.prompt_vars["generic_tools"] and config.prompt_vars["sam3_enabled"]
        )
        assert "sam3" in {
            item["name"] for item in spec.resolve_dashboard(args)["runtime_components"]
        }
        owned, clients = spec.init_runtime(args, tmp_path, events, {"sam3"})
        assert owned == [] and set(clients) == {"sam3_client"}
        toolkit = get_toolkit(
            config=config,
            dashboard_events=events,
            runtime_kwargs={**clients, "env": env, "model": Mock(), "seed": 7},
            state_output_dir=tmp_path,
        )
        names = {definition.name for definition in toolkit.list_tools()}
        assert {"back_project", "segment"} <= names
        assert {"sample_world_xyz", "query_world_map"}.isdisjoint(names)

        env.offset = 100
        toolkit.execute_tool("render", {})
        selection = {
            "image_shape": [4, 6],
            "points_rc": [[3, 5], [0, 0]],
        }
        for i, camera in enumerate(ROBOTWIN_CAMERA_NAMES):
            projected = toolkit.execute_tool(
                "back_project", {"camera": camera, "step": 0, "selection": selection}
            ).data
            assert projected["samples_xyz"] == [[10 * i + 2, 7, 2], None]
        latest = toolkit.execute_tool(
            "back_project", {"camera": "left_wrist", "selection": selection}
        ).data
        assert latest["step"] == 1 and latest["samples_xyz"] == [[112, 7, 2], None]

        result = toolkit.execute_tool(
            "segment",
            {"camera": "left_wrist", "step": 0, "image_shape": [4, 6], "point": [3, 5]},
        )
        assert infer.call_args.kwargs["point"] == [3, 5]
        assert Image.open(io.BytesIO(infer.call_args.args[0])).getpixel((0, 0)) == (
            10,
            10,
            10,
        )
        assert result.data["world_frame_id"] == latest["world_frame_id"]
        assert result.data["world_xyz"] == [10.5, 6.0, 2.0]
        np.testing.assert_array_equal(
            toolkit.state.load(result.data["mask_artifact"], step=0), mask
        )
        assert (
            result.images
            and result.data["segment_artifact"] in toolkit.state.get(0).artifacts
        )
        assert result.data["segment_artifact"] not in toolkit.state.get(1).artifacts
        assert toolkit.state.latest_step == 1 and env.renders == 6
        toolkit.close()
