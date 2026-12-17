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


"""Check the painting tool surface, calibrated waypoints and private terminal score."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from components.tools.r1.geometry import encode_png
from robots.robopaint import r1
from rpent.r1.server import EpisodeService, ExecuteRequest, OpenRequest
from rpent.r1.wire import unpack_execute_response


class _PaintingSimulator:
    def __init__(self):
        self.views = [np.full((720, 960, 3), p, np.uint8) for p in (254, 246)]
        self.reference = encode_png(np.full((725, 1024, 3), 127, np.uint8))
        self.position = [-0.080179, 0.450221, 0.061349]
        self.quaternion = [0, 0, 0, 1]
        self.attempt_actions = 0
        self.episode_ended = False
        self.terminal_result = None
        self.max_steps_per_attempt = 96
        self.last_info = {}
        self.action_message = "Action status=motion_complete."
        self.commands = []

    def get_task_language(self):
        return "Paint the reference."

    def step(self, name, arguments):
        self.commands.append((name, arguments))
        self.attempt_actions += 1
        if name == "SubmitPainting":
            self.episode_ended = True
            self.terminal_result = {
                "reward": 0.37,
                "reward_components": {"lab": 0.37},
                "canvas_sha256": "a" * 64,
                "termination_reason": "submit_painting",
            }
        return self.last_info

    def close(self):
        pass


def test_invalid_seed_does_not_launch_unity(monkeypatch):
    monkeypatch.setattr(
        r1, "LocalRoboPaintEnv", lambda *a, **kw: pytest.fail("launched Unity")
    )
    with pytest.raises(ValueError, match="seed"):
        with r1.open_episode({"seed": []}):
            pytest.fail("invalid seed opened a session")


@pytest.mark.parametrize("limit", [3, 16, 17])
def test_robopaint_uses_runtime_batch_limit_and_observe(limit, monkeypatch):
    simulator = _PaintingSimulator()
    monkeypatch.setattr(r1, "LocalRoboPaintEnv", lambda *args, **kwargs: simulator)
    with r1.open_episode({}, image_size=480, max_actions_per_call=limit) as toolkit:
        prompt, _ = toolkit.render_prompts()
        assert (
            f"Pack 8 to 16 waypoints into each batch when the {limit}-waypoint limit allows it."
            in prompt
        )
        opening = toolkit.initial_observation()
        assert len(opening.images) == 3
        assert opening.data["position_unit"] == "cm"
        assert opening.data["state"]["step"] == 0
        reference = io.BytesIO()
        Image.new("RGB", (480, 340), (127, 127, 127)).save(reference, format="PNG")
        assert opening.images[0] == reference.getvalue()
        assert opening.data["images"][0] == {"camera": "reference", "size": [340, 480]}
        view = toolkit.execute_tool("view_env", {"camera": "all"})
        assert view.data["position_unit"] == "cm"
        assert [image["size"] for image in view.data["images"]] == [[360, 480]] * 2
        assert [image["camera"] for image in view.data["images"]] == [
            "overhead",
            "side",
        ]
        arguments = {"actions": [{"action": "move_to", "xyz": [45.02, 8.02, 6.13]}]}
        invalid = toolkit.execute_tool(
            "execute_actions", {**arguments, "observe": "reference"}
        )
        assert invalid.is_error and "observe" in invalid.to_text()
        oversized = toolkit.execute_tool(
            "execute_actions", {"actions": arguments["actions"] * (limit + 1)}
        )
        assert oversized.is_error
        stroke = {**arguments["actions"][0], "duration_s": 11}
        too_long = toolkit.execute_tool(
            "execute_actions", {"actions": [stroke, stroke]}
        )
        assert too_long.is_error
        assert toolkit.infrastructure_error is None
        assert simulator.commands == []

        for observe, cameras in (
            ("none", []),
            ("side", ["side"]),
            ("all", ["overhead", "side"]),
        ):
            result = toolkit.execute_tool(
                "execute_actions", {**arguments, "observe": observe}
            )
            assert result.data["status"] == "ok", result.data
            assert result.data["position_unit"] == "cm"
            assert len(result.images) == len(cameras)
            assert [
                frame["camera"]
                for frame in result.data.get("observation", {}).get("images", [])
            ] == cameras
        assert [name for name, _ in simulator.commands] == ["MoveFlange"] * 3
        waypoint = json.loads(simulator.commands[0][1]["waypointsJson"])["waypoints"][0]
        assert waypoint["position_m"] == pytest.approx([-0.0802, 0.4502, 0.0613])


def test_motion_feedback_uses_the_last_waypoint_and_measured_flange(monkeypatch):
    simulator = _PaintingSimulator()
    simulator.action_message = "Action status=motion_not_reached."
    monkeypatch.setattr(r1, "LocalRoboPaintEnv", lambda *args, **kwargs: simulator)
    with r1.open_episode({}) as toolkit:
        result = toolkit.execute_tool(
            "execute_actions",
            {
                "actions": [
                    {"action": "move_to", "xyz": [44, -8, 16]},
                    {"action": "move_to", "xyz": [45, -7, 7.5]},
                ]
            },
        )
        assert result.data["feedback"]["commanded_target_xyz_cm"] == [45, -7, 7.5]
        assert result.data["feedback"]["measured_xyz_cm"] == [45.02, 8.02, 6.13]
        assert result.data["remaining_actions_in_attempt"] == 95


@pytest.mark.parametrize(
    "interruption", [None, "upward-progress", "completed-motion", "lateral-waypoint"]
)
def test_contact_retreat_requires_six_consecutive_stalls_in_model_payload(
    monkeypatch, interruption
):
    simulator = _PaintingSimulator()
    simulator.position = [0.0602, 0.0034, 0.0596]
    simulator.action_message = "Action status=contact_protection. Simulated time=1.0 s."
    monkeypatch.setattr(r1, "LocalRoboPaintEnv", lambda *args, **kwargs: simulator)
    host = EpisodeService("robopaint", r1.open_episode, timeout_s=60, options={})
    initial = host.open(
        OpenRequest(task={"task_name": "pelican", "seed": 107}), False, "canvas"
    )
    assert initial["image_cameras"] == ["reference", "overhead", "side"]
    assert [tool["function"]["name"] for tool in initial["tools"]] == [
        "view_env",
        "execute_actions",
        "submit_painting",
    ]
    assert (
        initial["tools"][1]["function"]["parameters"]["properties"]["actions"][
            "maxItems"
        ]
        == 32
    )
    assert "reward" not in initial

    def move(z_cm, *, y_cm=-6.02, lateral_waypoint=False):
        actions = [{"action": "move_to", "xyz": [0.34, y_cm, z_cm], "duration_s": 2.0}]
        if lateral_waypoint:
            actions.append(
                {"action": "move_to", "xyz": [2.34, y_cm, z_cm], "duration_s": 2.0}
            )
        packet = host.execute(
            "canvas",
            ExecuteRequest(name="execute_actions", arguments={"actions": actions}),
            True,
        )
        meta, _ = unpack_execute_response(packet.body)
        assert "0.339999" not in meta["text"]
        return json.loads(meta["text"])

    try:
        first = move(5.8)
        assert first["state"]["xyz"] == [0.34, -6.02, 5.96]
        assert "cm" in initial["initial_observation"]
        assert first["status"] == "contact_protection"

        # A sideways slip gives no upward progress. Use the measured XY on later retreats.
        simulator.position = [0.0623, 0.0034, 0.0595]
        for index in range(5):
            retreat = move(7.96, y_cm=-6.02 if index == 0 else -6.23)
            assert retreat["status"] == "contact_protection"
            assert "reason" not in retreat
            assert "at least 2 s" in retreat["feedback"]["protection"]
            assert len(simulator.commands) == index + 2

        if interruption == "upward-progress":
            simulator.position[2] = 0.062
            assert move(17, y_cm=-6.23)["status"] == "contact_protection"
        elif interruption == "completed-motion":
            contact_message = simulator.action_message
            simulator.action_message = "Action status=motion_complete."
            assert move(17, y_cm=-6.23)["status"] == "ok"
            simulator.action_message = contact_message
            assert move(5.8, y_cm=-6.23)["status"] == "contact_protection"
        elif interruption == "lateral-waypoint":
            assert move(17, y_cm=-6.23, lateral_waypoint=True)["status"] == (
                "contact_protection"
            )
        if interruption is not None:
            for _ in range(5):
                assert move(17, y_cm=-6.23)["status"] == "contact_protection"

        count = len(simulator.commands)
        blocked = move(17, y_cm=-6.23)
        assert blocked["status"] == "partial" and blocked["reason"] == "blocked"
        assert len(simulator.commands) == count + 1
        assert move(17, y_cm=-6.23)["reason"] == "blocked"
        assert len(simulator.commands) == count + 1
        assert "submit_painting" in blocked["feedback"]["protection"]
        submitted = host.execute(
            "canvas", ExecuteRequest(name="submit_painting"), False
        )
        assert submitted["done"] and not submitted["success"]
        assert submitted["reward"] == 0.37
        assert submitted["termination_reason"] == "submit_painting"
        assert "reward" not in json.loads(submitted["text"])
    finally:
        host.close()
