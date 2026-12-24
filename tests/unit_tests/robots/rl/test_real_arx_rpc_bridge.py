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

"""Single and dual ARX5 harnesses over HTTP, from RGB-D observations to controller feedback."""

from __future__ import annotations

import zlib
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Thread

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from robots.rl.envs.real_arx_rpc import ArxStation
from robots.rl.real_robot import run_real_arx
from robots.rl.toolkit import RLToolkit, episode_tools, openai_tool_schemas
from rpent.utils.rpc.http_rpc import HttpRpcServer

_CONFIGS = Path(run_real_arx.__file__).resolve().parents[1] / "configs"


def _serve(stack, handler):
    server = stack.enter_context(HttpRpcServer(("127.0.0.1", 0), handler))
    worker = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    worker.start()
    stack.callback(worker.join)
    stack.callback(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


@contextmanager
def _episode(config, arm):
    name = "real_dual_arx" if arm == "dual" else "real_arx"
    with (
        closing(ArxStation(config, arm, "task", allow_motion=True)) as env,
        closing(RLToolkit(environment=name, runtime_kwargs={"env": env})) as tk,
    ):
        yield env, tk


@dataclass
class FakeArxStation:
    """One test rig exposing the two arm endpoints and synchronized camera endpoint."""

    config: Path
    calls: list[tuple[str, str, dict]] = field(default_factory=list)
    poses: dict[str, dict] = field(default_factory=dict)
    views: dict[str, dict] = field(default_factory=dict)
    captures: list[set[str]] = field(default_factory=list)

    def dispatch(self, side: str, method: str, args: tuple, kwargs: dict) -> dict:
        if side == "cameras":
            assert method == "env.get_observation"
            selected = {name: self.views[name] for name in kwargs["views"]}
            self.captures.append(set(selected))
            return {"observation_id": "test", "poses": self.poses, "views": selected}
        if method == "env.observe":
            return self.poses[side]
        if method == "env.preview_interpolated_pose":
            assert kwargs["token"] == side
            return {"status": "prepared"}
        assert method in {"env.move_interpolated_pose", "env.set_gripper"}
        self.calls.append((side, method, kwargs))
        assert kwargs["token"] == side
        return {
            "ok": True,
            "command_sent": True,
            "control": {"ready": True, "token": side},
            "status": "completed",
        }


@pytest.fixture
def station(tmp_path: Path):
    """Serve an isolated station with a separate RPC connection per device."""
    rig = FakeArxStation(tmp_path / "eval.yaml")

    def pixels(shape, dtype):
        return np.frombuffer(zlib.compress(np.ones(shape, dtype).tobytes()), np.uint8)

    cameras = {}
    for name in ("head", "left_wrist", "right_wrist"):
        cameras[name] = {
            "serial": name,
            "size": [64, 48],
            "parent_from_camera": np.eye(4).tolist(),
        }
        rig.views[name] = {
            "serial": name,
            "intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24},
            "rgb_zlib": pixels((48, 64, 3), "u1"),
            "depth_m_zlib": pixels((48, 64), "<f4"),
        }

    arms = {}
    ports = {"left": "can1", "right": "can3"}
    with ExitStack() as stack:
        for side, port in ports.items():
            base = np.eye(4)
            base[:3, 3] = [0, 0.3 if side == "left" else -0.3, 0.18]
            arms[side] = {
                "endpoint": _serve(stack, partial(rig.dispatch, side)),
                "table_from_base": base.tolist(),
            }
            rig.poses[side] = {
                "schema": "rpent.arx5.status.v1",
                "arm": side,
                "arm_type": 0,
                "can_port": port,
                "tcp_frame": f"{side}_sdk_zero",
                "gripper_open_rad": 5,
                "gripper_closed_rad": 0,
                "control": {"ready": True, "token": side},
                "state": {
                    "tcp_xyz_m": [0.2, 0, 0.1],
                    "tcp_quaternion_xyzw": [0, 0, 0, 1],
                    "gripper_position_rad": 2.5,
                },
            }
        settings = yaml.safe_load((_CONFIGS / "real_arx.example.yaml").read_text())
        settings["can_ports"] = ports
        settings["inference"].update(model_name=None, model_url=None)
        rig.config.write_text(yaml.safe_dump(settings))
        (tmp_path / "station.yaml").write_text(
            yaml.safe_dump(
                {
                    "arms": arms,
                    "cameras": cameras,
                    "j6_to_tcp_m": [0.12, 0, 0],
                    "camera_endpoint": _serve(stack, partial(rig.dispatch, "cameras")),
                }
            )
        )
        yield rig


@pytest.mark.parametrize("prefix", ["real_", "real_dual_"])
def test_arx_matches_franka_tool_contract(prefix):
    arx = openai_tool_schemas(episode_tools(None, prefix + "arx"))
    franka = openai_tool_schemas(episode_tools(None, prefix + "franka"))
    assert arx == franka


@pytest.mark.parametrize("arm", ["left", "right", "dual"])
def test_actions_and_frames(station, arm):
    config, calls = station.config, station.calls
    dual = arm == "dual"
    with _episode(config, arm) as (_, tk):
        obs = tk.initial_observation()
        assert len(obs.images) == (3 if dual else 2)
        sources = (
            {"head", "left_wrist", "right_wrist"} if dual else {"head", f"{arm}_wrist"}
        )
        assert station.captures == [sources]
        state = obs.data["state"]
        if dual:
            np.testing.assert_allclose(state["right"]["pose"]["xyz"], [32, -30, 10])
            state = state["left"]
        np.testing.assert_allclose(state["pose"]["xyz"], [32, 30 if dual else 0, 10])
        assert state["opening"] == 0.5
        # The head camera is fixed in the table frame, 18 cm below the mounts.
        point = tk.execute_tool(
            "back_project",
            {
                "camera": "overview" if dual else "third_person",
                "step": 0,
                "pixel": [24, 32],
            },
        )
        expected_y = {"dual": 0, "left": -30, "right": 30}[arm]
        np.testing.assert_allclose(
            point.data["world_xyz"], [0, expected_y, 82], atol=0.01
        )
        assert station.captures == [sources]
        target = {"arm": "left"} if dual else {}
        batch = tk.execute_tool(
            "execute_actions",
            {
                "observe": "all",
                "actions": [
                    {
                        "action": "move_to",
                        "xyz": [35, 30 if dual else 0, 10],
                        **target,
                    },
                    {"action": "set_gripper", "opening": 0, **target},
                ],
            },
        )
        assert batch.data["status"] == "completed"
        assert batch.data["executed_count"] == 2
        assert len(batch.images) == len(sources)
        # Each recorded step fetches all cameras together. Reading views reuses that snapshot.
        assert station.captures == [sources] * 3
        assert [c[1] for c in calls] == [
            "env.move_interpolated_pose",
            "env.set_gripper",
        ]
        assert [c[0] for c in calls] == ["left" if dual else arm] * 2
        np.testing.assert_allclose(calls[0][2]["xyz"], [0.23, 0, 0.1], atol=1e-8)
        np.testing.assert_allclose(calls[0][2]["quaternion_xyzw"], [0, 0, 0, 1])
        assert calls[1][2]["mode"] == "close"
        assert not tk.solved()


def test_pad_center_tracks_measured_opening_in_both_directions(station):
    config, calls, poses = station.config, station.calls, station.poses
    settings = yaml.safe_load(config.read_text())
    settings["motion"].update(pad_shift_open_m=0.020, pad_shift_closed_m=0.030)
    config.write_text(yaml.safe_dump(settings))
    with _episode(config, "dual") as (env, tk):
        poses["left"]["state"]["gripper_position_rad"] = 5
        state = tk._primitives.robot_state()
        assert state["left"]["pose"]["xyz"][0] == pytest.approx(0.340)
        assert state["right"]["pose"]["xyz"][0] == pytest.approx(0.345)
        # At half travel the centre is 145 mm from J6. Tilt along the tool axis.
        rpy = [np.pi, 0.3, 0.1]
        target = np.array([0.20, -0.12, -0.08])
        result = tk._primitives.move_to(target.tolist(), rpy, arm="right")
        assert result.data["status"] == "ok" and len(calls) == 1
        params = calls[0][2]
        rotation = Rotation.from_euler("xyz", rpy).as_matrix()
        np.testing.assert_allclose(
            params["xyz"], target + [0, 0.30, 0] - rotation[:, 2] * 0.145, atol=1e-9
        )
        feedback = {
            "tcp_xyz_m": params["xyz"],
            "tcp_quaternion_xyzw": params["quaternion_xyzw"],
            "gripper_position_rad": 0,
        }
        error = env.pose_error(poses["right"], feedback, params)
        assert error.j6_m == pytest.approx(0)
        assert error.tcp_m == pytest.approx(0.005)
        measured, _ = tk._primitives._pose("right", poses["right"], feedback)
        np.testing.assert_allclose(
            env.coordinates.points(measured), target + rotation[:, 2] * 0.005, atol=1e-9
        )


def test_wrist_pose_uses_measured_j6_without_tcp_offset(station):
    config, calls, poses = station.config, station.calls, station.poses
    with closing(ArxStation(config, "right", "task")) as env:
        frames = env.capture()
        np.testing.assert_allclose(
            np.array(frames["wrist"][2]["extrinsic_cam2world"])[:3, 3],
            [0.2, -0.3, 0.28],
        )
        np.testing.assert_allclose(
            frames["third_person"][2]["extrinsic_cam2world"], np.eye(4)
        )
        poses["right"]["can_port"] = "can1"
        with pytest.raises(ValueError, match="controller"):
            env.capture()
    assert not calls
