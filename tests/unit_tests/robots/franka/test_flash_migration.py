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

"""Flash version migration through recorded RGB-D and startup boundaries."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from components.models.molmo.client import MolmoResult
from robots.franka.flash.common import GroundingError, fingerprint, validate_card
from robots.franka.flash.generate import generate
from robots.franka.flash.replay import replay
from robots.franka.runtime_config import get_robot_config_path
from robots.franka.toolkit import FrankaToolkit
from rpent.cli.main import main
from rpent.dashboard.events import NullDashboardEventSink


def _legacy_movement_card(version):
    return {
        "version": version,
        "robot": "franka",
        "task": "franka_t0",
        "human_verdict": "success",
        "requirements": fingerprint(),
        "plan": [
            {"source_step": 1, "action": "open_gripper", "arguments": {}},
            {
                "source_step": 2,
                "action": "move_delta",
                "arguments": {"delta_xyz": [0, 0, 0.05]},
                "anchor": {"camera": "third_person", "phrase": "object top"},
                "offset_xyz": [0, 0, 0.05],
            },
        ],
    }


@pytest.mark.parametrize("version", [1, 2], ids=["legacy", "only-version-edited"])
def test_legacy_movement_is_rejected_before_runtime_or_first_action(
    franka_recording, tmp_path, monkeypatch, capsys, version
):
    from robots.franka import env_client, robot_spec

    def unexpected(*args, **kwargs):
        pytest.fail(
            "legacy movement reached hardware, operator confirmation or an action"
        )

    monkeypatch.setattr(env_client, "FrankaEnvClient", unexpected)
    monkeypatch.setattr(robot_spec, "_init_runtime", unexpected)
    path = tmp_path / "legacy.json"
    card = _legacy_movement_card(version)
    path.write_text(json.dumps(card))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot=franka",
            "--planner=flash",
            "--task-id=0",
            f"--robot-config={get_robot_config_path()}",
            f"--flash-plan={path}",
            "--molmo-endpoint=http://localhost:1",
            f"--output-dir={tmp_path / 'output'}",
            "--memory-profile=local",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "regenerate from the source recording and review" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()

    toolkit = SimpleNamespace(
        execute_tool=unexpected,
        refresh_flash_state=unexpected,
        raise_if_cancelled=unexpected,
    )
    with pytest.raises(ValueError, match="legacy or unknown projection"):
        replay(toolkit, card, None, {}, human=unexpected)


@pytest.mark.parametrize(
    "fields",
    [
        {"foreground_replaced": False},
        {"depth_m": 0.6},
        {"depth_m": float("nan"), "foreground_replaced": True},
        {"depth_m": 0.6, "foreground_replaced": "false"},
    ],
)
def test_incomplete_depth_reference_is_rejected_before_replay(franka_recording, fields):
    card = _legacy_movement_card(2)
    move = card["plan"][1]
    move["projection"] = "foreground_rgbd"
    move["anchor"].update(fields)
    with pytest.raises(ValueError, match="depth_m.*foreground_replaced"):
        validate_card(card)


class ReplayEnv:
    def __init__(self, depth, meta):
        self.depth, self.meta = depth, meta
        self.pose = np.array([0, 0, 0.60, 0, 0, 0, 1.0])
        self.moves = []

    def get_robot_state(self):
        return {"raw_base_state": {"tcp_pose": self.pose.tolist()}}

    def get_camera_meta(self):
        return self.meta

    def get_observation(self):
        image = np.zeros((*self.depth.shape, 3), dtype=np.uint8)
        return {
            "main_images": image,
            "extra_view_images": image[None],
            "main_depths": self.depth,
            "extra_view_depths": self.depth[None],
        }

    def move_delta(self, delta):
        self.moves.append(delta.copy())
        self.pose[:3] += delta
        return {"ok": True}


def _generate(tmp_path, annotations, molmo=None):
    return generate(
        tmp_path / "run",
        annotations,
        robot="franka",
        task="franka_t0",
        molmo=molmo,
        human_verdict="success",
    )


def _toolkit(env, tmp_path):
    return FrankaToolkit(
        runtime_kwargs={"env": env, "task_description": "pick up the object"},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path / "replay",
    )


def test_regeneration_recomputes_offset_and_replay_reaches_recorded_target(
    franka_recording, record_franka_rgbd, tmp_path
):
    depth = np.full((10, 10), 0.60)
    depth[3:7, 3:7] = 0.55
    depth[6, 6] = 0.60
    metadata = {"intrinsic_K": [[100, 0, 6], [0, 100, 6], [0, 0, 1]]}
    record_franka_rgbd(depth, metadata=metadata, pose=[0, 0, 0.60, 0, 0, 0, 1])
    record_franka_rgbd(
        depth,
        metadata=metadata,
        pose=[0, 0, 0.65, 0, 0, 0, 1],
        command={"action": "move_delta", "delta_xyz": [0, 0, 0.05]},
    )
    run_dir = tmp_path / "run"
    original = {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    grounder = SimpleNamespace(ground=lambda *a: MolmoResult(True, (6, 6)))
    card = _generate(
        tmp_path,
        {"1": {"camera": "third_person", "phrase": "object top", "intent": "approach"}},
        grounder,
    )
    assert card["version"] == 2
    assert card["plan"][0]["projection"] == "foreground_rgbd"
    assert card["plan"][0]["anchor"]["foreground_replaced"] is True
    assert card["plan"][0]["anchor"]["depth_m"] == 0.55
    assert card["plan"][0]["reference_xyz"] == pytest.approx([0, 0, 0.55])
    assert card["plan"][0]["offset_xyz"] == pytest.approx([0, 0, 0.10])
    assert {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()} == original

    env = ReplayEnv(depth, franka_recording.load("camera_meta.json"))
    toolkit = _toolkit(env, tmp_path)
    try:
        answers = iter(["start", "success"])
        outcome = replay(
            toolkit,
            card,
            grounder,
            {"ee_pose_limit_min": [-1, -1, 0], "ee_pose_limit_max": [1, 1, 1]},
            human=lambda *a: next(answers),
        )
        assert outcome["done"]
        assert len(env.moves) == 1
        assert env.moves[0] == pytest.approx([0, 0, 0.05])
        assert env.pose[:3] == pytest.approx([0, 0, 0.65])
        assert toolkit.state.latest_record().command["action"] == "move_delta"
    finally:
        toolkit.stop_calls()


@pytest.mark.parametrize("source_col,live_col", [(7, 6), (6, 7)])
def test_flash_depth_edge_switch_requires_reselection(
    franka_recording, record_franka_rgbd, tmp_path, source_col, live_col, caplog
):
    # Both center pixels are 1 m away. Only column 6 sees the rim in its window.
    depth = np.ones((12, 12))
    depth[:, :5] = 0.94
    record_franka_rgbd(depth, pose=[0, 0, 0.60, 0, 0, 0, 1])
    record_franka_rgbd(
        depth,
        pose=[0, 0, 0.59, 0, 0, 0, 1],
        command={"action": "move_delta", "delta_xyz": [0, 0, -0.01]},
    )

    def selector(col):
        return SimpleNamespace(ground=lambda *a: MolmoResult(True, (col, 6)))

    card = _generate(
        tmp_path,
        {"1": {"camera": "third_person", "phrase": "cup rim", "intent": "approach"}},
        selector(source_col),
    )
    if source_col == 6:
        (warning,) = caplog.messages
        assert "source step 1" in warning
        assert "third_person" in warning and "cup rim" in warning
        assert "1.0 m" in warning and "0.94 m" in warning
    else:
        assert not caplog.messages

    workspace = {"ee_pose_limit_min": [-1, -1, 0], "ee_pose_limit_max": [1, 1, 1]}
    env = ReplayEnv(depth, franka_recording.load("camera_meta.json"))
    toolkit = _toolkit(env, tmp_path)
    try:
        with pytest.raises(GroundingError, match="foreground"):
            replay(
                toolkit, card, selector(live_col), workspace, human=lambda *a: "start"
            )
        assert not env.moves

        # A point directly on the rim can match a foreground estimate at its edge.
        retry_col = 4 if source_col == 6 else source_col
        answers = iter(["start", "success"])
        replay(
            toolkit,
            card,
            selector(live_col),
            workspace,
            grounding_agent=selector(retry_col),
            human=lambda *a: next(answers),
        )
        assert len(env.moves) == 1
        assert env.moves[0][2] == pytest.approx(-0.01)
    finally:
        toolkit.stop_calls()


@pytest.mark.parametrize("flag", ["aborted", "interrupted"])
def test_gripper_interruption_stops_flash_before_next_command(
    record_franka_rgbd, tmp_path, flag
):
    depth = np.ones((10, 10))
    record_franka_rgbd(depth)
    record_franka_rgbd(depth, command={"action": "set_gripper", "mode": "open"})
    record_franka_rgbd(depth, command={"action": "set_gripper", "open": False})
    card = _generate(tmp_path, {})
    assert card["plan"] == [
        {"source_step": 1, "action": "set_gripper", "arguments": {"open": True}},
        {"source_step": 2, "action": "set_gripper", "arguments": {"open": False}},
    ]

    env = ReplayEnv(depth, {})
    commands = []

    def stop(*, open):
        commands.append(open)
        return {flag: True, "status": flag}

    env.set_gripper = stop
    toolkit = _toolkit(env, tmp_path)
    try:
        with pytest.raises(RuntimeError, match=flag):
            replay(toolkit, card, None, {}, human=lambda *a: "start")
        assert commands == [True]
        assert toolkit.state.latest_record().result == {
            flag: True,
            "status": flag,
            "error": f"Franka gripper command was {flag}",
        }
        assert not toolkit.solved()
    finally:
        toolkit.stop_calls()


def test_flash_wrist_anchor_uses_ee_but_motion_uses_actual_tcp(
    record_franka_rgbd, tmp_path
):
    depth = np.full((10, 10), 0.1)
    for z, command in (
        (0.6, None),
        (0.65, {"action": "move_delta", "delta_xyz": [0, 0, 0.05]}),
    ):
        record_franka_rgbd(
            depth,
            pose=[0, 0, z, 1, 0, 0, 0],
            ee_pose=[0, 0, z + 0.1, 1, 0, 0, 0],
            command=command,
        )
    card = _generate(
        tmp_path,
        {"1": {"camera": "wrist", "phrase": "object top", "intent": "lift"}},
        SimpleNamespace(ground=lambda *a: MolmoResult(True, (5, 5))),
    )
    move = card["plan"][0]
    assert move["reference_xyz"] == pytest.approx([0, 0, 0.60])
    assert move["offset_xyz"] == pytest.approx([0, 0, 0.05])
