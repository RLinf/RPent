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
from robots.franka.flash.common import fingerprint, validate_card
from robots.franka.flash.generate import generate
from robots.franka.flash.replay import replay
from robots.franka.runtime_config import get_robot_config_path
from robots.franka.toolkit import FrankaToolkit
from rpent.cli.main import main
from rpent.dashboard.events import NullDashboardEventSink


def legacy_movement_card():
    return {
        "version": 1,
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
    card = legacy_movement_card()
    card["version"] = version
    path.write_text(json.dumps(card))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "franka",
            "--planner",
            "flash",
            "--task-id",
            "0",
            "--robot-config",
            str(get_robot_config_path()),
            "--flash-plan",
            str(path),
            "--molmo-endpoint",
            "http://localhost:1",
            "--output-dir",
            str(tmp_path / "output"),
            "--memory-profile",
            "local",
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


@pytest.mark.parametrize("use_fallback", [False, True], ids=["molmo", "agent"])
def test_regeneration_recomputes_offset_and_replay_reaches_recorded_target(
    franka_recording,
    record_franka_rgbd,
    tmp_path,
    use_fallback,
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
    card = generate(
        run_dir,
        {"1": {"camera": "third_person", "phrase": "object top", "intent": "approach"}},
        robot="franka",
        task="franka_t0",
        molmo=grounder,
        human_verdict="success",
    )
    assert card["version"] == 2
    assert card["plan"][0]["projection"] == "foreground_rgbd"
    assert card["plan"][0]["reference_xyz"] == pytest.approx([0, 0, 0.55])
    assert card["plan"][0]["offset_xyz"] == pytest.approx([0, 0, 0.10])
    assert {p: p.read_bytes() for p in run_dir.rglob("*") if p.is_file()} == original

    env = ReplayEnv(depth, franka_recording.load("camera_meta.json"))
    toolkit = FrankaToolkit(
        runtime_kwargs={"env": env, "task_description": "approach"},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path / "replay",
    )
    try:
        answers = iter(["start", "success"])
        miss = SimpleNamespace(ground=lambda *a: MolmoResult(False))
        outcome = replay(
            toolkit,
            card,
            miss if use_fallback else grounder,
            {"ee_pose_limit_min": [-1, -1, 0], "ee_pose_limit_max": [1, 1, 1]},
            human=lambda *a: next(answers),
            grounding_agent=grounder if use_fallback else None,
        )
        assert outcome["done"]
        assert len(env.moves) == 1
        assert env.moves[0] == pytest.approx([0, 0, 0.05])
        assert env.pose[:3] == pytest.approx([0, 0, 0.65])
        assert toolkit.state.latest_record().command["action"] == "move_delta"
    finally:
        toolkit.close()


@pytest.mark.parametrize(
    "arguments,opened", [({"open": False}, False), ({"mode": "open"}, True)]
)
def test_generate_supports_unified_gripper_recordings(
    franka_recording, record_franka_rgbd, tmp_path, arguments, opened
):
    record_franka_rgbd(np.ones((10, 10)))
    record_franka_rgbd(
        np.ones((10, 10)), command={"action": "set_gripper", **arguments}
    )
    card = generate(
        tmp_path / "run",
        {},
        robot="franka",
        task="franka_t0",
        molmo=None,
        human_verdict="success",
    )
    assert card["version"] == 2
    assert card["plan"] == [
        {"source_step": 1, "action": "set_gripper", "arguments": {"open": opened}}
    ]


@pytest.mark.parametrize("flag", ["aborted", "interrupted"])
def test_gripper_interruption_stops_flash_before_next_command(
    franka_recording, tmp_path, flag
):
    env = ReplayEnv(np.ones((10, 10)), {})
    commands = []

    def stop(*, open):
        commands.append(open)
        return {flag: True, "status": flag}

    env.set_gripper = stop
    card = legacy_movement_card()
    card["plan"][1] = {"source_step": 2, "action": "close_gripper", "arguments": {}}
    toolkit = FrankaToolkit(
        runtime_kwargs={"env": env, "task_description": "gripper"},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path / "replay",
    )
    try:
        answers = iter(["start", "success"])
        with pytest.raises(RuntimeError, match=flag):
            replay(toolkit, card, None, {}, human=lambda *a: next(answers))
        assert commands == [True]
        assert toolkit.state.latest_record().result == {flag: True, "status": flag}
        assert not toolkit.solved()
    finally:
        toolkit.close()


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
    card = generate(
        tmp_path / "run",
        {"1": {"camera": "wrist", "phrase": "object top", "intent": "lift"}},
        robot="franka",
        task="franka_t0",
        molmo=SimpleNamespace(ground=lambda *a: MolmoResult(True, (5, 5))),
        human_verdict="success",
    )
    move = card["plan"][0]
    assert move["reference_xyz"] == pytest.approx([0, 0, 0.60])
    assert move["offset_xyz"] == pytest.approx([0, 0, 0.05])


def test_dual_cards_keep_version_one_and_arm_gripper_contract(franka_recording):
    card = legacy_movement_card()
    card.update(robot="dual_franka", task="dual_franka_t0")
    for entry in card["plan"]:
        entry["arguments"]["arm"] = "right"
    card["plan"][1]["anchor"]["camera"] = "base"
    assert validate_card(card) == card
    card["version"] = 2
    with pytest.raises(ValueError, match="unsupported"):
        validate_card(card)
