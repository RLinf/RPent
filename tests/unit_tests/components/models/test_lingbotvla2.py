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


"""LingBot-VLA 2.0 worker contracts at the native policy and WebSocket boundaries."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from components.models.lingbotvla2.client import (
    LingBotVLA2Client,
    RoboTwinLingBotVLA2Client,
)
from components.models.lingbotvla2.contracts import robotwin_runtime_contract
from components.models.lingbotvla2.server import LingBotVLA2Facade, main


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("missing", ["config", "stats"])
def test_worker_resolves_eef_files_before_loading_weights(
    tmp_path, monkeypatch, override, missing
):
    checkpoint = tmp_path / "checkpoints/step/hf_ckpt"
    checkpoint.mkdir(parents=True)
    config = checkpoint / "configs/robot_configs/robotwin_eef.yaml"
    stats = checkpoint / "norm_stats/robotwin_eef.json"
    options = [
        "server",
        "--robotwin-eef",
        "--model-path",
        str(checkpoint),
        "--port",
        "8116",
    ]
    if override:
        config = tmp_path / "custom.yaml"
        stats = tmp_path / "custom.json"
        options.extend(["--robot-config", str(config), "--norm-path", str(stats)])
    expected, present = (config, stats) if missing == "config" else (stats, config)
    present.parent.mkdir(parents=True, exist_ok=True)
    present.touch()
    monkeypatch.setattr(sys, "argv", options)
    with pytest.raises(FileNotFoundError) as error:
        main()
    assert str(expected) in str(error.value)


@pytest.mark.parametrize("missing", ["--robot-config", "--norm-path"])
def test_standalone_worker_requires_explicit_files(monkeypatch, capsys, missing):
    options = ["server", "--model-path", "hf_ckpt", "--port", "8116"]
    for flag, path in (("--robot-config", "robot.yaml"), ("--norm-path", "stats.json")):
        if flag != missing:
            options.extend([flag, path])
    monkeypatch.setattr(sys, "argv", options)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert missing in capsys.readouterr().err.split("error:")[-1]


@pytest.fixture
def transform():
    """Expose the upstream metadata of an EE checkpoint without loading the SDK."""
    mapping = {
        f"observation.images.cam_{source}": {
            "target_key": f"observation.images.camera_{target}"
        }
        for source, target in (
            ("high", "top"),
            ("left_wrist", "wrist_left"),
            ("right_wrist", "wrist_right"),
        )
    }
    features = {
        "images": list(mapping),
        "states": ["observation.state"],
        "actions": ["action"],
    }
    stats = {}
    for key in ("observation.state", "action"):
        pose = f"{key}.arm.position"
        gripper = f"{key}.effector.position"
        mapping[key] = [
            {"target_key": pose, "start": 0, "end": 7},
            {"target_key": pose, "start": 8, "end": 15},
            {"target_key": gripper, "start": 7, "end": 8},
            {"target_key": gripper, "start": 15, "end": 16},
        ]
        stats[pose] = {"mean": np.zeros(14)}
        stats[gripper] = {"mean": np.zeros(2)}
    return SimpleNamespace(
        org_features=features,
        key_reverse_mapping=mapping,
        action_subtract_state={
            "action.arm.position": False,
            "action.effector.position": False,
        },
        normalizer=SimpleNamespace(norm_stats=stats),
    )


@pytest.fixture
def policy():
    return SimpleNamespace(config=SimpleNamespace(chunk_size=60), vla=SimpleNamespace())


def test_worker_binds_eef_transform_and_forwards_only_inference_fields(
    transform, policy
):
    def infer(payload):
        assert set(payload) == {
            "task",
            "observation.state",
            *transform.org_features["images"],
        }
        assert payload["task"] == "move"
        assert payload["observation.state"].dtype == np.float32
        return {"action": np.tile(payload["observation.state"], (policy.use_length, 1))}

    policy.infer = infer
    facade = LingBotVLA2Facade(policy, transform, robotwin_eef=True)
    assert facade.get_model_meta() == robotwin_runtime_contract()
    assert policy.vla.feature_transform is transform
    assert policy.action_key == ["action"]
    obs = {
        "task": "move",
        **{
            key: np.zeros((3, 5, 3), np.uint8)
            for key in transform.org_features["images"]
        },
        "observation.state": np.arange(16),
        "reset": True,
    }
    np.testing.assert_array_equal(
        facade.infer(obs)["action"], np.tile(np.arange(16), (50, 1))
    )
    obs["observation.state"] = np.arange(14)
    with pytest.raises(ValueError, match="observation.state"):
        facade.infer(obs)


def test_eef_worker_rejects_incompatible_transform(transform, policy):
    def check(message):
        with pytest.raises(ValueError, match=message):
            LingBotVLA2Facade(policy, transform, robotwin_eef=True)

    stats = transform.normalizer.norm_stats
    stats["action.arm.position"]["mean"] = np.zeros(12)
    check("normalization")
    stats["action.arm.position"]["mean"] = np.zeros(14)
    transform.action_subtract_state["action.arm.position"] = True
    check("relative")
    transform.action_subtract_state["action.arm.position"] = False
    mapping = transform.key_reverse_mapping
    mapping["action"][0], mapping["action"][1] = (
        mapping["action"][1],
        mapping["action"][0],
    )
    check("slices")
    mapping["observation.images.cam_left_wrist"] = mapping[
        "observation.images.cam_right_wrist"
    ]
    check("cam_left_wrist")


@pytest.mark.parametrize("length", [0, 49, 61])
def test_eef_worker_requires_a_full_50_step_chunk(transform, policy, length):
    with pytest.raises(ValueError, match="use_length|EEF16"):
        LingBotVLA2Facade(policy, transform, length, robotwin_eef=True)


class _Loopback:
    """Use the native request and response format without loading the LingBot SDK."""

    def __init__(self, facade):
        self.facade = facade
        self.closed = False

    def call(self, method, args=(), *, timeout_s):
        if method == "vla.get_model_meta":
            return self.facade.get_model_meta()
        assert method == "vla.predict"
        payload, options = args
        assert options is None
        return {**self.facade.infer(payload), "server_timing": {"infer_ms": 1}}

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    "bad", [np.zeros((50, 14)), np.zeros((49, 16)), np.full((50, 16), np.nan)]
)
def test_client_rejects_invalid_actions(transform, policy, bad):
    policy.infer = lambda payload: {"action": bad}
    facade = LingBotVLA2Facade(policy, transform, robotwin_eef=True)
    client = RoboTwinLingBotVLA2Client(_Loopback(facade))
    with pytest.raises(ValueError, match="finite action"):
        client.predict(
            {
                "images": {
                    key: np.zeros((2, 3, 3), np.uint8)
                    for key in transform.org_features["images"]
                },
                "state": {"observation.state": np.zeros(16)},
                "instruction": "move",
            }
        )
    client.close()


def test_standalone_model_does_not_advertise_ee_by_shape(transform, policy):
    facade = LingBotVLA2Facade(policy, transform, 50)
    transport = _Loopback(facade)
    assert "control" not in LingBotVLA2Client(transport).model_meta
    with pytest.raises(ValueError, match="--robotwin-eef"):
        RoboTwinLingBotVLA2Client(transport)
    assert transport.closed
