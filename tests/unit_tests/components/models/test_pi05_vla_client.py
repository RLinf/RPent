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

from unittest.mock import Mock

import numpy as np
import pytest

from components.models.openpi.client import Pi05VLAClient


@pytest.mark.parametrize(
    "embodiment,field,shape",
    [
        ("libero", "wrist_images", None),
        ("libero", "wrist_images", (4, 5, 3)),
        ("libero", "extra_view_images", (4, 5, 3)),
        ("franka", "extra_view_images", None),
        ("franka", "extra_view_images", (4, 5, 3)),
        ("franka", "extra_view_images", (2, 4, 5, 3)),
    ],
)
def test_prediction_preserves_optional_camera_wire_format(embodiment, field, shape):
    rpc = Mock(call=Mock(return_value=np.zeros((1, 5, 7))))
    client = Pi05VLAClient(rpc, embodiment=embodiment)
    view = None if shape is None else np.full(shape, 127, dtype=np.float32)
    result = client.predict(
        {"main_images": np.zeros((4, 5, 3)), "states": np.zeros(8), field: view}
    )
    assert rpc.call.call_args.args == ("vla.predict",)
    assert rpc.call.call_args.kwargs["args"][1] is None
    assert rpc.call.call_args.kwargs["timeout_s"] == 120.0
    assert result.shape == (5, 7)
    encoded = rpc.call.call_args.kwargs["args"][0][field]
    if view is None:
        assert encoded is None
    else:
        assert encoded.shape == (1, *shape)
        assert encoded.dtype == np.uint8
        np.testing.assert_array_equal(encoded[0], view)
        assert view.dtype == np.float32


@pytest.mark.parametrize(
    "embodiment,field,shape",
    [
        ("libero", "wrist_images", (2, 4, 5, 3)),
        ("libero", "extra_view_images", (2, 4, 5, 3)),
        ("franka", "extra_view_images", (4, 5)),
    ],
)
def test_invalid_camera_rank_fails_before_rpc(embodiment, field, shape):
    rpc = Mock()
    client = Pi05VLAClient(rpc, embodiment=embodiment)
    with pytest.raises(ValueError, match="image, got shape"):
        client.predict(
            {
                "main_images": np.zeros((4, 5, 3)),
                "states": np.zeros(8),
                field: np.zeros(shape),
            }
        )
    rpc.call.assert_not_called()


@pytest.fixture
def robodojo_observation():
    return {
        "vision": {
            camera: {"color": np.full((2, 4, 3), i, dtype=np.float32)}
            for i, camera in enumerate(
                ("cam_head", "cam_left_wrist", "cam_right_wrist"), start=1
            )
        },
        "state": {
            "left_arm_joint_state": list(range(6)),
            "right_arm_joint_state": list(range(6, 12)),
            "left_ee_joint_state": [1.0],
            "right_ee_joint_state": [0.0],
        },
        "instruction": "pick the bottle",
    }


def test_robodojo_wire_keys_views_and_unflipped_state(robodojo_observation):
    encoded = Pi05VLAClient(None, embodiment="robodojo").encode_obs(
        robodojo_observation
    )
    assert set(encoded) == {
        "main_images",
        "wrist_images",
        "extra_view_images",
        "states",
        "task_descriptions",
    }
    for i, key in enumerate(
        ("main_images", "wrist_images", "extra_view_images"), start=1
    ):
        assert encoded[key].dtype == np.uint8
        np.testing.assert_array_equal(encoded[key], np.full((1, 2, 4, 3), i))
    assert encoded["states"].dtype == np.float32
    np.testing.assert_array_equal(encoded["states"], [list(range(12)) + [1.0, 0.0]])
    assert encoded["task_descriptions"] == ["pick the bottle"]


@pytest.mark.parametrize("instruction,expected", [(None, ""), ("", ""), (123, "123")])
def test_robodojo_instruction_conversion(robodojo_observation, instruction, expected):
    robodojo_observation["instruction"] = instruction
    client = Pi05VLAClient(None, embodiment="robodojo")
    assert client.encode_obs(robodojo_observation)["task_descriptions"] == [expected]
    del robodojo_observation["instruction"]
    assert client.encode_obs(robodojo_observation)["task_descriptions"] == [""]


@pytest.mark.parametrize("camera", ["cam_head", "cam_left_wrist", "cam_right_wrist"])
@pytest.mark.parametrize("missing", ["camera", "color"])
def test_robodojo_missing_camera_fails(robodojo_observation, camera, missing):
    if missing == "camera":
        del robodojo_observation["vision"][camera]
    else:
        del robodojo_observation["vision"][camera]["color"]
    with pytest.raises(
        ValueError, match=f"missing RoboDojo camera: vision/{camera}/color"
    ):
        Pi05VLAClient(None, embodiment="robodojo").encode_obs(robodojo_observation)


@pytest.mark.parametrize(
    "key",
    [
        "left_arm_joint_state",
        "right_arm_joint_state",
        "left_ee_joint_state",
        "right_ee_joint_state",
    ],
)
def test_robodojo_missing_state_fails(robodojo_observation, key):
    del robodojo_observation["state"][key]
    with pytest.raises(ValueError, match=f"missing RoboDojo state: state/{key}"):
        Pi05VLAClient(None, embodiment="robodojo").encode_obs(robodojo_observation)


@pytest.mark.parametrize("section", ["vision", "state"])
def test_robodojo_missing_section_fails(robodojo_observation, section):
    del robodojo_observation[section]
    with pytest.raises(ValueError, match="missing RoboDojo"):
        Pi05VLAClient(None, embodiment="robodojo").encode_obs(robodojo_observation)


@pytest.mark.parametrize("shape", [(1, 2, 4, 3), (2, 4), (2, 4, 4)])
def test_robodojo_rejects_non_rgb_single_view(robodojo_observation, shape):
    robodojo_observation["vision"]["cam_head"]["color"] = np.zeros(shape)
    with pytest.raises(ValueError, match="cam_head: expected"):
        Pi05VLAClient(None, embodiment="robodojo").encode_obs(robodojo_observation)


@pytest.mark.parametrize("value", [[0] * 5, [[0] * 6], None])
def test_robodojo_rejects_invalid_state_shape(robodojo_observation, value):
    robodojo_observation["state"]["left_arm_joint_state"] = value
    with pytest.raises(ValueError, match="state/left_arm_joint_state: expected"):
        Pi05VLAClient(None, embodiment="robodojo").encode_obs(robodojo_observation)


def test_robolab_pi05_encoder_preserves_droid_contract():
    obs = {
        "main_images": np.zeros((224, 224, 3), dtype=np.uint8),
        "wrist_images": np.ones((224, 224, 3), dtype=np.uint8),
        "states": np.arange(8, dtype=np.float32),
        "task_descriptions": "Put the banana in the bowl.",
    }
    client = Pi05VLAClient(object(), embodiment="robolab")
    encoded = client.encode_obs(obs)
    assert encoded["main_images"].shape == (1, 224, 224, 3)
    assert encoded["wrist_images"].shape == (1, 224, 224, 3)
    assert encoded["states"].shape == (1, 8)
    assert encoded["task_descriptions"] == [obs["task_descriptions"]]
