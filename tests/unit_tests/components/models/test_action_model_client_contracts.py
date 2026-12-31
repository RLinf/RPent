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

"""Predict-contract conformance and statelessness checks for VLA and WAM clients."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from components.models.awomo05.client import REPLAN_STEPS as AWOMO05_REPLAN_STEPS
from components.models.awomo05.client import Awomo05Client
from components.models.lingbot.client import LingBotVLAClient
from components.models.openpi.client import Pi05VLAClient
from components.models.rldx.client import RoboCasaVLAClient
from components.models.vpp2.client import (
    ACTION_HORIZON as VPP2_ACTION_HORIZON,
)
from components.models.vpp2.client import (
    REPLAN_STEPS as VPP2_REPLAN_STEPS,
)
from components.models.vpp2.client import VPP2Client
from components.models.xpolicylab.client import XPolicyLabVLAClient
from components.sim.libero.control import LIBERO_OSC
from components.sim.libero.wam_client import LiberoWAMClient
from components.sim.metaworld.control import METAWORLD_CONTROL
from components.sim.metaworld.wam_client import MetaWorldWAMClient
from components.sim.robodojo.access import ARX_X5_JOINT_FIELDS
from components.sim.robotwin.control import ROBOTWIN_QPOS
from components.sim.robotwin.wam_client import RoboTwinWAMClient
from rpent.components.models.client import BaseAMClient, BaseVLAClient, BaseWAMClient


def _robotwin_obs() -> dict[str, Any]:
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    return {
        "views": {
            "head": {"rgb": img},
            "left_wrist": {"rgb": img},
            "right_wrist": {"rgb": img},
        },
        "robot_state": {
            "left_eef_pose": np.zeros(7, dtype=np.float32),
            "right_eef_pose": np.zeros(7, dtype=np.float32),
            "left_gripper": np.array([0.5], dtype=np.float32),
            "right_gripper": np.array([0.5], dtype=np.float32),
        },
        "task_language": "pick up the cup",
    }


def _metaworld_obs() -> dict[str, Any]:
    return {
        "rgb": np.zeros((3, 4, 3), dtype=np.uint8),
        "eef_position": np.zeros(3, dtype=np.float32),
        "gripper_opening": 0.5,
        "instruction": "reach",
    }


def _libero_obs() -> dict[str, Any]:
    return {
        "agentview_image": np.zeros((4, 4, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((4, 4, 3), dtype=np.uint8),
        "robot0_eef_pos": np.zeros(3, dtype=np.float32),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "robot0_gripper_qpos": np.zeros(2, dtype=np.float32),
        "task_descriptions": "pick up the bowl",
    }


def _base_wam_meta(
    control: Any,
    *,
    uses_sessions: bool,
    camera_roles: list[str] | None = None,
    state_schema: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "control": dict(control),
        "camera_roles": camera_roles or ["primary"],
        "state_schema": state_schema or {"eef_position": 3, "gripper_opening": 1},
        "chunk_size": None,
        "uses_sessions": uses_sessions,
    }


def test_base_am_and_vla_client_defaults_fail_closed() -> None:
    am_rpc = Mock()
    am_client = BaseAMClient(am_rpc, timeout_s=10.0)
    assert callable(getattr(am_client, "reset", None))
    assert callable(getattr(am_client, "close", None))
    assert isinstance(am_client.is_stateless, bool)
    assert am_client.is_stateless is False
    am_client.reset()
    am_rpc.call.assert_not_called()

    client = BaseVLAClient(Mock())
    assert callable(getattr(client, "predict", None))
    assert callable(getattr(client, "reset", None))
    assert callable(getattr(client, "close", None))
    assert isinstance(client.is_stateless, bool)
    assert client.is_stateless is False


@pytest.mark.parametrize(
    ("client_factory", "expected_stateless"),
    [
        (lambda: Pi05VLAClient(Mock(), embodiment="libero"), True),
        (lambda: LingBotVLAClient("127.0.0.1", 9001), True),
        (lambda: VPP2Client(Mock()), True),
        (lambda: RoboCasaVLAClient(Mock()), False),
        (lambda: Awomo05Client(Mock()), False),
        (lambda: XPolicyLabVLAClient(Mock()), False),
    ],
)
def test_all_vla_clients_satisfy_protocol_and_statelessness(
    client_factory: Any, expected_stateless: bool
) -> None:
    client = client_factory()
    assert callable(getattr(client, "predict", None))
    assert callable(getattr(client, "reset", None))
    assert callable(getattr(client, "close", None))
    assert isinstance(client.is_stateless, bool)
    assert client.is_stateless is expected_stateless


def test_pi05_single_arg_predict_forwards_none_options() -> None:
    rpc = Mock(call=Mock(return_value=np.zeros((1, 5, 7), dtype=np.float32)))
    client = Pi05VLAClient(rpc, embodiment="libero")
    out = client.predict(
        {
            "main_images": np.zeros((4, 4, 3), dtype=np.uint8),
            "states": np.zeros(8, dtype=np.float32),
            "task_descriptions": "grasp",
        }
    )
    assert out.shape == (5, 7)
    assert rpc.call.call_args.args == ("vla.predict",)
    assert rpc.call.call_args.kwargs["args"][1] is None


def test_lingbot_single_arg_predict_encodes_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = LingBotVLAClient("127.0.0.1", 9001)
    expected = np.arange(32, dtype=np.float64).reshape(2, 16)
    policy = Mock(infer=Mock(return_value={"action": expected}))
    monkeypatch.setattr(client._transport, "_get_policy", lambda: policy)

    out = client.predict(_robotwin_obs())
    np.testing.assert_array_equal(out, expected)
    payload = policy.infer.call_args.args[0]
    assert payload["observation.state"].shape == (16,)
    assert payload["task"] == "pick up the cup"

    # Wrong shape fails loudly.
    policy.infer.return_value = {"action": np.zeros((2, 14))}
    with pytest.raises(RuntimeError, match=r"expected \[chunk, 16\]"):
        client.predict(_robotwin_obs())


def test_vpp2_single_arg_predict_validates_instruction_and_output() -> None:
    rpc = Mock()
    client = VPP2Client(rpc)

    for bad_obs in (
        {"state": np.zeros(16)},
        {"instruction": ""},
        {"instruction": "   "},
        {"instruction": 123},
    ):
        with pytest.raises(ValueError, match="instruction"):
            client.predict(bad_obs)
    rpc.call.assert_not_called()

    raw = np.arange(VPP2_ACTION_HORIZON * 16, dtype=np.float32).reshape(
        VPP2_ACTION_HORIZON, 16
    )
    rpc.call.return_value = raw
    actions = client.predict({"instruction": "pick block"})
    assert len(actions) == VPP2_REPLAN_STEPS
    assert set(actions[0]) == {
        "left_ee_pose",
        "left_ee_joint_state",
        "right_ee_pose",
        "right_ee_joint_state",
    }
    assert rpc.call.call_args.kwargs["args"][1] is None

    # Non-finite or wrong-shape output raises exact ValueError.
    rpc.call.return_value = np.zeros((24, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="VPP2 must return finite actions"):
        client.predict({"instruction": "pick block"})


def test_rldx_single_arg_predict_and_request_reset() -> None:
    rpc = Mock(call=Mock(return_value={"actions": np.zeros((1, 12))}))
    client = RoboCasaVLAClient(rpc)

    # Default single-arg call sends reset_memory=[False].
    client.predict({"obs": 1})
    assert rpc.call.call_args.kwargs["args"][1] == {"reset_memory": [False]}

    # request_reset() affects exactly the next single-arg call.
    client.request_reset()
    client.predict({"obs": 2})
    assert rpc.call.call_args.kwargs["args"][1] == {"reset_memory": [True]}
    client.predict({"obs": 3})
    assert rpc.call.call_args.kwargs["args"][1] == {"reset_memory": [False]}

    # Explicit options without reset_memory preserve pending reset flag.
    client.request_reset()
    client.predict({"obs": 4}, options={"other": 1})
    assert rpc.call.call_args.kwargs["args"][1] == {"other": 1}
    client.predict({"obs": 5})
    assert rpc.call.call_args.kwargs["args"][1] == {"reset_memory": [True]}

    # Explicit options with reset_memory=[False] preserve pending reset flag.
    client.request_reset()
    client.predict({"obs": 6}, options={"reset_memory": [False]})
    assert rpc.call.call_args.kwargs["args"][1] == {"reset_memory": [False]}
    client.predict({"obs": 7})
    assert rpc.call.call_args.kwargs["args"][1] == {"reset_memory": [True]}

    # Scalar False and tuple (False,) also preserve pending reset flag.
    client.request_reset()
    client.predict({"obs": 8}, options={"reset_memory": False})
    client.predict({"obs": 9}, options={"reset_memory": (False,)})
    client.predict({"obs": 10})
    assert rpc.call.call_args.kwargs["args"][1] == {"reset_memory": [True]}

    # Explicit options requesting reset_memory=True clear pending reset flag.
    client.request_reset()
    client.predict({"obs": 11}, options={"reset_memory": [True]})
    client.predict({"obs": 12})
    assert rpc.call.call_args.kwargs["args"][1] == {"reset_memory": [False]}

    # reset() clears pending reset flag after RPC succeeds.
    assert not hasattr(client, "reset_session")
    client.request_reset()
    client.reset()
    client.predict({"obs": 13})
    assert rpc.call.call_args.kwargs["args"][1] == {"reset_memory": [False]}


def test_rldx_reset_preserves_pending_reset_on_rpc_failure() -> None:
    ok_resp = {"actions": np.zeros((1, 12))}
    rpc = Mock(call=Mock(side_effect=[RuntimeError("reset down"), ok_resp]))
    client = RoboCasaVLAClient(rpc)

    client.request_reset()
    with pytest.raises(RuntimeError, match="reset down"):
        client.reset()

    client.predict({"obs": 1})
    assert rpc.call.call_args_list[1].kwargs["args"][1] == {"reset_memory": [True]}


def test_rldx_pending_reset_survives_failed_predict_until_success() -> None:
    ok_resp = {"actions": np.zeros((1, 12))}
    rpc = Mock(call=Mock(side_effect=[RuntimeError("timeout"), ok_resp, ok_resp]))
    client = RoboCasaVLAClient(rpc)

    client.request_reset()
    with pytest.raises(RuntimeError, match="timeout"):
        client.predict({"obs": 1})
    assert rpc.call.call_args_list[0].kwargs["args"][1] == {"reset_memory": [True]}

    # Retry still sends reset_memory=[True].
    client.predict({"obs": 2})
    assert rpc.call.call_args_list[1].kwargs["args"][1] == {"reset_memory": [True]}

    # Subsequent call after success clears the flag.
    client.predict({"obs": 3})
    assert rpc.call.call_args_list[2].kwargs["args"][1] == {"reset_memory": [False]}


def test_awomo05_single_arg_predict_delegates_to_get_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_chunk = [
        {
            key: np.zeros(size, dtype=np.float32)
            for key, size in ARX_X5_JOINT_FIELDS.items()
        }
        for _ in range(AWOMO05_REPLAN_STEPS)
    ]
    rpc = Mock(call=Mock(return_value=valid_chunk))
    client = Awomo05Client(rpc)
    assert not hasattr(client, "reset_session")

    assert client.predict({"ignored": True}) == valid_chunk
    rpc.call.assert_called_once_with("vla.get_action", timeout_s=120.0)

    # Monkeypatching get_action intercepts predict().
    sentinel = [{"mocked": True}]
    monkeypatch.setattr(client, "get_action", lambda: sentinel)
    assert client.predict({"ignored": True}) is sentinel


def test_xpolicylab_single_arg_predict() -> None:
    rpc = Mock(call=Mock(return_value=np.zeros((2, 7))))
    client = XPolicyLabVLAClient(rpc)
    out = client.predict({"obs": 1})
    assert out.shape == (2, 7)
    assert rpc.call.call_args.args == ("vla.predict",)
    assert rpc.call.call_args.kwargs["args"] == ({"obs": 1}, None)


@pytest.mark.parametrize("uses_sessions", [False, True])
def test_all_wam_clients_satisfy_protocol_statelessness_and_single_arg_predict(
    uses_sessions: bool,
) -> None:
    expected_stateless = not uses_sessions

    # BaseWAMClient
    base_rpc = Mock()
    base_rpc.call.side_effect = [
        _base_wam_meta(METAWORLD_CONTROL, uses_sessions=uses_sessions),
        {"actions": np.zeros((2, 4), dtype=np.float32)},
    ]
    base_client = BaseWAMClient(base_rpc)
    assert callable(getattr(base_client, "predict", None))
    assert callable(getattr(base_client, "reset", None))
    assert callable(getattr(base_client, "close", None))
    assert isinstance(base_client.is_stateless, bool)
    assert base_client.is_stateless is expected_stateless
    assert base_client.predict({"actions_req": True})["actions"].shape == (2, 4)

    # MetaWorldWAMClient
    mw_rpc = Mock()
    mw_rpc.call.side_effect = [
        _base_wam_meta(METAWORLD_CONTROL, uses_sessions=uses_sessions),
        {"actions": np.zeros((2, 4), dtype=np.float32)},
    ]
    mw_client = MetaWorldWAMClient(mw_rpc)
    assert callable(getattr(mw_client, "predict", None))
    assert callable(getattr(mw_client, "reset", None))
    assert callable(getattr(mw_client, "close", None))
    assert isinstance(mw_client.is_stateless, bool)
    assert mw_client.is_stateless is expected_stateless
    assert mw_client.predict(_metaworld_obs())["actions"].shape == (2, 4)

    # LiberoWAMClient
    lib_rpc = Mock()
    lib_rpc.call.side_effect = [
        _base_wam_meta(LIBERO_OSC, uses_sessions=uses_sessions),
        {"actions": np.zeros((2, 7), dtype=np.float32)},
    ]
    lib_client = LiberoWAMClient(lib_rpc)
    assert callable(getattr(lib_client, "predict", None))
    assert callable(getattr(lib_client, "reset", None))
    assert callable(getattr(lib_client, "close", None))
    assert isinstance(lib_client.is_stateless, bool)
    assert lib_client.is_stateless is expected_stateless
    assert lib_client.predict(_libero_obs()).shape == (2, 7)

    # RoboTwinWAMClient
    rt_rpc = Mock()
    rt_rpc.call.side_effect = [
        _base_wam_meta(ROBOTWIN_QPOS, uses_sessions=uses_sessions),
        {"actions": np.zeros((2, 14), dtype=np.float32)},
    ]
    rt_client = RoboTwinWAMClient(rt_rpc)
    assert callable(getattr(rt_client, "predict", None))
    assert callable(getattr(rt_client, "reset", None))
    assert callable(getattr(rt_client, "close", None))
    assert isinstance(rt_client.is_stateless, bool)
    assert rt_client.is_stateless is expected_stateless
    assert rt_client.predict(_robotwin_obs()).shape == (2, 14)
