# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the thin FastPerceptionClient wrapper delegating to SegmenterClient."""

from __future__ import annotations

import base64
import zlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.infra.inference.clients import SegmenterClient
from components.infra.inference.transport import RoleRpcTransport
from components.models.fast_perception.client import FastPerceptionClient


def _pack_mask(mask: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(mask, dtype=bool)
    packed = np.packbits(arr.ravel(), bitorder="little").tobytes()
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "b64": base64.b64encode(zlib.compress(packed)).decode("ascii"),
    }


class _FakeRoleTransport(RoleRpcTransport):
    def __init__(self, handler: Any) -> None:
        super().__init__("http://127.0.0.1:0", prefer_msgpack=False, allow_shm=False)
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(
        self,
        method: str,
        *,
        kwargs: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        del timeout_s
        payload = dict(kwargs or {})
        self.calls.append((method, payload))
        return self._handler(method, payload)


def test_fast_perception_client_delegates_to_segmenter_perceive() -> None:
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:8, 3:9] = True

    def handle(method: str, kw: dict[str, Any]) -> dict[str, Any]:
        if method == "segmenter.describe":
            return {"role": "segmenter", "capabilities": ["perceive"]}
        assert method == "segmenter.perceive"
        assert kw["observation_id"] == "obs_1"
        assert len(kw["frames"]) == 1
        assert kw["frames"][0]["camera"] == "agentview"
        return {
            "observation_id": "obs_1",
            "frames": [
                [
                    {
                        "score": 0.91,
                        "valid_mask": _pack_mask(mask),
                        "label": {"region_id": "r0", "category": "cup"},
                        "matching": {"category": "cup"},
                        "image_sector": {"horizontal": "left", "vertical": "upper"},
                        "box_xyxy": [3.0, 2.0, 9.0, 8.0],
                    }
                ]
            ],
            "stats": {"frontend_seconds": 0.02},
        }

    transport = _FakeRoleTransport(handle)
    client = FastPerceptionClient(SegmenterClient(transport))
    assert client.describe()["capabilities"] == ["perceive"]

    frame = SimpleNamespace(
        observation_id="obs_1",
        camera="agentview",
        rgb=np.full((16, 16, 3), 120, dtype=np.uint8),
        world_xyz=np.ones((16, 16, 3), dtype=np.float64),
    )
    rows, stats = client.perceive([frame])
    assert len(rows) == 1
    out_frame, regions = rows[0]
    assert out_frame is frame
    assert len(regions) == 1
    assert np.array_equal(regions[0]["valid_mask"], mask)
    assert regions[0]["label"]["category"] == "cup"
    assert regions[0]["box_xyxy"] == [3.0, 2.0, 9.0, 8.0]
    assert stats == {"frontend_seconds": 0.02}


def test_fast_perception_client_rejects_mismatched_mask_shape() -> None:
    bad_mask = _pack_mask(np.ones((4, 64), dtype=bool))
    transport = _FakeRoleTransport(
        lambda *_: {
            "frames": [
                [
                    {
                        "score": 0.9,
                        "valid_mask": bad_mask,
                        "label": {"region_id": "r0", "category": "cup"},
                        "matching": {},
                        "image_sector": {},
                    }
                ]
            ],
            "stats": {},
        }
    )
    client = FastPerceptionClient(transport)
    frame = SimpleNamespace(
        observation_id="obs_2",
        camera="agentview",
        rgb=np.full((16, 16, 3), 120, dtype=np.uint8),
        world_xyz=np.ones((16, 16, 3), dtype=np.float64),
    )
    with pytest.raises(RuntimeError, match="differs from expected"):
        client.perceive([frame])


def test_fast_perception_client_requires_same_observation_frames() -> None:
    client = FastPerceptionClient(_FakeRoleTransport(lambda *_: {}))
    f1 = SimpleNamespace(
        observation_id="a",
        camera="agentview",
        rgb=np.zeros((8, 8, 3), dtype=np.uint8),
        world_xyz=np.ones((8, 8, 3)),
    )
    f2 = SimpleNamespace(
        observation_id="b",
        camera="wrist",
        rgb=np.zeros((8, 8, 3), dtype=np.uint8),
        world_xyz=np.ones((8, 8, 3)),
    )
    with pytest.raises(ValueError, match="same-observation"):
        client.perceive([f1, f2])
