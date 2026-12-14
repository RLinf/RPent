# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the native FastPerceptionClient over RpcClient."""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pytest

from components.models.fast_perception.client import FastPerceptionClient


def _encode_mask_png(mask: np.ndarray) -> str:
    buf = io.BytesIO()
    imageio.imwrite(
        buf,
        np.ascontiguousarray(mask > 0, dtype=np.uint8) * 255,
        format="png",
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _FakeRpcClient:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        del args, timeout_s
        payload = dict(kwargs or {})
        self.calls.append((method, payload))
        return self._handler(method, payload)


def test_fast_perception_client_calls_native_perceive_rpc() -> None:
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:8, 3:9] = True
    rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
    world_xyz = np.ones((16, 16, 3), dtype=np.float64)
    world_xyz[0:2, 0:2] = np.nan

    def handle(method: str, kw: dict[str, Any]) -> dict[str, Any]:
        assert method == "fast_perception.perceive"
        assert kw["observation_id"] == "obs_1"
        assert len(kw["frames"]) == 1
        wire = kw["frames"][0]
        assert wire["camera"] == "agentview"
        decoded_rgb = np.asarray(
            imageio.imread(io.BytesIO(base64.b64decode(wire["rgb_png_base64"])))
        )
        assert np.array_equal(decoded_rgb, rgb)
        decoded_vd = np.asarray(
            imageio.imread(io.BytesIO(base64.b64decode(wire["valid_depth_png_base64"])))
        )
        assert np.array_equal(decoded_vd > 0, np.isfinite(world_xyz).all(axis=2))
        return {
            "observation_id": "obs_1",
            "frames": [
                [
                    {
                        "score": 0.91,
                        "valid_mask_png_base64": _encode_mask_png(mask),
                        "valid_mask_shape": [16, 16],
                        "label": {"region_id": "r0", "category": "cup"},
                        "matching": {"category": "cup"},
                        "image_sector": {"horizontal": "left", "vertical": "upper"},
                        "box_xyxy": [3.0, 2.0, 9.0, 8.0],
                    }
                ]
            ],
            "stats": {"frontend_seconds": 0.02},
        }

    rpc = _FakeRpcClient(handle)
    client = FastPerceptionClient(rpc)  # type: ignore[arg-type]

    frame = SimpleNamespace(
        observation_id="obs_1",
        camera="agentview",
        rgb=rgb,
        world_xyz=world_xyz,
    )
    rows, stats = client.perceive([frame])
    assert len(rows) == 1
    out_frame, regions = rows[0]
    assert out_frame is frame
    assert len(regions) == 1
    assert regions[0]["score"] == pytest.approx(0.91)
    assert np.array_equal(regions[0]["valid_mask"], mask)
    assert regions[0]["label"]["category"] == "cup"
    assert regions[0]["matching"] == {"category": "cup"}
    assert regions[0]["image_sector"] == {"horizontal": "left", "vertical": "upper"}
    assert regions[0]["box_xyxy"] == [3.0, 2.0, 9.0, 8.0]
    assert stats == {"frontend_seconds": 0.02}


def test_fast_perception_client_rejects_mismatched_mask_shape() -> None:
    bad_mask_b64 = _encode_mask_png(np.ones((4, 64), dtype=bool))
    rpc = _FakeRpcClient(
        lambda *_: {
            "frames": [
                [
                    {
                        "score": 0.9,
                        "valid_mask_png_base64": bad_mask_b64,
                        "valid_mask_shape": [4, 64],
                        "label": {"region_id": "r0", "category": "cup"},
                        "matching": {},
                        "image_sector": {},
                    }
                ]
            ],
            "stats": {},
        }
    )
    client = FastPerceptionClient(rpc)  # type: ignore[arg-type]
    frame = SimpleNamespace(
        observation_id="obs_2",
        camera="agentview",
        rgb=np.full((16, 16, 3), 120, dtype=np.uint8),
        world_xyz=np.ones((16, 16, 3), dtype=np.float64),
    )
    with pytest.raises(RuntimeError, match="differs from expected"):
        client.perceive([frame])


def test_fast_perception_client_requires_same_observation_frames() -> None:
    client = FastPerceptionClient(_FakeRpcClient(lambda *_: {}))  # type: ignore[arg-type]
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
