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

"""Unit tests for FastSAM-x + SigLIP2 perception matcher, frontend helpers, and RPC."""

from __future__ import annotations

import base64
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from components.models.fast_perception.client import FastPerceptionClient
from components.models.fast_perception.frontend import (
    DEFAULT_ALLOWED_CATEGORIES,
    FastPerceptionConfig,
    accepted_label,
    image_sector,
    resolve_default_checkpoints,
)
from components.models.fast_perception.matcher import (
    NEGATIVE_PROMPTS,
    rank_regions,
    region_crops,
    validate_vocabulary,
)
from components.models.fast_perception.server import (
    FastPerceptionFacade,
    decode_bool_mask,
    encode_bool_mask,
)


def test_resolve_default_checkpoints_uses_args_then_env_and_rejects_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RPENT_FASTSAM_CHECKPOINT", raising=False)
    monkeypatch.delenv("RPENT_SIGLIP2_CHECKPOINT", raising=False)

    with pytest.raises(ValueError, match="RPENT_FASTSAM_CHECKPOINT"):
        resolve_default_checkpoints()

    monkeypatch.setenv("RPENT_FASTSAM_CHECKPOINT", "/env/fastsam.pt")
    with pytest.raises(ValueError, match="RPENT_SIGLIP2_CHECKPOINT"):
        resolve_default_checkpoints()

    monkeypatch.setenv("RPENT_SIGLIP2_CHECKPOINT", "/env/siglip2")
    assert resolve_default_checkpoints() == ("/env/fastsam.pt", "/env/siglip2")
    assert resolve_default_checkpoints("/arg/fastsam.pt", "/arg/siglip2") == (
        "/arg/fastsam.pt",
        "/arg/siglip2",
    )


def test_default_vocabulary_and_negative_prompts() -> None:
    assert DEFAULT_ALLOWED_CATEGORIES == (
        "table",
        "counter",
        "cabinet",
        "drawer",
        "handle",
        "stove",
        "sink",
        "cup",
        "bowl",
        "plate",
        "bottle",
        "box",
        "unknown",
    )
    assert NEGATIVE_PROMPTS == (
        "a photo of a robot arm.",
        "a photo of a robot gripper.",
        "a photo of an empty background.",
    )
    assert validate_vocabulary(list(DEFAULT_ALLOWED_CATEGORIES)) == list(
        DEFAULT_ALLOWED_CATEGORIES
    )
    with pytest.raises(ValueError, match="including unknown"):
        validate_vocabulary(["cup", "bowl"])
    with pytest.raises(ValueError, match="unique"):
        validate_vocabulary(["cup", "cup", "unknown"])


def test_region_crops_masked_gray_and_ranking_and_accepted_label() -> None:
    rgb = np.full((32, 32, 3), 200, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[10:20, 10:20] = True

    crops = region_crops(rgb, [mask], style="masked_gray", padding=4)
    assert len(crops) == 1
    arr = np.asarray(crops[0])
    assert arr.shape == (18, 18, 3)
    # Border outside mask filled with 127; interior keeps original 200.
    assert int(arr[0, 0, 0]) == 127
    assert int(arr[6, 6, 0]) == 200

    # 2 positive labels + 3 negatives
    scores = np.array(
        [
            [0.35, 0.34, 0.10, 0.12, 0.15],  # small pos margin (0.01 < 0.02) but > neg
            [0.20, 0.15, 0.25, 0.10, 0.12],  # negative wins -> unknown
        ],
        dtype=np.float32,
    )
    ranked = rank_regions(scores, ["cup", "bowl"], reject_margin=0.02)
    assert ranked[0]["closed_set_label"] == "cup"
    assert ranked[0]["category"] == "unknown"  # margin policy rejects
    assert accepted_label(ranked[0], "margin") == "unknown"
    assert accepted_label(ranked[0], "negative_only") == "cup"

    assert accepted_label(ranked[1], "negative_only") == "unknown"
    assert accepted_label(ranked[1], "margin") == "unknown"


def test_image_sector_and_bool_mask_roundtrip() -> None:
    mask = np.zeros((30, 30), dtype=bool)
    mask[22:28, 2:8] = True
    sector = image_sector(mask)
    assert sector == {
        "horizontal": "left",
        "vertical": "lower",
        "reference_frame": "image_pixels_not_world_axes",
        "method": "mask_median_equal_image_thirds",
    }

    encoded = encode_bool_mask(mask)
    decoded = decode_bool_mask(encoded)
    assert np.array_equal(decoded, mask)
    assert np.array_equal(decode_bool_mask(encoded, expected_shape=(30, 30)), mask)


def test_decode_bool_mask_rejects_invalid_shape_and_length() -> None:
    valid = encode_bool_mask(np.ones((4, 4), dtype=bool))
    with pytest.raises(ValueError, match="expected shape"):
        decode_bool_mask(valid, expected_shape=(4, 5))

    for bad_shape in ([0, 4], [-1, 4], [4, 4, 1], [True, 4], ["4", 4], [4.0, 4]):
        with pytest.raises(ValueError, match="two positive ints"):
            decode_bool_mask({"shape": bad_shape, "b64": valid["b64"]})

    # Truncated decompressed bytes (expected 2 bytes for 4x4, give 1 byte)
    short_b64 = base64.b64encode(zlib.compress(b"\xff")).decode("ascii")
    with pytest.raises(ValueError, match="decompressed length mismatch"):
        decode_bool_mask({"shape": [4, 4], "b64": short_b64})

    # Extra trailing decompressed bytes (expected 2 bytes for 4x4, give 10 bytes)
    long_b64 = base64.b64encode(zlib.compress(b"\xff" * 10)).decode("ascii")
    with pytest.raises(ValueError, match="decompressed length mismatch"):
        decode_bool_mask({"shape": [4, 4], "b64": long_b64})


def test_fast_perception_client_rejects_mismatched_response_mask_shape() -> None:
    class _BadMaskRpc:
        def call(self, method, *, kwargs=None, timeout_s=None):
            del kwargs, timeout_s
            assert method == "fast_perception.perceive"
            # Return a 4x64 mask (same element count as 16x16, wrong 2D shape).
            bad_mask = encode_bool_mask(np.ones((4, 64), dtype=bool))
            return {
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

    client = FastPerceptionClient(_BadMaskRpc())
    frame = SimpleNamespace(
        observation_id="sensor_001",
        camera="agentview",
        rgb=np.full((16, 16, 3), 120, dtype=np.uint8),
        world_xyz=np.ones((16, 16, 3), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="expected shape"):
        client.perceive([frame])


def test_fast_perception_facade_client_rpc_roundtrip(make_server_and_client) -> None:
    class _FakeFrontend:
        def describe(self):
            return {
                "backend": "fastsam_frozen_region_matcher",
                "matcher": "siglip2_fast",
                "label_policy": "negative_only",
            }

        def perceive_raw(self, observation_id, items):
            per_frame = []
            for rgb, valid_depth in items:
                mask = np.zeros(rgb.shape[:2], dtype=bool)
                mask[2:10, 2:10] = True
                valid = mask & valid_depth
                per_frame.append(
                    [
                        {
                            "score": 0.85,
                            "mask": mask,
                            "valid_mask": valid,
                            "label": {
                                "region_id": "r0",
                                "category": "bowl",
                                "description": "bowl",
                                "kind": "object",
                            },
                            "matching": {
                                "closed_set_label": "bowl",
                                "category": "bowl",
                                "cosine_margin": 0.1,
                                "negative_max_cosine": 0.05,
                                "top3": [{"label": "bowl", "cosine": 0.4}],
                                "rejection_rule": "generic_negative_or_uncalibrated_cosine_margin",
                            },
                            "image_sector": image_sector(mask),
                        }
                    ]
                )
            return per_frame, {
                **self.describe(),
                "observation_id": observation_id,
                "frontend_seconds": 0.01,
            }

    facade = FastPerceptionFacade(FastPerceptionConfig(), frontend=_FakeFrontend())
    with make_server_and_client(facade, "http") as rpc:
        client = FastPerceptionClient(rpc)
        assert client.describe()["matcher"] == "siglip2_fast"
        frames = [
            SimpleNamespace(
                observation_id="sensor_001",
                camera=cam,
                rgb=np.full((16, 16, 3), 120, dtype=np.uint8),
                world_xyz=np.ones((16, 16, 3), dtype=np.float64),
            )
            for cam in ("agentview", "wrist")
        ]
        rows, stats = client.perceive(frames)
        assert stats["observation_id"] == "sensor_001"
        assert len(rows) == 2
        for (frame, regions), expected_cam in zip(
            rows, ("agentview", "wrist"), strict=True
        ):
            assert frame.camera == expected_cam
            assert len(regions) == 1
            assert regions[0]["label"]["category"] == "bowl"
            assert regions[0]["valid_mask"].shape == (16, 16)
            assert int(regions[0]["valid_mask"].sum()) == 64
