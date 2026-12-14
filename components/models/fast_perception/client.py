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

"""Transport-independent client for RPent's FastPerception service."""

from __future__ import annotations

import base64
import io
from collections.abc import Iterable, Mapping
from typing import Any

import imageio.v2 as imageio
import numpy as np

from rpent.utils.rpc import RpcClient


def _encode_png_base64(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    imageio.imwrite(buffer, array, format="png")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_mask_png(
    encoded_mask: Any,
    shape: Any,
    *,
    expected_hw: tuple[int, int],
) -> np.ndarray:
    if not isinstance(encoded_mask, str) or not encoded_mask:
        raise RuntimeError(
            "fast_perception response region missing valid_mask_png_base64"
        )
    if shape is not None:
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 2
            or any(type(dim) is not int or dim <= 0 for dim in shape)
        ):
            raise RuntimeError(f"invalid valid_mask_shape: {shape!r}")
        declared_hw = (int(shape[0]), int(shape[1]))
        if declared_hw != expected_hw:
            raise RuntimeError(
                f"valid_mask_shape {declared_hw} differs from expected {expected_hw}"
            )

    try:
        raw = base64.b64decode(encoded_mask, validate=True)
        decoded = np.asarray(imageio.imread(io.BytesIO(raw)))
    except Exception as exc:
        raise RuntimeError(f"could not decode fast_perception PNG mask: {exc}") from exc
    if decoded.ndim == 3:
        decoded = decoded[..., 0]
    if decoded.shape != expected_hw:
        raise RuntimeError(
            f"valid_mask shape {decoded.shape} differs from expected {expected_hw}"
        )
    return np.ascontiguousarray(decoded > 0, dtype=bool)


class FastPerceptionClient:
    """Client wrapping ``fast_perception.perceive`` over any :class:`RpcClient`."""

    def __init__(self, client: RpcClient, *, timeout_s: float = 120.0) -> None:
        self._client = client
        self._timeout_s = float(timeout_s)

    def perceive(
        self, frames: Iterable[Any]
    ) -> tuple[list[tuple[Any, list[dict[str, Any]]]], dict[str, Any]]:
        """Run ``fast_perception.perceive`` across same-observation camera frames."""
        frame_list = list(frames)
        if not frame_list or len({f.observation_id for f in frame_list}) != 1:
            raise ValueError("fast frontend needs same-observation camera frames")

        wire_frames: list[dict[str, Any]] = []
        expected_shapes: list[tuple[int, int]] = []
        for frame in frame_list:
            rgb = np.ascontiguousarray(frame.rgb, dtype=np.uint8)
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"expected HxWx3 RGB frame, got shape {rgb.shape}")
            hw = (int(rgb.shape[0]), int(rgb.shape[1]))
            expected_shapes.append(hw)

            valid_depth = getattr(frame, "valid_depth", None)
            if valid_depth is None:
                valid_depth = np.isfinite(frame.world_xyz).all(axis=2)
            valid_mask_u8 = (
                np.ascontiguousarray(valid_depth, dtype=bool).astype(np.uint8) * 255
            )
            if valid_mask_u8.shape != hw:
                raise ValueError(
                    f"valid_depth shape {valid_mask_u8.shape} differs from RGB shape {hw}"
                )

            wire_frames.append(
                {
                    "camera": str(frame.camera),
                    "rgb_png_base64": _encode_png_base64(rgb),
                    "valid_depth_png_base64": _encode_png_base64(valid_mask_u8),
                }
            )

        payload = self._client.call(
            "fast_perception.perceive",
            kwargs={
                "observation_id": str(frame_list[0].observation_id),
                "frames": wire_frames,
            },
            timeout_s=self._timeout_s,
        )
        return self._decode_response(payload, frame_list, expected_shapes)

    @staticmethod
    def _decode_response(
        payload: Any,
        frame_list: list[Any],
        expected_shapes: list[tuple[int, int]],
    ) -> tuple[list[tuple[Any, list[dict[str, Any]]]], dict[str, Any]]:
        if not isinstance(payload, Mapping):
            raise RuntimeError(
                f"invalid fast_perception.perceive response: {payload!r}"
            )
        raw_frames = payload.get("frames")
        if not isinstance(raw_frames, list) or len(raw_frames) != len(frame_list):
            raise RuntimeError(
                f"fast_perception.perceive returned "
                f"{len(raw_frames) if isinstance(raw_frames, list) else type(raw_frames).__name__} "
                f"frames, expected {len(frame_list)}"
            )

        rows: list[tuple[Any, list[dict[str, Any]]]] = []
        for frame, expected_hw, raw_regions in zip(
            frame_list, expected_shapes, raw_frames, strict=True
        ):
            if not isinstance(raw_regions, list):
                raise RuntimeError(f"invalid region list in perceive: {raw_regions!r}")
            decoded: list[dict[str, Any]] = []
            for region in raw_regions:
                if not isinstance(region, Mapping):
                    raise RuntimeError(f"invalid region entry: {region!r}")
                valid_mask = _decode_mask_png(
                    region.get("valid_mask_png_base64"),
                    region.get("valid_mask_shape"),
                    expected_hw=expected_hw,
                )
                entry: dict[str, Any] = {
                    "score": float(region["score"]),
                    "valid_mask": valid_mask,
                    "label": dict(region.get("label") or {}),
                    "matching": dict(region.get("matching") or {}),
                    "image_sector": dict(region.get("image_sector") or {}),
                }
                if region.get("box_xyxy") is not None:
                    entry["box_xyxy"] = [float(v) for v in region["box_xyxy"]]
                decoded.append(entry)
            rows.append((frame, decoded))

        stats = dict(payload.get("stats") or {})
        return rows, stats

    def close(self) -> None:
        """No-op; the caller owns the underlying :class:`RpcClient`."""


__all__ = ["FastPerceptionClient"]
