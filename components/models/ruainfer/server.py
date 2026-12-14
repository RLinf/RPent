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

"""Protocol bridge RPC server translating native RPent model RPCs to RUAInfer.

Exposes RPent's native ``sam3.*``, ``molmo.*``, or ``fast_perception.*`` RPC
contracts on a local :class:`~rpent.utils.rpc.RpcFacade` and forwards requests
to an upstream RUAInfer endpoint (discovered via ``/v1/ruainfer/manifest`` or
configured directly via ``--upstream-url``).

Example::

    python -m components.models.ruainfer.server \
        --role sam3 --host 127.0.0.1 --port 8114 \
        --ruainfer-url http://127.0.0.1:9000
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
from collections.abc import Mapping
from typing import Any, Literal

import imageio.v2 as imageio
import numpy as np

from components.models.ruainfer.protocol import (
    GrounderClient,
    PerceiveFrame,
    SegmenterClient,
    resolve_bridge_endpoint,
)
from rpent.utils.logging import get_logger
from rpent.utils.rpc import RpcFacade

logger = get_logger("ruainfer_bridge_server")

BridgeRole = Literal["sam3", "molmo", "fast_perception"]
_VALID_ROLES: tuple[str, ...] = ("sam3", "molmo", "fast_perception")
_DEFAULT_TIMEOUTS_S: dict[str, float] = {
    "sam3": 120.0,
    "molmo": 180.0,
    "fast_perception": 120.0,
}


def _decode_base64_bytes(value: Any, *, field_name: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    if not value:
        raise ValueError(f"{field_name} is empty")
    raw = base64.b64decode(value, validate=True)
    if not raw:
        raise ValueError(f"{field_name} is empty")
    return raw


def _encode_mask_png(mask: np.ndarray) -> str:
    arr = np.ascontiguousarray(mask > 0, dtype=np.uint8) * 255
    buffer = io.BytesIO()
    imageio.imwrite(buffer, arr, format="png")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_png_rgb(value: Any, *, field_name: str = "rgb_png_base64") -> np.ndarray:
    raw = _decode_base64_bytes(value, field_name=field_name)
    arr = np.asarray(imageio.imread(io.BytesIO(raw)), dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB PNG for {field_name}, got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _decode_png_bool_mask(
    value: Any,
    *,
    field_name: str = "valid_depth_png_base64",
    expected_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    raw = _decode_base64_bytes(value, field_name=field_name)
    arr = np.asarray(imageio.imread(io.BytesIO(raw)))
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"expected 2D mask PNG for {field_name}, got {arr.shape}")
    if expected_hw is not None and arr.shape != expected_hw:
        raise ValueError(
            f"{field_name} shape {arr.shape} differs from expected {expected_hw}"
        )
    return np.ascontiguousarray(arr > 0, dtype=bool)


class RUAInferBridgeFacade(RpcFacade):
    """Protocol bridge translating native RPent RPCs to RUAInfer role RPCs."""

    def __init__(
        self,
        *,
        role: BridgeRole,
        upstream_client: SegmenterClient | GrounderClient | None = None,
        ruainfer_url: str | None = None,
        upstream_url: str | None = None,
        api_key: str | None = None,
        prefer_msgpack: bool = True,
        allow_shm: bool = True,
        timeout_s: float | None = None,
    ) -> None:
        if role not in _VALID_ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {_VALID_ROLES}")
        super().__init__()
        self._role = role
        effective_timeout = (
            float(timeout_s) if timeout_s is not None else _DEFAULT_TIMEOUTS_S[role]
        )

        if upstream_client is not None:
            self._upstream = upstream_client
            self._owns_upstream = False
        else:
            endpoint = resolve_bridge_endpoint(
                role,
                ruainfer_url=ruainfer_url,
                upstream_url=upstream_url,
                api_key=api_key,
                prefer_msgpack=prefer_msgpack,
                allow_shm=allow_shm,
            )
            if role == "molmo":
                self._upstream = GrounderClient(endpoint, timeout_s=effective_timeout)
            else:
                self._upstream = SegmenterClient(endpoint, timeout_s=effective_timeout)
            self._owns_upstream = True

        self._register_rpc()

    def _register_rpc(self) -> None:
        if self._role == "sam3":
            self._rpc["sam3.segment"] = self.sam3_segment
            self._readonly_methods.add("sam3.segment")
        elif self._role == "molmo":
            self._rpc["molmo.ground"] = self.molmo_ground
            self._readonly_methods.add("molmo.ground")
            self._rpc["molmo.verify"] = self.molmo_verify
            self._readonly_methods.add("molmo.verify")
        else:
            self._rpc["fast_perception.perceive"] = self.fast_perception_perceive
            self._readonly_methods.add("fast_perception.perceive")

    def close(self) -> None:
        """Close the owned upstream RUAInfer client, if any."""
        if self._owns_upstream and getattr(self, "_upstream", None) is not None:
            self._upstream.close()
            self._upstream = None  # type: ignore[assignment]

    def sam3_segment(
        self,
        image_base64: str,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        """Translate native ``sam3.segment`` (``[row, col]``) to ``segmenter.segment`` (``[x, y]``)."""
        prompt = text_prompt.strip() if isinstance(text_prompt, str) else None
        has_text = bool(prompt)
        has_point = point is not None
        if has_text == has_point:
            raise ValueError("provide exactly one of text_prompt or point")
        if has_point and (not isinstance(point, (list, tuple)) or len(point) != 2):
            raise ValueError("point must be [row, col]")
        try:
            score_thresh = float(min_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"min_score must be a number, got {min_score!r}") from exc
        if not 0.0 <= score_thresh <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        image_bytes = _decode_base64_bytes(image_base64, field_name="image_base64")
        point_xy: list[float] | None = None
        if has_point:
            assert point is not None
            row, col = float(point[0]), float(point[1])
            point_xy = [col, row]

        assert isinstance(self._upstream, SegmenterClient)
        result = self._upstream.segment(
            image_bytes,
            text_prompt=prompt if has_text else None,
            point_xy=point_xy,
            min_score=score_thresh,
        )

        out: dict[str, Any] = {"found": bool(result.found)}
        if result.score is not None:
            out["score"] = float(result.score)
        if result.box_xyxy is not None:
            out["box"] = [float(v) for v in result.box_xyxy]
        if result.found:
            if result.mask is None:
                raise RuntimeError(
                    "upstream segmenter.segment marked found=True without mask"
                )
            out["mask_png_base64"] = _encode_mask_png(result.mask)
            out["mask_shape"] = [int(result.mask.shape[0]), int(result.mask.shape[1])]
        if result.reason is not None:
            out["reason"] = result.reason
        return out

    def molmo_ground(
        self,
        image_base64: str,
        query: str,
        *,
        point_mode: Literal["manipulation", "native", "surface"] = "manipulation",
    ) -> dict[str, Any]:
        """Translate native ``molmo.ground`` to ``grounder.ground``."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("ground requires a non-empty query")
        if point_mode not in ("manipulation", "native", "surface"):
            raise ValueError("point_mode must be manipulation, native, or surface")
        image_bytes = _decode_base64_bytes(image_base64, field_name="image_base64")

        assert isinstance(self._upstream, GrounderClient)
        result = self._upstream.ground(
            image_bytes,
            query.strip(),
            point_mode=point_mode,
        )

        out: dict[str, Any] = {}
        if result.found and result.point_xy is not None:
            out["point_xy"] = [float(result.point_xy[0]), float(result.point_xy[1])]
        if result.answer is not None:
            out["answer"] = result.answer
        if result.image_size is not None:
            out["image_size"] = [int(result.image_size[0]), int(result.image_size[1])]
        return out

    def molmo_verify(
        self,
        image_base64: str,
        query: str | None = None,
        *,
        isolated: bool = False,
    ) -> dict[str, str]:
        """Translate native ``molmo.verify`` to ``grounder.verify``."""
        if query is not None and (not isinstance(query, str) or not query.strip()):
            raise ValueError("verification requires a nonempty target")
        image_bytes = _decode_base64_bytes(image_base64, field_name="image_base64")

        assert isinstance(self._upstream, GrounderClient)
        result = self._upstream.verify(
            image_bytes,
            query.strip() if query is not None else None,
            isolated=bool(isolated),
        )
        return {"answer": result.answer}

    def fast_perception_perceive(
        self,
        observation_id: str,
        frames: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Translate native ``fast_perception.perceive`` to ``segmenter.perceive``."""
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError("observation_id must be a non-empty string")
        if not isinstance(frames, list) or not frames:
            raise ValueError("frames must be a non-empty list")

        perceive_frames: list[PerceiveFrame] = []
        for idx, frame in enumerate(frames):
            if not isinstance(frame, Mapping):
                raise ValueError(f"frame[{idx}] must be a mapping")
            camera = str(frame.get("camera") or "")
            if not camera:
                raise ValueError(f"frame[{idx}] missing camera")
            rgb = _decode_png_rgb(
                frame.get("rgb_png_base64"),
                field_name=f"frames[{idx}].rgb_png_base64",
            )
            hw = (int(rgb.shape[0]), int(rgb.shape[1]))
            raw_valid_depth = frame.get("valid_depth_png_base64")
            valid_depth = (
                _decode_png_bool_mask(
                    raw_valid_depth,
                    field_name=f"frames[{idx}].valid_depth_png_base64",
                    expected_hw=hw,
                )
                if raw_valid_depth is not None
                else None
            )
            perceive_frames.append(
                PerceiveFrame(camera=camera, rgb=rgb, valid_depth=valid_depth)
            )

        assert isinstance(self._upstream, SegmenterClient)
        result = self._upstream.perceive(observation_id, perceive_frames)

        encoded_frames: list[list[dict[str, Any]]] = []
        for region_tuple in result.frames:
            encoded_regions: list[dict[str, Any]] = []
            for region in region_tuple:
                entry: dict[str, Any] = {
                    "score": float(region.score),
                    "valid_mask_png_base64": _encode_mask_png(region.valid_mask),
                    "valid_mask_shape": [
                        int(region.valid_mask.shape[0]),
                        int(region.valid_mask.shape[1]),
                    ],
                    "label": dict(region.label),
                    "matching": dict(region.matching),
                    "image_sector": dict(region.image_sector),
                }
                if region.box_xyxy is not None:
                    entry["box_xyxy"] = [float(v) for v in region.box_xyxy]
                encoded_regions.append(entry)
            encoded_frames.append(encoded_regions)

        return {
            "observation_id": result.observation_id,
            "frames": encoded_frames,
            "stats": dict(result.stats),
        }


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RUAInfer protocol bridge RPC server for RPent"
    )
    parser.add_argument(
        "--role",
        required=True,
        choices=list(_VALID_ROLES),
        help="Native RPent model RPC role to expose",
    )
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8114)
    upstream = parser.add_mutually_exclusive_group(required=True)
    upstream.add_argument(
        "--ruainfer-url",
        default=None,
        help="Base URL of the RUAInfer server (discovers endpoints via /v1/ruainfer/manifest)",
    )
    upstream.add_argument(
        "--upstream-url",
        default=None,
        help="Direct upstream RUAInfer role RPC endpoint URL",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key for the upstream RUAInfer endpoint",
    )
    parser.add_argument(
        "--prefer-msgpack",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Negotiate msgpack transport with the upstream RUAInfer endpoint",
    )
    parser.add_argument(
        "--allow-shm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow /dev/shm zero-copy transfer for same-host upstream msgpack calls",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help="Upstream RPC call timeout in seconds",
    )
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Start the RUAInfer protocol bridge RPC server and serve until terminated."""
    args = _build_argparser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    facade = RUAInferBridgeFacade(
        role=args.role,
        ruainfer_url=args.ruainfer_url,
        upstream_url=args.upstream_url,
        api_key=args.api_key,
        prefer_msgpack=args.prefer_msgpack,
        allow_shm=args.allow_shm,
        timeout_s=args.timeout_s,
    )
    logger.info(
        "starting RUAInfer bridge (role=%s, transport=%s, host=%s, port=%d)",
        args.role,
        args.transport,
        args.host,
        args.port,
    )
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
