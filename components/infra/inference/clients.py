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

"""Role-based RPC client wrappers (``grounder.*``, ``segmenter.*``, ``am_actor.*``, ``custom.*``)."""

from __future__ import annotations

import base64
import io
import math
import zlib
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import imageio.v2 as imageio
import numpy as np

from components.infra.inference.config import RoleEndpointConfig
from components.infra.inference.contracts import (
    GroundResult,
    PerceivedRegion,
    PerceiveFrame,
    PerceiveResult,
    SegmentResult,
    VerifyResult,
)
from components.infra.inference.transport import DEFAULT_RPC_TIMEOUT_S, RoleRpcTransport


def _normalize_image_input(
    image: bytes | bytearray | memoryview | np.ndarray,
) -> np.ndarray | bytes:
    if isinstance(image, np.ndarray):
        return np.ascontiguousarray(image)
    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        if not raw:
            raise ValueError("image bytes must be non-empty")
        return raw
    raise TypeError(
        f"image must be bytes-like or numpy.ndarray, got {type(image).__name__}"
    )


def _infer_image_size(
    image: bytes | bytearray | memoryview | np.ndarray,
) -> tuple[int, int] | None:
    if isinstance(image, np.ndarray) and image.ndim >= 2:
        return (int(image.shape[1]), int(image.shape[0]))
    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
            w = int.from_bytes(raw[16:20], "big")
            h = int.from_bytes(raw[20:24], "big")
            if w > 0 and h > 0:
                return (w, h)
    return None


def _coerce_transport(
    transport_or_endpoint: RoleRpcTransport | RoleEndpointConfig | str,
    *,
    default_timeout_s: float,
) -> tuple[RoleRpcTransport, bool, float]:
    if isinstance(transport_or_endpoint, RoleRpcTransport):
        return transport_or_endpoint, False, default_timeout_s
    if isinstance(transport_or_endpoint, RoleEndpointConfig):
        if not transport_or_endpoint.url:
            raise ValueError(
                f"endpoint config for role {transport_or_endpoint.role.value!r} has no url"
            )
        effective_timeout = (
            transport_or_endpoint.timeout_s
            if transport_or_endpoint.timeout_s is not None
            else default_timeout_s
        )
        transport = RoleRpcTransport(
            transport_or_endpoint.url,
            timeout_s=effective_timeout,
            prefer_msgpack=transport_or_endpoint.prefer_msgpack,
            allow_shm=transport_or_endpoint.allow_shm,
            api_key=transport_or_endpoint.api_key,
        )
        return transport, True, effective_timeout
    if isinstance(transport_or_endpoint, str):
        transport = RoleRpcTransport(
            transport_or_endpoint,
            timeout_s=default_timeout_s,
        )
        return transport, True, default_timeout_s
    raise TypeError(
        "expected RoleRpcTransport, RoleEndpointConfig, or URL string; "
        f"got {type(transport_or_endpoint).__name__}"
    )


def _normalize_box_xyxy(
    raw_box: Any,
) -> tuple[float, float, float, float] | None:
    if raw_box is None:
        return None
    if isinstance(raw_box, np.ndarray):
        raw_box = raw_box.tolist()
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise RuntimeError(f"invalid box_xyxy: {raw_box!r}")
    coords = tuple(float(v) for v in raw_box)
    if not all(math.isfinite(v) for v in coords):
        raise RuntimeError(f"non-finite box_xyxy: {raw_box!r}")
    return coords  # type: ignore[return-value]


def _decode_mask_payload(
    raw_mask: Any, *, expected_hw: tuple[int, int] | None = None
) -> np.ndarray:
    if isinstance(raw_mask, np.ndarray):
        arr = np.asarray(raw_mask)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise RuntimeError(f"expected 2D mask array, got shape {arr.shape}")
        mask = np.ascontiguousarray(arr > 0, dtype=bool)
        if expected_hw is not None and mask.shape != expected_hw:
            raise RuntimeError(
                f"mask shape {mask.shape} differs from expected {expected_hw}"
            )
        return mask
    if isinstance(raw_mask, list):
        arr = np.asarray(raw_mask)
        if arr.ndim != 2:
            raise RuntimeError(f"expected 2D mask list, got shape {arr.shape}")
        mask = np.ascontiguousarray(arr > 0, dtype=bool)
        if expected_hw is not None and mask.shape != expected_hw:
            raise RuntimeError(
                f"mask shape {mask.shape} differs from expected {expected_hw}"
            )
        return mask
    if isinstance(raw_mask, Mapping) and "shape" in raw_mask and "b64" in raw_mask:
        shape = raw_mask["shape"]
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 2
            or any(type(d) is not int or d <= 0 for d in shape)
        ):
            raise RuntimeError(f"invalid packed mask shape: {shape!r}")
        h, w = int(shape[0]), int(shape[1])
        if expected_hw is not None and (h, w) != expected_hw:
            raise RuntimeError(
                f"packed mask shape {(h, w)} differs from expected {expected_hw}"
            )
        expected_nbytes = (h * w + 7) // 8
        compressed = base64.b64decode(str(raw_mask["b64"]).encode("ascii"))
        raw = zlib.decompress(compressed)
        if len(raw) != expected_nbytes:
            raise RuntimeError(
                f"packed mask byte length mismatch: expected {expected_nbytes}, got {len(raw)}"
            )
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
        return np.ascontiguousarray(bits[: h * w].reshape((h, w)), dtype=bool)
    if isinstance(raw_mask, str):
        decoded = np.asarray(imageio.imread(io.BytesIO(base64.b64decode(raw_mask))))
        if decoded.ndim == 3:
            decoded = decoded[..., 0]
        mask = np.ascontiguousarray(decoded > 0, dtype=bool)
        if expected_hw is not None and mask.shape != expected_hw:
            raise RuntimeError(
                f"mask shape {mask.shape} differs from expected {expected_hw}"
            )
        return mask
    raise RuntimeError(f"unsupported mask payload type: {type(raw_mask).__name__}")


class _BaseRoleClient:
    """Shared lifecycle wrapper around :class:`RoleRpcTransport`."""

    def __init__(
        self,
        transport_or_endpoint: RoleRpcTransport | RoleEndpointConfig | str,
        *,
        timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
    ) -> None:
        transport, owns, effective_timeout = _coerce_transport(
            transport_or_endpoint, default_timeout_s=timeout_s
        )
        self._transport = transport
        self._owns_transport = owns
        self._timeout_s = float(effective_timeout)

    @property
    def transport(self) -> RoleRpcTransport:
        """Return the underlying :class:`RoleRpcTransport`."""
        return self._transport

    def health(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """Query endpoint health."""
        return self._transport.health(timeout_s=timeout_s)

    def wait_for_ready(
        self,
        *,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.25,
        daemon: Any | None = None,
    ) -> dict[str, Any]:
        """Poll endpoint health until ready."""
        return self._transport.wait_for_ready(
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            daemon=daemon,
        )

    def close(self) -> None:
        """Close the transport if owned by this client."""
        if self._owns_transport:
            self._transport.close()

    def __enter__(self) -> _BaseRoleClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class GrounderClient(_BaseRoleClient):
    """Client for the ``grounder`` role (``grounder.describe``, ``grounder.ground``, ``grounder.verify``)."""

    def __init__(
        self,
        transport_or_endpoint: RoleRpcTransport | RoleEndpointConfig | str,
        *,
        timeout_s: float = 180.0,
        default_point_mode: Literal[
            "manipulation", "native", "surface"
        ] = "manipulation",
    ) -> None:
        if default_point_mode not in {"manipulation", "native", "surface"}:
            raise ValueError(
                "default_point_mode must be 'manipulation', 'native', or 'surface'"
            )
        super().__init__(transport_or_endpoint, timeout_s=timeout_s)
        self._default_point_mode = default_point_mode

    def describe(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Call ``grounder.describe`` and return capability metadata."""
        payload = self._transport.call(
            "grounder.describe",
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def ground(
        self,
        image: bytes | bytearray | memoryview | np.ndarray | None = None,
        query: str = "",
        *,
        point_mode: Literal["manipulation", "native", "surface"] | None = None,
        frame_ref: str | None = None,
        timeout_s: float | None = None,
    ) -> GroundResult:
        """Locate ``query`` in ``image`` using unified ``point_xy = (x, y)`` (``(col, row)``)."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("ground requires a non-empty query")
        mode = point_mode if point_mode is not None else self._default_point_mode
        if mode not in {"manipulation", "native", "surface"}:
            raise ValueError(
                "point_mode must be 'manipulation', 'native', or 'surface'"
            )

        call_kwargs: dict[str, Any] = {
            "query": query.strip(),
            "mode": mode,
        }
        if frame_ref is not None:
            call_kwargs["frame_ref"] = frame_ref
        if image is not None:
            call_kwargs["image"] = _normalize_image_input(image)
        elif frame_ref is None:
            raise ValueError("ground requires either 'image' or 'frame_ref'")
        payload = self._transport.call(
            "grounder.ground",
            kwargs=call_kwargs,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return self._decode_ground_result(
            payload,
            fallback_image_size=(
                _infer_image_size(image) if image is not None else None
            ),
        )

    def verify(
        self,
        image: bytes | bytearray | memoryview | np.ndarray | None = None,
        query: str | None = None,
        *,
        point_xy: Sequence[float | int] | None = None,
        isolated: bool = False,
        frame_ref: str | None = None,
        timeout_s: float | None = None,
    ) -> VerifyResult:
        """Verify candidate identity in ``image`` or ``frame_ref`` against ``query``."""
        kwargs: dict[str, Any] = {
            "query": query.strip()
            if isinstance(query, str) and query.strip()
            else None,
            "isolated": bool(isolated),
        }
        if frame_ref is not None:
            kwargs["frame_ref"] = frame_ref
        if image is not None:
            kwargs["image"] = _normalize_image_input(image)
        elif frame_ref is None:
            raise ValueError("verify requires either 'image' or 'frame_ref'")
        if point_xy is not None:
            if len(point_xy) != 2:
                raise ValueError(f"point_xy must be [x, y], got {point_xy!r}")
            kwargs["point_xy"] = [float(point_xy[0]), float(point_xy[1])]

        payload = self._transport.call(
            "grounder.verify",
            kwargs=kwargs,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return self._decode_verify_result(payload)

    @staticmethod
    def _decode_ground_result(
        payload: Any, *, fallback_image_size: tuple[int, int] | None = None
    ) -> GroundResult:
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"invalid grounder.ground response: {payload!r}")
        raw = dict(payload)
        raw_size = payload.get("image_size")
        if raw_size is None and isinstance(payload.get("extra"), Mapping):
            raw_size = payload["extra"].get("image_size")
        image_size: tuple[int, int] | None = fallback_image_size
        if raw_size is not None:
            if (
                not isinstance(raw_size, (list, tuple))
                or len(raw_size) != 2
                or any(type(v) is not int or v <= 0 for v in raw_size)
            ):
                raise RuntimeError(f"invalid grounder image_size: {raw_size!r}")
            image_size = (int(raw_size[0]), int(raw_size[1]))

        raw_answer = payload.get("answer")
        if raw_answer is None:
            raw_answer = payload.get("raw_text")
        answer = str(raw_answer) if raw_answer is not None else None

        raw_score = payload.get("score")
        if raw_score is None:
            raw_score = payload.get("confidence")
        score = float(raw_score) if raw_score is not None else None

        raw_point = payload.get("point_xy")
        if raw_point is None:
            found_flag = bool(payload.get("found", False))
            if found_flag:
                raise RuntimeError(
                    "grounder.ground response marked found=True without point_xy"
                )
            return GroundResult(
                found=False,
                point_xy=None,
                image_size=image_size,
                answer=answer,
                score=score,
                raw=raw,
            )

        if isinstance(raw_point, np.ndarray):
            raw_point = raw_point.tolist()
        if not isinstance(raw_point, (list, tuple)) or len(raw_point) != 2:
            raise RuntimeError(f"invalid grounder point_xy: {raw_point!r}")
        try:
            col, row = float(raw_point[0]), float(raw_point[1])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"invalid grounder point_xy: {raw_point!r}") from exc
        if not math.isfinite(col) or not math.isfinite(row):
            raise RuntimeError(f"non-finite grounder point_xy: {raw_point!r}")

        found = bool(payload.get("found", True))
        return GroundResult(
            found=found,
            point_xy=(col, row) if found else None,
            image_size=image_size,
            answer=answer,
            score=score,
            raw=raw,
        )

    @staticmethod
    def _decode_verify_result(payload: Any) -> VerifyResult:
        if isinstance(payload, str):
            return VerifyResult(answer=payload, raw={"answer": payload})
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"invalid grounder.verify response: {payload!r}")
        raw = dict(payload)
        verified_raw = payload.get("verified")
        if verified_raw is None:
            verified_raw = payload.get("match")
        verified = bool(verified_raw) if isinstance(verified_raw, bool) else None

        answer_raw = payload.get("answer")
        if answer_raw is None:
            answer_raw = payload.get("reason")
        if answer_raw is None and verified is not None:
            answer_raw = "yes" if verified else "no"
        if not isinstance(answer_raw, str):
            raise RuntimeError(f"invalid grounder.verify answer: {payload!r}")

        conf_raw = payload.get("confidence")
        confidence = float(conf_raw) if conf_raw is not None else None
        return VerifyResult(
            answer=answer_raw,
            verified=verified,
            confidence=confidence,
            raw=raw,
        )


class SegmenterClient(_BaseRoleClient):
    """Client for the ``segmenter`` role (``segmenter.describe``, ``segmenter.perceive``, ``segmenter.segment``)."""

    def __init__(
        self,
        transport_or_endpoint: RoleRpcTransport | RoleEndpointConfig | str,
        *,
        timeout_s: float = 120.0,
    ) -> None:
        super().__init__(transport_or_endpoint, timeout_s=timeout_s)

    def describe(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Call ``segmenter.describe`` and return capability metadata."""
        payload = self._transport.call(
            "segmenter.describe",
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def perceive(
        self,
        observation_id: str,
        frames: Sequence[PerceiveFrame | Mapping[str, Any] | Any],
        *,
        timeout_s: float | None = None,
    ) -> PerceiveResult:
        """Call ``segmenter.perceive`` across a batch of camera frames."""
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError("observation_id must be a non-empty string")
        frame_list = list(frames)
        if not frame_list:
            raise ValueError("perceive requires at least one frame")

        wire_frames: list[dict[str, Any]] = []
        expected_shapes: list[tuple[int, int] | None] = []
        for frame in frame_list:
            if isinstance(frame, PerceiveFrame):
                camera = frame.camera
                rgb = (
                    np.ascontiguousarray(frame.rgb, dtype=np.uint8)
                    if frame.rgb is not None
                    else None
                )
                valid_depth = frame.valid_depth
            elif isinstance(frame, Mapping):
                camera = str(frame.get("camera") or frame.get("camera_id") or "")
                rgb_val = frame.get("rgb")
                if rgb_val is None:
                    rgb_val = frame.get("image")
                if rgb_val is None and not frame.get("frame_ref"):
                    raise ValueError(
                        "frame mapping requires 'rgb', 'image', or 'frame_ref'"
                    )
                rgb = (
                    np.ascontiguousarray(rgb_val, dtype=np.uint8)
                    if rgb_val is not None
                    else None
                )
                valid_depth = frame.get("valid_depth")
            else:
                camera = str(getattr(frame, "camera"))
                frame_ref = getattr(frame, "frame_ref", None)
                raw_rgb = getattr(frame, "rgb", None)
                rgb = (
                    np.ascontiguousarray(raw_rgb, dtype=np.uint8)
                    if raw_rgb is not None
                    else None
                )
                valid_depth = getattr(frame, "valid_depth", None)
                if valid_depth is None:
                    world_xyz = getattr(frame, "world_xyz", None)
                    if world_xyz is not None:
                        valid_depth = np.isfinite(world_xyz).all(axis=2)

            if rgb is not None:
                if rgb.ndim != 3 or rgb.shape[2] != 3:
                    raise ValueError(f"expected HxWx3 RGB frame, got shape {rgb.shape}")
                expected_shapes.append((int(rgb.shape[0]), int(rgb.shape[1])))
                item: dict[str, Any] = {"camera": camera, "rgb": rgb}
            else:
                if isinstance(frame, Mapping):
                    frame_ref = frame.get("frame_ref")
                else:
                    frame_ref = getattr(frame, "frame_ref", None)
                if not frame_ref:
                    raise ValueError(f"frame {camera!r} missing 'rgb' and 'frame_ref'")
                expected_shapes.append(None)
                item = {"camera": camera, "frame_ref": str(frame_ref)}
            if valid_depth is not None:
                item["valid_depth"] = np.ascontiguousarray(valid_depth, dtype=bool)
            wire_frames.append(item)

        payload = self._transport.call(
            "segmenter.perceive",
            kwargs={"observation_id": observation_id, "frames": wire_frames},
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return self._decode_perceive_result(
            payload,
            observation_id=observation_id,
            expected_shapes=expected_shapes,
        )

    def segment(
        self,
        image: bytes | bytearray | memoryview | np.ndarray | None = None,
        *,
        text_prompt: str | None = None,
        point_xy: Sequence[float | int] | None = None,
        box_xyxy: Sequence[float | int] | None = None,
        min_score: float = 0.2,
        frame_ref: str | None = None,
        timeout_s: float | None = None,
    ) -> SegmentResult:
        """Segment ``image`` using ``text_prompt``, ``point_xy = [x, y]``, or ``box_xyxy = [x1, y1, x2, y2]``."""
        prompt = text_prompt.strip() if isinstance(text_prompt, str) else None
        has_text = bool(prompt)
        has_point = point_xy is not None
        has_box = box_xyxy is not None
        if not has_text and not has_point and not has_box:
            raise ValueError(
                "segment requires at least one of text_prompt, point_xy, or box_xyxy"
            )
        score_thresh = float(min_score)
        if not 0.0 <= score_thresh <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        kwargs: dict[str, Any] = {"min_score": score_thresh}
        if frame_ref is not None:
            kwargs["frame_ref"] = frame_ref
        if image is not None:
            kwargs["image"] = _normalize_image_input(image)
        elif frame_ref is None:
            raise ValueError("segment requires either 'image' or 'frame_ref'")
        if has_text:
            kwargs["text_prompt"] = prompt
        if has_point:
            assert point_xy is not None
            if len(point_xy) != 2:
                raise ValueError(
                    f"point_xy must have 2 elements [x, y], got {point_xy!r}"
                )
            x_val, y_val = float(point_xy[0]), float(point_xy[1])
            if not math.isfinite(x_val) or not math.isfinite(y_val):
                raise ValueError(f"point_xy must be finite, got {point_xy!r}")
            kwargs["point_xy"] = [x_val, y_val]
        if has_box:
            assert box_xyxy is not None
            if len(box_xyxy) != 4:
                raise ValueError(
                    f"box_xyxy must have 4 elements [x1, y1, x2, y2], got {box_xyxy!r}"
                )
            coords = [float(v) for v in box_xyxy]
            if not all(math.isfinite(v) for v in coords):
                raise ValueError(f"box_xyxy must be finite, got {box_xyxy!r}")
            kwargs["box_xyxy"] = coords

        payload = self._transport.call(
            "segmenter.segment",
            kwargs=kwargs,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return self._decode_segment_result(payload)

    @staticmethod
    def _decode_perceive_result(
        payload: Any,
        *,
        observation_id: str,
        expected_shapes: list[tuple[int, int] | None],
    ) -> PerceiveResult:
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"invalid segmenter.perceive response: {payload!r}")
        raw_frames = payload.get("frames")
        if not isinstance(raw_frames, list) or len(raw_frames) != len(expected_shapes):
            raise RuntimeError(
                f"segmenter.perceive returned {len(raw_frames) if isinstance(raw_frames, list) else type(raw_frames).__name__} frames, "
                f"expected {len(expected_shapes)}"
            )
        decoded_frames: list[tuple[PerceivedRegion, ...]] = []
        for expected_hw, raw_regions in zip(expected_shapes, raw_frames, strict=True):
            if not isinstance(raw_regions, list):
                raise RuntimeError(f"invalid region list in perceive: {raw_regions!r}")
            regions: list[PerceivedRegion] = []
            for region in raw_regions:
                if not isinstance(region, Mapping):
                    raise RuntimeError(f"invalid region entry: {region!r}")
                mask = _decode_mask_payload(
                    region["valid_mask"], expected_hw=expected_hw
                )
                regions.append(
                    PerceivedRegion(
                        score=float(region["score"]),
                        valid_mask=mask,
                        label=dict(region.get("label") or {}),
                        matching=dict(region.get("matching") or {}),
                        image_sector=dict(region.get("image_sector") or {}),
                        box_xyxy=_normalize_box_xyxy(region.get("box_xyxy")),
                        raw=dict(region),
                    )
                )
            decoded_frames.append(tuple(regions))
        return PerceiveResult(
            observation_id=str(payload.get("observation_id") or observation_id),
            frames=tuple(decoded_frames),
            stats=dict(payload.get("stats") or {}),
            raw=dict(payload),
        )

    @staticmethod
    def _decode_segment_result(payload: Any) -> SegmentResult:
        if not isinstance(payload, Mapping) or not isinstance(
            payload.get("found"), bool
        ):
            raise RuntimeError(f"invalid segmenter.segment response: {payload!r}")
        raw = dict(payload)
        score = payload.get("score")
        if (
            score is None
            and isinstance(payload.get("scores"), list)
            and payload["scores"]
        ):
            score = payload["scores"][0]
        score_val = float(score) if score is not None else None

        raw_box = payload.get("box_xyxy")
        if (
            raw_box is None
            and isinstance(payload.get("boxes_xyxy"), list)
            and payload["boxes_xyxy"]
        ):
            raw_box = payload["boxes_xyxy"][0]
        box_xyxy = _normalize_box_xyxy(raw_box)

        if not payload["found"]:
            return SegmentResult(
                found=False,
                score=score_val,
                box_xyxy=box_xyxy,
                reason=str(payload.get("reason") or "segmenter found no mask"),
                raw=raw,
            )

        raw_mask = payload.get("mask")
        if raw_mask is None:
            raw_mask = payload.get("masks")
        if raw_mask is None:
            raise RuntimeError(
                "segmenter.segment response marked found=True without mask"
            )
        mask = _decode_mask_payload(raw_mask)
        shape_raw = payload.get("mask_shape")
        if shape_raw is not None:
            if (
                not isinstance(shape_raw, (list, tuple))
                or len(shape_raw) != 2
                or any(type(d) is not int or d <= 0 for d in shape_raw)
            ):
                raise RuntimeError(f"invalid mask_shape: {shape_raw!r}")
            mask_shape = (int(shape_raw[0]), int(shape_raw[1]))
            if mask.shape != mask_shape:
                raise RuntimeError(
                    f"segmenter mask shape mismatch: response={mask_shape}, decoded={mask.shape}"
                )
        else:
            mask_shape = (int(mask.shape[0]), int(mask.shape[1]))

        return SegmentResult(
            found=True,
            score=score_val,
            box_xyxy=box_xyxy,
            mask=mask,
            mask_shape=mask_shape,
            reason=str(payload["reason"])
            if payload.get("reason") is not None
            else None,
            raw=raw,
        )


class AMActorClient(_BaseRoleClient):
    """Client for the reserved ``am_actor`` role (``am_actor.*``)."""

    def describe(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Call ``am_actor.describe``."""
        payload = self._transport.call(
            "am_actor.describe",
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def act(
        self,
        observation: Mapping[str, Any],
        *,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Call ``am_actor.act`` with ``observation``."""
        payload = self._transport.call(
            "am_actor.act",
            kwargs={"observation": dict(observation), **kwargs},
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def reset(self, *, timeout_s: float | None = None, **kwargs: Any) -> dict[str, Any]:
        """Call ``am_actor.reset``."""
        payload = self._transport.call(
            "am_actor.reset",
            kwargs=kwargs,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def call(
        self, method: str, *, timeout_s: float | None = None, **kwargs: Any
    ) -> Any:
        """Invoke any ``am_actor.*`` method."""
        rpc_method = method if method.startswith("am_actor.") else f"am_actor.{method}"
        return self._transport.call(
            rpc_method,
            kwargs=kwargs,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )


class CustomRoleClient(_BaseRoleClient):
    """Client for the reserved ``custom`` role (``custom.*``)."""

    def describe(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Call ``custom.describe``."""
        payload = self._transport.call(
            "custom.describe",
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def invoke(
        self,
        action: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Invoke ``custom.invoke`` with ``action`` and optional ``payload``."""
        return self._transport.call(
            "custom.invoke",
            kwargs={
                "action": action,
                "payload": dict(payload) if payload is not None else {},
                **kwargs,
            },
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )

    def call(
        self, method: str, *, timeout_s: float | None = None, **kwargs: Any
    ) -> Any:
        """Invoke an arbitrary ``custom.<method>`` RPC endpoint."""
        rpc_method = method if method.startswith("custom.") else f"custom.{method}"
        return self._transport.call(
            rpc_method,
            kwargs=kwargs,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
