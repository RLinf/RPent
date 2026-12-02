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

"""Transport-independent client for RPent's SAM3 segmentation service."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Any

import imageio.v2 as imageio
import numpy as np

from rpent.utils.rpc import RpcClient, RpcError


@dataclass(frozen=True)
class Sam3Result:
    """One top-ranked SAM3 segmentation result."""

    found: bool
    score: float | None = None
    box: list[float] | None = None
    mask: np.ndarray | None = None
    mask_shape: tuple[int, int] | None = None
    reason: str | None = None


def _image_payload(image: bytes | bytearray | memoryview | np.ndarray) -> str:
    if isinstance(image, np.ndarray):
        buffer = io.BytesIO()
        imageio.imwrite(buffer, image, format="png")
        image_bytes = buffer.getvalue()
    else:
        image_bytes = bytes(image)
    return base64.b64encode(image_bytes).decode("ascii")


def _unknown_method(error: RpcError) -> bool:
    return str(error) == f"{error.method}: unknown RPC method: {error.method!r}"


class Sam3Client:
    """Client wrapping the SAM3 service over any :class:`RpcClient`."""

    def __init__(self, client: RpcClient, *, timeout_s: float = 120.0) -> None:
        self._client = client
        self._timeout_s = timeout_s

    def supports_segment_candidates(self) -> bool:
        """Check whether the service can list text masks without running inference."""
        method = "sam3.segment_candidates"
        timeout_s = min(self._timeout_s, 5.0)
        try:
            methods = self._client.call("sam3.capabilities", timeout_s=timeout_s)
        except RpcError as exc:
            if not _unknown_method(exc):
                raise
        else:
            if not isinstance(methods, list):
                raise RuntimeError(f"invalid SAM3 capabilities: {methods!r}")
            return method in methods

        # Services predating discovery validate the prompt before decoding the image.
        try:
            payload = self._client.call(
                method,
                kwargs={"image_base64": "", "text_prompt": ""},
                timeout_s=timeout_s,
            )
        except RpcError as exc:
            if _unknown_method(exc):
                return False
            if str(exc) == f"{method}: segment_candidates requires a text prompt":
                return True
            raise
        return isinstance(payload, dict) and isinstance(payload.get("candidates"), list)

    def segment(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Sam3Result:
        """Segment an image using exactly one text prompt or positive point.

        Point coordinates use RPent's image convention: ``[row, col]``.
        """
        prompt = text_prompt.strip() if isinstance(text_prompt, str) else None
        has_text = bool(prompt)
        has_point = point is not None
        if has_text == has_point:
            raise ValueError("segment requires exactly one of text_prompt or point")
        if has_point and (not isinstance(point, list) or len(point) != 2):
            raise ValueError("point must be [row, col]")
        if not 0.0 <= float(min_score) <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        body: dict[str, Any] = {
            "image_base64": _image_payload(image),
            "min_score": float(min_score),
        }
        if has_text:
            body["text_prompt"] = prompt
        else:
            body["point"] = [int(point[0]), int(point[1])]

        payload = self._client.call(
            "sam3.segment",
            kwargs=body,
            timeout_s=self._timeout_s,
        )
        return self._decode_result(payload)

    def segment_candidates(
        self, image: bytes | np.ndarray, *, text_prompt: str, min_score: float = 0.2
    ) -> list[Sam3Result]:
        """Return all nonempty text masks scoring strictly above the threshold, best first."""
        if not isinstance(text_prompt, str) or not text_prompt.strip():
            raise ValueError("segment_candidates requires a text prompt")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        payload = self._client.call(
            "sam3.segment_candidates",
            kwargs={
                "image_base64": _image_payload(image),
                "text_prompt": text_prompt.strip(),
                "min_score": min_score,
            },
            timeout_s=self._timeout_s,
        )
        if not isinstance(payload, dict) or not isinstance(
            payload.get("candidates"), list
        ):
            raise RuntimeError("invalid SAM3 candidate list")
        return [self._decode_result(item) for item in payload["candidates"]]

    @staticmethod
    def _decode_result(payload: Any) -> Sam3Result:
        if not isinstance(payload, dict) or not isinstance(payload.get("found"), bool):
            raise RuntimeError(f"invalid SAM3 segment response: {payload!r}")

        score = payload.get("score")
        if score is not None:
            score = float(score)
        box = payload.get("box")
        if box is not None:
            if not isinstance(box, list) or len(box) != 4:
                raise RuntimeError(f"invalid SAM3 box: {box!r}")
            box = [float(value) for value in box]

        if not payload["found"]:
            return Sam3Result(
                found=False,
                score=score,
                box=box,
                reason=str(payload.get("reason") or "SAM3 found no mask"),
            )

        encoded_mask = payload.get("mask_png_base64")
        shape = payload.get("mask_shape")
        if not isinstance(encoded_mask, str) or not encoded_mask:
            raise RuntimeError("SAM3 response marked found but omitted mask_png_base64")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or not all(isinstance(value, int) and value > 0 for value in shape)
        ):
            raise RuntimeError(f"invalid SAM3 mask_shape: {shape!r}")

        try:
            raw = base64.b64decode(encoded_mask, validate=True)
            decoded = np.asarray(imageio.imread(io.BytesIO(raw)))
        except Exception as exc:
            raise RuntimeError(f"could not decode SAM3 PNG mask: {exc}") from exc
        if decoded.ndim == 3:
            decoded = decoded[..., 0]
        expected_shape = (shape[0], shape[1])
        if decoded.shape != expected_shape:
            raise RuntimeError(
                "SAM3 mask shape mismatch: "
                f"response={expected_shape}, decoded={decoded.shape}"
            )

        mask = decoded > 0
        return Sam3Result(
            found=True,
            score=score,
            box=box,
            mask=mask,
            mask_shape=expected_shape,
        )
