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


class Sam3Client:
    """Client wrapping the SAM3 service over any :class:`RpcClient`."""

    def __init__(self, client: RpcClient, *, timeout_s: float = 120.0) -> None:
        self._client = client
        self._timeout_s = timeout_s
        self._supports_segment_texts = True

    @staticmethod
    def _encode_image_bytes(
        image: bytes | bytearray | memoryview | np.ndarray,
    ) -> bytes:
        if isinstance(image, np.ndarray):
            buffer = io.BytesIO()
            imageio.imwrite(buffer, image, format="png")
            return buffer.getvalue()
        return bytes(image)

    @staticmethod
    def _validate_prompts(prompts: list[str]) -> list[str]:
        if not isinstance(prompts, list) or not prompts:
            raise ValueError(
                f"prompts must be a nonempty list of strings, got {prompts!r}"
            )
        cleaned: list[str] = []
        for prompt in prompts:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(
                    f"prompts must contain only nonempty strings, got {prompts!r}"
                )
            cleaned.append(prompt.strip())
        return cleaned

    @staticmethod
    def _validate_min_score(min_score: float) -> float:
        if isinstance(min_score, (bool, np.bool_)):
            raise ValueError(f"min_score must be between 0 and 1, got {min_score!r}")
        try:
            score = float(min_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"min_score must be between 0 and 1, got {min_score!r}"
            ) from exc
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"min_score must be between 0 and 1, got {min_score!r}")
        return score

    def segment_texts(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        prompts: list[str],
        *,
        min_score: float = 0.2,
    ) -> list[Sam3Result]:
        """Return the highest-scoring nonempty mask for each text prompt on one frame.

        ``prompts`` must be a nonempty list of nonempty strings. Older servers
        that do not expose ``sam3.segment_texts`` fall back to single
        ``sam3.segment`` calls (which consider only the top candidate), and
        subsequent calls on this client skip the unsupported batch RPC.
        """
        cleaned = self._validate_prompts(prompts)
        score = self._validate_min_score(min_score)
        image_bytes = self._encode_image_bytes(image)
        if not self._supports_segment_texts:
            return [
                self.segment(image_bytes, text_prompt=prompt, min_score=score)
                for prompt in cleaned
            ]
        try:
            response = self._client.call(
                "sam3.segment_texts",
                kwargs={
                    "image_base64": base64.b64encode(image_bytes).decode("ascii"),
                    "prompts": cleaned,
                    "min_score": score,
                },
                timeout_s=self._timeout_s,
            )
        except RpcError as exc:
            if "unknown RPC method: 'sam3.segment_texts'" not in str(exc):
                raise
            self._supports_segment_texts = False
            return [
                self.segment(image_bytes, text_prompt=prompt, min_score=score)
                for prompt in cleaned
            ]
        if not isinstance(response, list) or len(response) != len(cleaned):
            found = (
                f"list of length {len(response)}"
                if isinstance(response, list)
                else type(response).__name__
            )
            raise RuntimeError(
                "SAM3 returned the wrong number of segmentations: "
                f"expected {len(cleaned)}, got {found}"
            )
        return [self._decode_result(item) for item in response]

    def segment(
        self,
        image: bytes | bytearray | memoryview | np.ndarray,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Sam3Result:
        """Segment an image using exactly one text prompt or positive point.

        Only the top candidate is considered. Points use ``[row, col]``.
        """
        prompt = text_prompt.strip() if isinstance(text_prompt, str) else None
        has_text = bool(prompt)
        has_point = point is not None
        if has_text == has_point:
            raise ValueError("segment requires exactly one of text_prompt or point")
        if has_point and (not isinstance(point, list) or len(point) != 2):
            raise ValueError("point must be [row, col]")
        score = self._validate_min_score(min_score)

        image_bytes = self._encode_image_bytes(image)
        body: dict[str, Any] = {
            "image_base64": base64.b64encode(image_bytes).decode("ascii"),
            "min_score": score,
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
