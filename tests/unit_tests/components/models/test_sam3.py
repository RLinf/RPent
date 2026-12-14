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

"""Unit tests for native Sam3Facade and Sam3Client RPC contracts."""

from __future__ import annotations

import base64
import binascii
import io
import threading
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pytest

from components.models.sam3.client import Sam3Client, Sam3Result
from components.models.sam3.server import Sam3Facade, _encode_mask_png
from components.models.sam3.server import Sam3Result as ServerSam3Result


class _StubSam3(Sam3Facade):
    """Sam3Facade with CUDA checkpoint loading and inference stubbed out."""

    def __init__(
        self,
        *,
        height: int = 8,
        width: int = 8,
        mask: np.ndarray | None = None,
    ) -> None:
        self._height = height
        self._width = width
        self._stub_mask = mask
        super().__init__("unused-checkpoint")

    def _load(self, checkpoint: str) -> None:
        self._torch = None
        self._model = None
        self._processor = None
        self._device = "cpu"
        self._lock = threading.Lock()
        self._image_digest = None
        self._image_state = None

    def _state_for_image(self, image_bytes: bytes) -> dict[str, Any]:
        return {"original_height": self._height, "original_width": self._width}

    def _segment_text(
        self, state: Any, prompt: str, min_score: float
    ) -> ServerSam3Result:
        if self._stub_mask is not None:
            return ServerSam3Result(
                found=True,
                score=0.95,
                box=[1.0, 2.0, 5.0, 6.0],
                mask_png_base64=_encode_mask_png(self._stub_mask),
                mask_shape=[
                    int(self._stub_mask.shape[0]),
                    int(self._stub_mask.shape[1]),
                ],
            )
        return ServerSam3Result(found=True, score=1.0, reason=prompt)

    def _segment_point(
        self, state: Any, row: int, col: int, min_score: float
    ) -> ServerSam3Result:
        if self._stub_mask is not None:
            return ServerSam3Result(
                found=True,
                score=0.9,
                box=[0.0, 0.0, 4.0, 4.0],
                mask_png_base64=_encode_mask_png(self._stub_mask),
                mask_shape=[
                    int(self._stub_mask.shape[0]),
                    int(self._stub_mask.shape[1]),
                ],
            )
        return ServerSam3Result(found=True, score=1.0, reason=f"{row},{col}")


class _LoopbackRpcClient:
    def __init__(self, facade: Sam3Facade) -> None:
        self.facade = facade
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        del timeout_s
        payload = dict(kwargs or {})
        self.calls.append((method, payload))
        return self.facade._dispatch(method, args, payload)


class _FakeRpcClient:
    def __init__(self, payload: Any) -> None:
        self._payload = payload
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
        return self._payload


def _image_b64(payload: bytes = b"image-bytes") -> str:
    return base64.b64encode(payload).decode("ascii")


def test_sam3_segment_is_a_readonly_namespaced_rpc() -> None:
    facade = _StubSam3()
    assert facade._rpc["sam3.segment"] == facade.segment
    assert "sam3.segment" in facade._readonly_methods
    assert "segment" not in facade._rpc


def test_sam3_dispatch_rejects_the_bare_method_name() -> None:
    with pytest.raises(ValueError, match="unknown RPC method"):
        _StubSam3()._dispatch("segment", (), {})


def test_sam3_dispatch_routes_the_registered_method() -> None:
    result = _StubSam3()._dispatch(
        "sam3.segment", (_image_b64(),), {"text_prompt": "the cup"}
    )
    assert result["found"] is True
    assert result["reason"] == "the cup"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "provide exactly one of text_prompt or point"),
        ({"text_prompt": "   "}, "provide exactly one of text_prompt or point"),
        (
            {"text_prompt": "cup", "point": [0, 0]},
            "provide exactly one of text_prompt or point",
        ),
        ({"point": [0]}, r"point must be \[row, col\]"),
        ({"point": "0,0"}, r"point must be \[row, col\]"),
        ({"point": [0, 0], "min_score": "high"}, "min_score must be a number"),
        ({"point": [0, 0], "min_score": 1.5}, "min_score must be between 0 and 1"),
    ],
)
def test_sam3_segment_rejects_bad_arguments(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _StubSam3().segment(_image_b64(), **kwargs)


@pytest.mark.parametrize("bad_image", [None, 123, b"bytes"])
def test_sam3_segment_rejects_a_non_string_image(bad_image: Any) -> None:
    with pytest.raises(ValueError, match="image_base64 must be a string"):
        _StubSam3().segment(bad_image, text_prompt="cup")


def test_sam3_segment_rejects_an_empty_image() -> None:
    with pytest.raises(ValueError, match="image_base64 is empty"):
        _StubSam3().segment("", text_prompt="cup")


def test_sam3_segment_rejects_invalid_base64() -> None:
    with pytest.raises(binascii.Error):
        _StubSam3().segment("!!!not-base64!!!", text_prompt="cup")


@pytest.mark.parametrize("point", [[4, 0], [0, 5], [-1, 0], [0, -1]])
def test_sam3_segment_rejects_a_point_outside_the_image(point: list[int]) -> None:
    facade = _StubSam3(height=4, width=5)
    with pytest.raises(ValueError, match="outside image shape"):
        facade._segment_bytes(
            b"image-bytes", text_prompt=None, point=point, min_score=0.2
        )


def test_sam3_segment_bytes_routes_text_and_point_prompts() -> None:
    facade = _StubSam3()
    text = facade._segment_bytes(
        b"image-bytes", text_prompt="the cup", point=None, min_score=0.2
    )
    point = facade._segment_bytes(
        b"image-bytes", text_prompt=None, point=[1, 2], min_score=0.2
    )
    assert text.reason == "the cup"
    assert point.reason == "1,2"


def test_sam3_result_to_dict_drops_none_fields() -> None:
    assert ServerSam3Result(found=False).to_dict() == {"found": False}
    assert ServerSam3Result(found=True, score=0.5, reason=None).to_dict() == {
        "found": True,
        "score": 0.5,
    }


def test_sam3_client_loopback_roundtrip_with_ndarray_and_point() -> None:
    mask = np.zeros((10, 12), dtype=bool)
    mask[3:7, 4:9] = True
    rpc = _LoopbackRpcClient(_StubSam3(height=10, width=12, mask=mask))
    client = Sam3Client(rpc)  # type: ignore[arg-type]

    rgb = np.full((10, 12, 3), 64, dtype=np.uint8)
    res = client.segment(rgb, point=[4, 6], min_score=0.3)

    method, kw = rpc.calls[-1]
    assert method == "sam3.segment"
    assert kw["point"] == [4, 6]
    assert kw["min_score"] == pytest.approx(0.3)
    decoded_rgb = np.asarray(
        imageio.imread(io.BytesIO(base64.b64decode(kw["image_base64"])))
    )
    assert np.array_equal(decoded_rgb, rgb)
    assert isinstance(res, Sam3Result)
    assert res.found is True
    assert res.score == pytest.approx(0.9)
    assert res.box == [0.0, 0.0, 4.0, 4.0]
    assert res.mask_shape == (10, 12)
    assert res.mask is not None and np.array_equal(res.mask, mask)


def test_sam3_client_handles_miss_and_validates_inputs() -> None:
    client = Sam3Client(
        _FakeRpcClient({"found": False, "score": 0.1, "reason": "below threshold"})  # type: ignore[arg-type]
    )
    miss = client.segment(b"png-bytes", text_prompt="cup")
    assert miss.found is False
    assert miss.score == pytest.approx(0.1)
    assert miss.reason == "below threshold"
    assert miss.mask is None

    with pytest.raises(ValueError, match="exactly one"):
        client.segment(b"png-bytes")
    with pytest.raises(ValueError, match="exactly one"):
        client.segment(b"png-bytes", text_prompt="cup", point=[1, 2])
    with pytest.raises(ValueError, match=r"point must be \[row, col\]"):
        client.segment(b"png-bytes", point=[1])
    with pytest.raises(ValueError, match="min_score"):
        client.segment(b"png-bytes", text_prompt="cup", min_score=1.5)


def test_sam3_client_rejects_invalid_mask_payload() -> None:
    bad_shape_client = Sam3Client(
        _FakeRpcClient(  # type: ignore[arg-type]
            {
                "found": True,
                "mask_png_base64": _encode_mask_png(np.ones((4, 4), dtype=bool)),
                "mask_shape": [8, 8],
            }
        )
    )
    with pytest.raises(RuntimeError, match="mask shape mismatch"):
        bad_shape_client.segment(b"png-bytes", text_prompt="cup")
