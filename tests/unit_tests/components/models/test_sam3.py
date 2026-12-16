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

from __future__ import annotations

import base64
import binascii
import threading
from typing import Any

import numpy as np
import pytest

from components.models.sam3.server import Sam3Facade, Sam3Result


class _StubSam3(Sam3Facade):
    """Sam3Facade with the CUDA checkpoint load and inference stubbed out."""

    def __init__(self, *, height: int = 8, width: int = 8) -> None:
        self._height = height
        self._width = width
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

    def _segment_text(self, state: Any, prompt: str, min_score: float) -> Sam3Result:
        return Sam3Result(found=True, score=1.0, reason=prompt)

    def _segment_point(
        self, state: Any, row: int, col: int, min_score: float
    ) -> Sam3Result:
        return Sam3Result(found=True, score=1.0, reason=f"{row},{col}")


def _image_b64(payload: bytes = b"image-bytes") -> str:
    return base64.b64encode(payload).decode("ascii")


def test_sam3_segment_is_a_readonly_namespaced_rpc() -> None:
    facade = _StubSam3()
    assert facade._rpc["sam3.segment"] == facade.segment
    assert "sam3.segment" in facade._readonly_methods
    # The bare name is not a valid RPC method.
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
    assert Sam3Result(found=False).to_dict() == {"found": False}
    assert Sam3Result(found=True, score=0.5, reason=None).to_dict() == {
        "found": True,
        "score": 0.5,
    }


def test_grouped_texts_keep_the_best_nonempty_mask_per_prompt(monkeypatch):
    from unittest.mock import Mock

    from components.models.sam3.client import Sam3Client

    def predict(*, prompt, state):
        masks = np.zeros((2, 1, 8, 8), dtype=bool)
        masks[1, 0, 2:4, 1 if prompt == "cup" else 6] = True
        return {
            "masks": masks,
            "scores": np.array([0.9, 0.1 if prompt == "missing" else 0.7]),
            "boxes": np.array([[0, 0, 8, 8], [1, 2, 7, 4]]),
        }

    monkeypatch.setattr(Sam3Facade, "_load", _StubSam3._load)
    facade = Sam3Facade("unused-checkpoint")
    facade._state_for_image = Mock(
        return_value={"original_height": 8, "original_width": 8}
    )
    facade._processor = Mock(set_text_prompt=predict)
    rpc = Mock()
    rpc.call.side_effect = lambda name, kwargs, **kw: facade._dispatch(name, (), kwargs)
    client = Sam3Client(rpc)
    cup, miss, plate = client.segment_texts(b"frame", ["cup", "missing", "plate"])
    facade._state_for_image.assert_called_once_with(b"frame")
    assert cup.score == plate.score == 0.7 and not miss.found
    assert cup.box == [1, 2, 7, 4]
    assert cup.mask[2, 1] and plate.mask[2, 6]
    # Single queries keep the original top-candidate behavior.
    assert not client.segment(b"frame", text_prompt="cup").found
    with pytest.raises(ValueError):
        facade.segment_texts(_image_b64(), ["cup", "  "])
    rpc.call.side_effect = None
    rpc.call.return_value = [{"found": False}]
    with pytest.raises(RuntimeError, match="wrong number"):
        client.segment_texts(b"frame", ["cup", "plate"])


def test_unknown_method_falls_back_to_existing_sam_only():
    from unittest.mock import Mock

    from components.models.sam3.client import Sam3Client
    from rpent.utils.rpc import RpcError

    rpc = Mock()
    rpc.call.side_effect = [
        RpcError("sam3.segment_texts", "unknown RPC method: 'sam3.segment_texts'"),
        {"found": False},
        {"found": False},
        RpcError("sam3.segment_texts", "timeout"),
    ]
    client = Sam3Client(rpc)
    assert len(client.segment_texts(b"png", ["a", "b"])) == 2
    with pytest.raises(RpcError, match="timeout"):
        client.segment_texts(b"png", ["a", "b"])
    assert rpc.call.call_count == 4
