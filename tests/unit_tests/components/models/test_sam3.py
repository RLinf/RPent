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


def test_sam3_select_top_copies_only_the_chosen_tensor_mask() -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    masks = torch.randn(5, 1, 8, 8, generator=generator)
    scores = torch.tensor([0.1, 0.7, 0.3, 0.9, 0.2])
    boxes = torch.arange(20, dtype=torch.float32).reshape(5, 4)

    from_tensors = Sam3Facade._select_top(
        masks=masks, scores=scores, boxes=boxes, min_score=0.2
    )
    from_arrays = Sam3Facade._select_top(
        masks=masks.numpy(),
        scores=scores.numpy(),
        boxes=boxes.numpy(),
        min_score=0.2,
    )

    assert from_tensors.found
    assert from_tensors.to_dict() == from_arrays.to_dict()
    assert from_tensors.box == [12.0, 13.0, 14.0, 15.0]


def test_sam3_select_top_rejects_empty_tensor_candidates() -> None:
    torch = pytest.importorskip("torch")
    result = Sam3Facade._select_top(
        masks=torch.zeros(0, 8, 8), scores=torch.zeros(0), boxes=None, min_score=0.2
    )
    assert not result.found


class _TrackingTensor:
    """Minimal tensor double that records every host copy."""

    def __init__(self, data: np.ndarray, copied_shapes: list[tuple[int, ...]]) -> None:
        self._data = data
        self._copied_shapes = copied_shapes

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    def detach(self) -> _TrackingTensor:
        return self

    def __getitem__(self, key: Any) -> _TrackingTensor:
        return _TrackingTensor(self._data[key], self._copied_shapes)

    def float(self) -> _TrackingTensor:
        return _TrackingTensor(self._data.astype(np.float32), self._copied_shapes)

    def __gt__(self, other: Any) -> _TrackingTensor:
        return _TrackingTensor(self._data > other, self._copied_shapes)

    def cpu(self) -> _TrackingTensor:
        self._copied_shapes.append(self._data.shape)
        return self

    def numpy(self) -> np.ndarray:
        return self._data


def test_sam3_select_top_copies_only_the_chosen_mask_to_host() -> None:
    rng = np.random.default_rng(0)
    raw_masks = rng.standard_normal((5, 1, 8, 8)).astype(np.float32)
    scores = np.array([0.1, 0.7, 0.3, 0.9, 0.2], dtype=np.float32)
    boxes = np.arange(20, dtype=np.float32).reshape(5, 4)
    copied_shapes: list[tuple[int, ...]] = []

    selected = Sam3Facade._select_top(
        masks=_TrackingTensor(raw_masks, copied_shapes),
        scores=scores,
        boxes=boxes,
        min_score=0.2,
    )
    from_arrays = Sam3Facade._select_top(
        masks=raw_masks, scores=scores, boxes=boxes, min_score=0.2
    )

    assert selected.found
    assert selected.to_dict() == from_arrays.to_dict()
    assert copied_shapes == [(8, 8)]

    copied_shapes.clear()
    below = Sam3Facade._select_top(
        masks=_TrackingTensor(raw_masks, copied_shapes),
        scores=scores,
        boxes=boxes,
        min_score=0.95,
    )
    assert not below.found
    assert copied_shapes == []

    copied_shapes.clear()
    empty = Sam3Facade._select_top(
        masks=_TrackingTensor(np.zeros((0, 8, 8), dtype=np.float32), copied_shapes),
        scores=np.zeros((0,), dtype=np.float32),
        boxes=None,
        min_score=0.2,
    )
    assert not empty.found
    assert copied_shapes == []
