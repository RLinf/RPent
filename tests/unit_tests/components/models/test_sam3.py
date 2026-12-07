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

"""Unit tests for the thin Sam3Client wrapper delegating to SegmenterClient."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from components.models.sam3.client import Sam3Client, Sam3Result
from rpent.inference.clients import SegmenterClient
from rpent.inference.contracts import SegmentResult
from rpent.inference.transport import RoleRpcTransport


class _FakeRoleTransport(RoleRpcTransport):
    def __init__(self, handler: Any) -> None:
        super().__init__("http://127.0.0.1:0", prefer_msgpack=False, allow_shm=False)
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(
        self,
        method: str,
        *,
        kwargs: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        del timeout_s
        payload = dict(kwargs or {})
        self.calls.append((method, payload))
        return self._handler(method, payload)


def test_sam3_result_aliases_segment_result() -> None:
    assert Sam3Result is SegmentResult


def test_sam3_client_delegates_to_segmenter_segment_with_point_xy() -> None:
    mask = np.zeros((10, 12), dtype=bool)
    mask[3:7, 4:9] = True
    transport = _FakeRoleTransport(
        lambda method, kw: (
            {"role": "segmenter", "capabilities": ["segment"]}
            if method == "segmenter.describe"
            else {
                "found": True,
                "score": 0.92,
                "box_xyxy": [4.0, 3.0, 9.0, 7.0],
                "mask": mask,
                "mask_shape": [10, 12],
            }
        )
    )
    client = Sam3Client(SegmenterClient(transport))
    assert client.describe() == {"role": "segmenter", "capabilities": ["segment"]}

    rgb = np.zeros((10, 12, 3), dtype=np.uint8)
    res = client.segment(rgb, point_xy=[6, 4], min_score=0.3)
    method, kw = transport.calls[-1]
    assert method == "segmenter.segment"
    assert kw["point_xy"] == [6.0, 4.0]
    assert kw["min_score"] == pytest.approx(0.3)
    assert res.found is True
    assert res.score == pytest.approx(0.92)
    assert res.box_xyxy == (4.0, 3.0, 9.0, 7.0)
    assert np.array_equal(res.mask, mask)


def test_sam3_client_validates_inputs() -> None:
    client = Sam3Client(_FakeRoleTransport(lambda *_: {}))
    with pytest.raises(ValueError, match="at least one"):
        client.segment(b"png-bytes")
    with pytest.raises(ValueError, match="point_xy"):
        client.segment(b"png-bytes", point_xy=[1])
    with pytest.raises(ValueError, match="min_score"):
        client.segment(b"png-bytes", text_prompt="cup", min_score=1.5)
