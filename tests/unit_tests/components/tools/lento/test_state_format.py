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

"""Unit tests for shared ndarray IPC, quaternion checks, and StepArtifactRefs."""

from __future__ import annotations

import numpy as np
import pytest

from components.tools.lento.state_format import (
    NDARRAY_WIRE_KEY,
    StepArtifactRefs,
    decode_ndarray_wire,
    encode_ndarray_wire,
    is_unit_quaternion,
    move_delta_guidance,
)
from rpent.code_policy.worker import _decode_ndarray_markers
from rpent.session import StepRecord


def test_ndarray_wire_and_unit_quaternion() -> None:
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    wire = encode_ndarray_wire(arr)
    dec = _decode_ndarray_markers(wire)
    assert NDARRAY_WIRE_KEY in wire and np.array_equal(dec, arr)
    assert np.array_equal(decode_ndarray_wire(wire), arr)
    dec[0, 0] = 999.0
    assert arr[0, 0] == 0.0
    assert is_unit_quaternion([0, 0, 0, 1]) and not any(
        is_unit_quaternion(v) for v in ([0, 0, 0, 2], [0, 0, 0, 0])
    )
    assert "data.read()" in move_delta_guidance("agentview", python=True)
    assert "data.read()" not in move_delta_guidance("agentview", python=False)


def test_step_artifact_refs_retention_and_budget() -> None:
    rec = StepRecord(step_idx=0, state={"episode_id": "ep", "observation_id": "o0"})
    rgb, target = np.full((4, 6, 3), 7, np.uint8), np.full((2, 2, 3), 9, np.uint8)
    extra = [("t:0", "target", "rgb", None, target)]
    refs = StepArtifactRefs(max_bytes=rgb.nbytes + target.nbytes)
    refs.put_step(0, {"head": {"rgb": rgb}})
    rows = refs.refs_for_step(rec, ("head",), extra_items=extra)
    assert len(rows) == 2 and np.array_equal(
        _decode_ndarray_markers(refs.read_wire(rows[1]["ref"])), target
    )
    refs.put_step(5, {"head": {"rgb": rgb}})
    refs.put_step(3, {"head": {"rgb": rgb}})
    assert refs._step_idx == 5

    tight = StepArtifactRefs(max_bytes=rgb.nbytes + target.nbytes - 1)
    tight.put_step(0, {"head": {"rgb": rgb}})
    with pytest.raises(RuntimeError, match="observation retention limit reached"):
        tight.refs_for_step(rec, ("head",), extra_items=extra)
    assert tight.size == 0 and not tight._rows and not tight._tokens
    assert len(tight.refs_for_step(rec, ("head",))) == 1
