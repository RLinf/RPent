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

"""Offline RPC attachment contracts for single and multi-view observations."""

import io
import json
import struct
import zlib

import numpy as np
import pytest

from rpent.utils.rpc.array_wire import ArrayWire, Jpeg
from rpent.utils.rpc.http_rpc import _from_json, _NumpyEncoder


def test_rgbd_stream():
    rgb = np.full((1, 480, 640, 3), [213, 80, 41], np.uint8)
    depth = np.arange(480 * 640, dtype="<f4").reshape(480, 640)
    depth[0, :4] = [np.nan, np.inf, -np.inf, -0.0]
    result = {"color": rgb, "depth": depth, "state": np.arange(7)}
    reply = {"ok": True, "result": result}
    full = ArrayWire({("color",): Jpeg(), ("depth",): "lossless"})
    preview = ArrayWire({("color",): Jpeg(85, 2, 336)})
    packet = full.encode(-5, reply)
    assert len(packet) < len(json.dumps(reply, cls=_NumpyEncoder))
    error = {"ok": False, "error": "stopped"}
    reader = io.BytesIO(
        packet + preview.encode(6, {"result": {"color": rgb}}) + full.encode(7, error)
    )
    seq, response = full.receive(reader)
    assert seq == -5
    obs = _from_json(response["result"])
    assert obs["depth"].tobytes() == depth.tobytes()
    np.testing.assert_allclose(obs["color"], rgb, atol=3)
    np.testing.assert_array_equal(obs["state"], result["state"])
    assert full.receive(reader)[1]["result"]["color"].shape == (1, 252, 336, 3)
    assert full.receive(reader) == (7, error)
    assert result["color"] is rgb and result["depth"] is depth
    with pytest.raises(EOFError):
        full.receive(io.BytesIO(packet[:-1]))


def test_nested_views_preserve_pixels_and_precompressed_data():
    rgb = np.arange(180, dtype=np.uint8).reshape(6, 10, 3)[:, ::2]
    depth = np.arange(30, dtype=">u2").reshape(6, 5)
    encoded = np.frombuffer(zlib.compress(rgb.tobytes()), dtype="u1")
    views = {"left": {"rgb": rgb, "depth": depth}, "right": {"rgb_zlib": encoded}}
    reply = {"result": {"views": views, "frames": {"left": rgb}}}
    wire = ArrayWire(
        {
            ("views", "left", "rgb"): "lossless",
            ("views", "left", "depth"): "lossless",
            ("views", "right", "rgb_zlib"): "raw",
            ("frames", "left"): "lossless",
        }
    )
    packet = wire.encode(1, reply)
    assert b"__ndarray__" not in packet
    result = wire.receive(io.BytesIO(packet))[1]["result"]
    for name, original in views.items():
        for field, value in original.items():
            restored = result["views"][name][field]
            assert restored.dtype == value.dtype and restored.shape == value.shape
            assert restored.tobytes() == value.tobytes()
    np.testing.assert_array_equal(result["frames"]["left"], rgb)
    assert views["left"]["rgb"] is rgb


@pytest.mark.parametrize("shape", [(4, 3), (6, 5, 4), (2, 6, 5, 3)])
def test_invalid_rgb(shape):
    with pytest.raises(ValueError, match="RGB"):
        ArrayWire({("rgb",): Jpeg()}).encode(
            1, {"result": {"rgb": np.zeros(shape, np.uint8)}}
        )


@pytest.mark.parametrize(
    "key,shape,blob",
    [
        ("other", [1], b"a"),
        ("rgb", [1, 3], b"xyz"),
        ("depth", [2**30], b"x"),
        ("depth", [1], b"invalid"),
        ("depth", [1], zlib.compress(b"too long")),
        ("depth", [1], zlib.compress(b"x") + b"tail"),
        ("raw", [2], b"x"),
    ],
)
def test_invalid_attachments(key, shape, blob):
    wire = ArrayWire({("rgb",): Jpeg(), ("depth",): "lossless", ("raw",): "raw"})
    header = json.dumps([1, {"result": {}}, [[key, shape, "|u1", len(blob)]]]).encode()
    with pytest.raises(ValueError):
        wire.receive(io.BytesIO(struct.pack(">I", len(header)) + header + blob))


def test_plain_json_metadata_and_duplicate_attachments():
    wire = ArrayWire({("pixels",): "raw"})
    descriptor = ["pixels", [1], "|u1", 1]
    header = json.dumps([1, {"result": {}}, [descriptor, descriptor]]).encode()
    with pytest.raises(ValueError, match="duplicate"):
        wire.receive(io.BytesIO(struct.pack(">I", len(header)) + header + b"ab"))
    reply = {"result": {"state": "idle"}}
    assert wire.receive(io.BytesIO(wire.encode(2, reply))) == (2, reply)


def test_flat_reply_compatibility():
    """A single-key peer uses a string in the descriptor and byte-plane depth."""
    depth = np.arange(12, dtype="<f4").reshape(3, 4)
    blob = zlib.compress(depth.view("u1").reshape(-1, 4).T.tobytes(), 1)
    header = json.dumps(
        [-2, {"result": {}}, [["depth", [3, 4], "<f4", len(blob)]]]
    ).encode()
    packet = struct.pack(">I", len(header)) + header + blob
    wire = ArrayWire({("depth",): "lossless"})
    assert wire.encode(-2, {"result": {"depth": depth}}) == packet
    np.testing.assert_array_equal(
        wire.receive(io.BytesIO(packet))[1]["result"]["depth"], depth
    )
