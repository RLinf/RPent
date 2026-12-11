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
import io
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from components.models.molmo.client import MolmoClient
from components.models.molmo.server import (
    MolmoFacade,
    MolmoResult,
    _parse_point,
    _parse_surface_point,
    surface_point_prompt,
)


class _StubMolmo(MolmoFacade):
    """MolmoFacade with the CUDA checkpoint load and inference stubbed out."""

    def _load(self, checkpoint: str) -> None:
        self._torch = None
        self._model = None
        self._processor = None
        self._lock = threading.Lock()


class _InferenceMolmo(MolmoFacade):
    """Exercise real prompting and pixel conversion without a GPU checkpoint."""

    def __init__(self, answer):
        self.answer = answer
        super().__init__("unused-checkpoint")

    def _load(self, checkpoint):
        self._lock = threading.Lock()
        self._torch = SimpleNamespace(inference_mode=nullcontext)
        input_ids = SimpleNamespace(shape=(1, 2))
        input_ids.to = lambda device: input_ids

        def apply_chat_template(messages, **kwargs):
            self.messages = messages
            return {"input_ids": input_ids}

        def generate(**kwargs):
            import numpy as np

            self.generation_options = kwargs
            return np.array([[0, 0, 1]])

        self._model = SimpleNamespace(device="cpu", generate=generate)
        self._processor = SimpleNamespace(
            apply_chat_template=apply_chat_template,
            tokenizer=SimpleNamespace(decode=lambda *a, **kw: self.answer),
        )


class _LoopbackRpcClient:
    def __init__(self, facade):
        self.facade = facade
        self.calls = []

    def call(self, method, *, kwargs=None, timeout_s=None):
        self.calls.append((method, kwargs))
        return self.facade._dispatch(method, (), kwargs or {})


class _FakeRpcClient:
    """Records calls and replays a canned payload."""

    def __init__(self, payload: Any) -> None:
        self._payload = payload
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, method: str, *, kwargs: dict | None = None, timeout_s: Any = None):
        self.calls.append((method, kwargs or {}))
        return self._payload


def _image_b64(payload: bytes = b"image-bytes") -> str:
    return base64.b64encode(payload).decode("ascii")


def _png():
    buffer = io.BytesIO()
    Image.new("RGB", (800, 400)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_parse_molmo2_point() -> None:
    assert _parse_point('<points coords="1 1 399 756"/>') == (399.0, 756.0)
    assert _parse_point('<points coords="1 399 756"/>') == (399.0, 756.0)


def test_parse_first_of_multiple_points() -> None:
    assert _parse_point('<points coords="1 1 125 875; 2 500 600"/>') == (
        125.0,
        875.0,
    )
    assert _parse_point('<points coords="1 125 875; 2 500 600"/>') == (
        125.0,
        875.0,
    )


def test_reject_invalid_or_out_of_range_point() -> None:
    assert _parse_point("This isn't in the image.") is None
    assert _parse_point('<points coords="1 1 1001 200"/>') is None
    assert _parse_point('<points coords="1 1 399"/>') is None
    assert _parse_point('<points coords="1 399"/>') is None


def test_molmo_ground_is_a_readonly_namespaced_rpc() -> None:
    facade = _StubMolmo("unused-checkpoint")
    assert facade._rpc["molmo.ground"] == facade.ground
    assert "molmo.ground" in facade._readonly_methods
    # The bare name is not a valid RPC method.
    assert "ground" not in facade._rpc


def test_local_identity_uses_same_facade_without_requesting_a_point():
    facade = _InferenceMolmo("No.")
    assert "molmo.verify" in facade._readonly_methods
    result = MolmoClient(_LoopbackRpcClient(facade)).verify(_png(), "the white mug")
    assert result == "No."
    assert "the white mug" in facade.messages[0]["content"][0]["text"]
    named = _InferenceMolmo("white mug")
    assert (
        MolmoClient(_LoopbackRpcClient(named)).verify(_png(), None, isolated=True)
        == "white mug"
    )
    assert "mug" not in named.messages[0]["content"][0]["text"]


def test_molmo_dispatch_rejects_the_bare_method_name() -> None:
    with pytest.raises(ValueError, match="unknown RPC method"):
        _StubMolmo("unused-checkpoint")._dispatch("ground", (), {})


def test_molmo_dispatch_routes_the_registered_method() -> None:
    answer = '<points coords="1 250 500"/>'
    result = _InferenceMolmo(answer)._dispatch(
        "molmo.ground", (_image_b64(_png()),), {"query": "the cup"}
    )
    assert result == {
        "point_xy": [200.0, 200.0],
        "answer": answer,
        "image_size": [800, 400],
    }


@pytest.mark.parametrize("bad_query", [None, 123, "", "   "])
def test_molmo_ground_requires_a_nonempty_query(bad_query: Any) -> None:
    with pytest.raises(ValueError, match="ground requires a non-empty query"):
        _StubMolmo("unused-checkpoint").ground(_image_b64(), bad_query)


@pytest.mark.parametrize("bad_image", [None, 123, b"bytes"])
def test_molmo_ground_rejects_a_non_string_image(bad_image: Any) -> None:
    with pytest.raises(ValueError, match="image_base64 must be a string"):
        _StubMolmo("unused-checkpoint").ground(bad_image, "the cup")


def test_molmo_ground_rejects_an_empty_image() -> None:
    with pytest.raises(ValueError, match="image_base64 is empty"):
        _StubMolmo("unused-checkpoint").ground("", "the cup")


def test_molmo_ground_rejects_invalid_base64() -> None:
    with pytest.raises(binascii.Error):
        _StubMolmo("unused-checkpoint").ground("!!!not-base64!!!", "the cup")


def test_molmo_result_to_dict_drops_none_fields() -> None:
    assert MolmoResult().to_dict() == {}
    assert MolmoResult(point_xy=[1.0, 2.0], answer="x").to_dict() == {
        "point_xy": [1.0, 2.0],
        "answer": "x",
    }


def test_molmo_client_calls_the_namespaced_rpc_method() -> None:
    client = _FakeRpcClient({"point_xy": [10.0, 20.0], "image_size": [100, 200]})
    result = MolmoClient(client).ground(b"fake-png", "the cup")
    method, kwargs = client.calls[0]
    assert method == "molmo.ground"
    assert kwargs["query"] == "the cup"
    assert kwargs["image_base64"] == base64.b64encode(b"fake-png").decode("ascii")
    assert set(kwargs) == {"query", "image_base64"}
    assert result.found is True
    assert result.point_xy == (10.0, 20.0)
    assert result.image_size == (100, 200)
    assert result.answer is None


def test_molmo_client_reports_a_miss_without_a_point() -> None:
    client = _FakeRpcClient({"answer": "no object here"})
    result = MolmoClient(client).ground(b"fake-png", "the cup")
    assert result.found is False
    assert result.point_xy is None
    assert result.answer == "no object here"


@pytest.mark.parametrize(
    "answer,expected",
    [
        ('<points coords="1 000 000"/>', (0, 0)),
        ('<points coords="1 1 1000 1000"/>', (799, 399)),
        ("not found", None),
        ('<points coords="1 1 1001 500"/>', None),
        ('<points coords="1 125 750; 2 500 600"/>', None),
        ('<points coords="1 125 750"/><points coords="1 500 600"/>', None),
        ('<points coords="2 1 125 750"/>', None),
    ],
)
def test_native_mode_handles_border_and_unresolved_points(answer, expected):
    facade = _InferenceMolmo(answer)
    result = MolmoClient(_LoopbackRpcClient(facade), point_mode="native").ground(
        _png(), "the sealed top lid of the blue-and-yellow soup can"
    )
    assert result.found is (expected is not None)
    assert result.point_xy == expected
    assert result.image_size == (800, 400)
    assert result.answer == answer
    assert (
        facade.messages[0]["content"][0]["text"]
        == "Point to the sealed top lid of the blue-and-yellow soup can."
    )
    assert facade.generation_options["max_new_tokens"] == 48


def test_default_flash_prompt_generation_and_first_point_are_unchanged():
    facade = _InferenceMolmo('<points coords="1 125 750; 2 500 600"/>')
    rpc = _LoopbackRpcClient(facade)
    result = MolmoClient(rpc).ground(_png(), "the cup")
    assert result.point_xy == (100, 300)
    assert set(rpc.calls[0][1]) == {"query", "image_base64"}
    assert facade.messages[0]["content"][0]["text"] == (
        "Point to the cup in this robot camera image. Choose the final "
        "safe manipulation point yourself, on visible object surface and "
        "away from edges. Return one point only."
    )
    assert facade.generation_options["max_new_tokens"] == 48
    assert facade.generation_options["do_sample"] is False


def test_reject_unknown_mode_on_client_and_rpc():
    with pytest.raises(ValueError, match="point_mode"):
        MolmoClient(_FakeRpcClient({}), point_mode="other")
    with pytest.raises(ValueError, match="point_mode"):
        _StubMolmo("unused").ground(_image_b64(), "the cup", point_mode="other")


@pytest.mark.parametrize("point", [[float("nan"), 1], [1, "invalid"]])
def test_molmo_client_rejects_invalid_coordinates(point):
    with pytest.raises(RuntimeError, match="invalid Molmo point_xy"):
        MolmoClient(_FakeRpcClient({"point_xy": point})).ground(_png(), "the cup")


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ('<points coords="1 1 5 25"/>', (5.0, 25.0)),
        ('<point coords="1 0 1000"/>', (0.0, 1000.0)),
        ('<points coords="1 1 262 581"/>', (262.0, 581.0)),
        ('<points coords="2 1 262 581"/>', None),
        ('<points coords="1 1 1001 500"/>', None),
        ('<points coords="1 1 125 750; 2 500 600"/>', None),
        ('<points coords="1 125 750"/><points coords="1 500 600"/>', None),
        ('<points coords="1 2 3 4 5"/>', None),
        ("no target visible", None),
    ],
)
def test_surface_point_parser_handles_1_to_4_digits_and_rejects_ambiguous(
    answer, expected
):
    assert _parse_surface_point(answer) == expected


def test_ground_surface_rpc_and_point_mode_surface_use_single_prompt():
    facade = _InferenceMolmo('<points coords="1 1 50 500"/>')
    assert "molmo.ground_surface" in facade._readonly_methods
    rpc = _LoopbackRpcClient(facade)

    res_rpc = MolmoClient(rpc).ground_surface(_png(), "the alphabet soup")
    assert rpc.calls[0][0] == "molmo.ground_surface"
    assert res_rpc.found is True
    assert res_rpc.point_xy == (40.0, 200.0)
    assert res_rpc.image_size == (800, 400)
    prompt = facade.messages[0]["content"][0]["text"]
    assert prompt == surface_point_prompt("the alphabet soup")
    assert prompt.startswith("Point to ONE visible surface point")
    assert "Point to Point to" not in prompt

    res_mode = MolmoClient(rpc, point_mode="surface").ground(
        _png(), "the alphabet soup"
    )
    assert rpc.calls[1][0] == "molmo.ground"
    assert rpc.calls[1][1]["point_mode"] == "surface"
    assert res_mode.point_xy == (40.0, 200.0)
    assert facade.messages[0]["content"][0]["text"] == prompt

    border_facade = _InferenceMolmo('<points coords="1 1 1000 1000"/>')
    border_res = MolmoClient(_LoopbackRpcClient(border_facade)).ground_surface(
        _png(), "the edge"
    )
    assert border_res.point_xy == (799.0, 399.0)

    for blank in ("", "   "):
        with pytest.raises(
            ValueError, match="ground_surface requires a non-empty query"
        ):
            MolmoClient(rpc).ground_surface(_png(), blank)
