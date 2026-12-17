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

from components.infra.inference.clients import SegmenterClient
from components.infra.inference.contracts import SegmentResult
from components.infra.inference.transport import RoleRpcTransport
from components.models.sam3.client import Sam3Client, Sam3Result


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


class _StubSam3Processor:
    def __init__(self) -> None:
        self.set_image_calls = 0
        self.last_text_prompt: str | None = None

    def set_image(self, image: Any) -> dict[str, Any]:
        self.set_image_calls += 1
        return {"original_height": image.height, "original_width": image.width}

    def set_text_prompt(self, *, prompt: str, state: dict[str, Any]) -> dict[str, Any]:
        self.last_text_prompt = prompt
        h, w = int(state["original_height"]), int(state["original_width"])
        if prompt == "missing":
            return {
                "masks": np.zeros((0, h, w)),
                "scores": np.zeros((0,)),
                "boxes": None,
            }
        if prompt == "low score":
            mask = np.ones((1, h, w), dtype=bool)
            return {
                "masks": mask,
                "scores": np.asarray([0.1], dtype=np.float32),
                "boxes": np.asarray([[1.0, 2.0, 5.0, 6.0]], dtype=np.float32),
            }
        mask = np.zeros((1, h, w), dtype=bool)
        mask[0, 2:6, 3:8] = True
        return {
            "masks": mask,
            "scores": np.asarray([0.88], dtype=np.float32),
            "boxes": np.asarray([[3.0, 2.0, 8.0, 6.0]], dtype=np.float32),
        }


class _StubSam3Model:
    def __init__(self) -> None:
        self.inst_interactive_predictor = object()
        self.last_predict_kwargs: dict[str, Any] | None = None

    def predict_inst(
        self, state: dict[str, Any], **kwargs: Any
    ) -> tuple[Any, Any, None]:
        self.last_predict_kwargs = kwargs
        h, w = int(state["original_height"]), int(state["original_width"])
        mask = np.zeros((2, h, w), dtype=bool)
        if "point_coords" in kwargs:
            col = int(kwargs["point_coords"][0, 0])
            row = int(kwargs["point_coords"][0, 1])
            mask[1, row, col] = True
        elif "box" in kwargs:
            x1, y1, x2, y2 = (int(v) for v in kwargs["box"][0])
            mask[1, y1:y2, x1:x2] = True
        scores = np.asarray([0.2, 0.93], dtype=np.float32)
        return mask, scores, None


def _make_stub_sam3_service() -> tuple[Any, _StubSam3Processor, _StubSam3Model]:
    from components.models.sam3.server import Sam3Service

    service = Sam3Service("/tmp/stub_sam3.pt", load=False)
    processor = _StubSam3Processor()
    model = _StubSam3Model()
    service._processor = processor
    service._model = model
    service._device = "cpu"
    service._loaded = True
    return service, processor, model


@pytest.mark.parametrize("prefer_msgpack", [False, True])
def test_sam3_service_role_rpc_roundtrips_and_caches_image(
    prefer_msgpack: bool,
) -> None:
    from components.infra.inference.transport import RoleRpcError
    from components.models.sam3.server import create_server

    service, processor, model = _make_stub_sam3_service()
    rgb = np.full((12, 16, 3), 64, dtype=np.uint8)
    with create_server(service, enable_shm_responses=prefer_msgpack) as server:
        transport = RoleRpcTransport(
            server.url,
            prefer_msgpack=prefer_msgpack,
            allow_shm=prefer_msgpack,
        )
        client = Sam3Client(SegmenterClient(transport))
        try:
            meta = client.describe()
            assert meta["role"] == "segmenter"
            assert meta["variant"] == "sam3"

            text_res = client.segment(rgb, text_prompt="cup", min_score=0.2)
            assert text_res.found is True
            assert text_res.score == pytest.approx(0.88)
            assert text_res.box_xyxy == (3.0, 2.0, 8.0, 6.0)
            assert text_res.mask is not None and text_res.mask.shape == (12, 16)
            assert processor.set_image_calls == 1

            # point_xy = [x, y] ([col, row]) must be forwarded without swapping axes.
            pt_res = client.segment(rgb, point_xy=[11, 4], min_score=0.2)
            assert pt_res.found is True
            assert pt_res.score == pytest.approx(0.93)
            assert model.last_predict_kwargs is not None
            coords = model.last_predict_kwargs["point_coords"]
            assert coords.shape == (1, 2)
            assert coords[0, 0] == pytest.approx(11.0)
            assert coords[0, 1] == pytest.approx(4.0)
            assert bool(pt_res.mask[4, 11]) is True
            assert processor.set_image_calls == 1

            box_res = client.segment(rgb, box_xyxy=[2, 3, 9, 8], min_score=0.2)
            assert box_res.found is True
            assert box_res.box_xyxy == (2.0, 3.0, 9.0, 8.0)

            low_res = client.segment(rgb, text_prompt="low score", min_score=0.5)
            assert low_res.found is False
            assert "below min_score" in (low_res.reason or "")

            empty_res = client.segment(rgb, text_prompt="missing", min_score=0.2)
            assert empty_res.found is False

            with pytest.raises(RoleRpcError, match="outside image bounds"):
                transport.call(
                    "segmenter.segment",
                    kwargs={"image": rgb, "point_xy": [20.0, 2.0]},
                )
            with pytest.raises(RoleRpcError, match="cannot be combined"):
                transport.call(
                    "segmenter.segment",
                    kwargs={"image": rgb, "text_prompt": "cup", "point_xy": [1, 2]},
                )
        finally:
            client.close()


def test_spawn_sam3_server_requires_checkpoint_and_fails_fast(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from components.infra.inference.transport import RoleRpcError
    from components.models.sam3 import server as sam3_server

    monkeypatch.delenv("SAM3_CHECKPOINT_PATH", raising=False)
    with pytest.raises(RuntimeError, match="SAM3_CHECKPOINT_PATH"):
        sam3_server.spawn_sam3_server(tmp_path)

    captured: dict[str, Any] = {}

    class _ExitedDaemon:
        name = "sam3_server"

        def __init__(self, name: str, cmd: list[str], **kwargs: Any) -> None:
            captured["name"] = name
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs

        def start(self) -> None:
            captured["started"] = True

        def poll(self) -> int:
            return 2

        def stop(self) -> None:
            captured["stopped"] = True

    monkeypatch.setattr(sam3_server, "ProcessDaemon", _ExitedDaemon)
    daemon, client = sam3_server.spawn_sam3_server(
        tmp_path, cuda_device=3, checkpoint="/tmp/sam3.pt", port=41234
    )
    try:
        assert captured["started"] is True
        assert captured["cmd"][1:9] == [
            "-u",
            "-m",
            "components.models.sam3.server",
            "--transport",
            "http",
            "--host",
            "127.0.0.1",
            "--port",
        ]
        assert "41234" in captured["cmd"]
        assert "--parent-watch" in captured["cmd"]
        assert "--cuda-device" in captured["cmd"] and "3" in captured["cmd"]
        assert captured["kwargs"]["env_overrides"]["CUDA_VISIBLE_DEVICES"] == "3"
        with pytest.raises(RoleRpcError, match="exited"):
            client.wait_for_ready(timeout_s=5.0, daemon=daemon)
    finally:
        client.close()


def test_sam3_large_mask_disables_shm_for_no_allow_shm_and_remote_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from components.infra.inference import server as rpc_server
    from components.infra.inference.transport import ShmReaderCache
    from components.models.sam3 import server as sam3_server

    rgb = np.zeros(
        (256, 320, 3), dtype=np.uint8
    )  # 256x320 bool mask = 80 KiB >= 64 KiB
    service, _processor, _model = _make_stub_sam3_service()
    server = sam3_server.create_server(
        service, host="127.0.0.1", port=0, enable_shm_responses=True
    )

    def _fail_shm(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("SHM must not be used for remote or --no-allow-shm peers")

    monkeypatch.setattr(ShmReaderCache, "read_array", _fail_shm)

    with server:
        # Case 1: loopback client with allow_shm=False (--no-allow-shm)
        transport_no_shm = RoleRpcTransport(
            server.url, prefer_msgpack=True, allow_shm=False
        )
        client_no_shm = Sam3Client(SegmenterClient(transport_no_shm))
        try:
            res = client_no_shm.segment(rgb, point_xy=[10, 5], min_score=0.2)
            assert res.found is True
            assert res.mask is not None and res.mask.shape == (256, 320)
            assert bool(res.mask[5, 10]) is True
        finally:
            client_no_shm.segmenter.close()

        # Case 2: remote peer (non-loopback) even if peer sends opt-in SHM header
        monkeypatch.setattr(rpc_server, "_is_loopback_client", lambda _addr: False)
        transport_remote = RoleRpcTransport(
            server.url,
            prefer_msgpack=True,
            allow_shm=False,
            extra_headers={"X-RUAInfer-Allow-SHM": "1"},
        )
        client_remote = Sam3Client(SegmenterClient(transport_remote))
        try:
            res_remote = client_remote.segment(rgb, point_xy=[12, 6], min_score=0.2)
            assert res_remote.found is True
            assert res_remote.mask is not None and bool(res_remote.mask[6, 12]) is True
        finally:
            client_remote.segmenter.close()


def test_spawn_sam3_server_and_runtime_clean_up_owned_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from components.models.sam3 import server as sam3_server
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.robots.runtime import try_connect_role_client
    from rpent.utils.daemon import ProcessDaemon

    started: list[Any] = []

    def _fake_start(self: ProcessDaemon) -> None:
        started.append(self)

    monkeypatch.setattr(ProcessDaemon, "start", _fake_start)
    daemon, client = sam3_server.spawn_sam3_server(
        tmp_path, checkpoint="/tmp/sam3.pt", port=41235
    )
    assert client.transport._closed is False
    assert client.transport._http is not None
    daemon.stop()
    assert client.transport._closed is True
    assert client.transport._http.is_closed is True

    class _ExternalClient:
        def __init__(self, *, fail: bool) -> None:
            self.fail = fail
            self.closed = 0

        def wait_for_ready(self, timeout_s: float = 30.0, daemon: Any = None) -> None:
            del timeout_s, daemon
            if self.fail:
                raise RuntimeError("boom")

        def close(self) -> None:
            self.closed += 1

    ext = _ExternalClient(fail=True)
    with pytest.raises(RuntimeError, match="wait / role connect failed"):
        try_connect_role_client(
            {},
            NullDashboardEventSink(),
            "sam3",
            ext,
            lambda c: {"sam3_client": c},
            daemon=None,
        )
    assert ext.closed == 0

    class _NoCleanupDaemon:
        stopped = False

        def stop(self) -> None:
            self.stopped = True

    owned_daemon = _NoCleanupDaemon()
    owned_client = _ExternalClient(fail=True)
    daemons: dict[str, Any] = {}
    with pytest.raises(RuntimeError, match="wait / role connect failed"):
        try_connect_role_client(
            daemons,
            NullDashboardEventSink(),
            "sam3",
            owned_client,
            lambda c: {"sam3_client": c},
            daemon=owned_daemon,  # type: ignore[arg-type]
        )
    assert owned_client.closed == 1
    assert owned_daemon.stopped is True
