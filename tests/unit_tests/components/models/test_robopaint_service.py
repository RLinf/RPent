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

"""Verify RoboPaint HTTP reward delivery without loading GPU models."""

import asyncio
import json
import threading
from email.parser import BytesParser
from email.policy import default

import httpx
import pytest

from components.models.robopaint.client import score_canvas
from components.models.robopaint.contract import RoboPaintError
from components.models.robopaint.server import create_app

_CANVAS = b"\xf4synthetic-canvas"
_REFERENCE = b"\xf5synthetic-reference"
_MASK = b"\xf6synthetic-mask"
_PARTS = {
    "canvas": ("canvas.png", _CANVAS, "image/png"),
    "reference": ("reference.png", _REFERENCE, "image/png"),
    "subject_mask": ("subject_mask.png", _MASK, "image/png"),
}


def _use_transport(monkeypatch, handler) -> None:
    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "components.models.robopaint.client.httpx.AsyncClient",
        lambda **kwargs: client_class(transport=transport, **kwargs),
    )


@pytest.mark.parametrize("url", ["reward.example", "http://reward:bad"])
def test_invalid_scorer_url_is_not_retried(url, monkeypatch):
    async def unexpected_retry(delay):
        pytest.fail("A malformed endpoint cannot recover on retry")

    monkeypatch.setattr(asyncio, "sleep", unexpected_retry)
    with pytest.raises(RoboPaintError) as caught:
        score_canvas(url, canvas=_CANVAS, reference=_REFERENCE, timeout_s=1)
    assert not caught.value.retryable


def test_client_retries_the_same_multipart_bytes_once_after_503(monkeypatch) -> None:
    calls = []

    def request_body(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/prefix/score"
        content_type = request.headers["content-type"].encode("ascii")
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: " + content_type + b"\r\n\r\n" + request.read()
        )
        calls.append(
            {
                part.get_param("name", header="Content-Disposition"): part.get_payload(
                    decode=True
                )
                for part in message.iter_parts()
            }
        )
        if len(calls) == 1:
            return httpx.Response(503, json={"detail": "scorer busy"})
        return httpx.Response(
            200,
            json={
                "reward": 0.32,
                "reward_components": {"lab": 0.25},
                "scorer_version": "fixture",
            },
        )

    _use_transport(monkeypatch, request_body)
    result = score_canvas(
        "http://reward.example/prefix/",
        canvas=_CANVAS,
        reference=_REFERENCE,
        subject_mask=_MASK,
        stage=2,
        timeout_s=3.0,
    )
    assert (
        calls
        == [
            {
                "stage": b"2",
                "canvas": _CANVAS,
                "reference": _REFERENCE,
                "subject_mask": _MASK,
            }
        ]
        * 2
    )
    assert result["reward"] == 0.32


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"reward": False},
        {"reward": "0.3"},
        {"reward": float("nan")},
        {"reward": float("inf")},
        {"reward": 1.01},
    ],
)
def test_bad_score_is_a_nonretryable_protocol_error(monkeypatch, payload) -> None:
    calls = []

    def reply(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=json.dumps(payload).encode())

    _use_transport(monkeypatch, reply)
    with pytest.raises(RoboPaintError, match="finite number") as caught:
        score_canvas(
            "http://reward.example", canvas=_CANVAS, reference=_REFERENCE, timeout_s=2.0
        )
    assert not caught.value.retryable
    assert len(calls) == 1


def test_scoring_deadline_interrupts_an_inflight_request(monkeypatch) -> None:
    entered = threading.Event()

    async def hung_request(_request: httpx.Request) -> httpx.Response:
        entered.set()
        await asyncio.Future()
        raise AssertionError("The request should have been cancelled")

    _use_transport(monkeypatch, hung_request)
    with pytest.raises(RoboPaintError, match="did not score") as caught:
        score_canvas(
            "http://reward.example", canvas=_CANVAS, reference=_REFERENCE, timeout_s=0.2
        )
    assert entered.is_set()
    assert caught.value.retryable is True
    assert caught.value.kind == "scorer_timeout"


def test_service_reports_queue_overload_while_health_stays_available() -> None:
    async def scenario() -> None:
        entered = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()

        class HeldScorer:
            scorer_version = "fixture"

            def score(self, canvas, reference, subject_mask, *, stage):
                assert (canvas, reference, subject_mask, stage) == (
                    _CANVAS,
                    _REFERENCE,
                    _MASK,
                    2,
                )
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(timeout=2.0)
                return {
                    "reward": 0.0,
                    "reward_components": {"lab": 0.0},
                    "scorer_version": self.scorer_version,
                }

        app = create_app(HeldScorer(), concurrency=1, max_pending=1)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://reward"
        ) as client:
            first = asyncio.create_task(
                client.post("/score", files=_PARTS, data={"stage": "2"})
            )
            await entered.wait()
            try:
                running = (await client.get("/health")).raise_for_status().json()
                assert running["active"] == 1 and running["scores_completed"] == 0
                overloaded = await client.post(
                    "/score", files=_PARTS, data={"stage": "2"}
                )
                assert overloaded.status_code == 503
                assert overloaded.json()["detail"]["retryable"] is True
            finally:
                release.set()
            assert (await first).raise_for_status().json()["reward"] == 0.0
            finished = (await client.get("/health")).raise_for_status().json()
            assert finished["active"] == finished["queued"] == 0
            assert finished["scores_completed"] == 1
            assert finished["scorer_version"] == "fixture"
            assert (
                finished["inference_s"]["samples"]
                == finished["queue_s"]["samples"]
                == 1
            )

    asyncio.run(asyncio.wait_for(scenario(), timeout=4.0))
