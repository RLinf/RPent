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

"""Send already-validated RoboPaint PNG data to the dedicated reward service."""

from __future__ import annotations

import asyncio
import math
from typing import Any

import httpx

from robots.robopaint.contract import RoboPaintError


def validate_score_response(payload: Any) -> dict[str, Any]:
    """Validate finite scoring data without coercing booleans or strings."""
    if not isinstance(payload, dict):
        raise RoboPaintError(
            "scorer_protocol", "Reward response must be an object", retryable=False
        )
    raw_reward = payload.get("reward")
    if (
        isinstance(raw_reward, bool)
        or not isinstance(raw_reward, (float, int))
        or not 0.0 <= raw_reward <= 1.0
    ):
        raise RoboPaintError(
            "scorer_protocol",
            f"Reward must be a finite number in [0, 1], got {raw_reward!r}",
            retryable=False,
        )
    components = payload.get("reward_components")
    if not isinstance(components, dict) or any(
        not isinstance(name, str)
        or isinstance(value, bool)
        or not isinstance(value, (float, int))
        or (isinstance(value, float) and not math.isfinite(value))
        for name, value in components.items()
    ):
        raise RoboPaintError(
            "scorer_protocol",
            "Reward components must map names to finite numbers",
            retryable=False,
        )
    result = {"reward": float(raw_reward), "reward_components": components}
    if "scorer_version" in payload:
        version = payload["scorer_version"]
        if not isinstance(version, str) or not version:
            raise RoboPaintError(
                "scorer_protocol",
                "Scorer version must be a nonempty string",
                retryable=False,
            )
        result["scorer_version"] = version
    return result


def _parse_score(response: httpx.Response) -> dict[str, Any]:
    if response.status_code >= 400:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        detail = payload.get("detail") if isinstance(payload, dict) else None
        if isinstance(detail, dict) and isinstance(detail.get("retryable"), bool):
            raise RoboPaintError(
                str(detail.get("kind", "scorer_http")),
                str(detail.get("message", detail)),
                retryable=detail["retryable"],
            )
        raise RoboPaintError(
            "scorer_http",
            f"Reward service HTTP {response.status_code}: {response.text[:300]}",
            retryable=response.status_code in (429, 502, 503, 504),
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise RoboPaintError(
            "scorer_protocol", "Reward service returned malformed JSON", retryable=False
        ) from exc
    return validate_score_response(payload)


async def _score_with_retries(
    endpoint: str,
    files: dict[str, tuple[str, bytes, str]],
    stage: int | None,
) -> dict[str, Any]:
    form = {} if stage is None else {"stage": str(stage)}
    async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
        for retry_delay in (0.15, 0.35, 0.75, 1.5, 3.0, 5.0, None):
            try:
                response = await client.post(
                    f"{endpoint.rstrip('/')}/score", data=form, files=files
                )
                return _parse_score(response)
            except httpx.TransportError as exc:
                if retry_delay is None:
                    raise RoboPaintError(
                        "scorer_transport",
                        f"Reward service transport failed: {exc}",
                        retryable=True,
                    ) from exc
            except RoboPaintError as exc:
                if retry_delay is None or not exc.retryable:
                    raise
            await asyncio.sleep(retry_delay)
    raise AssertionError("unreachable")


async def _score_before_deadline(
    endpoint: str,
    files: dict[str, tuple[str, bytes, str]],
    stage: int | None,
    timeout_s: float,
) -> dict[str, Any]:
    try:
        return await asyncio.wait_for(
            _score_with_retries(endpoint, files, stage), timeout_s
        )
    except asyncio.TimeoutError as exc:
        raise RoboPaintError(
            "scorer_timeout",
            f"Reward service did not score the verified canvas within {timeout_s:g}s",
            retryable=True,
        ) from exc


def score_canvas(
    endpoint: str,
    *,
    canvas: bytes,
    reference: bytes,
    subject_mask: bytes | None = None,
    stage: int | None = None,
    timeout_s: float,
) -> dict[str, Any]:
    """Score the same verified PNG data across bounded HTTP retries."""
    files = {
        "canvas": ("canvas.png", canvas, "image/png"),
        "reference": ("reference.png", reference, "image/png"),
    }
    if subject_mask is not None:
        files["subject_mask"] = ("subject_mask.png", subject_mask, "image/png")
    return asyncio.run(_score_before_deadline(endpoint, files, stage, timeout_s))
