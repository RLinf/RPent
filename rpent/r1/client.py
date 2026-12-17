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

"""Async R1 client. All retries and task selection belong to the caller."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from typing import Any

import httpx

from rpent.r1.wire import (
    BINARY_EXECUTE_MEDIA_TYPE,
    unpack_execute_batch_response,
    unpack_execute_response,
)


class EpisodeError(RuntimeError):
    """Typed infrastructure error raised by ``EpisodeClient``."""

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        retryable: bool = True,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.detail = detail


def terminal_reason(receipt: dict[str, Any]) -> str | None:
    """Check service failures before using the native verdict on either path."""
    if receipt.get("infrastructure_error") or receipt.get("sam3_service_errors"):
        raise EpisodeError(
            "Simulator or perception failed",
            kind="tool_infrastructure",
            retryable=False,
        )
    done = receipt.get("done")
    if done is True and receipt.get("status") == "error":
        return "infrastructure_error"
    if (
        type(done) is not bool
        or (not done and "reward" in receipt)
        or any(
            type(receipt.get(key)) is not bool
            for key in ("success", "truncated")
            if done or key in receipt
        )
    ):
        raise EpisodeError(
            "Invalid simulator completion flags or nonterminal reward",
            kind="tool_infrastructure",
            retryable=False,
        )
    if not done:
        return None
    if "reward" in receipt:
        value = receipt["reward"]
        if type(value) not in (float, int) or not math.isfinite(value):
            raise EpisodeError(
                "Non-finite terminal reward",
                kind="tool_infrastructure",
                retryable=False,
            )
        # A scored submission can succeed even when the last step used the budget.
        reason = receipt.get("termination_reason")
        if isinstance(reason, str) and reason:
            return reason
    if receipt.get("success"):
        return "success"
    return "environment_step_limit" if receipt.get("truncated") else "terminated"


def _decode_response(
    resp: httpx.Response, *, kind: str, batch: bool
) -> list[tuple[dict[str, Any], list[bytes]]]:
    if resp.status_code >= 400:
        try:
            data = resp.json()
        except ValueError:
            data = None
        detail = data.get("detail") if isinstance(data, dict) else None
        if isinstance(detail, dict) and isinstance(detail.get("retryable"), bool):
            raise EpisodeError(
                str(detail.get("message", detail)),
                kind=str(detail.get("kind", kind)),
                retryable=kind == "env_setup" and detail["retryable"],
                detail=detail,
            )
        raise EpisodeError(
            f"HTTP {resp.status_code} on {resp.request.url}: {resp.text[:300]}",
            kind="env_busy"
            if kind == "env_setup" and resp.status_code == 429
            else kind,
            retryable=kind == "env_setup"
            and (resp.status_code >= 500 or resp.status_code in (408, 429, 499)),
        )
    try:
        if BINARY_EXECUTE_MEDIA_TYPE in resp.headers.get("content-type", ""):
            if batch:
                return unpack_execute_batch_response(resp.content)
            return [unpack_execute_response(resp.content)]
        data = resp.json()
        items = data.get("results") if batch else [data]
        if not isinstance(items, list):
            raise ValueError("expected a list of results")
        results = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("expected object metadata")
            encoded = item.pop("images_b64", None) or []
            if not isinstance(encoded, list):
                raise ValueError("expected a list of images")
            images = [base64.b64decode(b, validate=True) for b in encoded]
            results.append((item, images))
        return results
    except (AttributeError, TypeError, ValueError) as exc:
        raise EpisodeError(
            f"Malformed simulator response: {exc}", kind=kind, retryable=False
        ) from exc


class EpisodeClient:
    """Open a simulator session and dispatch tools for an online episode."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        close_timeout_s: float = 120.0,
    ) -> None:
        self._client = http_client
        self._close_timeout_s = close_timeout_s

    async def _post(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        batch: bool = False,
        opening: bool = False,
        timeout: float | None = None,
    ) -> list[tuple[dict[str, Any], list[bytes]]]:
        """Only session setup can be retried. An action may already have run."""
        kind = "env_setup" if opening else "tool_infrastructure"
        try:
            response = await self._client.post(
                url,
                json=payload,
                headers={"Accept": BINARY_EXECUTE_MEDIA_TYPE},
                timeout=self._client.timeout if timeout is None else timeout,
            )
        except (httpx.HTTPError, OSError) as exc:
            raise EpisodeError(
                f"{type(exc).__name__}: {exc}", kind=kind, retryable=opening
            ) from exc
        return _decode_response(response, kind=kind, batch=batch)

    async def open_session(
        self,
        endpoint: str,
        task: dict[str, Any],
        *,
        open_timeout_s: float | None = None,
        **options: Any,
    ) -> tuple[dict[str, Any], list[bytes]]:
        """Reserve an episode on the chosen endpoint. Never change the seed."""
        [(meta, images)] = await self._post(
            f"{endpoint.rstrip('/')}/sessions/open",
            {"task": task, **options},
            opening=True,
            timeout=open_timeout_s,
        )
        if not isinstance(meta.get("session_id"), str) or not meta["session_id"]:
            raise EpisodeError(
                "Opening response has no session ID", kind="env_setup", retryable=False
            )
        # Older simulators accept the limit without echoing it in the opening.
        if "max_parallel_read_calls" in options:
            meta.setdefault(
                "max_parallel_read_calls", options["max_parallel_read_calls"]
            )
        return meta, images

    @asynccontextmanager
    async def session(
        self, endpoint: str, task: dict[str, Any], **options: Any
    ) -> AsyncIterator[tuple[dict[str, Any], list[bytes]]]:
        """Release the session even when the caller leaves before success."""
        opening = await self.open_session(endpoint, task, **options)
        sid = opening[0]["session_id"]
        try:
            yield opening
        except BaseException:
            # A disconnect during cleanup must not replace cancellation or a tool error.
            with suppress(EpisodeError):
                await self.close_session(endpoint, sid)
            raise
        else:
            await self.close_session(endpoint, sid)

    async def execute(
        self,
        endpoint: str,
        session_id: str,
        name: str,
        arguments: dict[str, Any],
        *,
        finalize: bool = False,
    ) -> tuple[dict[str, Any], list[bytes]]:
        """Execute a single tool call or evaluator finalization over binary HTTP."""
        url = f"{endpoint.rstrip('/')}/sessions/{session_id}/execute"
        payload: dict[str, Any] = {"name": name, "arguments": arguments}
        if finalize:
            payload["finalize"] = True
        [result] = await self._post(url, payload)
        return result

    async def execute_batch(
        self,
        endpoint: str,
        session_id: str,
        calls: Sequence[tuple[str, dict[str, Any]]],
    ) -> list[tuple[dict[str, Any], list[bytes]]]:
        """Execute 1..K tool calls in a single RPC (delegates single calls to ``execute``)."""
        if not calls:
            return []
        if len(calls) == 1:
            return [await self.execute(endpoint, session_id, *calls[0])]
        url = f"{endpoint.rstrip('/')}/sessions/{session_id}/execute_batch"
        payload = {
            "calls": [
                {"name": name, "arguments": arguments} for name, arguments in calls
            ]
        }
        results = await self._post(url, payload, batch=True)
        if len(results) != len(calls):
            raise EpisodeError(
                "Simulator returned the wrong number of results",
                kind="tool_infrastructure",
                retryable=False,
            )
        return results

    async def finalize_episode(
        self, endpoint: str, session_id: str
    ) -> tuple[str, int, bool]:
        """Collect the case verifier's verdict, control steps, and truncation flag."""
        try:
            receipt, _ = await self.execute(
                endpoint, session_id, "finish", {}, finalize=True
            )
            if terminal_reason(receipt) in (None, "infrastructure_error"):
                raise ValueError("Missing native verdict")
            terminal = json.loads(receipt["text"])
            verdict = terminal["verdict"]
            steps = terminal["env_steps"]
            if (
                verdict not in {"success", "failure", "inconclusive"}
                or receipt["success"] is not (verdict == "success")
                or type(steps) is not int
                or steps < 0
            ):
                raise ValueError("Expected a valid native terminal verdict")
            return verdict, steps, receipt["truncated"]
        except (EpisodeError, ValueError, TypeError, KeyError) as exc:
            raise EpisodeError(
                f"Final verification failed: {exc}", kind="verify", retryable=False
            ) from exc

    async def close_session(self, endpoint: str, session_id: str) -> None:
        """Release one session. Closing it again is safe."""
        try:
            response = await self._client.post(
                f"{endpoint.rstrip('/')}/sessions/{session_id}/close",
                json={},
                timeout=self._close_timeout_s,
            )
            response.raise_for_status()
        except (httpx.HTTPError, OSError) as exc:
            raise EpisodeError(str(exc), kind="env_close", retryable=False) from exc

    async def health(self, endpoint: str) -> dict[str, Any]:
        resp = await self._client.get(
            f"{endpoint.rstrip('/')}/health",
            timeout=self._close_timeout_s,
        )
        resp.raise_for_status()
        return resp.json()
