# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Track the native Codex input chain for one Responses WebSocket."""

from __future__ import annotations

from typing import Any

from rpent.session import Payload, PlannerRecord
from rpent.session.codex_capture import expand_codex_request


class NativeHistory:
    """Keep raw input and completed output, independent of the selected context."""

    def __init__(self) -> None:
        self._parent: PlannerRecord | None = None
        self._pending: Payload | None = None
        self._items: dict[int, dict[str, Any]] = {}

    def expand(self, frame: dict[str, Any]) -> Payload:
        """Expand a native delta without committing a request that may still fail."""
        if self._pending is not None or frame.get("type") != "response.create":
            raise ValueError("Expected one sequential response.create request")
        items = frame.get("input", [])
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise ValueError("Expected a list of Codex input items")
        parent_id = frame.get("previous_response_id")
        if parent_id is not None and (
            self._parent is None or parent_id != self._parent.planner_id
        ):
            raise ValueError("Unknown Codex previous_response_id on this connection")
        raw = Payload(
            "codex.inference_request",
            {**frame, "input": items},
            completeness="complete",
        )
        return expand_codex_request(raw, self._parent)

    def begin(self, request: Payload) -> None:
        """Mark the raw input pending only after selection and serialization succeed."""
        self._pending = request
        self._items.clear()

    def observe(self, event: dict[str, Any]) -> bool:
        """Return whether this response ended. Only completed turns can be parents."""
        kind = event.get("type")
        if kind == "response.output_item.done" and self._pending is not None:
            self._items[event["output_index"]] = event["item"]
        if kind not in {
            "response.completed",
            "response.failed",
            "response.incomplete",
            "response.cancelled",
            "error",
        }:
            return False
        response = event.get("response") or {}
        self._parent = None
        if (
            kind == "response.completed"
            and response.get("id")
            and response.get("status", "completed") == "completed"
            and self._pending is not None
        ):
            output = response.get("output") or [
                self._items[i] for i in sorted(self._items)
            ]
            self._parent = PlannerRecord(
                response["id"],
                "codex",
                "completed",
                self._pending,
                Payload(
                    "codex.inference_response",
                    {"output_items": output},
                    completeness="complete",
                ),
            )
        self._pending = None
        self._items.clear()
        return True
