# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Match native Codex traces to the input actually forwarded by Skim."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from rpent.evaluation.result import write_json_atomic
from rpent.session import MissingInfo, Payload


class ForwardedRequests:
    """Record transformed inputs without copying authentication headers."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, request: dict[str, Any]) -> Path:
        # Match the native input independently of SDK-added transport flags.
        value = request.get("input")
        if request.get("previous_response_id") is not None:
            # Identical deltas can refer to different raw histories.
            value = [request["previous_response_id"], value]
        data = json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        return self.root / (hashlib.sha256(data).hexdigest() + ".json")

    def save(self, source: dict[str, Any], forwarded: dict[str, Any]) -> None:
        """Save the input projection before handing a request to the upstream."""
        self.root.mkdir(parents=True, exist_ok=True)
        if source is forwarded:
            write_json_atomic(self._path(source), {"unchanged": True})
            return
        write_json_atomic(
            self._path(source),
            {
                "input": forwarded.get("input"),
                **({"tools": forwarded["tools"]} if "tools" in forwarded else {}),
            },
        )

    def resolve(self, native: Payload) -> Payload:
        """Replace native input, or mark it missing rather than claim false capture."""
        if not isinstance(native.data, dict):
            return native
        data = dict(native.data)
        try:
            forwarded = json.loads(self._path(data).read_text(encoding="utf-8"))
            if forwarded == {"unchanged": True}:
                return native
            if not isinstance(forwarded, dict) or "input" not in forwarded:
                raise ValueError("Invalid forwarded input record")
            # The wire input is already complete. Do not expand it a second time.
            data.pop("previous_response_id", None)
            data["input"] = forwarded["input"]
            if "tools" in forwarded:
                data["tools"] = forwarded["tools"]
        except (OSError, ValueError, KeyError) as exc:
            data.pop("input", None)
            data.pop("previous_response_id", None)
            return replace(
                native,
                data=data,
                completeness="partial",
                missing={
                    **native.missing,
                    "/input": MissingInfo(
                        "capture_failed",
                        f"Skim forwarded input unavailable: {type(exc).__name__}",
                    ),
                },
            )
        return replace(native, data=data)
