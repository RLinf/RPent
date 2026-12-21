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

"""Monotonic session clock and per-action stage-latency telemetry helpers."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_CLOCK_KEYS = (
    "observation",
    "transport",
    "inference",
    "statement",
    "safety_gate",
    "execution",
    "feedback",
    "total",
)


class SessionClock:
    """Monotonic run-scoped clock shared across streaming, safety, and execution."""

    def __init__(self, origin: float | None = None) -> None:
        self._origin = time.monotonic() if origin is None else float(origin)

    def now(self) -> float:
        """Seconds elapsed since session start."""
        return max(0.0, time.monotonic() - self._origin)

    def from_mono(self, mono_t: float) -> float:
        """Convert a ``time.monotonic()`` timestamp into session-relative seconds."""
        return max(0.0, float(mono_t) - self._origin)


@dataclass
class ActionTiming:
    """Per-statement timestamps forming the Seven Clocks breakdown."""

    turn: int
    index: int
    command: str
    frame_t: float | None = None
    request_t: float | None = None
    headers_t: float | None = None
    statement_start_t: float | None = None
    statement_done_t: float | None = None
    safety_start_t: float | None = None
    safety_done_t: float | None = None
    exec_start_t: float | None = None
    exec_done_t: float | None = None
    feedback_t: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def clocks_ms(self) -> dict[str, float | None]:
        """Compute stage durations in milliseconds."""
        return {
            "observation": _ms(self.frame_t, self.request_t),
            "transport": _ms(self.request_t, self.headers_t),
            "inference": _ms(self.headers_t, self.statement_start_t),
            "statement": _ms(self.statement_start_t, self.statement_done_t),
            "safety_gate": _ms(self.safety_start_t, self.safety_done_t),
            "execution": _ms(self.exec_start_t, self.exec_done_t),
            "feedback": _ms(self.exec_done_t, self.feedback_t),
            "total": _ms(self.request_t, self.feedback_t or self.exec_done_t),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize timing entry with derived ``clocks_ms``."""
        d = asdict(self)
        d["clocks_ms"] = self.clocks_ms()
        return d


def summarize_clocks(timings: Sequence[ActionTiming]) -> dict[str, dict[str, float | None]]:
    """Compute median and p95 latency (ms) per clock across ``timings``."""
    med: dict[str, float | None] = {}
    p95: dict[str, float | None] = {}
    for k in _CLOCK_KEYS:
        vals = sorted(
            v
            for tm in timings
            if (v := tm.clocks_ms().get(k)) is not None
        )
        med[k] = round(statistics.median(vals), 2) if vals else None
        p95[k] = round(vals[min(len(vals) - 1, int(len(vals) * 0.95))], 2) if vals else None
    return {"median_ms": med, "p95_ms": p95}


@dataclass(frozen=True)
class TurnOverlapSpan:
    """Per-turn decode vs. execution timestamps for overlap accounting."""

    turn: int
    frame_t: float | None = None
    request_t: float | None = None
    first_token_t: float | None = None
    stream_done_t: float | None = None
    first_exec_start_t: float | None = None
    last_exec_done_t: float | None = None

    def overlap_saved_ms(self) -> float:
        """Milliseconds where token decoding and statement execution overlapped."""
        if (
            self.first_token_t is None
            or self.stream_done_t is None
            or self.first_exec_start_t is None
            or self.last_exec_done_t is None
        ):
            return 0.0
        lo = max(self.first_token_t, self.first_exec_start_t)
        hi = min(self.stream_done_t, self.last_exec_done_t)
        return round(max(0.0, hi - lo) * 1000.0, 2)


def summarize_turn_overlap(
    spans: Sequence[TurnOverlapSpan],
) -> dict[str, float | None]:
    """Summarize TTFT, TTFA, and decode/action overlap savings across turns."""
    ttfts = [
        v
        for sp in spans
        if (v := _ms(sp.request_t, sp.first_token_t)) is not None
    ]
    ttfas = [
        v
        for sp in spans
        if (v := _ms(sp.request_t, sp.first_exec_start_t)) is not None
    ]
    overlaps = [sp.overlap_saved_ms() for sp in spans]
    return {
        "mean_ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else None,
        "mean_ttfa_ms": round(statistics.mean(ttfas), 2) if ttfas else None,
        "total_overlap_saved_ms": round(sum(overlaps), 2) if overlaps else 0.0,
        "mean_overlap_saved_ms": round(statistics.mean(overlaps), 2) if overlaps else 0.0,
    }


def write_timings_jsonl(path: Path, timings: Sequence[ActionTiming]) -> None:
    """Persist per-statement timing rows as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for tm in timings:
            fh.write(json.dumps(tm.to_dict(), ensure_ascii=False) + "\n")


def _ms(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b < a:
        return None
    return round((b - a) * 1000.0, 2)
