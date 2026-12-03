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

"""Shared base classes for tool-level evaluation under ``components/tools/``."""

from __future__ import annotations

import math
import sys
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Generic, TextIO, TypeVar

import numpy as np

from rpent.evaluation import write_json_atomic

CaseT = TypeVar("CaseT", bound="EvalCase")
OutputT = TypeVar("OutputT")


class EvalInfrastructureError(RuntimeError):
    """Fatal environment or runtime setup error that aborts evaluation."""


@dataclass(frozen=True)
class EvalCase:
    """Base evaluation case shared by tool evaluators."""

    case_id: str
    tags: dict[str, str] = field(default_factory=dict, kw_only=True)


@dataclass(frozen=True)
class CaseResult:
    """Graded outcome for one evaluation case."""

    case_id: str
    success: bool
    failure_reason: str | None = None
    metrics: dict[str, float | int | bool | None] = field(default_factory=dict)
    elapsed_s: float = 0.0
    tags: dict[str, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalReport:
    """Aggregated success rate, failure breakdown, and metrics for one tool run."""

    tool_name: str
    total: int
    succeeded: int
    failed: int
    success_rate: float
    failure_breakdown: dict[str, int]
    metrics_summary: dict[str, dict[str, float]]
    by_tag: dict[str, dict[str, dict[str, float | int]]]
    metadata: dict[str, Any] = field(default_factory=dict)
    cases: tuple[CaseResult, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)

    def save(self, destination: Path | str) -> Path:
        """Write the report atomically as JSON."""
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        return write_json_atomic(path, self.to_dict())


def _summarize_metrics(results: Sequence[CaseResult]) -> dict[str, dict[str, float]]:
    """Compute summary statistics across finite numeric case metrics."""
    buckets: dict[str, list[float]] = {}
    for result in results:
        for key, value in result.metrics.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                buckets.setdefault(key, []).append(float(value))
    summary: dict[str, dict[str, float]] = {}
    for key, values in sorted(buckets.items()):
        arr = np.asarray(values, dtype=np.float64)
        summary[key] = {
            "count": len(values),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }
    return summary


def _summarize_by_tag(
    results: Sequence[CaseResult],
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Aggregate total, succeeded, and success rate per case tag."""
    counts: dict[str, dict[str, list[int]]] = {}
    for result in results:
        for key, value in result.tags.items():
            pair = counts.setdefault(key, {}).setdefault(value, [0, 0])
            pair[0] += 1
            if result.success:
                pair[1] += 1
    return {
        key: {
            value: {
                "total": total,
                "succeeded": succeeded,
                "success_rate": succeeded / total,
            }
            for value, (total, succeeded) in sorted(values.items())
        }
        for key, values in sorted(counts.items())
    }


def _format_duration(seconds: float) -> str:
    """Format elapsed or remaining seconds as ``MM:SS`` or ``H:MM:SS``."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _failure_summary(result: CaseResult) -> str:
    """Format a failure reason, appending the error line for exception failures."""
    reason = result.failure_reason or "unknown"
    if reason.startswith("exception:"):
        detail = result.details.get("error")
        if detail:
            first_line = str(detail).splitlines()[0].strip()
            if first_line:
                return f"{reason}: {first_line}"
    return reason


class _EvalProgress:
    """Zero-dependency progress renderer on ``stderr`` (TTY bar or log lines)."""

    _BAR_WIDTH = 20

    def __init__(self, tool_name: str, total: int, stream: TextIO) -> None:
        """Initialize progress tracking and emit a non-TTY header when needed."""
        self._tool_name = tool_name
        self._total = total
        self._stream = stream
        self._is_tty = bool(stream.isatty())
        self._started = time.perf_counter()
        self._completed = 0
        self._succeeded = 0
        self._failed = 0
        self._width = max(1, len(str(total)))
        self._last_len = 0
        if not self._is_tty and self._total > 0:
            self._stream.write(f"[{self._tool_name}] running {self._total} cases\n")
            self._stream.flush()

    def _render_bar(self, suffix: str) -> None:
        """Redraw the single-line TTY progress bar with ETA and suffix."""
        ratio = (self._completed / self._total) if self._total else 1.0
        filled = int(round(ratio * self._BAR_WIDTH))
        bar = "█" * filled + "░" * (self._BAR_WIDTH - filled)
        pct = int(round(ratio * 100))
        elapsed = time.perf_counter() - self._started
        if 0 < self._completed < self._total:
            eta = (elapsed / self._completed) * (self._total - self._completed)
            timing = f"{_format_duration(elapsed)} < {_format_duration(eta)}"
        elif self._completed >= self._total:
            timing = _format_duration(elapsed)
        else:
            timing = f"{_format_duration(elapsed)} < --:--"
        line = (
            f"[{self._tool_name}] [{bar}] "
            f"{self._completed:>{self._width}}/{self._total} ({pct:3d}%) "
            f"success={self._succeeded} fail={self._failed} | {timing}"
        )
        if suffix:
            line = f"{line} | {suffix}"
        pad = " " * max(0, self._last_len - len(line))
        self._last_len = len(line)
        self._stream.write(f"\r{line}{pad}")
        self._stream.flush()

    def on_start(self, case_id: str) -> None:
        """Update the TTY progress bar when a case begins."""
        if self._is_tty:
            self._render_bar(f"running: {case_id}")

    def on_finish(self, result: CaseResult) -> None:
        """Record a finished case and emit its progress update."""
        self._completed += 1
        if result.success:
            self._succeeded += 1
        else:
            self._failed += 1
        if self._is_tty:
            if not result.success:
                clear = " " * self._last_len
                reason = _failure_summary(result)
                self._stream.write(
                    f"\r{clear}\r  FAIL {result.case_id} ({reason}, {result.elapsed_s:.1f}s)\n"
                )
                self._last_len = 0
            suffix = (
                "done" if self._completed == self._total else f"last: {result.case_id}"
            )
            self._render_bar(suffix)
            return
        status = "PASS" if result.success else f"FAIL:{_failure_summary(result)}"
        elapsed = time.perf_counter() - self._started
        remaining = self._total - self._completed
        eta_part = (
            f", eta={_format_duration((elapsed / self._completed) * remaining)}"
            if remaining > 0
            else ""
        )
        self._stream.write(
            f"[{self._tool_name}] [{self._completed:>{self._width}}/{self._total}] "
            f"{result.case_id} {status} "
            f"({result.elapsed_s:.1f}s, success={self._succeeded}/{self._completed}{eta_part})\n"
        )
        self._stream.flush()

    def close(self) -> None:
        """Finalize the TTY progress line with a trailing newline."""
        if self._is_tty and self._total > 0:
            self._stream.write("\n")
            self._stream.flush()


class ToolEvaluator(ABC, Generic[CaseT, OutputT]):
    """Template base class for evaluating a tool's success rate and metrics."""

    tool_name: str

    def setup_case(self, case: CaseT) -> None:
        """Prepare state before executing ``case`` (e.g. ``env.reset()``)."""

    def teardown_case(self, case: CaseT) -> None:
        """Clean up after executing ``case``; always runs in ``finally``."""

    def metadata(self) -> dict[str, Any]:
        """Return run-level environment or configuration metadata."""
        return {}

    @abstractmethod
    def run_case(self, case: CaseT) -> OutputT:
        """Invoke the evaluated tool directly on ``case``."""

    @abstractmethod
    def judge_case(self, case: CaseT, output: OutputT) -> CaseResult:
        """Grade ``output`` against the tool's success contract."""

    def evaluate(
        self,
        cases: Sequence[CaseT],
        *,
        output_path: Path | str | None = None,
        progress: bool = False,
    ) -> EvalReport:
        """Run all ``cases``, aggregate success rate and metrics, and optionally save."""
        reporter = (
            _EvalProgress(self.tool_name, len(cases), sys.stderr) if progress else None
        )
        results: list[CaseResult] = []
        try:
            for case in cases:
                if reporter is not None:
                    reporter.on_start(case.case_id)
                started = time.perf_counter()
                try:
                    self.setup_case(case)
                    output = self.run_case(case)
                    result = self.judge_case(case, output)
                    result = replace(
                        result,
                        elapsed_s=round(time.perf_counter() - started, 4),
                        tags=result.tags or dict(case.tags),
                    )
                except EvalInfrastructureError:
                    raise
                except Exception as exc:
                    result = CaseResult(
                        case_id=case.case_id,
                        success=False,
                        failure_reason=f"exception:{type(exc).__name__}",
                        elapsed_s=round(time.perf_counter() - started, 4),
                        tags=dict(case.tags),
                        details={"error": str(exc)},
                    )
                finally:
                    self.teardown_case(case)
                results.append(result)
                if reporter is not None:
                    reporter.on_finish(result)
        finally:
            if reporter is not None:
                reporter.close()

        total = len(results)
        succeeded = sum(1 for item in results if item.success)
        failed = total - succeeded
        failures = Counter(
            item.failure_reason or "unknown" for item in results if not item.success
        )
        report = EvalReport(
            tool_name=self.tool_name,
            total=total,
            succeeded=succeeded,
            failed=failed,
            success_rate=(succeeded / total) if total else 0.0,
            failure_breakdown=dict(sorted(failures.items())),
            metrics_summary=_summarize_metrics(results),
            by_tag=_summarize_by_tag(results),
            metadata=dict(self.metadata()),
            cases=tuple(results),
        )
        if output_path is not None:
            report.save(output_path)
        return report
