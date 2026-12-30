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

"""Core contracts and report aggregation for tool-level evaluation."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from rpent.evaluation.result import write_json_atomic

if TYPE_CHECKING:
    import argparse

    from rpent.evaluation.replay import CallClassifier, ReplayExtrasExtractor
    from rpent.robots.robot_spec import RobotSpec
    from rpent.tools import Toolkit


class EvalInfrastructureError(RuntimeError):
    """Fatal environment or runtime setup error that aborts evaluation."""


@dataclass(frozen=True)
class EvalCase:
    """One tool evaluation case with optional trajectory replay prefix."""

    case_id: str
    tool_args: dict[str, Any]
    episode_id: str | None = None
    prefix_actions: tuple[dict[str, Any], ...] = ()
    expected: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalRuntime:
    """Environment, services, and optional toolkit borrowed by one evaluation case."""

    env: Any = None
    services: Mapping[str, Any] = field(default_factory=dict)
    toolkit: Toolkit | None = None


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


class ToolEvaluator(Protocol):
    """Protocol implemented by a tool-specific evaluator."""

    tool_name: str

    def evaluate_case(self, case: EvalCase, runtime: EvalRuntime) -> CaseResult:
        """Execute and grade ``case`` against the prepared ``runtime``."""
        ...

    def metadata(self) -> dict[str, Any]:
        """Return run-level configuration metadata stored on ``EvalReport``."""
        ...


@dataclass(frozen=True)
class ToolEvalSpec:
    """Describe how to export, replay, and grade a tool call."""

    tool_name: str
    description: str
    create_evaluator: Callable[[RobotSpec, argparse.Namespace], ToolEvaluator]
    runtime_components: tuple[str, ...] = ()
    #: A classifier enables case export from recorded tool calls.
    classify_call: CallClassifier | None = None
    extract_extras: ReplayExtrasExtractor | None = None
    #: Export the actions needed to restore the environment before each call.
    include_action_prefix: bool = False
    add_run_args: Callable[[argparse.ArgumentParser], None] | None = None
    #: Build a fresh robot toolkit after replay and close it after each case.
    requires_toolkit: bool = False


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


def summarize_report(
    tool_name: str,
    results: Sequence[CaseResult],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> EvalReport:
    """Aggregate case results into an :class:`EvalReport`."""
    total = len(results)
    succeeded = sum(1 for item in results if item.success)
    failed = total - succeeded
    failures = Counter(
        item.failure_reason or "unknown" for item in results if not item.success
    )
    return EvalReport(
        tool_name=tool_name,
        total=total,
        succeeded=succeeded,
        failed=failed,
        success_rate=(succeeded / total) if total else 0.0,
        failure_breakdown=dict(sorted(failures.items())),
        metrics_summary=_summarize_metrics(results),
        by_tag=_summarize_by_tag(results),
        metadata=dict(metadata) if metadata is not None else {},
        cases=tuple(results),
    )
