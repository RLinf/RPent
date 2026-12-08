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

"""Shared base classes for tool-level evaluation."""

from __future__ import annotations

import math
import sys
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TextIO, TypeVar

import numpy as np

from rpent.evaluation.result import write_json_atomic

if TYPE_CHECKING:
    import argparse

    from rpent.robots.robot_spec import RobotSpec

CaseT = TypeVar("CaseT", bound="EvalCase")
ReplayCaseT = TypeVar("ReplayCaseT", bound="ReplayEvalCase")
OutputT = TypeVar("OutputT")

REPLAY_BUNDLE_SCHEMA_VERSION = 1


def build_replay_case_entry(
    *,
    case_id: str,
    episode_id: str,
    prefix_start: int,
    prefix_len: int,
    tool_args: dict[str, Any],
    expected_before_xyz: Sequence[float] | None = None,
    source: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build one JSON-serializable case entry for a trajectory replay bundle."""
    return {
        "case_id": case_id,
        "episode_id": episode_id,
        "prefix_start": int(prefix_start),
        "prefix_len": int(prefix_len),
        "tool_args": dict(tool_args),
        "expected_before_xyz": (
            [float(expected_before_xyz[i]) for i in range(3)]
            if expected_before_xyz is not None
            else None
        ),
        "source": dict(source) if source is not None else {},
        "tags": dict(tags) if tags is not None else {},
    }


def build_replay_bundle_document(
    *,
    tool_name: str,
    robot: str | None,
    episodes: dict[str, dict[str, Any]],
    cases: Sequence[dict[str, Any]],
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a top-level trajectory replay bundle JSON document."""
    document: dict[str, Any] = {
        "schema_version": REPLAY_BUNDLE_SCHEMA_VERSION,
        "tool_name": tool_name,
        "robot": robot,
    }
    if summary is not None:
        document["summary"] = summary
    document["episodes"] = episodes
    document["cases"] = list(cases)
    return document


def parse_case_int(value: Any, field_name: str, *, case_id: Any) -> int:
    """Require a non-bool integer for replay bundle or tool-case fields."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"case {case_id!r} field {field_name!r} must be an integer, got {value!r}"
        )
    return value


class EvalInfrastructureError(RuntimeError):
    """Fatal environment or runtime setup error that aborts evaluation."""


@dataclass(frozen=True)
class EvalCase:
    """Base evaluation case shared by tool evaluators."""

    case_id: str
    tags: dict[str, str] = field(default_factory=dict, kw_only=True)


@dataclass(frozen=True)
class ReplayEvalCase(EvalCase):
    """Evaluation case carrying trajectory replay metadata."""

    episode_id: str | None = field(default=None, kw_only=True)
    prefix_actions: tuple[dict[str, Any], ...] = field(default=(), kw_only=True)
    expected_before_xyz: tuple[float, float, float] | None = field(
        default=None, kw_only=True
    )
    source: dict[str, Any] = field(default_factory=dict, kw_only=True)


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

    def finalize_case_result(self, case: CaseT, result: CaseResult) -> CaseResult:
        """Enrich a graded ``CaseResult`` before timing and aggregation."""
        del case
        return result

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
                    result = self.finalize_case_result(case, result)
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


@dataclass(frozen=True)
class ReplayCaseRecord:
    """Validated replay case payload handed from ``ToolEvalRunner`` to a tool spec."""

    case_id: str
    episode_id: str
    prefix_actions: tuple[dict[str, Any], ...]
    tool_args: dict[str, Any]
    expected_before_xyz: tuple[float, float, float] | None = None
    source: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ReplayBundle(Generic[CaseT]):
    """Validated trajectory replay bundle parsed for one tool evaluator."""

    tool_name: str
    robot: str
    episodes: dict[str, dict[str, Any]]
    cases: list[CaseT]
    records: tuple[ReplayCaseRecord, ...] = ()


@dataclass(frozen=True)
class EpisodeRuntime:
    """Live environment hooks returned when ``ToolEvalRunner`` switches episodes."""

    env: Any
    reset_fn: Callable[[], Any]
    replay_fn: Callable[[Sequence[dict[str, Any]]], None] | None = None


EpisodeSwitchFn = Callable[[str], EpisodeRuntime]


class ReplayToolEvaluator(ToolEvaluator[ReplayCaseT, OutputT], ABC):
    """Base evaluator that manages episode switching, reset, and prefix replay."""

    def __init__(
        self,
        *,
        env: Any = None,
        reset_fn: Callable[[], Any] | None = None,
        replay_fn: Callable[[Sequence[dict[str, Any]]], None] | None = None,
        switch_episode_fn: EpisodeSwitchFn | None = None,
        respawn_env_per_case: bool = False,
        robot_name: str | None = None,
    ) -> None:
        """Configure environment lifecycle hooks for trajectory replay evaluation."""
        self.env = env
        self._reset_fn = reset_fn
        self._replay_fn = replay_fn
        self._switch_episode_fn = switch_episode_fn
        self._respawn_env_per_case = respawn_env_per_case
        self._active_episode_id: str | None = None
        self._last_replay_error_m: float | None = None
        self.robot_name = robot_name

    def on_episode_clear(self) -> None:
        """Release tool-bound handles before switching to another episode env."""

    def on_env_ready(self, env: Any, case: ReplayCaseT) -> None:
        """Bind tool adapters to ``env`` after reset and prefix replay."""
        del env, case

    def current_eef_xyz(self, case: ReplayCaseT) -> np.ndarray | Sequence[float] | None:
        """Return the post-replay end-effector position ``[x, y, z]``, or ``None``."""
        del case
        return None

    def setup_case(self, case: ReplayCaseT) -> None:
        """Switch episodes if needed, reset, replay prefix actions, and check alignment."""
        self._last_replay_error_m = None
        if (
            self._switch_episode_fn is not None
            and case.episode_id is not None
            and (
                self._respawn_env_per_case or case.episode_id != self._active_episode_id
            )
        ):
            self.on_episode_clear()
            self.env = None
            self._reset_fn = None
            self._replay_fn = None
            self._active_episode_id = None
            runtime = self._switch_episode_fn(case.episode_id)
            self.env = runtime.env
            self._reset_fn = runtime.reset_fn
            self._replay_fn = runtime.replay_fn
            self._active_episode_id = case.episode_id
        if self._reset_fn is not None:
            self._reset_fn()
        if case.prefix_actions:
            if self._replay_fn is None:
                raise RuntimeError("replay_fn is required to replay prefix actions")
            self._replay_fn(case.prefix_actions)
        if self.env is not None:
            self.on_env_ready(self.env, case)
        if case.expected_before_xyz is not None:
            actual = self.current_eef_xyz(case)
            if actual is not None:
                actual_arr = np.asarray(actual, dtype=np.float64)
                expected = np.asarray(case.expected_before_xyz, dtype=np.float64)
                self._last_replay_error_m = float(np.linalg.norm(actual_arr - expected))

    def finalize_case_result(self, case: ReplayCaseT, result: CaseResult) -> CaseResult:
        """Attach replay alignment error and source metadata to ``result``."""
        if self._last_replay_error_m is None and not case.source:
            return result
        metrics = dict(result.metrics)
        details = dict(result.details)
        if self._last_replay_error_m is not None:
            metrics.setdefault("replay_before_error_m", self._last_replay_error_m)
            details.setdefault("replay_before_error_m", self._last_replay_error_m)
        if case.source:
            details.setdefault("source", dict(case.source))
        return replace(result, metrics=metrics, details=details)


@dataclass(frozen=True)
class ToolEvalSpec(Generic[CaseT]):
    """Declarative specification for evaluating a shared tool via ``ToolEvalRunner``."""

    tool_name: str
    description: str
    parse_case: Callable[[ReplayCaseRecord], CaseT]
    create_evaluator: Callable[
        [RobotSpec, EpisodeSwitchFn, argparse.Namespace],
        ToolEvaluator[CaseT, Any],
    ]
    validate_robot: Callable[[RobotSpec], None] | None = None
    add_cli_args: Callable[[argparse.ArgumentParser], None] | None = None
