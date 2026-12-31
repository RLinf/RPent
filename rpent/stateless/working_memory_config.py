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

"""Typed configuration and robot profile contracts for stateless working memory."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Literal, Protocol

WorkingMemoryMode = Literal["off", "deterministic", "hybrid"]
HoldingDetector = Callable[[Mapping[str, Any]], bool | None]


class EpochSummarizer(Protocol):
    """Protocol for robot-specific epoch summarizer hooks."""

    def __call__(
        self,
        records_slice: Sequence[Mapping[str, Any]],
        *,
        epoch_index: int,
        start_cell: int,
        end_cell: int,
    ) -> tuple[dict[str, Any], dict[str, Any], str]: ...


DEFAULT_SOFT_CELLS = 18
DEFAULT_HARD_CELLS = 24
DEFAULT_KEEP_RECENT_CELLS = 2
DEFAULT_SOFT_WINDOW_TOKENS = 45_000
DEFAULT_HARD_WINDOW_TOKENS = 60_000
MAX_PRIOR_EPOCH_SUMMARIES = 4

VALID_MODES: frozenset[str] = frozenset(("off", "deterministic", "hybrid"))


def _parse_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than 0, got {parsed}")
    return parsed


def _parse_non_negative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a non-negative integer, got {value!r}"
        ) from exc
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0, got {parsed}")
    return parsed


@dataclass(frozen=True)
class WorkingMemoryProfile:
    """Typed per-robot defaults and optional extractors for working-memory compaction.

    Robots may attach a ``WorkingMemoryProfile`` to ``RobotSpec.working_memory`` to
    override default window thresholds, provide a domain-specific ``holding_detector``
    (returning ``True``, ``False``, or ``None`` for unknown) or ``epoch_summarizer``,
    or disable the built-in manipulation extractor for non-grasping robots.
    """

    soft_cells: int | None = None
    hard_cells: int | None = None
    keep_recent_cells: int | None = None
    compaction_hint: str | None = None
    holding_detector: HoldingDetector | None = None
    epoch_summarizer: EpochSummarizer | None = None
    use_manipulation_extractor: bool = True

    def __post_init__(self) -> None:
        if self.soft_cells is not None:
            _parse_positive_int(self.soft_cells, name="WorkingMemoryProfile.soft_cells")
        if self.hard_cells is not None:
            _parse_positive_int(self.hard_cells, name="WorkingMemoryProfile.hard_cells")
        if self.keep_recent_cells is not None:
            _parse_non_negative_int(
                self.keep_recent_cells, name="WorkingMemoryProfile.keep_recent_cells"
            )
        if self.compaction_hint is not None and not isinstance(
            self.compaction_hint, str
        ):
            raise TypeError(
                "WorkingMemoryProfile.compaction_hint must be a str or None, "
                f"got {type(self.compaction_hint).__name__}"
            )
        if self.holding_detector is not None and not callable(self.holding_detector):
            raise TypeError(
                "WorkingMemoryProfile.holding_detector must be callable or None"
            )
        if self.epoch_summarizer is not None and not callable(self.epoch_summarizer):
            raise TypeError(
                "WorkingMemoryProfile.epoch_summarizer must be callable or None"
            )
        if not isinstance(self.use_manipulation_extractor, bool):
            raise TypeError(
                "WorkingMemoryProfile.use_manipulation_extractor must be a bool"
            )


_PROFILE_FIELDS: frozenset[str] = frozenset(
    f.name for f in fields(WorkingMemoryProfile)
)


def coerce_working_memory_profile(
    raw: WorkingMemoryProfile | Mapping[str, Any] | None,
) -> WorkingMemoryProfile | None:
    """Validate and coerce a robot working-memory profile at the boundary."""
    if raw is None:
        return None
    if isinstance(raw, WorkingMemoryProfile):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(
            "working_memory_profile must be a WorkingMemoryProfile, mapping, or None, "
            f"got {type(raw).__name__}"
        )
    unknown = set(raw) - _PROFILE_FIELDS
    if unknown:
        raise ValueError(f"Unknown working_memory_profile keys: {sorted(unknown)}")
    return WorkingMemoryProfile(**dict(raw))


@dataclass(frozen=True)
class WorkingMemoryConfig:
    """Resolved, validated configuration consumed by ``WorkingMemoryManager``."""

    mode: WorkingMemoryMode = "off"
    soft_cells: int = DEFAULT_SOFT_CELLS
    hard_cells: int = DEFAULT_HARD_CELLS
    keep_recent_cells: int = DEFAULT_KEEP_RECENT_CELLS
    soft_window_tokens: int = DEFAULT_SOFT_WINDOW_TOKENS
    hard_window_tokens: int = DEFAULT_HARD_WINDOW_TOKENS
    compaction_hint: str | None = None
    holding_detector: HoldingDetector | None = None
    epoch_summarizer: EpochSummarizer | None = None
    use_manipulation_extractor: bool = True

    @property
    def enabled(self) -> bool:
        """Whether working-memory compaction is active."""
        return self.mode != "off" and self.soft_cells > 0


def resolve_working_memory_mode(
    *,
    explicit_mode: str | None = None,
    default_mode: str = "off",
) -> WorkingMemoryMode:
    """Resolve and validate the working-memory compaction mode."""
    raw = default_mode if explicit_mode is None else explicit_mode
    mode = str(raw).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(
            f"Unknown working_memory_mode {mode!r}; expected one of {sorted(VALID_MODES)}"
        )
    return mode  # type: ignore[return-value]


def resolve_working_memory_config(
    *,
    mode: str | None = None,
    default_mode: str = "off",
    soft_cells: int | None = None,
    hard_cells: int | None = None,
    keep_recent_cells: int | None = None,
    soft_window_tokens: int | None = None,
    hard_window_tokens: int | None = None,
    profile: WorkingMemoryProfile | Mapping[str, Any] | None = None,
) -> WorkingMemoryConfig:
    """Resolve working-memory configuration once (explicit args > profile > defaults)."""
    resolved_profile = coerce_working_memory_profile(profile)
    resolved_mode = resolve_working_memory_mode(
        explicit_mode=mode,
        default_mode=default_mode,
    )

    profile_soft = (
        resolved_profile.soft_cells if resolved_profile is not None else None
    )
    profile_hard = (
        resolved_profile.hard_cells if resolved_profile is not None else None
    )
    profile_keep = (
        resolved_profile.keep_recent_cells if resolved_profile is not None else None
    )

    resolved_soft = (
        _parse_positive_int(soft_cells, name="working_memory_soft_cells")
        if soft_cells is not None
        else (profile_soft if profile_soft is not None else DEFAULT_SOFT_CELLS)
    )
    resolved_hard = (
        _parse_positive_int(hard_cells, name="working_memory_hard_cells")
        if hard_cells is not None
        else (profile_hard if profile_hard is not None else DEFAULT_HARD_CELLS)
    )
    if resolved_hard < resolved_soft:
        resolved_hard = resolved_soft

    resolved_keep = (
        _parse_non_negative_int(
            keep_recent_cells, name="working_memory_keep_recent_cells"
        )
        if keep_recent_cells is not None
        else (profile_keep if profile_keep is not None else DEFAULT_KEEP_RECENT_CELLS)
    )

    resolved_soft_tokens = (
        _parse_positive_int(
            soft_window_tokens, name="working_memory_soft_window_tokens"
        )
        if soft_window_tokens is not None
        else DEFAULT_SOFT_WINDOW_TOKENS
    )
    resolved_hard_tokens = (
        _parse_positive_int(
            hard_window_tokens, name="working_memory_hard_window_tokens"
        )
        if hard_window_tokens is not None
        else DEFAULT_HARD_WINDOW_TOKENS
    )
    if resolved_hard_tokens < resolved_soft_tokens:
        resolved_hard_tokens = resolved_soft_tokens

    raw_hint = (
        resolved_profile.compaction_hint if resolved_profile is not None else None
    )
    hint = raw_hint.strip() if raw_hint and raw_hint.strip() else None

    return WorkingMemoryConfig(
        mode=resolved_mode,
        soft_cells=resolved_soft,
        hard_cells=resolved_hard,
        keep_recent_cells=resolved_keep,
        soft_window_tokens=resolved_soft_tokens,
        hard_window_tokens=resolved_hard_tokens,
        compaction_hint=hint,
        holding_detector=(
            resolved_profile.holding_detector if resolved_profile is not None else None
        ),
        epoch_summarizer=(
            resolved_profile.epoch_summarizer if resolved_profile is not None else None
        ),
        use_manipulation_extractor=(
            resolved_profile.use_manipulation_extractor
            if resolved_profile is not None
            else True
        ),
    )
