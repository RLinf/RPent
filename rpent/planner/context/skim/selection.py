# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Score-mass selection and changes in normalized action/state values."""

from __future__ import annotations

from collections.abc import Mapping
from math import acos, isfinite, pi, sqrt
from typing import Any

from .features import Features


def select_by_score_mass(scores: dict[str, float], rho: float) -> set[str]:
    """Select descending score mass; insertion order breaks ties by recency."""
    if not 0 < rho <= 1:
        raise ValueError("rho must be in (0, 1]")
    if any(not isfinite(score) or score < 0 for score in scores.values()):
        raise ValueError("Skim scores must be finite and nonnegative")
    total = sum(scores.values())
    if total <= 0 or rho == 1:
        return set(scores)
    rank = {key: index for index, key in enumerate(scores)}
    selected, retained = set(), 0.0
    for key in sorted(scores, key=lambda key: (-scores[key], -rank[key])):
        selected.add(key)
        retained += scores[key]
        if retained >= rho * total:
            break
    return selected


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten numerical vectors and nested mappings into field paths."""
    if isinstance(value, dict):
        entries = value.items()
    elif isinstance(value, (list, tuple)):
        entries = enumerate(value)
    else:
        return {prefix: value}
    return {
        key: leaf
        for name, part in entries
        for key, leaf in flatten(
            part, f"{prefix}.{name}" if prefix else str(name)
        ).items()
    }


def difference(
    current: dict[str, Any],
    previous: dict[str, Any],
    ranges: Mapping[str, tuple[float, float]],
    features: Features | None = None,
) -> float | None:
    """Average known changes; numerical values require explicit physical scales."""
    changes = []
    for key in current.keys() & previous.keys():
        a, b = current[key], previous[key]
        if isinstance(a, bool) and isinstance(b, bool):
            changes.append(float(a != b))
        elif type(a) in (int, float) and type(b) in (int, float):
            if key in ranges and isfinite(a) and isfinite(b):
                low, high = ranges[key]
                span = high - low
                if not isfinite(span) or span <= 0:
                    raise ValueError(
                        f"Expected a positive finite range for {key}, got {(low, high)}"
                    )
                changes.append(min(1.0, abs(a - b) / span))
        elif isinstance(a, str) and isinstance(b, str):
            if features is not None and key.rsplit(".", 1)[-1] in {
                "prompt",
                "instruction",
            }:
                changes.append(1 - features.similarity(a, b))
            else:
                changes.append(float(a != b))
    return sum(changes) / len(changes) if changes else None


def orientation_difference(
    current: dict[str, Any], previous: dict[str, Any], *, fields: tuple[str, ...]
) -> float | None:
    """Measure quaternion rotation independently of sign and scalar normalization."""
    changes = []
    for key in current.keys() & previous.keys():
        if key not in fields:
            continue
        a, b = current[key], previous[key]
        if not (
            isinstance(a, (list, tuple))
            and isinstance(b, (list, tuple))
            and len(a) == len(b) == 4
            and all(type(v) in (int, float) and isfinite(v) for v in (*a, *b))
        ):
            continue
        na, nb = sqrt(sum(v * v for v in a)), sqrt(sum(v * v for v in b))
        if not all(isfinite(norm) and norm > 1e-12 for norm in (na, nb)):
            continue
        dot = abs(sum((x / na) * (y / nb) for x, y in zip(a, b)))
        changes.append(2 * acos(min(1.0, dot)) / pi)
    return sum(changes) / len(changes) if changes else None


def physical_change(
    current: dict[str, Any],
    previous: dict[str, Any],
    ranges: Mapping[str, tuple[float, float]],
    features: Features | None = None,
    *,
    quaternion_fields: tuple[str, ...] = (),
) -> float | None:
    """Combine scalar changes with quaternion angular distance."""

    def scalars(value: dict[str, Any]) -> dict[str, Any]:
        leaves = flatten(
            {key: item for key, item in value.items() if key not in quaternion_fields}
        )
        if features is None:
            return {
                key: item for key, item in leaves.items() if not isinstance(item, str)
            }
        return leaves

    parts = [
        part
        for part in (
            difference(scalars(current), scalars(previous), ranges, features),
            orientation_difference(current, previous, fields=quaternion_fields),
        )
        if part is not None
    ]
    return sum(parts) / len(parts) if parts else None
