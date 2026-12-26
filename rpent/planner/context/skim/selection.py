# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Score-mass selection and changes in normalized action/state values."""

from __future__ import annotations

from collections.abc import Mapping
from math import acos, hypot, isfinite, pi
from numbers import Integral, Real
from typing import Any

from .features import Features


def select_by_score_mass(scores: dict[str, float], rho: float) -> set[str]:
    """Select by descending score mass, preferring recent entries on ties.

    Keep all entries when their total score is zero.
    """
    if not _real(rho) or not 0 < rho <= 1:
        raise ValueError(f"rho must be a finite real number in (0, 1], got {rho!r}")
    rho = float(rho)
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


def flatten(
    value: Any, prefix: str = "", *, preserve: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Flatten mappings and sequences, keeping named vectors intact."""
    leaves = {}

    def visit(item, path):
        if isinstance(item, Mapping):
            entries = item.items()
        elif isinstance(item, (list, tuple)) and path not in preserve:
            entries = enumerate(item)
        else:
            if path in leaves:
                raise ValueError(f"Ambiguous field path: {path}")
            leaves[path] = item
            return
        for name, child in entries:
            visit(child, f"{path}.{name}" if path else str(name))

    visit(value, prefix)
    return leaves


def _real(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _subtract(a, b):
    # Subtract integers exactly without NumPy wraparound or float rounding.
    if isinstance(a, Integral) and isinstance(b, Integral):
        return int(a) - int(b)
    return float(a) - float(b)


def difference(
    current: Mapping[str, Any],
    previous: Mapping[str, Any],
    ranges: Mapping[str, tuple[float, float]],
    features: Features | None = None,
) -> float | None:
    """Average known changes; numerical values require explicit physical scales."""
    changes = []
    for key in current.keys() & previous.keys():
        a, b = current[key], previous[key]
        if isinstance(a, bool) and isinstance(b, bool):
            changes.append(float(a != b))
        elif _real(a) and _real(b):
            if key in ranges:
                low, high = ranges[key]
                span = _subtract(high, low)
                if not isfinite(span) or span <= 0:
                    raise ValueError(
                        f"Expected a positive finite range for {key}, got {(low, high)}"
                    )
                changes.append(min(1.0, abs(_subtract(a, b)) / span))
        elif isinstance(a, str) and isinstance(b, str):
            if a == b:
                changes.append(0.0)
            elif features is not None and key in {"prompt", "instruction"}:
                changes.append(1 - features.similarity(a, b))
            else:
                changes.append(1.0)
    return sum(changes) / len(changes) if changes else None


def orientation_difference(
    current: Mapping[str, Any], previous: Mapping[str, Any], *, fields: tuple[str, ...]
) -> float | None:
    """Measure quaternion rotation independently of sign and scalar normalization."""
    return _rotation(
        flatten(current, preserve=fields), flatten(previous, preserve=fields), fields
    )


def _rotation(current, previous, fields):
    changes = []
    for key in dict.fromkeys(fields):
        a, b = current.get(key), previous.get(key)
        if not (
            isinstance(a, (list, tuple))
            and isinstance(b, (list, tuple))
            and len(a) == len(b) == 4
            and all(_real(v) for v in (*a, *b))
        ):
            continue
        na, nb = hypot(*a), hypot(*b)
        if not all(isfinite(norm) and norm > 1e-12 for norm in (na, nb)):
            continue
        dot = abs(sum((float(x) / na) * (float(y) / nb) for x, y in zip(a, b)))
        # Roundoff near unity must not turn a stationary history into nonzero scores.
        changes.append(0.0 if dot >= 1.0 - 1e-15 else 2 * acos(dot) / pi)
    return sum(changes) / len(changes) if changes else None


def physical_change(
    current: Mapping[str, Any],
    previous: Mapping[str, Any],
    ranges: Mapping[str, tuple[float, float]],
    features: Features | None = None,
    *,
    quaternion_fields: tuple[str, ...] = (),
    include_strings: bool = False,
) -> float | None:
    """Compare scaled state and rotation at dotted paths, including sequence indices.

    State descriptions are ignored by default. For commands, set
    ``include_strings=True`` to compare discrete labels and use the optional
    encoder only for top-level prompt and instruction fields.
    """
    a = flatten(current, preserve=quaternion_fields)
    b = flatten(previous, preserve=quaternion_fields)

    def scalars(leaves):
        return {
            key: item
            for key, item in leaves.items()
            if key not in quaternion_fields
            and (include_strings or not isinstance(item, str))
        }

    parts = [
        part
        for part in (
            difference(scalars(a), scalars(b), ranges, features),
            _rotation(a, b, quaternion_fields),
        )
        if part is not None
    ]
    return sum(parts) / len(parts) if parts else None
