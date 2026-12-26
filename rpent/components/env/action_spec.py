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

"""Environment-owned structured specifications for flat native action vectors.

Action specifications carry only physical layout metadata (per-coordinate
bounds, optional controller name, and ordered coordinate segments) in plain
JSON-serializable dictionaries. The payload is shared between RPent RPC
(``env.get_action_spec``) and RLinf ``Env.spec()["action_specs"]``, while
agent-side tool builders render model-facing descriptions independently.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _plain_json(value: Any, *, field_name: str) -> Any:
    """Normalize NumPy containers/scalars to finite JSON-serializable values."""
    if isinstance(value, np.ndarray):
        return _plain_json(value.tolist(), field_name=field_name)
    if isinstance(value, np.generic):
        return _plain_json(value.item(), field_name=field_name)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"action segment field {field_name!r} must be finite, got {value!r}"
            )
        return value
    if isinstance(value, (list, tuple)):
        return [_plain_json(item, field_name=field_name) for item in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, np.str_):
                key = key.item()
            if not isinstance(key, str):
                raise TypeError(
                    f"action segment mapping keys in {field_name!r} must be str, "
                    f"got {type(key).__name__}"
                )
            out[key] = _plain_json(item, field_name=f"{field_name}.{key}")
        return out
    raise TypeError(
        f"action segment field {field_name!r} must be JSON-serializable, "
        f"got {type(value).__name__}"
    )


def _validate_segments(
    segments: Sequence[Mapping[str, Any]], dim: int
) -> list[dict[str, Any]]:
    """Validate unique, non-overlapping segments that partition ``[0, dim)``."""
    if (
        isinstance(segments, (str, bytes))
        or not isinstance(segments, Sequence)
        or not segments
    ):
        raise ValueError("action segments must be a non-empty sequence of mappings")

    normalized: list[dict[str, Any]] = []
    occupied: set[int] = set()
    seen_names: set[str] = set()
    for idx, raw in enumerate(segments):
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"action segment[{idx}] must be a mapping, got {type(raw).__name__}"
            )
        raw_name = raw.get("name")
        raw_kind = raw.get("kind")
        if isinstance(raw_name, np.str_):
            raw_name = raw_name.item()
        if isinstance(raw_kind, np.str_):
            raw_kind = raw_kind.item()
        start = raw.get("start")
        end = raw.get("end")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"action segment[{idx}].name must be a non-empty string")
        if not isinstance(raw_kind, str) or not raw_kind.strip():
            raise ValueError(f"action segment[{idx}].kind must be a non-empty string")
        name = raw_name.strip()
        kind = raw_kind.strip()
        if name in seen_names:
            raise ValueError(f"duplicate action segment name: {name!r}")
        seen_names.add(name)

        if (
            isinstance(start, (bool, np.bool_))
            or not isinstance(start, (int, np.integer))
            or isinstance(end, (bool, np.bool_))
            or not isinstance(end, (int, np.integer))
        ):
            raise ValueError(
                f"action segment {name!r} start/end must be integers, "
                f"got start={start!r}, end={end!r}"
            )
        start_i, end_i = int(start), int(end)
        if not (0 <= start_i < end_i <= dim):
            raise ValueError(
                f"action segment {name!r} slice [{start_i}:{end_i}] must lie within "
                f"[0:{dim}] with start < end"
            )
        indices = set(range(start_i, end_i))
        overlap = occupied & indices
        if overlap:
            raise ValueError(
                f"action segment {name!r} overlaps earlier segments at indices "
                f"{sorted(overlap)}"
            )
        occupied.update(indices)

        entry: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "start": start_i,
            "end": end_i,
        }
        for key, value in raw.items():
            if isinstance(key, np.str_):
                key = key.item()
            if key in {"name", "kind", "start", "end"}:
                continue
            if not isinstance(key, str) or not key:
                raise ValueError(
                    f"action segment {name!r} field keys must be non-empty strings"
                )
            entry[key] = _plain_json(value, field_name=f"{name}.{key}")
        if "axes" in entry and entry["axes"] is not None:
            axes = entry["axes"]
            if (
                not isinstance(axes, list)
                or len(axes) != end_i - start_i
                or not all(isinstance(axis, str) and axis.strip() for axis in axes)
            ):
                raise ValueError(
                    f"action segment {name!r} axes must list {end_i - start_i} "
                    f"non-empty strings, got {axes!r}"
                )
            entry["axes"] = [axis.strip() for axis in axes]
        normalized.append(entry)

    missing = sorted(set(range(dim)) - occupied)
    if missing:
        raise ValueError(
            f"action segments must cover all {dim} coordinates; missing indices {missing}"
        )
    normalized.sort(key=lambda seg: seg["start"])
    return normalized


def _normalize_bounds(
    low: Any, high: Any
) -> tuple[list[float | None], list[float | None]]:
    """Validate and serialize 1-D lower/upper bounds, mapping infinities to ``None``."""
    if isinstance(low, (str, bytes)) or isinstance(high, (str, bytes)):
        raise ValueError("action bounds must be nonempty vectors of equal shape")
    if (
        isinstance(low, Sequence) and any(isinstance(x, (bool, np.bool_)) for x in low)
    ) or (
        isinstance(high, Sequence)
        and any(isinstance(x, (bool, np.bool_)) for x in high)
    ):
        raise ValueError("action bounds must be numeric, not boolean")
    low_seq = (
        [-np.inf if x is None else x for x in low]
        if isinstance(low, (list, tuple))
        else low
    )
    high_seq = (
        [np.inf if x is None else x for x in high]
        if isinstance(high, (list, tuple))
        else high
    )
    try:
        low_raw = np.asarray(low_seq)
        high_raw = np.asarray(high_seq)
    except ValueError as exc:
        raise ValueError(
            "action bounds must be nonempty vectors of equal shape"
        ) from exc
    if low_raw.dtype == bool or high_raw.dtype == bool:
        raise ValueError("action bounds must be numeric, not boolean")
    try:
        low_arr = np.asarray(low_raw, dtype=float)
        high_arr = np.asarray(high_raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid environment action bounds") from exc
    if low_arr.ndim != 1 or not low_arr.size or high_arr.shape != low_arr.shape:
        raise ValueError("action bounds must be nonempty vectors of equal shape")
    if (
        np.isnan(low_arr).any()
        or np.isnan(high_arr).any()
        or (low_arr > high_arr).any()
    ):
        raise ValueError("invalid environment action bounds")
    return (
        [float(x) if np.isfinite(x) else None for x in low_arr],
        [float(x) if np.isfinite(x) else None for x in high_arr],
    )


def box_action_spec(
    low: Any,
    high: Any,
    *,
    controller: str | None = None,
    segments: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Serialize native per-coordinate bounds and optional physical layout metadata.

    Non-finite bounds serialize as ``None`` (JSON ``null``). When provided,
    ``segments`` must partition ``[0, len(low))`` into unique, non-overlapping
    structured descriptors ordered by start index without model-facing prose.
    """
    low_list, high_list = _normalize_bounds(low, high)
    spec: dict[str, Any] = {"low": low_list, "high": high_list}
    if controller is not None:
        if isinstance(controller, np.str_):
            controller = controller.item()
        if not isinstance(controller, str) or not controller.strip():
            raise ValueError("action controller must be a non-empty string")
        spec["controller"] = controller.strip()
    if segments is not None:
        spec["segments"] = _validate_segments(segments, len(low_list))
    return spec


def validate_action_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a serialized action spec received across a boundary."""
    if not isinstance(spec, Mapping):
        raise TypeError(f"action spec must be a mapping, got {type(spec).__name__}")
    if "low" not in spec or "high" not in spec:
        raise ValueError("action spec must define 'low' and 'high' bounds")
    return box_action_spec(
        spec["low"],
        spec["high"],
        controller=spec.get("controller"),
        segments=spec.get("segments"),
    )


def validate_action(values: Any, spec: Mapping[str, Any]) -> np.ndarray:
    """Validate one native action against the active environment's bounds."""
    action = np.asarray(values, dtype=float)
    low = np.asarray([x if x is not None else -np.inf for x in spec["low"]])
    high = np.asarray([x if x is not None else np.inf for x in spec["high"]])
    if action.shape != low.shape or not np.isfinite(action).all():
        raise ValueError(f"values must contain {len(low)} finite numbers")
    if (action < low).any() or (action > high).any():
        raise ValueError("action values are outside the environment's bounds")
    return action
