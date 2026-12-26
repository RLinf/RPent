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

"""Helpers for converting values into pickle-safe wire formats."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any


def to_jsonable_tree(value: Any) -> Any:
    """Explicitly convert numpy/Path values into strict JSON native types.

    This is a caller-side boundary conversion for artifact payloads; unknown
    values pass through unchanged so the strict JSON codec still rejects them.
    """
    import numpy as np

    def _convert(obj: Any, ancestors: set[int]) -> Any:
        obj_type = type(obj)
        if (
            obj is None
            or obj_type is bool
            or obj_type is int
            or obj_type is float
            or obj_type is str
        ):
            return obj
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            raw = obj.tolist()
            return _convert(raw, ancestors) if obj.dtype.hasobject else raw
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, str):
            return str.__str__(obj)
        if isinstance(obj, int):
            return int.__int__(obj)
        if isinstance(obj, float):
            return float.__float__(obj)
        if isinstance(obj, dict):
            ident = id(obj)
            if ident in ancestors:
                raise ValueError("value contains a circular reference")
            ancestors.add(ident)
            try:
                result: dict[str, Any] = {}
                for key, item in obj.items():
                    if not isinstance(key, str):
                        raise TypeError(
                            f"JSON object keys must be str, got {type(key).__name__}"
                        )
                    norm_key = key if type(key) is str else str.__str__(key)
                    result[norm_key] = _convert(item, ancestors)
                return result
            finally:
                ancestors.remove(ident)
        if isinstance(obj, (list, tuple)):
            ident = id(obj)
            if ident in ancestors:
                raise ValueError("value contains a circular reference")
            ancestors.add(ident)
            try:
                return [_convert(item, ancestors) for item in obj]
            finally:
                ancestors.remove(ident)
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            ident = id(obj)
            if ident in ancestors:
                raise ValueError("value contains a circular reference")
            ancestors.add(ident)
            try:
                return {
                    f.name: _convert(getattr(obj, f.name), ancestors)
                    for f in dataclasses.fields(obj)
                }
            finally:
                ancestors.remove(ident)
        return obj

    return _convert(value, set())


def to_numpy_tree(value: Any) -> Any:
    """Recursively convert tensors and nested values into pickle-safe data."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return value.detach().cpu().numpy()
    if dataclasses.is_dataclass(value):
        return to_numpy_tree(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {key: to_numpy_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_numpy_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_numpy_tree(item) for item in value)
    return value
