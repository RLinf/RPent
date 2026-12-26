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

"""Tests for serialization tree helpers."""

from __future__ import annotations

import dataclasses
import enum
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rpent.utils.serialization import to_jsonable_tree, to_numpy_tree


class _FakeTensor:
    """Duck-typed tensor stand-in (torch is not a unit-test dependency)."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


@dataclasses.dataclass
class _FakeObservation:
    state: np.ndarray
    reward: np.float32


def test_tensor_like_values_become_numpy_arrays() -> None:
    array = np.arange(3, dtype=np.float32)
    # CPU tensors convert zero-copy: the array shares memory with the source.
    assert to_numpy_tree(_FakeTensor(array)) is array


def test_numpy_arrays_pass_through_unchanged() -> None:
    array = np.arange(3)
    assert to_numpy_tree(array) is array


def test_numpy_scalars_pass_through_unchanged() -> None:
    # np.generic values are pickle-safe as-is and the RPC transports
    # round-trip them with dtype fidelity, so they need no unwrapping.
    for value in (np.float32(1.5), np.bool_(True), np.int64(7)):
        assert to_numpy_tree(value) is value


def test_nested_containers_recurse() -> None:
    value: Any = {
        "states": [_FakeTensor(np.zeros(2))],
        "info": (np.float32(0.25), {"done": np.bool_(False)}),
    }
    result = to_numpy_tree(value)
    assert result["states"][0].tolist() == [0.0, 0.0]
    assert result["info"][0] == np.float32(0.25)
    assert isinstance(result["info"][0], np.float32)
    assert result["info"][1] == {"done": np.bool_(False)}
    assert isinstance(result["info"][1]["done"], np.bool_)


def test_dataclasses_recurse() -> None:
    result = to_numpy_tree(_FakeObservation(np.ones(2), np.float32(3.5)))
    assert isinstance(result, dict)
    assert result["state"].tolist() == [1.0, 1.0]
    assert result["reward"] == np.float32(3.5)
    assert isinstance(result["reward"], np.float32)


def test_plain_values_pass_through() -> None:
    assert to_numpy_tree(None) is None
    assert to_numpy_tree("x") == "x"
    assert to_numpy_tree(3) == 3


class _Color(enum.Enum):
    RED = "red"


class _Number(enum.IntEnum):
    TWO = 2


class _Label(str, enum.Enum):
    HELLO = "hello"


class _Weight(float, enum.Enum):
    HALF = 0.5


class _StrSubclass(str):
    pass


class _IntSubclass(int):
    pass


class _FloatSubclass(float):
    pass


@dataclasses.dataclass
class _JsonRecord:
    count: np.int64
    label: str
    path: Path


@dataclasses.dataclass
class _Node:
    child: Any = None


def test_jsonable_tree_normalizes_numpy_paths_containers_and_dataclasses() -> None:
    assert to_jsonable_tree(None) is None
    assert to_jsonable_tree(True) is True
    assert type(to_jsonable_tree(True)) is bool
    assert to_jsonable_tree(3) == 3 and type(to_jsonable_tree(3)) is int
    assert to_jsonable_tree(1.5) == 1.5 and type(to_jsonable_tree(1.5)) is float
    assert to_jsonable_tree("text") == "text"
    assert to_jsonable_tree(np.int64(7)) == 7
    assert type(to_jsonable_tree(np.int64(7))) is int
    assert to_jsonable_tree(np.bool_(True)) is True
    assert type(to_jsonable_tree(np.bool_(True))) is bool
    assert to_jsonable_tree(np.float32(1.5)) == 1.5
    assert type(to_jsonable_tree(np.float32(1.5))) is float
    assert to_jsonable_tree(Path("a/b")) == "a/b"
    assert to_jsonable_tree(np.arange(3)) == [0, 1, 2]
    object_array = np.array([Path("a"), np.int64(2)], dtype=object)
    assert to_jsonable_tree(object_array) == ["a", 2]
    assert to_jsonable_tree({"pair": (1, np.int64(2))}) == {"pair": [1, 2]}
    record = _JsonRecord(np.int64(4), "x", Path("file.json"))
    assert to_jsonable_tree(record) == {
        "count": 4,
        "label": "x",
        "path": "file.json",
    }


def test_jsonable_tree_normalizes_enum_and_scalar_subclasses() -> None:
    assert to_jsonable_tree(_Color.RED) is _Color.RED
    assert to_jsonable_tree(_Number.TWO) == 2
    assert type(to_jsonable_tree(_Number.TWO)) is int
    assert to_jsonable_tree(_Label.HELLO) == "hello"
    assert type(to_jsonable_tree(_Label.HELLO)) is str
    assert to_jsonable_tree(_Weight.HALF) == 0.5
    assert type(to_jsonable_tree(_Weight.HALF)) is float
    assert to_jsonable_tree(_StrSubclass("s")) == "s"
    assert type(to_jsonable_tree(_StrSubclass("s"))) is str
    assert to_jsonable_tree(_IntSubclass(5)) == 5
    assert type(to_jsonable_tree(_IntSubclass(5))) is int
    assert to_jsonable_tree(_FloatSubclass(0.25)) == 0.25
    assert type(to_jsonable_tree(_FloatSubclass(0.25))) is float
    normalized_key = to_jsonable_tree({_StrSubclass("key"): 1})
    assert normalized_key == {"key": 1}
    assert type(next(iter(normalized_key))) is str


def test_jsonable_tree_allows_shared_dag_and_rejects_cycles() -> None:
    shared = {"values": [1, np.int64(2)]}
    assert to_jsonable_tree([shared, shared]) == [
        {"values": [1, 2]},
        {"values": [1, 2]},
    ]
    cycle_dict: dict[str, Any] = {}
    cycle_dict["self"] = cycle_dict
    with pytest.raises(ValueError, match="circular"):
        to_jsonable_tree(cycle_dict)
    cycle_list: list[Any] = []
    cycle_list.append(cycle_list)
    with pytest.raises(ValueError, match="circular"):
        to_jsonable_tree(cycle_list)
    node = _Node()
    node.child = node
    with pytest.raises(ValueError, match="circular"):
        to_jsonable_tree(node)


def test_jsonable_tree_rejects_non_string_keys_and_passes_unknown_through() -> None:
    with pytest.raises(TypeError, match="JSON object keys must be str"):
        to_jsonable_tree({1: "value"})
    unknown = object()
    assert to_jsonable_tree({"unknown": unknown})["unknown"] is unknown
    lone_surrogate = "\ud800"
    assert to_jsonable_tree(lone_surrogate) == lone_surrogate
