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

"""Unit tests for shared Lento semantic-map view formatting."""

from __future__ import annotations

from types import SimpleNamespace as NS

from components.tools.lento.semantic_map import format_semantic_map_view


def test_format_semantic_map_view_statuses_and_error() -> None:
    assert format_semantic_map_view(None, "obs_1") is None
    for oid, err, exp in (
        (None, None, "unavailable"),
        ("obs_1", None, "current"),
        ("obs_0", "timeout", "historical"),
    ):
        fake = NS(view=lambda o=oid: {"observation_id": o, "objects": [], "timing": {}})
        view = format_semantic_map_view(fake, "obs_1", err)
        assert view and "timing" not in view and view["status"] == exp
        assert view.get("error") == err
