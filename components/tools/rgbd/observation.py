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

"""Compatibility re-exports for :mod:`rpent.tools.perception.frame`."""

from rpent.tools.perception.frame import (
    GeometryObservation,
    ImageSelection,
    Index,
    MultiViewObservationProvider,
    ObservationProvider,
    Size,
    _check_raster,
    _MultiResolutionProvider,
    recorded_observation,
)

__all__ = [
    "GeometryObservation",
    "ImageSelection",
    "Index",
    "MultiViewObservationProvider",
    "ObservationProvider",
    "Size",
    "_MultiResolutionProvider",
    "_check_raster",
    "recorded_observation",
]
