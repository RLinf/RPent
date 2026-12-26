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

"""Shared perception tools for calibrated RGB-D frames, projection, segmentation, and storage."""

from rpent.tools.perception.back_project import back_project, measure_selection
from rpent.tools.perception.frame import (
    GeometryObservation,
    ImageSelection,
    MultiViewObservationProvider,
    ObservationProvider,
    recorded_observation,
)
from rpent.tools.perception.segment import (
    BatchSegmenter,
    Segmenter,
    SegmentResult,
    SegmentTool,
)
from rpent.tools.perception.store import InMemoryObservationStore, StoredMask

__all__ = [
    "BatchSegmenter",
    "GeometryObservation",
    "ImageSelection",
    "InMemoryObservationStore",
    "MultiViewObservationProvider",
    "ObservationProvider",
    "SegmentResult",
    "SegmentTool",
    "Segmenter",
    "StoredMask",
    "back_project",
    "measure_selection",
    "recorded_observation",
]
