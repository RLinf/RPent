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

"""Robot bindings for replaying the native move_to tool."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from rpent.evaluation import EvalRuntime
    from rpent.tools import Tool


@dataclass(frozen=True)
class MoveToReplay:
    """Bind the native tool after prefix replay and locate its EEF in world metres."""

    bind: Callable[[EvalRuntime], Tool]
    read_xyz: Callable[[Any, str | None], ArrayLike]
    #: Path in recorded observation data. The first three values are xyz.
    #: Dual-arm robots substitute the requested arm for ``{arm}``.
    observation_xyz_path: tuple[str, ...]
