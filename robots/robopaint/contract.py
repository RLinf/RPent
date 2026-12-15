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


"""Canvas dimensions and scoring failures shared with the standalone scorer."""

from typing import Any

CANVAS_SIZE = (1024, 725)
PAPER_RGB = (251, 250, 243)
MAX_STEPS_PER_ATTEMPT = 96
SUCCESS_THRESHOLD = 0.5


class RoboPaintError(RuntimeError):
    """A failed painting episode with explicit episode retry eligibility."""

    def __init__(self, kind: str, message: str, *, retryable: bool):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable

    def as_dict(self) -> dict[str, Any]:
        """Return the structured error transported by the simulation worker."""
        return {
            "kind": self.kind,
            "message": str(self),
            "retryable": self.retryable,
        }
