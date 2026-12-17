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

import math
from typing import Any

CANVAS_SIZE = (1024, 725)
PAPER_RGB = (251, 250, 243)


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


def validate_score_response(payload: Any) -> dict[str, Any]:
    """Validate finite scoring data without coercing booleans or strings."""
    if not isinstance(payload, dict):
        raise RoboPaintError(
            "scorer_protocol", "Reward response must be an object", retryable=False
        )
    raw_reward = payload.get("reward")
    if (
        isinstance(raw_reward, bool)
        or not isinstance(raw_reward, (float, int))
        or not 0.0 <= raw_reward <= 1.0
    ):
        raise RoboPaintError(
            "scorer_protocol",
            f"Reward must be a finite number in [0, 1], got {raw_reward!r}",
            retryable=False,
        )
    components = payload.get("reward_components")
    if not isinstance(components, dict) or any(
        not isinstance(name, str)
        or isinstance(value, bool)
        or not isinstance(value, (float, int))
        or (isinstance(value, float) and not math.isfinite(value))
        for name, value in components.items()
    ):
        raise RoboPaintError(
            "scorer_protocol",
            "Reward components must map names to finite numbers",
            retryable=False,
        )
    result = {"reward": float(raw_reward), "reward_components": components}
    if "scorer_version" in payload:
        version = payload["scorer_version"]
        if not isinstance(version, str) or not version:
            raise RoboPaintError(
                "scorer_protocol",
                "Scorer version must be a nonempty string",
                retryable=False,
            )
        result["scorer_version"] = version
    return result
