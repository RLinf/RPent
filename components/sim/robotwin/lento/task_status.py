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

"""Read RoboTwin's native verdict without advancing the simulator."""

from typing import Any


def read_native_task_status(task: Any, episode_id: str) -> dict[str, Any]:
    """Reject verdicts if evaluation changed physics or native control state."""

    def physical() -> tuple[bytes, int, bool]:
        return (
            bytes(task.scene.physx_system.pack()),
            int(task.take_action_cnt),
            bool(task.eval_success),
        )

    before = physical()
    success = bool(task.check_success())
    if before != physical():
        raise RuntimeError("native task checker changed physical/control state")
    return {
        "episode_id": episode_id,
        "task_success": success,
        "physics_unchanged": True,
        "native_action_count": before[1],
    }
