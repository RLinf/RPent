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

"""Sequential TaskRun coordination for one long-lived Dashboard Session."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rpent.dashboard.state import ClaimedTask, DashboardState
from rpent.robots.runtime import RobotRuntime
from rpent.utils.logging import get_logger

logger = get_logger("dashboard_session")


class DashboardTaskCancelled(Exception):
    """The planner cancelled the claimed task."""


class DashboardSessionController:
    """Own shared services and run one claimed TaskRun at a time."""

    def __init__(
        self,
        *,
        state: DashboardState,
        start_shared: Callable[[], RobotRuntime],
        run_task: Callable[
            [ClaimedTask, dict[str, Any]],
            BaseException | str | None,
        ],
    ) -> None:
        self._state = state
        self._start_shared = start_shared
        self._run_task = run_task

    def run(self) -> None:
        """Start shared services, then consume last-write-wins task commands."""
        try:
            shared_runtime = self._start_shared()
        except Exception as exc:
            self._state.fail_session(exc)
            return

        try:
            with shared_runtime:
                self._state.shared_services_ready()
                while True:
                    claimed = self._state.wait_for_task()
                    if claimed is None:
                        break
                    try:
                        error = self._run_task(claimed, shared_runtime.resources)
                    except DashboardTaskCancelled:
                        self._state.complete_task(state="cancelled")
                        continue
                    except Exception as exc:
                        error = exc

                    if error:
                        state = "failed"
                    elif (
                        self._state.task_finalization_cancelled
                        or self._state.task_replacement_requested
                    ):
                        state = "cancelled"
                    else:
                        state = "succeeded"
                    self._state.complete_task(state=state, error=error)
        finally:
            if shared_runtime.cleanup_errors:
                logger.warning(
                    "shared runtime cleanup failed: %s",
                    "; ".join(str(err.error) for err in shared_runtime.cleanup_errors),
                )
