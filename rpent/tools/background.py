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

"""Single-action background job lifecycle for planner sessions."""

from __future__ import annotations

import contextvars
import threading
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

T = TypeVar("T")


class BackgroundJobStatus(str, Enum):
    """Lifecycle states for a background job."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        """Return whether the job has completed or was cancelled."""
        return self in {
            BackgroundJobStatus.SUCCEEDED,
            BackgroundJobStatus.FAILED,
            BackgroundJobStatus.CANCELLED,
        }


@dataclass(frozen=True)
class BackgroundJob:
    """Immutable view of a background job."""

    job_id: str
    status: BackgroundJobStatus
    result: Any = None
    error: BaseException | None = None


class BackgroundJobBusy(RuntimeError):
    """Raised when another background action has not finished."""


@dataclass
class _Job:
    snapshot: BackgroundJob
    call: Callable[[], Any] | None
    context: contextvars.Context | None


class BackgroundToolJobs:
    """Run one background action at a time and retain recent results.

    A single condition protects admission, queue order, cancellation, job state,
    and shutdown so cancellation cannot race an action's start transition.
    """

    def __init__(self, *, history_limit: int = 32) -> None:
        """Create a background worker.

        Args:
            history_limit: Maximum number of recent terminal jobs to retain.
        """
        if history_limit < 1:
            raise ValueError("history_limit must be at least 1")
        self._condition = threading.Condition()
        self._history_limit = history_limit
        self._jobs: dict[str, _Job] = {}
        self._queue: deque[str] = deque()
        self._pending_id: str | None = None
        self._closed = False
        self._worker = threading.Thread(
            target=self._run, name="rpent-background-tool", daemon=True
        )
        self._worker.start()

    @property
    def has_pending(self) -> bool:
        """Return whether an action is queued or running."""
        with self._condition:
            return self._pending_id is not None

    def submit(
        self, function: Callable[..., T], /, *args: Any, **kwargs: Any
    ) -> BackgroundJob:
        """Queue one call and return its initial state.

        Args:
            function: The tool execution callable.
            *args: Positional arguments passed to the callable.
            **kwargs: Keyword arguments passed to the callable.

        Raises:
            BackgroundJobBusy: If a queued or running job already exists.
            RuntimeError: If this executor has been closed.
        """
        with self._condition:
            if self._closed:
                raise RuntimeError("Background tool jobs are closed.")
            if self._pending_id is not None:
                raise BackgroundJobBusy("A background tool job is already pending.")
            job_id = uuid.uuid4().hex
            snapshot = BackgroundJob(job_id, BackgroundJobStatus.QUEUED)
            self._jobs[job_id] = _Job(
                snapshot=snapshot,
                call=lambda: function(*args, **kwargs),
                context=contextvars.copy_context(),
            )
            self._queue.append(job_id)
            self._pending_id = job_id
            self._condition.notify_all()
            return snapshot

    def get(self, job_id: str) -> BackgroundJob | None:
        """Return the latest state for a retained job."""
        with self._condition:
            job = self._jobs.get(job_id)
            return job.snapshot if job is not None else None

    def wait(self, job_id: str, timeout: float | None = None) -> BackgroundJob:
        """Wait for a job to become terminal, or return its current state.

        Args:
            job_id: Identifier returned by :meth:`submit`.
            timeout: Maximum wait in seconds; ``None`` waits without a limit.

        """
        with self._condition:
            job = self._jobs[job_id]
            self._condition.wait_for(lambda: job.snapshot.status.terminal, timeout)
            return job.snapshot

    def cancel(self, job_id: str) -> bool:
        """Cancel a queued job; running jobs cannot be cancelled here."""
        with self._condition:
            job = self._jobs.get(job_id)
            if job is None or job.snapshot.status is not BackgroundJobStatus.QUEUED:
                return False
            self._queue.remove(job_id)
            job.snapshot = BackgroundJob(job_id, BackgroundJobStatus.CANCELLED)
            job.call = None
            job.context = None
            self._pending_id = None
            self._prune_history()
            self._condition.notify_all()
            return True

    def close(self, *, wait: bool = True) -> None:
        """Reject submissions, cancel queued work, and optionally join the worker.

        An action that has started is allowed to reach its normal completion
        boundary; its owner is responsible for cancelling the underlying toolkit.
        """
        with self._condition:
            self._closed = True
            if self._queue:
                job_id = self._queue.popleft()
                job = self._jobs[job_id]
                job.snapshot = BackgroundJob(job_id, BackgroundJobStatus.CANCELLED)
                job.call = None
                job.context = None
                self._pending_id = None
            self._condition.notify_all()
        if wait:
            self._worker.join()

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or bool(self._queue))
                if self._closed and not self._queue:
                    return
                job_id = self._queue.popleft()
                job = self._jobs[job_id]
                job.snapshot = BackgroundJob(job_id, BackgroundJobStatus.RUNNING)
                call, context = job.call, job.context
                self._condition.notify_all()
            try:
                result = context.run(call)
            except BaseException as error:
                snapshot = BackgroundJob(
                    job_id, BackgroundJobStatus.FAILED, error=error
                )
            else:
                snapshot = BackgroundJob(
                    job_id, BackgroundJobStatus.SUCCEEDED, result=result
                )
            with self._condition:
                job.snapshot = snapshot
                job.call = None
                job.context = None
                self._pending_id = None
                self._prune_history()
                self._condition.notify_all()
            del call, context

    def _prune_history(self) -> None:
        terminal = [
            job_id
            for job_id, job in self._jobs.items()
            if job.snapshot.status.terminal and job_id != self._pending_id
        ]
        while len(terminal) > self._history_limit:
            del self._jobs[terminal.pop(0)]
