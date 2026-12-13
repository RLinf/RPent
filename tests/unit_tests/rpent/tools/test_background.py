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

"""Tests for planner background tool job lifecycle."""

import contextvars
import gc
import threading
import weakref

import pytest

from rpent.tools.background import (
    BackgroundJobBusy,
    BackgroundJobStatus,
    BackgroundToolJobs,
)


def test_submit_returns_before_execution_and_propagates_context() -> None:
    jobs = BackgroundToolJobs()
    value = contextvars.ContextVar("job-value", default="missing")
    started = threading.Event()
    release = threading.Event()
    value.set("captured")

    def action() -> str:
        started.set()
        assert release.wait(2)
        return value.get()

    try:
        submitted = jobs.submit(action)
        assert submitted.status is BackgroundJobStatus.QUEUED
        assert started.wait(2)
        assert jobs.has_pending
        with pytest.raises(BackgroundJobBusy):
            jobs.submit(lambda: None)
        assert (
            jobs.wait(submitted.job_id, timeout=0).status is BackgroundJobStatus.RUNNING
        )
        value.set("changed")
        release.set()
        result = jobs.wait(submitted.job_id, timeout=2)
        assert result.status is BackgroundJobStatus.SUCCEEDED
        assert result.result == "captured"
        assert not jobs.has_pending
    finally:
        release.set()
        jobs.close()


def test_failure_is_retained_and_running_job_cannot_be_cancelled() -> None:
    jobs = BackgroundToolJobs()
    started = threading.Event()
    release = threading.Event()
    failure = ValueError("tool failed")

    def action() -> None:
        started.set()
        assert release.wait(2)
        raise failure

    try:
        submitted = jobs.submit(action)
        assert started.wait(2)
        assert not jobs.cancel(submitted.job_id)
        release.set()
        result = jobs.wait(submitted.job_id, timeout=2)
        assert result.status is BackgroundJobStatus.FAILED
        assert result.error is failure
    finally:
        release.set()
        jobs.close()


def test_cancel_queued_job_and_close_rejects_new_work() -> None:
    jobs = BackgroundToolJobs()
    # Keep the worker from claiming the job until cancellation wins.
    with jobs._condition:
        submitted = jobs.submit(lambda: pytest.fail("cancelled job executed"))
        assert jobs.cancel(submitted.job_id)
    assert (
        jobs.wait(submitted.job_id, timeout=2).status is BackgroundJobStatus.CANCELLED
    )
    jobs.close()
    with pytest.raises(RuntimeError, match="closed"):
        jobs.submit(lambda: None)


def test_close_can_be_called_before_and_after_active_work_finishes() -> None:
    jobs = BackgroundToolJobs()
    started = threading.Event()
    release = threading.Event()

    def action() -> str:
        started.set()
        assert release.wait(2)
        return "done"

    submitted = jobs.submit(action)
    assert started.wait(2)
    jobs.close(wait=False)
    assert jobs.get(submitted.job_id).status is BackgroundJobStatus.RUNNING
    release.set()
    jobs.close(wait=True)
    assert jobs.get(submitted.job_id).result == "done"


def test_unknown_and_pruned_jobs_are_not_retained() -> None:
    jobs = BackgroundToolJobs(history_limit=1)
    assert jobs.get("unknown") is None
    assert not jobs.cancel("unknown")
    first = jobs.submit(lambda: "first")
    assert jobs.wait(first.job_id, timeout=2).result == "first"
    second = jobs.submit(lambda: "second")
    assert jobs.wait(second.job_id, timeout=2).result == "second"
    assert jobs.get(first.job_id) is None
    assert jobs.get(second.job_id).result == "second"
    jobs.close()


def test_terminal_job_releases_callable_context() -> None:
    jobs = BackgroundToolJobs()

    class Callable:
        def __call__(self) -> str:
            return "done"

    function = Callable()
    reference = weakref.ref(function)
    submitted = jobs.submit(function)
    del function
    assert jobs.wait(submitted.job_id, timeout=2).result == "done"
    gc.collect()
    assert reference() is None
    jobs.close()
