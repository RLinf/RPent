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

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.toolkit import ToolCancelled, current_tool_operation


class ScheduledToolkit(Toolkit):
    def __init__(self, tmp_path):
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            memory=SimpleNamespace(),
            state=EnvState(tmp_path),
        )
        self.entered = {
            name: threading.Event() for name in ("read1", "read2", "write1", "write2")
        }
        self.release = {name: threading.Event() for name in self.entered}
        self.captured = threading.Event()
        self.release_capture = threading.Event()
        self.order = []
        self.add_tools((self.read, self.write))

    def _register_common_tools(self):
        pass

    @tool(readonly=True)
    def read(self, label: str) -> ToolResult:
        return self.block(label)

    @tool
    def write(self, label: str) -> ToolResult:
        return self.block(label)

    def block(self, label):
        self.order.append(label)
        self.entered[label].set()
        assert self.release[label].wait(5)
        self.raise_if_cancelled()
        return ToolResult(data={"label": label})

    def get_env_state(self, *, command, result, elapsed_s):
        self.captured.set()
        assert self.release_capture.wait(5)
        return ToolResult(data=result)

    def release_all(self):
        for event in self.release.values():
            event.set()
        self.release_capture.set()


@pytest.fixture
def scheduled(tmp_path):
    toolkit = ScheduledToolkit(tmp_path)
    with ThreadPoolExecutor(max_workers=6) as pool:
        try:
            yield toolkit, pool
        finally:
            toolkit.release_all()
    toolkit.stop_calls()


def submit(pool, toolkit, label):
    return pool.submit(toolkit.execute_tool, label.rstrip("12"), {"label": label})


def wait_pending(toolkit, count):
    # Observe admission so ordering assertions never rely on thread timing.
    with toolkit._scheduler.condition:
        assert toolkit._scheduler.condition.wait_for(
            lambda: len(toolkit._scheduler.pending) == count, timeout=3
        )


def test_readonly_calls_overlap(scheduled):
    toolkit, pool = scheduled
    first = submit(pool, toolkit, "read1")
    second = submit(pool, toolkit, "read2")
    assert toolkit.entered["read1"].wait(3)
    assert toolkit.entered["read2"].wait(3)
    assert not toolkit.captured.is_set()
    toolkit.release_all()
    assert not first.result(timeout=3).is_error
    assert not second.result(timeout=3).is_error


def test_exclusive_calls_keep_order_and_block_new_readers_through_capture(scheduled):
    toolkit, pool = scheduled
    first = submit(pool, toolkit, "read1")
    assert toolkit.entered["read1"].wait(3)
    writer1 = submit(pool, toolkit, "write1")
    wait_pending(toolkit, 1)
    reader = submit(pool, toolkit, "read2")
    wait_pending(toolkit, 2)
    writer2 = submit(pool, toolkit, "write2")
    wait_pending(toolkit, 3)
    toolkit.release["read1"].set()
    assert not first.result(timeout=3).is_error
    assert toolkit.entered["write1"].wait(3)
    assert not toolkit.entered["read2"].is_set()
    assert not toolkit.entered["write2"].is_set()
    toolkit.release["write1"].set()
    assert toolkit.captured.wait(3)
    assert not toolkit.entered["read2"].is_set()
    assert not toolkit.entered["write2"].is_set()
    toolkit.release_capture.set()
    assert not writer1.result(timeout=3).is_error
    assert toolkit.entered["write2"].wait(3)
    assert not toolkit.entered["read2"].is_set()
    toolkit.release_all()
    assert not writer2.result(timeout=3).is_error
    assert not reader.result(timeout=3).is_error
    assert toolkit.order == ["read1", "write1", "write2", "read2"]


@pytest.mark.parametrize("close", [False, True])
def test_cancel_drains_shared_and_queued_calls_then_requires_resume(scheduled, close):
    toolkit, pool = scheduled
    active = [submit(pool, toolkit, label) for label in ("read1", "read2")]
    for label in ("read1", "read2"):
        assert toolkit.entered[label].wait(3)
    waiting = submit(pool, toolkit, "write1")
    wait_pending(toolkit, 1)
    cancel = pool.submit(
        toolkit.stop_calls if close else toolkit.cancel_active_and_wait
    )
    assert waiting.result(timeout=3).data["code"] == "tool_cancelled"
    assert not cancel.done()
    with pytest.raises(RuntimeError, match="cleanup"):
        toolkit.resume_calls()
    assert toolkit.execute_tool("read", {"label": "read1"}).is_error
    toolkit.release_all()
    for result in active:
        assert result.result(timeout=3).data["code"] == "tool_cancelled"
    cancel.result(timeout=3)
    assert not toolkit.entered["write1"].is_set()
    toolkit.resume_calls()
    assert toolkit.execute_tool("read", {"label": "read1"}).is_error is close


def test_close_waits_for_final_capture(scheduled):
    toolkit, pool = scheduled
    active = submit(pool, toolkit, "write1")
    assert toolkit.entered["write1"].wait(3)
    toolkit.release["write1"].set()
    assert toolkit.captured.wait(3)
    closing = pool.submit(toolkit.stop_calls)
    with toolkit._scheduler.condition:
        assert toolkit._scheduler.condition.wait_for(
            lambda: toolkit._scheduler.closed, timeout=3
        )
    assert not closing.done()
    toolkit.release_capture.set()
    active.result(timeout=3)
    closing.result(timeout=3)


def test_overlapping_cancellations_wait_for_the_same_call(scheduled):
    toolkit, pool = scheduled
    active = submit(pool, toolkit, "read1")
    assert toolkit.entered["read1"].wait(3)
    cancellations = [pool.submit(toolkit.cancel_active_and_wait) for _ in range(2)]
    with toolkit._scheduler.condition:
        assert toolkit._scheduler.condition.wait_for(
            lambda: toolkit._scheduler.paused, timeout=3
        )
    with pytest.raises(ToolCancelled):
        toolkit.raise_if_cancelled()
    assert not any(future.done() for future in cancellations)
    toolkit.release_all()
    assert active.result(timeout=3).is_error
    for future in cancellations:
        future.result(timeout=3)
    toolkit.resume_calls()
    assert not toolkit.execute_tool("read", {"label": "read1"}).is_error


def test_readonly_batch_operation_avoids_writer_deadlock_and_enforces_budget(
    tmp_path,
):
    toolkit = ScheduledToolkit(tmp_path)
    toolkit.set_tool_budget(3)
    batch_entered = threading.Event()
    release_batch = threading.Event()
    writer_started = threading.Event()

    with ThreadPoolExecutor(max_workers=4) as pool:

        def run_batch() -> list[ToolResult]:
            with toolkit.readonly_batch_operation(2) as admitted:
                assert admitted == 2
                batch_entered.set()
                assert release_batch.wait(3)
                # Executing multiple work items under the same shared lease does
                # not re-acquire the scheduler while a writer is queued.
                toolkit.raise_if_cancelled()
                return [ToolResult(data={"i": i}) for i in range(admitted)]

        def run_writer() -> ToolResult:
            writer_started.set()
            return toolkit.execute_tool("write", {"label": "write1"})

        try:
            batch_future = pool.submit(run_batch)
            assert batch_entered.wait(3)
            writer_future = pool.submit(run_writer)
            assert writer_started.wait(3)
            wait_pending(toolkit, 1)
            assert not toolkit.entered["write1"].is_set()
            release_batch.set()
            assert [r.data["i"] for r in batch_future.result(timeout=3)] == [0, 1]
            assert toolkit.entered["write1"].wait(3)
            toolkit.release_all()
            assert not writer_future.result(timeout=3).is_error
            assert toolkit.tool_calls_used == 3
            assert toolkit.tool_limit_reached

            # Budget exhausted -> yields 0 without blocking or incrementing calls.
            with toolkit.readonly_batch_operation(2) as admitted:
                assert admitted == 0
            assert toolkit.tool_calls_used == 3
        finally:
            release_batch.set()
            toolkit.release_all()
            toolkit.stop_calls()

    with pytest.raises(ValueError, match="non-negative integer"):
        with toolkit.readonly_batch_operation(-1):
            pass
    with pytest.raises(ValueError, match="non-negative integer"):
        with toolkit.readonly_batch_operation(True):  # type: ignore[arg-type]
            pass
    with toolkit.readonly_batch_operation(0) as admitted:
        assert admitted == 0


def test_execute_readonly_batch_validation_partial_budget_and_cancellation() -> None:
    calls_executed: list[str] = []

    class _BatchKit(Toolkit):
        def __init__(self) -> None:
            super().__init__(memory=None, include_common_tools=False)
            self.add_tools(
                (self.read, self.read_single, self.bad_json, self.side_effect, self.act)
            )

        @tool(readonly=True, parallel_batchable=True)
        def read(self, key: str) -> ToolResult:
            calls_executed.append(key)
            return ToolResult(data={"key": key})

        @tool(readonly=True)
        def read_single(self) -> ToolResult:
            return ToolResult(data={"ok": True})

        @tool(readonly=True, parallel_batchable=True)
        def bad_json(self) -> ToolResult:
            return ToolResult(data={"value": float("nan")})

        @tool(readonly=True, uncertain_on_error=True)
        def side_effect(self) -> ToolResult:
            return ToolResult(data={"ok": True})

        @tool
        def act(self) -> ToolResult:
            return ToolResult(data={"ok": True})

    kit = _BatchKit()
    assert kit.execute_readonly_batch([]) == []

    # Invalid or non-batchable calls do not consume budget; valid calls admit partially.
    kit.set_tool_budget(2)
    out = kit.execute_readonly_batch(
        [
            ("missing", {}),
            ("act", {}),
            ("side_effect", {}),
            ("read_single", {}),
            ("read", {"key": 123}),
            ("read", {"key": "a"}),
            ("bad_json", {}),
            ("read", {"key": "overflow"}),
        ]
    )
    assert len(out) == 8
    assert "unknown tool" in out[0].data["error"]
    assert "parallel_batchable=True" in out[1].data["error"]
    assert "parallel_batchable=True" in out[2].data["error"]
    assert "parallel_batchable=True" in out[3].data["error"]
    assert "bad arguments" in out[4].data["error"]
    assert out[5].data == {"key": "a"}
    assert out[6].data["code"] == "tool_result_serialization_failed"
    assert out[7].data["code"] == "tool_limit"
    assert calls_executed == ["a"]
    assert kit.tool_calls_used == 2

    # Closed toolkit returns independent tool_cancelled results for valid entries.
    kit.stop_calls()
    cancelled = kit.execute_readonly_batch(
        [("read", {"key": "x"}), ("read", {"key": "y"})]
    )
    assert len(cancelled) == 2
    assert all(r.data["code"] == "tool_cancelled" for r in cancelled)
    assert cancelled[0].data is not cancelled[1].data


def test_readonly_batch_writer_priority_cancellation_and_exception_cleanup(
    scheduled,
) -> None:
    toolkit, pool = scheduled

    # 1. Batch queued behind a pending writer waits for the writer (writer priority).
    first_reader = submit(pool, toolkit, "read1")
    assert toolkit.entered["read1"].wait(3)
    writer = submit(pool, toolkit, "write1")
    wait_pending(toolkit, 1)

    batch_entered = threading.Event()
    batch_release = threading.Event()

    def queued_batch() -> int:
        with toolkit.readonly_batch_operation(2) as admitted:
            batch_entered.set()
            assert batch_release.wait(3)
            return admitted

    batch_future = pool.submit(queued_batch)
    wait_pending(toolkit, 2)
    toolkit.release["read1"].set()
    assert not first_reader.result(timeout=3).is_error
    assert toolkit.entered["write1"].wait(3)
    assert not batch_entered.is_set()
    toolkit.release["write1"].set()
    assert toolkit.captured.wait(3)
    assert not batch_entered.is_set()
    toolkit.release_capture.set()
    assert not writer.result(timeout=3).is_error
    assert batch_entered.wait(3)
    batch_release.set()
    assert batch_future.result(timeout=3) == 2

    # 2. Exception inside readonly_batch_operation releases lease and restores context.
    assert current_tool_operation() is None
    with pytest.raises(RuntimeError, match="boom"):
        with toolkit.readonly_batch_operation(1) as admitted:
            assert admitted == 1
            assert current_tool_operation() is not None
            raise RuntimeError("boom")
    assert current_tool_operation() is None
    toolkit.wait_for_calls()

    # 3. Cancellation drains a queued batch and an active mid-batch execution.
    call1_entered = threading.Event()
    call1_release = threading.Event()
    executed: list[str] = []

    class _CancelBatchKit(Toolkit):
        def __init__(self) -> None:
            super().__init__(memory=None, include_common_tools=False)
            self.add_tools((self.slow_read, self.write_op))
            self.write_entered = threading.Event()
            self.write_release = threading.Event()

        @tool(readonly=True, parallel_batchable=True)
        def slow_read(self, label: str) -> ToolResult:
            executed.append(label)
            if label == "first":
                call1_entered.set()
                assert call1_release.wait(3)
                self.raise_if_cancelled()
            return ToolResult(data={"label": label})

        @tool
        def write_op(self) -> ToolResult:
            self.write_entered.set()
            assert self.write_release.wait(3)
            self.raise_if_cancelled()
            return ToolResult(data={"ok": True})

        def get_env_state(self, *, command, result, elapsed_s):
            del command, elapsed_s
            return ToolResult(data=result)

    kit = _CancelBatchKit()
    try:
        # 3a. Queued behind an active writer, then cancelled.
        active_writer = pool.submit(kit.execute_tool, "write_op", {})
        assert kit.write_entered.wait(3)
        queued = pool.submit(
            kit.execute_readonly_batch,
            [("slow_read", {"label": "queued1"}), ("slow_read", {"label": "queued2"})],
        )
        wait_pending(kit, 1)
        cancel_future = pool.submit(kit.cancel_active_and_wait)
        queued_out = queued.result(timeout=3)
        assert [r.data["code"] for r in queued_out] == [
            "tool_cancelled",
            "tool_cancelled",
        ]
        kit.write_release.set()
        assert active_writer.result(timeout=3).data["code"] == "tool_cancelled"
        cancel_future.result(timeout=3)
        kit.resume_calls()

        # 3b. Active mid-batch execution interrupted on first call; second never runs.
        executed.clear()
        running = pool.submit(
            kit.execute_readonly_batch,
            [("slow_read", {"label": "first"}), ("slow_read", {"label": "second"})],
        )
        assert call1_entered.wait(3)
        cancel2 = pool.submit(kit.cancel_active_and_wait)
        with kit._scheduler.condition:
            assert kit._scheduler.condition.wait_for(
                lambda: kit._scheduler.paused, timeout=3
            )
        call1_release.set()
        out = running.result(timeout=3)
        cancel2.result(timeout=3)
        assert [r.data["code"] for r in out] == ["tool_cancelled", "tool_cancelled"]
        assert executed == ["first"]
        kit.resume_calls()
        assert kit.execute_readonly_batch([("slow_read", {"label": "ok"})])[0].data == {
            "label": "ok"
        }
    finally:
        kit.write_release.set()
        call1_release.set()
        kit.stop_calls()


def test_resume_calls_runs_hook_before_unpausing_and_skips_when_closed(tmp_path):
    observations: list[tuple[bool, bool]] = []
    fail_once = False

    class HookedToolkit(ScheduledToolkit):
        def _on_calls_resumed(self) -> None:
            nonlocal fail_once
            acquired: list[bool] = []

            def probe() -> None:
                got = self._scheduler.condition.acquire(blocking=False)
                if got:
                    self._scheduler.condition.release()
                acquired.append(got)

            worker = threading.Thread(target=probe)
            worker.start()
            worker.join(timeout=2)
            observations.append((self._scheduler.paused, acquired[0]))
            if fail_once:
                fail_once = False
                raise RuntimeError("resume failed")

    toolkit = HookedToolkit(tmp_path)
    toolkit.cancel_active_and_wait()
    assert toolkit._scheduler.paused is True

    # Failure in _on_calls_resumed keeps scheduler paused.
    fail_once = True
    with pytest.raises(RuntimeError, match="resume failed"):
        toolkit.resume_calls()
    assert observations == [(True, False)]
    assert toolkit._scheduler.paused is True

    # Successful resume runs hook while paused and under lock, then unpauses.
    toolkit.resume_calls()
    assert observations == [(True, False), (True, False)]
    assert toolkit._scheduler.paused is False

    # Permanent stop prevents _on_calls_resumed from running on resume_calls().
    toolkit.stop_calls()
    toolkit.resume_calls()
    assert len(observations) == 2
    assert toolkit._scheduler.closed is True
    assert toolkit._scheduler.paused is True


def test_cancel_guarded_guard_false_is_noop_and_callbacks_run_unlocked(tmp_path):
    kit = ScheduledToolkit(tmp_path)
    kit.release_capture.set()
    events = []
    callback_saw_unlocked = []
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            active = pool.submit(kit.execute_tool, "write", {"label": "write1"})
            assert kit.entered["write1"].wait(3)
            with kit._scheduler.condition:
                op = next(iter(kit._scheduler.active))

            def failing_cb():
                events.append("failing")
                raise RuntimeError("boom")

            def unlocked_cb():
                events.append("unlocked")
                probe = threading.Thread(
                    target=lambda: (
                        kit._scheduler.condition.acquire(timeout=1)
                        and (
                            callback_saw_unlocked.append(True),
                            kit._scheduler.condition.release(),
                        )
                    )
                )
                probe.start()
                probe.join(timeout=2)

            op.on_cancel(failing_cb)
            op.on_cancel(unlocked_cb)

            guarded = kit._scheduler.cancel_guarded(
                close=True, before_cancel_locked=lambda: False
            )
            assert guarded.calls == [] and not guarded.had_active
            assert not kit._scheduler.paused and not kit._scheduler.closed
            assert events == []

            outcome = kit._scheduler.cancel_guarded(
                close=True, before_cancel_locked=lambda: True
            )
            assert outcome.had_active is True
            assert len(outcome.calls) == 1
            assert events == ["failing", "unlocked"]
            assert callback_saw_unlocked == [True]

            # Already-cancelled on_cancel isolates callback exceptions too.
            op.on_cancel(lambda: (_ for _ in ()).throw(ValueError("late boom")))

            kit.release["write1"].set()
            assert active.result(timeout=3).data["code"] == "tool_cancelled"
    finally:
        kit.release["write1"].set()


def test_cancel_guarded_close_prevents_queued_acquire_from_admitting(tmp_path):
    kit = ScheduledToolkit(tmp_path)
    kit.release_capture.set()
    kit.set_tool_budget(2)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            active = pool.submit(kit.execute_tool, "write", {"label": "write1"})
            assert kit.entered["write1"].wait(3)
            queued = pool.submit(kit._scheduler.acquire, readonly=False)
            wait_pending(kit, 1)

            outcome = kit._scheduler.cancel_guarded(close=True)
            assert outcome.had_active is True
            assert len(outcome.calls) == 2

            kit.release["write1"].set()
            assert active.result(timeout=3).data["code"] == "tool_cancelled"
            with pytest.raises(ToolCancelled):
                queued.result(timeout=3)
            assert kit.tool_calls_used == 1
    finally:
        kit.release["write1"].set()


def test_toolkit_checks_memory_layout_without_common_tools():
    called = []

    class FakeMemory:
        def check_layout(self):
            called.append(True)

    Toolkit(memory=FakeMemory(), include_common_tools=False)
    assert called == [True]
