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

"""Contracts for PlannerCancelController (Python 3.10-3.12 safe cancellation)."""

from __future__ import annotations

import asyncio
import inspect
import threading

import pytest

from rpent.planner.cancel import InternalCancelError, PlannerCancelController


def test_cancel_controller_internal_cancel_does_not_cancel_outer_task() -> None:
    controller = PlannerCancelController()
    started = asyncio.Event()
    child_cleaned_up = False

    async def _child() -> str:
        nonlocal child_cleaned_up
        started.set()
        try:
            await asyncio.sleep(10)
            return "unreachable"
        except asyncio.CancelledError:
            child_cleaned_up = True
            raise

    async def _outer() -> tuple[str, bool]:
        task = asyncio.create_task(controller.run(_child()))
        await started.wait()
        controller.cancel_internal("user_quit")
        with pytest.raises(InternalCancelError, match="user_quit") as exc_info:
            await task
        # Outer task remains completely uncancelled and usable.
        await asyncio.sleep(0)
        return str(exc_info.value), controller.is_internally_cancelled

    reason, flag = asyncio.run(_outer())
    assert reason == "user_quit"
    assert flag is True
    assert child_cleaned_up is True


def test_cancel_controller_internal_cancel_from_worker_thread() -> None:
    controller = PlannerCancelController()
    started = threading.Event()

    async def _child() -> str:
        started.set()
        await asyncio.sleep(10)
        return "unreachable"

    def _trigger() -> None:
        assert started.wait(timeout=3.0)
        controller.cancel_internal("dashboard_stop")

    async def _outer() -> None:
        thread = threading.Thread(target=_trigger)
        thread.start()
        try:
            with pytest.raises(InternalCancelError, match="dashboard_stop"):
                await controller.run(_child())
        finally:
            thread.join(timeout=3.0)

    asyncio.run(_outer())
    assert controller.is_internally_cancelled is True


def test_cancel_controller_external_cancel_awaits_child_cleanup_and_reraises() -> None:
    controller = PlannerCancelController()
    started = asyncio.Event()
    cleanup_finished = False

    async def _child() -> str:
        nonlocal cleanup_finished
        started.set()
        try:
            await asyncio.sleep(10)
            return "unreachable"
        except asyncio.CancelledError:
            await asyncio.sleep(0.02)
            cleanup_finished = True
            raise

    async def _outer() -> None:
        task = asyncio.create_task(controller.run(_child()))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert not isinstance(exc_info.value, InternalCancelError)
        assert cleanup_finished is True
        assert controller.is_internally_cancelled is False

    asyncio.run(_outer())


def test_cancel_controller_pre_cancelled_closes_coroutine() -> None:
    controller = PlannerCancelController()
    controller.cancel_internal("early_stop")
    entered = False

    async def _child() -> str:
        nonlocal entered
        entered = True
        return "never"

    coro = _child()

    async def _outer() -> None:
        with pytest.raises(InternalCancelError, match="early_stop"):
            await controller.run(coro)

    asyncio.run(_outer())
    assert entered is False
    # Closing an already-closed coroutine is a no-op; verify it was not left running.
    closed = inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED
    assert closed is True


def test_cancel_controller_normal_completion_returns_value() -> None:
    controller = PlannerCancelController()

    async def _work() -> int:
        await asyncio.sleep(0)
        return 42

    assert asyncio.run(controller.run(_work())) == 42
    assert controller.is_internally_cancelled is False


def test_cancel_controller_does_not_rely_on_task_uncancel() -> None:
    import ast

    import rpent.planner.cancel as cancel_mod

    tree = ast.parse(inspect.getsource(cancel_mod))
    uncancel_attrs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "uncancel"
    ]
    assert uncancel_attrs == []


def test_cancel_controller_active_child_task_snapshot() -> None:
    controller = PlannerCancelController()
    assert controller.active_child_task() == (None, None)
    started = asyncio.Event()
    release = asyncio.Event()

    async def _child() -> None:
        started.set()
        await release.wait()

    async def _outer() -> None:
        task = asyncio.create_task(controller.run(_child()))
        await started.wait()
        loop, active_child = controller.active_child_task()
        assert loop is asyncio.get_running_loop()
        assert active_child is not None and not active_child.done()
        release.set()
        await task
        assert controller.active_child_task() == (None, None)

    asyncio.run(_outer())


def test_cancel_controller_external_cancel_not_swallowed_when_internal_flag_set() -> (
    None
):
    controller = PlannerCancelController()
    started = asyncio.Event()

    async def _child() -> None:
        started.set()
        await asyncio.sleep(10)

    async def _outer() -> None:
        task = asyncio.create_task(controller.run(_child()))
        await started.wait()
        # Simulate race: internal flag already flipped before child task itself is cancelled.
        with controller._lock:
            controller._internal_requested = True
            controller._reason = "race_internal"
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert not isinstance(exc_info.value, InternalCancelError)

    asyncio.run(_outer())


def test_planner_cancellation_pre_cancelled_short_circuits_with_controller() -> None:
    from rpent.planner.base import PlannerCancellation, run_planner_loop

    cancellation = PlannerCancellation()
    cancellation.cancel()
    controller = PlannerCancelController()
    entered = False

    async def _solve():  # type: ignore[no-untyped-def]
        nonlocal entered
        entered = True
        raise AssertionError("pre-cancelled solve must not be entered")

    coro = _solve()
    with pytest.raises(asyncio.CancelledError) as exc_info:
        run_planner_loop(coro, cancellation, cancel_controller=controller)
    assert not isinstance(exc_info.value, InternalCancelError)
    assert entered is False
    assert controller.is_internally_cancelled is True
    assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED


def test_run_planner_loop_rejects_controller_without_cancellation() -> None:
    from rpent.planner.base import run_planner_loop

    controller = PlannerCancelController()

    async def _solve():  # type: ignore[no-untyped-def]
        raise AssertionError("solve must not be entered")

    coro = _solve()
    with pytest.raises(ValueError, match="cancel_controller requires cancellation"):
        run_planner_loop(coro, None, cancel_controller=controller)
    assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED


def test_internal_cancel_error_is_not_cancelled_error_subclass() -> None:
    assert not issubclass(InternalCancelError, asyncio.CancelledError)
    assert issubclass(InternalCancelError, Exception)


def test_cancel_controller_cancels_child_task_at_most_once() -> None:
    controller = PlannerCancelController()
    started = asyncio.Event()
    in_cleanup = asyncio.Event()
    release_cleanup = asyncio.Event()
    cancel_count = 0

    async def _child() -> None:
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            in_cleanup.set()
            await release_cleanup.wait()
            raise

    async def _outer() -> None:
        nonlocal cancel_count
        task = asyncio.create_task(controller.run(_child()))
        await started.wait()
        _loop, child = controller.active_child_task()
        assert child is not None
        orig_cancel = child.cancel

        def _counting_cancel(msg: object = None) -> bool:
            nonlocal cancel_count
            cancel_count += 1
            return orig_cancel(msg)

        child.cancel = _counting_cancel  # type: ignore[method-assign]
        controller.cancel_internal("first")
        controller.cancel_internal("second")
        await in_cleanup.wait()
        # External cancel while child is already cleaning up must not cancel child again.
        task.cancel()
        await asyncio.sleep(0)
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert not isinstance(exc_info.value, InternalCancelError)

    asyncio.run(_outer())
    assert cancel_count == 1


def test_cancel_controller_same_tick_internal_and_external_cancel_propagates() -> None:
    controller = PlannerCancelController()
    started = asyncio.Event()

    async def _child() -> None:
        started.set()
        await asyncio.sleep(10)

    async def _outer() -> None:
        task = asyncio.create_task(controller.run(_child()))
        await started.wait()
        # Trigger both cancellations back-to-back without yielding or touching privates.
        controller.cancel_internal("internal_stop")
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert not isinstance(exc_info.value, InternalCancelError)

    asyncio.run(_outer())


def test_cancel_controller_repeated_external_cancel_waits_for_cleanup() -> None:
    controller = PlannerCancelController()
    started = asyncio.Event()
    cleanup_entered = asyncio.Event()
    cleanup_done = False

    async def _child() -> None:
        nonlocal cleanup_done
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            cleanup_entered.set()
            await asyncio.sleep(0.03)
            cleanup_done = True

    async def _outer() -> None:
        task = asyncio.create_task(controller.run(_child()))
        await started.wait()
        task.cancel()
        await cleanup_entered.wait()
        # Second external cancel while caller is waiting on cleanup must not abort drain.
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert not isinstance(exc_info.value, InternalCancelError)
        assert cleanup_done is True

    asyncio.run(_outer())


def test_cancel_controller_immediate_cancel_no_unawaited_warning() -> None:
    import warnings

    controller = PlannerCancelController()

    async def _work() -> str:
        await asyncio.sleep(10)
        return "unreachable"

    async def _outer() -> None:
        loop = asyncio.get_running_loop()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            loop.call_soon(controller.cancel_internal, "immediate")
            with pytest.raises(InternalCancelError, match="immediate"):
                await controller.run(_work())
            await asyncio.sleep(0)
        unawaited = [w for w in caught if "was never awaited" in str(w.message)]
        assert unawaited == []

    asyncio.run(_outer())


def test_cancel_controller_defer_internal_cancel_nested_and_flushes_on_exit() -> None:
    controller = PlannerCancelController()
    entered_defer = asyncio.Event()
    release_defer = asyncio.Event()
    after_defer = False

    async def _child() -> str:
        nonlocal after_defer
        entered_defer.set()
        with controller.defer_internal_cancel():
            with controller.defer_internal_cancel():
                await release_defer.wait()
            # Still inside outermost defer scope: child must NOT be cancelled yet.
            await asyncio.sleep(0)
        # Exiting outermost scope flushes the deferred internal cancel.
        await asyncio.sleep(0)
        after_defer = True
        return "unreachable"

    async def _outer() -> None:
        task = asyncio.create_task(controller.run(_child()))
        await entered_defer.wait()
        controller.cancel_internal("deferred_stop")
        # Give the event loop a tick; child must stay alive while deferred.
        await asyncio.sleep(0.01)
        assert not task.done()
        release_defer.set()
        with pytest.raises(InternalCancelError, match="deferred_stop"):
            await task
        assert after_defer is False

    asyncio.run(_outer())


def test_cancel_controller_defer_blocks_prequeued_internal_callback() -> None:
    controller = PlannerCancelController()
    entered_defer = asyncio.Event()
    release_defer = asyncio.Event()

    async def _child() -> str:
        with controller.defer_internal_cancel():
            entered_defer.set()
            await release_defer.wait()
            return "kept_alive"

    async def _outer() -> str:
        task = asyncio.create_task(controller.run(_child()))
        await entered_defer.wait()
        _, child = controller.active_child_task()
        assert child is not None
        # Simulate a cross-thread callback queued before entering defer scope.
        controller._cancel_child_once(child)
        await asyncio.sleep(0.01)
        assert not task.done()
        release_defer.set()
        return await task

    assert asyncio.run(_outer()) == "kept_alive"


def test_cancel_controller_defer_does_not_block_external_cancel() -> None:
    controller = PlannerCancelController()
    entered_defer = asyncio.Event()
    cancelled_in_defer = False

    async def _child() -> str:
        nonlocal cancelled_in_defer
        with controller.defer_internal_cancel():
            entered_defer.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled_in_defer = True
                raise
        return "unreachable"

    async def _outer() -> None:
        task = asyncio.create_task(controller.run(_child()))
        await entered_defer.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await task
        assert not isinstance(exc_info.value, InternalCancelError)
        assert cancelled_in_defer is True

    asyncio.run(_outer())


def test_cancel_controller_defer_wrapping_run_preserves_depth() -> None:
    controller = PlannerCancelController()
    started = asyncio.Event()
    release = asyncio.Event()

    async def _child() -> str:
        started.set()
        await release.wait()
        return "completed_while_deferred"

    async def _outer() -> str:
        with controller.defer_internal_cancel():
            task = asyncio.create_task(controller.run(_child()))
            await started.wait()
            controller.cancel_internal("stop_while_outer_deferred")
            await asyncio.sleep(0.01)
            assert not task.done()
            release.set()
            result = await task
        assert controller._defer_depth == 0
        return result

    assert asyncio.run(_outer()) == "completed_while_deferred"
    assert controller.is_internally_cancelled is True
