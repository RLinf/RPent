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
        with pytest.raises(InternalCancelError, match="user_quit"):
            await task
        # Outer task remains completely uncancelled and usable.
        await asyncio.sleep(0)
        return controller.cancel_reason or "", controller.is_internally_cancelled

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
    assert controller.cancel_reason == "dashboard_stop"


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
    closed = False

    async def _child() -> str:
        nonlocal entered, closed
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
    assert controller.cancel_reason is None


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
    with pytest.raises(InternalCancelError):
        run_planner_loop(coro, cancellation, cancel_controller=controller)
    assert entered is False
    assert controller.is_internally_cancelled is True
    assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED
