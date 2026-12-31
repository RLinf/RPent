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

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.base import execute_tool
from rpent.planner.utils import agent_session
from rpent.planner.utils.agent_runtime import AgentArtifacts
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool


@pytest.mark.parametrize(
    "stage", ["budget", "session_deadline", "budget_drain_deadline"]
)
def test_budget_drain_preserves_active_calls_but_timeout_cancels(
    tmp_path, monkeypatch, stage
):
    timeout = stage != "budget"
    started, release = threading.Event(), threading.Event()
    completed = []

    class TestToolkit(Toolkit):
        def _register_common_tools(self):
            self.add_tool(self.inspect_scene)

        @tool(readonly=True)
        def inspect_scene(self) -> ToolResult:
            started.set()
            while not release.wait(0.005):
                self.raise_if_cancelled()
            completed.append(True)
            return ToolResult(data={})

    toolkit = TestToolkit(
        dashboard_events=NullDashboardEventSink(), memory=SimpleNamespace()
    )
    observers = []

    class Server:
        def __init__(self, toolkit, *, on_tool_result):
            observers.append(on_tool_result)

        def start(self):
            return "http://127.0.0.1/mcp/"

        def stop(self):
            pass

    class Session:
        diagnostics = ()
        cleanup_complete = None
        stop_reason = None

        async def run(self, prompt):
            self.active = asyncio.create_task(
                execute_tool(toolkit, "inspect_scene", {})
            )
            assert await asyncio.to_thread(started.wait, 2)
            if stage != "session_deadline":
                rejected = await execute_tool(toolkit, "inspect_scene", {})
                assert rejected.data["code"] == "tool_limit"
                observers[0]("inspect_scene", {}, rejected)
                if not timeout:
                    asyncio.get_running_loop().call_later(0.05, release.set)
            result = await asyncio.shield(self.active)
            observers[0]("inspect_scene", {}, result)
            await asyncio.Event().wait()

        async def close(self):
            await self.active

    monkeypatch.setattr(agent_session, "HttpMcpServer", Server)
    artifacts = AgentArtifacts("test", tmp_path / "agent.out")
    error, stop_reason, cleanup_complete = asyncio.run(
        agent_session.run_agent(
            prompt="task",
            toolkit=toolkit,
            max_turns=1,
            artifacts=artifacts,
            recorder=SimpleNamespace(finish_result=None),
            events=NullDashboardEventSink(),
            create_session=lambda *args: Session(),
            timeout_s=0.1 if timeout else 2,
            label="test agent",
            input_queue=None,
            interaction=None,
        )
    )
    assert bool(error) == timeout
    assert stop_reason == ("timeout" if timeout else "tool_limit")
    assert cleanup_complete is None
    assert completed == ([] if timeout else [True])
    assert toolkit.tool_calls_used == 1


@pytest.mark.parametrize("cancel_queued", [False, True])
def test_cancellation_drains_capture_and_executor_queue_with_full_pool(
    tmp_path, cancel_queued
):
    class TestToolkit(Toolkit):
        def _register_common_tools(self):
            pass

        def get_env_state(self, **kwargs):
            loop.call_soon_threadsafe(capturing.set)
            assert release.wait(5)
            return ToolResult(data=kwargs["result"])

    toolkit = TestToolkit(
        dashboard_events=NullDashboardEventSink(),
        state=EnvState(tmp_path),
        memory=SimpleNamespace(),
    )
    release = threading.Event()
    executed = []

    @tool
    def move(label: str) -> ToolResult:
        executed.append(label)
        if label == "active":
            loop.call_soon_threadsafe(started.set)
            while not release.wait(0.005):
                toolkit.raise_if_cancelled()
        return ToolResult(data={"label": label})

    toolkit.add_tool(move)

    async def scenario():
        nonlocal loop, started, capturing
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
        started, capturing = asyncio.Event(), asyncio.Event()
        active = asyncio.create_task(execute_tool(toolkit, "move", {"label": "active"}))
        tasks = [active]
        try:
            await asyncio.wait_for(started.wait(), 3)
            # One worker runs the action, the other waits in Toolkit, and the
            # remaining invocations are still queued in the default executor.
            tasks.extend(
                asyncio.create_task(execute_tool(toolkit, "move", {"label": str(i)}))
                for i in range(4)
            )
            await asyncio.sleep(0.05)
            cancelled = tasks[-1] if cancel_queued else active
            cancelled.cancel()
            await asyncio.wait_for(capturing.wait(), 3)
            assert not cancelled.done()
            release.set()
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True), 3
            )
            assert isinstance(results[tasks.index(cancelled)], asyncio.CancelledError)
            assert all(
                isinstance(result, asyncio.CancelledError) or result.is_error
                for result in results
            )
            assert executed == ["active"]
            toolkit.resume_calls()
            result = await execute_tool(toolkit, "move", {"label": "next"})
            assert not result.is_error
            assert executed == ["active", "next"]
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            toolkit.stop_calls()

    loop = started = capturing = None
    asyncio.run(scenario())


@pytest.mark.parametrize("wait_in_cancel", [False, True])
def test_repeated_cancellation_keeps_loop_responsive_until_worker_finishes(
    wait_in_cancel,
):
    release = threading.Event()
    started = threading.Event()
    draining = threading.Event()

    def execute(*args):
        started.set()
        assert release.wait(5)
        return ToolResult(data={})

    def cancel():
        draining.set()
        if wait_in_cancel:
            assert release.wait(5)

    async def scenario():
        toolkit = SimpleNamespace(execute_tool=execute, cancel_active_and_wait=cancel)
        task = asyncio.create_task(execute_tool(toolkit, "read", {}))
        try:
            while not started.is_set():
                await asyncio.sleep(0.001)
            task.cancel()
            while not draining.is_set():
                await asyncio.sleep(0.001)
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            # Only a responsive event loop can release the blocked worker.
            asyncio.get_running_loop().call_later(0.02, release.set)
            with pytest.raises(asyncio.CancelledError):
                await task
            assert release.is_set()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_execute_tool_accepts_duck_typed_cancellable_target():
    target = SimpleNamespace(
        execute_tool=lambda name, arguments: ToolResult(data={"name": name}),
        cancel_active_and_wait=lambda: None,
    )
    assert asyncio.run(execute_tool(target, "ping", {})).data == {"name": "ping"}


def test_run_blocking_with_cancel_drains_worker_and_propagates_drain_error():
    from rpent.planner.base import run_blocking_with_cancel
    from rpent.tools.toolkit import ToolCancelled

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def blocked_fn():
        started.set()
        assert release.wait(5)
        finished.set()
        raise ToolCancelled("cancelled in worker")

    def failing_cancel():
        release.set()
        raise RuntimeError("drain boom")

    async def scenario():
        task = asyncio.create_task(
            run_blocking_with_cancel(blocked_fn, cancel=failing_cancel)
        )
        while not started.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(RuntimeError, match="drain boom"):
            await task

    asyncio.run(scenario())
    assert finished.is_set()


def test_run_blocking_with_cancel_propagates_tool_cancelled_without_cancel():
    from rpent.planner.base import run_blocking_with_cancel
    from rpent.tools.toolkit import ToolCancelled

    def raise_cancelled():
        raise ToolCancelled("not cancelled by caller")

    with pytest.raises(ToolCancelled, match="not cancelled by caller"):
        asyncio.run(run_blocking_with_cancel(raise_cancelled, cancel=lambda: None))


def test_api_read_image_cancellation_triggers_toolkit_cancel_and_drains(tmp_path):
    from rpent.planner.api_loop import _HarnessToolkit
    from rpent.tools.toolkit import ToolCancelled, current_tool_operation

    class ImageToolkit(Toolkit):
        def _register_common_tools(self):
            pass

    toolkit = ImageToolkit(
        dashboard_events=NullDashboardEventSink(),
        state=EnvState(tmp_path),
        memory=None,
    )
    cancel_called = threading.Event()
    orig_cancel = toolkit.cancel_active_and_wait

    def tracked_cancel():
        cancel_called.set()
        orig_cancel()

    toolkit.cancel_active_and_wait = tracked_cancel

    session = object.__new__(_HarnessToolkit)
    session.toolkit = toolkit
    session.capture = None
    session.no_images = True
    session.stopping = threading.Event()
    session._record_call = lambda *args: None
    session._record_result = lambda *args: None

    holder_entered = threading.Event()
    holder_release = threading.Event()

    def hold_exclusive():
        with toolkit.tool_operation(readonly=False):
            op = current_tool_operation()
            assert op is not None
            op.on_cancel(holder_release.set)
            holder_entered.set()
            assert holder_release.wait(timeout=3)
            toolkit.raise_if_cancelled()

    async def scenario():
        holder = asyncio.create_task(asyncio.to_thread(hold_exclusive))
        try:
            while not holder_entered.is_set():
                await asyncio.sleep(0.001)
            read_task = asyncio.create_task(
                session.read_image(SimpleNamespace(tool_call_id="c1"), "cam.png")
            )
            while True:
                with toolkit._scheduler.condition:
                    if len(toolkit._scheduler.pending) == 1:
                        break
                await asyncio.sleep(0.001)
            read_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await read_task
            assert cancel_called.is_set()
            assert session.stopping.is_set()
            with pytest.raises(ToolCancelled):
                await holder
        finally:
            holder_release.set()

    asyncio.run(scenario())
