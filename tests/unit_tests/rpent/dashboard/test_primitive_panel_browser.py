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

"""Exercise manual controls against a live Dashboard in Chromium.

In the CPU test environment, install ``playwright``, run
``python -m playwright install chromium``, then run this file with pytest.
Set ``CHROME_BIN`` to use an existing Chromium executable.
"""

import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock

import pytest

from rpent.dashboard.events import RunStartedEvent, StepRecordEvent
from rpent.dashboard.server import DashboardServer
from rpent.dashboard.state import DashboardState
from rpent.session import EnvState, StepRecord
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.human_in_the_loop import HumanInTheLoopInput
from rpent.utils.logging import init_output_dir

playwright = pytest.importorskip("playwright.sync_api")


@tool(json_schema_extra={"additionalProperties": False})
def observe() -> ToolResult:
    """Look at the scene."""
    return ToolResult()


@tool(json_schema_extra={"additionalProperties": False})
def move(steps: int) -> ToolResult:
    """Move the test robot."""
    return ToolResult()


def _chromium_executable(managed):
    override = os.environ.get("CHROME_BIN")
    if override:
        return shutil.which(override)
    return (
        shutil.which(managed)
        or shutil.which("google-chrome")
        or shutil.which("chromium")
    )


@pytest.mark.parametrize(
    "override,managed_mode,expected",
    [(True, 0o755, "override"), (False, 0o755, "managed"), (False, 0o644, "chromium")],
)
def test_chromium_executable_precedence(
    tmp_path, monkeypatch, override, managed_mode, expected
):
    monkeypatch.setenv("PATH", str(tmp_path))
    for name, mode in [
        ("override", 0o755),
        ("managed", managed_mode),
        ("chromium", 0o755),
    ]:
        binary = tmp_path / name
        binary.touch()
        binary.chmod(mode)
    if override:
        monkeypatch.setenv("CHROME_BIN", str(tmp_path / "override"))
    else:
        monkeypatch.delenv("CHROME_BIN", raising=False)
    assert _chromium_executable(str(tmp_path / "managed")) == str(tmp_path / expected)


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as driver:
        executable = _chromium_executable(driver.chromium.executable_path)
        if not executable:
            pytest.skip("Dashboard browser tests require Chromium")
        browser = driver.chromium.launch(executable_path=executable)
        yield browser
        browser.close()


@pytest.fixture
def active_task(tmp_path):
    spec = {
        "task": {
            "command": "/task",
            "usage": "/task",
            "fields": (),
            "display": "test",
            "output_slug": "test",
        },
        "runtime_components": (),
        "primitives": ("observe", "move"),
    }
    init_output_dir(tmp_path)
    state = DashboardState(output_dir=tmp_path, dashboard_spec=spec)
    state.shared_services_ready()
    state.submit_input("/task")
    assert state.wait_for_task(timeout=0) is not None
    state.emit(RunStartedEvent())
    return state


@pytest.fixture
def dashboard_server(active_task):
    server = DashboardServer(state=active_task)
    yield server
    server.stop()


@pytest.mark.parametrize(
    "result,message,available",
    [
        (ToolResult(), "Executed", True),
        (ToolResult(data={"error": "target out of view"}), "target out of view", True),
        (ToolResult(execution_uncertain=True), "outcome is uncertain", False),
    ],
)
def test_manual_action_keeps_its_form_and_result(
    browser, active_task, dashboard_server, result, message, available
):
    state = active_task
    entered, release = Event(), Event()

    def execute(name, arguments):
        assert (name, arguments) == ("move", {"steps": 4})
        entered.set()
        assert release.wait(15)
        return result

    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (observe, move)
    toolkit.execute_tool.side_effect = execute
    state.bind_toolkit(toolkit)
    state.set_planner_activity("idle", accepting_input=True)
    page = browser.new_page()
    page.set_default_timeout(5000)
    try:
        page.goto(dashboard_server.start())
        page.locator("summary").filter(has_text="Primitive controls").click()
        choice = page.get_by_role("button", name="move", exact=True)
        choice.click()
        field = page.locator("#primitiveForm input")
        field.fill("4")
        button = page.locator("#executePrimitive")
        button.click()
        assert entered.wait(5)
        expect = playwright.expect
        expect(page.locator("#primitiveAvailability")).not_to_have_class(
            re.compile(r"\bavailable\b")
        )
        expect(field).to_have_value("4")
        expect(choice).to_be_disabled()
        expect(button).to_be_disabled()
        release.set()
        expect(page.locator("#primitiveStatus")).to_contain_text(message)
        expect(choice).to_have_attribute("aria-selected", "true")
        expect(field).to_have_value("4")
        if available:
            expect(button).to_be_enabled()
        else:
            expect(button).to_be_disabled()
        toolkit.execute_tool.assert_called_once()
    finally:
        release.set()
        page.close()


@pytest.mark.parametrize("failure", ["refresh", "journal"])
def test_manual_retry_restores_live_status_and_operator_prompts(
    browser, active_task, dashboard_server, failure
):
    state = active_task
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move,)
    toolkit.execute_tool.return_value = ToolResult(data={"executed_steps": 4})
    toolkit.refresh_observation.return_value = ToolResult(data={"view": "fresh"})
    state.bind_toolkit(toolkit)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=False
    )
    state.set_planner_activity("busy", accepting_input=True)
    assert state.request_interrupt() == "accepted"
    assert state.claim_interrupt_request()
    state.complete_interrupt()
    state.set_planner_activity("idle")
    operator = HumanInTheLoopInput(interactive=True, on_change=state.operator_changed)
    state.operator = operator
    page = browser.new_page()
    page.set_default_timeout(5000)
    try:
        page.goto(dashboard_server.start())
        journal = state.video_path.parent / "manual_actions.jsonl"
        if failure == "journal":
            journal.mkdir(parents=True)
        state.execute_primitive("move", {"steps": 4})
        if failure == "journal":
            journal.rmdir()
            state.execute_primitive("move", {"steps": 4})
            assert journal.is_file()
        else:
            toolkit.refresh_observation.side_effect = [
                RuntimeError("camera offline"),
                ToolResult(data={"view": "fresh"}),
            ]
            state.submit_input("resume")
            assert state.claim_next_pending_message() is None

        retry = state.submit_input("inspect the scene")
        assert state.claim_next_pending_message().observation is not None
        state.reconcile_consumed_message(retry.message_id)
        expect = playwright.expect
        status = page.locator("#interactionStatus")
        expect(status).to_contain_text("The agent is working")
        if failure == "refresh":
            expect(page.locator("#pendingMessages")).to_contain_text("camera offline")
        else:
            expect(page.locator("#transcript")).to_contain_text("manual_actions.jsonl")

        with ThreadPoolExecutor(max_workers=1) as pool:
            reply = pool.submit(
                operator.request, "Check the gripper.", lambda: None, kind="verdict"
            )
            try:
                expect(status).to_contain_text("Check the gripper.")
                field = page.locator("#chatInput")
                field.fill("/continue")
                field.press("Enter")
                assert reply.result(timeout=5) == "continue"
            finally:
                operator.close()

        state.fail_session("Toolkit cleanup failed")
        expect(status).to_contain_text("Toolkit cleanup failed")
    finally:
        page.close()


def test_delayed_timeline_keeps_a_new_operator_prompt(
    browser, active_task, dashboard_server, monkeypatch, tmp_path
):
    state = active_task
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move,)
    state.bind_toolkit(toolkit)
    state.set_planner_activity("busy", accepting_input=True)
    operator = HumanInTheLoopInput(interactive=True, on_change=state.operator_changed)
    state.operator = operator
    state.emit(
        StepRecordEvent(
            StepRecord(1, {}, command={"action": "move"}), EnvState(tmp_path / "robot")
        )
    )
    captured, release = Event(), Event()
    session_detail = state.session_detail

    def delayed_detail(**kwargs):
        snapshot = session_detail(**kwargs)
        if not captured.is_set():
            assert snapshot["operator"]["pending"] is None
            captured.set()
            assert release.wait(15)
        return snapshot

    monkeypatch.setattr(state, "session_detail", delayed_detail)
    page = browser.new_page()
    page.set_default_timeout(5000)
    try:
        page.goto(dashboard_server.start())
        assert captured.wait(5)
        with ThreadPoolExecutor(max_workers=1) as pool:
            reply = pool.submit(
                operator.request, "Check the gripper.", lambda: None, kind="verdict"
            )
            try:
                status = page.locator("#interactionStatus")
                playwright.expect(status).to_contain_text("Check the gripper.")
                release.set()
                playwright.expect(page.locator("#timeline .act")).to_have_text("move")
                playwright.expect(status).to_contain_text("Check the gripper.")
                field = page.locator("#chatInput")
                field.fill("/continue")
                field.press("Enter")
                assert reply.result(timeout=5) == "continue"
            finally:
                operator.close()
    finally:
        release.set()
        page.close()
