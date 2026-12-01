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
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock

import pytest

from rpent.dashboard.events import RunStartedEvent
from rpent.dashboard.server import DashboardServer
from rpent.dashboard.state import DashboardState
from rpent.tools import Toolkit, ToolResult, tool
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


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as driver:
        executable = (
            os.environ.get("CHROME_BIN")
            or shutil.which("google-chrome")
            or shutil.which("chromium")
            or driver.chromium.executable_path
        )
        if not Path(executable).is_file():
            pytest.skip("Dashboard browser tests require Chromium")
        browser = driver.chromium.launch(executable_path=executable)
        yield browser
        browser.close()


@pytest.mark.parametrize(
    "result,message,available",
    [
        (ToolResult(), "Executed", True),
        (ToolResult(data={"error": "target out of view"}), "target out of view", True),
        (ToolResult(execution_uncertain=True), "outcome is uncertain", False),
    ],
)
def test_manual_action_keeps_its_form_and_result(
    browser, tmp_path, result, message, available
):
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
    server = DashboardServer(state=state)
    page = browser.new_page()
    page.set_default_timeout(5000)
    try:
        page.goto(server.start())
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
        server._server.should_exit = True
