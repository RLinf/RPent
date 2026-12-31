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

"""Unit tests for slim ``RobotSession`` and ``open_robot_session``."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rpent.robots.base import open_robot_session
from rpent.robots.session import RobotSession


class _FakeToolkit:
    def __init__(self, log: list[str]) -> None:
        self._log = log
        self.mcp_servers: tuple[object, ...] = ()
        self.frozen = False

    def stop_calls(self) -> None:
        self._log.append("toolkit.stop_calls")

    def add_mcp_servers(self, servers: tuple[object, ...]) -> None:
        self._log.append("toolkit.add_mcp_servers")
        self.mcp_servers = servers

    def freeze(self) -> None:
        self._log.append("toolkit.freeze")
        self.frozen = True


def test_session_lifo_order_runs_stop_calls_first_and_is_idempotent() -> None:
    log: list[str] = []
    session = RobotSession(_FakeToolkit(log))  # type: ignore[arg-type]
    session.on_close("first", lambda: log.append("first"))
    session.on_close("second", lambda: log.append("second"))

    assert session.closed is False
    session.close()
    assert session.closed is True
    assert session.errors == ()
    assert log == ["toolkit.stop_calls", "second", "first"]

    session.close()
    assert log == ["toolkit.stop_calls", "second", "first"]


def test_session_default_logger_is_teardown() -> None:
    session = RobotSession(_FakeToolkit([]))  # type: ignore[arg-type]
    assert session._logger.name == "rpent.teardown"


def test_session_rejects_on_close_during_and_after_close() -> None:
    session = RobotSession(_FakeToolkit([]))  # type: ignore[arg-type]

    def _register_late() -> None:
        with pytest.raises(RuntimeError, match="closed or closing"):
            session.on_close("nested", lambda: None)

    session.on_close("hook", _register_late)
    session.close()
    with pytest.raises(RuntimeError, match="closed or closing"):
        session.on_close("after", lambda: None)


def test_session_fail_loud_on_normal_exit_with_multiple_errors() -> None:
    log: list[str] = []
    session = RobotSession(_FakeToolkit(log))  # type: ignore[arg-type]

    def _fail_first() -> None:
        log.append("fail_first")
        raise RuntimeError("cleanup one")

    def _fail_second() -> None:
        log.append("fail_second")
        raise ValueError("cleanup two")

    session.on_close("first", _fail_first)
    session.on_close("second", _fail_second)

    with pytest.raises(ValueError, match="cleanup two") as exc_info:
        with session:
            pass

    assert session.closed is True
    assert log == ["toolkit.stop_calls", "fail_second", "fail_first"]
    assert [name for name, _ in session.errors] == ["second", "first"]
    if hasattr(exc_info.value, "__notes__"):
        assert any("cleanup one" in note for note in exc_info.value.__notes__)


def test_session_stop_calls_error_captured_and_callbacks_still_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[str] = []
    toolkit = _FakeToolkit(log)
    toolkit.stop_calls = Mock(side_effect=RuntimeError("stop boom"))  # type: ignore[method-assign]
    session = RobotSession(toolkit, name="s_stop")  # type: ignore[arg-type]
    session.on_close("cleanup", lambda: log.append("cleanup"))

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        with pytest.raises(RuntimeError, match="stop boom"):
            session.close()

    assert session.closed is True
    assert log == ["cleanup"]
    assert [name for name, _ in session.errors] == ["toolkit.stop_calls"]
    assert "s_stop teardown toolkit.stop_calls failed" in caplog.text


def test_session_body_exception_preserved_over_cleanup_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[str] = []
    session = RobotSession(_FakeToolkit(log), name="s_body")  # type: ignore[arg-type]

    def _cleanup_boom() -> None:
        log.append("cleanup_boom")
        raise RuntimeError("cleanup boom")

    session.on_close("boom", _cleanup_boom)

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        with pytest.raises(KeyError, match="body boom"):
            with session:
                raise KeyError("body boom")

    assert session.closed is True
    assert log == ["toolkit.stop_calls", "cleanup_boom"]
    assert len(session.errors) == 1
    assert "s_body teardown boom failed" in caplog.text


def test_session_keyboard_interrupt_drains_remaining_callbacks_and_reraises() -> None:
    log: list[str] = []
    session = RobotSession(_FakeToolkit(log))  # type: ignore[arg-type]
    session.on_close("remaining", lambda: log.append("remaining"))
    session.on_close("ki", lambda: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c")))

    with pytest.raises(KeyboardInterrupt, match="ctrl-c"):
        with session:
            raise RuntimeError("body error")

    assert session.closed is True
    assert log == ["toolkit.stop_calls", "remaining"]

    with pytest.raises(RuntimeError, match="closed or closing"):
        session.on_close("late", lambda: log.append("late"))

    session.close()
    assert log == ["toolkit.stop_calls", "remaining"]


def test_session_stop_calls_keyboard_interrupt_drains_callbacks_and_reraises() -> None:
    log: list[str] = []
    toolkit = _FakeToolkit(log)
    toolkit.stop_calls = Mock(side_effect=KeyboardInterrupt("stop ctrl-c"))  # type: ignore[method-assign]
    session = RobotSession(toolkit)  # type: ignore[arg-type]
    session.on_close("first", lambda: log.append("first"))
    session.on_close("second", lambda: log.append("second"))

    with pytest.raises(KeyboardInterrupt, match="stop ctrl-c"):
        session.close()

    assert session.closed is True
    assert log == ["second", "first"]


def test_open_robot_session_attaches_mcp_and_freezes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []
    toolkit = _FakeToolkit(log)
    session = RobotSession(toolkit)  # type: ignore[arg-type]
    fake_robot = SimpleNamespace(open_session=Mock(return_value=session))
    monkeypatch.setattr("rpent.robots.base._resolve_robot", lambda name: fake_robot)

    config = SimpleNamespace(mcp_servers=("srv-a",))
    opened = open_robot_session("demo", config=config, extra=1)

    assert opened is session
    fake_robot.open_session.assert_called_once_with(config=config, extra=1)
    assert toolkit.mcp_servers == ("srv-a",)
    assert toolkit.frozen is True
    assert log == ["toolkit.add_mcp_servers", "toolkit.freeze"]


def test_open_robot_session_rejects_non_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_robot = SimpleNamespace(open_session=Mock(return_value=object()))
    monkeypatch.setattr("rpent.robots.base._resolve_robot", lambda name: fake_robot)

    with pytest.raises(TypeError, match="must return a RobotSession"):
        open_robot_session("demo")


@pytest.mark.parametrize("stage", ["add_mcp_servers", "freeze"])
def test_open_robot_session_rolls_back_on_init_failure(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    log: list[str] = []
    toolkit = _FakeToolkit(log)
    if stage == "add_mcp_servers":
        monkeypatch.setattr(
            toolkit, "add_mcp_servers", Mock(side_effect=RuntimeError("mcp boom"))
        )
    else:
        monkeypatch.setattr(
            toolkit, "freeze", Mock(side_effect=RuntimeError("freeze boom"))
        )
    session = RobotSession(toolkit)  # type: ignore[arg-type]
    session.on_close("cleanup", lambda: log.append("cleanup"))
    fake_robot = SimpleNamespace(open_session=Mock(return_value=session))
    monkeypatch.setattr("rpent.robots.base._resolve_robot", lambda name: fake_robot)

    config = SimpleNamespace(mcp_servers=("srv-a",))
    with pytest.raises(RuntimeError, match="boom"):
        open_robot_session("demo", config=config)

    assert session.closed is True
    assert log[-2:] == ["toolkit.stop_calls", "cleanup"]
