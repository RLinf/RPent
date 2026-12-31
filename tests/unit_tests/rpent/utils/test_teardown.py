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

"""Unit tests for the minimal stack-scoped teardown helper."""

from __future__ import annotations

import logging
import signal
import threading

import pytest

from rpent.utils.logging import get_logger
from rpent.utils.teardown import (
    CleanupError,
    GracefulTermination,
    TeardownStack,
    merge_interrupt,
    sigterm_guard,
)


def test_lifo_order_and_idempotence() -> None:
    events: list[str] = []
    stack = TeardownStack("test")
    stack.callback("first", lambda: events.append("first"))
    stack.callback("second", lambda: events.append("second"))
    stack.callback("third", lambda: events.append("third"))

    assert stack.closed is False
    assert stack.close() == []
    assert stack.closed is True
    assert events == ["third", "second", "first"]
    assert stack.close() == []
    assert events == ["third", "second", "first"]
    with pytest.raises(RuntimeError, match="already closed"):
        stack.callback("late", lambda: events.append("late"))


def test_default_logger_logs_cleanup_failures(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stack = TeardownStack("default-log")

    def _boom() -> None:
        raise RuntimeError("silent?")

    stack.callback("boom", _boom)

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        errors = stack.close()

    assert len(errors) == 1
    assert "default-log teardown boom failed" in caplog.text


def test_callback_rejected_while_closing() -> None:
    stack = TeardownStack("closing")

    def _register_during_close() -> None:
        assert stack.closed is False
        with pytest.raises(RuntimeError, match="closing"):
            stack.callback("nested", lambda: None)

    stack.callback("cb", _register_during_close)
    assert stack.close() == []
    assert stack.closed is True


def test_callback_validates_callable() -> None:
    stack = TeardownStack()
    with pytest.raises(TypeError, match="callable"):
        stack.callback("bad_fn", 123)  # type: ignore[arg-type]


def test_collects_exceptions_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    events: list[str] = []
    log = get_logger(__name__)
    stack = TeardownStack("job", logger=log)

    def _boom() -> None:
        raise RuntimeError("kapow")

    stack.callback("ok", lambda: events.append("ok"))
    stack.callback("boom", _boom)

    with caplog.at_level(logging.WARNING, logger=log.name):
        errors = stack.close()

    assert events == ["ok"]
    assert len(errors) == 1
    assert isinstance(errors[0], CleanupError)
    assert errors[0].name == "boom"
    assert str(errors[0]) == "boom: kapow"
    assert stack.errors == tuple(errors)
    assert stack.close() == errors
    assert "boom failed" in caplog.text


def test_reentrant_close_returns_without_recursing() -> None:
    events: list[str] = []
    stack = TeardownStack("reentrant")

    def _cb() -> None:
        events.append("cb")
        assert stack.close() == []

    stack.callback("outer", lambda: events.append("outer"))
    stack.callback("cb", _cb)
    assert stack.close() == []
    assert events == ["cb", "outer"]


def test_single_keyboard_interrupt_drains_all_then_reraises() -> None:
    events: list[str] = []
    ki = KeyboardInterrupt("first")
    stack = TeardownStack("ki")
    stack.callback("p1", lambda: events.append("p1"))

    def _interrupt() -> None:
        events.append("p2")
        raise ki

    stack.callback("p2", _interrupt)
    stack.callback("p3", lambda: events.append("p3"))

    with pytest.raises(KeyboardInterrupt) as exc_info:
        stack.close()
    assert exc_info.value is ki
    assert events == ["p3", "p2", "p1"]
    assert stack.close() == []
    assert events == ["p3", "p2", "p1"]


def test_second_keyboard_interrupt_stops_and_preserves_remaining() -> None:
    events: list[str] = []
    ki1 = KeyboardInterrupt("one")
    ki2 = KeyboardInterrupt("two")
    stack = TeardownStack("ki2")
    stack.callback("p1", lambda: events.append("p1"))

    def _raise_ki(exc: KeyboardInterrupt) -> None:
        events.append(str(exc))
        raise exc

    stack.callback("p2", lambda: _raise_ki(ki2))
    stack.callback("p3", lambda: _raise_ki(ki1))

    with pytest.raises(KeyboardInterrupt) as exc_info:
        stack.close()
    assert exc_info.value is ki1
    assert events == ["one", "two"]
    assert stack.closed is False

    assert stack.close() == []
    assert stack.closed is True
    assert events == ["one", "two", "p1"]


def test_second_interrupt_preserves_graceful_termination() -> None:
    gt = GracefulTermination(signal.SIGTERM)
    ki = KeyboardInterrupt("plain")

    # Earlier GracefulTermination is never downgraded by a second plain SIGINT.
    events_a: list[str] = []
    stack_a = TeardownStack("gt-first")
    stack_a.callback("p1", lambda: events_a.append("p1"))
    stack_a.callback("p2", lambda: (_ for _ in ()).throw(ki))
    stack_a.callback("p3", lambda: (_ for _ in ()).throw(gt))
    with pytest.raises(GracefulTermination) as exc_a:
        stack_a.close()
    assert exc_a.value is gt
    assert stack_a.closed is False
    assert stack_a.close() == []
    assert events_a == ["p1"]

    # Later GracefulTermination upgrades an earlier plain KeyboardInterrupt.
    events_b: list[str] = []
    stack_b = TeardownStack("gt-second")
    stack_b.callback("p1", lambda: events_b.append("p1"))
    stack_b.callback("p2", lambda: (_ for _ in ()).throw(gt))
    stack_b.callback("p3", lambda: (_ for _ in ()).throw(ki))
    with pytest.raises(GracefulTermination) as exc_b:
        stack_b.close()
    assert exc_b.value is gt
    assert stack_b.closed is False
    assert stack_b.close() == []
    assert events_b == ["p1"]


def test_merge_interrupt_priority_order() -> None:
    gt1 = GracefulTermination(signal.SIGTERM)
    gt2 = GracefulTermination(signal.SIGINT)
    ki1 = KeyboardInterrupt("one")
    ki2 = KeyboardInterrupt("two")
    err1 = RuntimeError("e1")
    err2 = ValueError("e2")

    assert merge_interrupt(None, None) is None
    assert merge_interrupt(None, ki1) is ki1
    assert merge_interrupt(ki1, None) is ki1
    assert merge_interrupt(ki1, ki2) is ki1
    assert merge_interrupt(ki1, gt1) is gt1
    assert merge_interrupt(gt1, ki1) is gt1
    assert merge_interrupt(gt1, gt2) is gt1
    assert merge_interrupt(err1, ki1) is ki1
    assert merge_interrupt(ki1, err1) is ki1
    assert merge_interrupt(err1, gt1) is gt1
    assert merge_interrupt(gt1, err1) is gt1
    assert merge_interrupt(err1, err2) is err1


def test_system_exit_drains_all_then_reraises() -> None:
    events: list[str] = []
    stack = TeardownStack("sysexit")
    stack.callback("p1", lambda: events.append("p1"))

    def _exit() -> None:
        events.append("p2")
        raise SystemExit(2)

    stack.callback("p2", _exit)
    stack.callback("p3", lambda: events.append("p3"))

    with pytest.raises(SystemExit) as exc_info:
        stack.close()
    assert exc_info.value.code == 2
    assert events == ["p3", "p2", "p1"]

    assert stack.close() == []
    assert events == ["p3", "p2", "p1"]


def test_context_manager_exit_interrupt_precedence(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gt = GracefulTermination(signal.SIGTERM)
    ki = KeyboardInterrupt("plain")
    se = SystemExit(2)
    err = RuntimeError("body boom")

    with caplog.at_level(logging.WARNING, logger="rpent.teardown"):
        # Preserves GracefulTermination when close() raises plain KeyboardInterrupt.
        stack_a = TeardownStack("gt-vs-ki")
        stack_a.callback("ki", lambda: (_ for _ in ()).throw(ki))
        with pytest.raises(GracefulTermination) as exc_a:
            with stack_a:
                raise gt
        assert exc_a.value is gt

        # Preserves GracefulTermination when close() raises SystemExit.
        stack_b = TeardownStack("gt-vs-se")
        stack_b.callback("se", lambda: (_ for _ in ()).throw(se))
        with pytest.raises(GracefulTermination) as exc_b:
            with stack_b:
                raise gt
        assert exc_b.value is gt

        # Escalates plain KeyboardInterrupt body to GracefulTermination from close().
        stack_c = TeardownStack("ki-vs-gt")
        stack_c.callback("gt", lambda: (_ for _ in ()).throw(gt))
        with pytest.raises(GracefulTermination) as exc_c:
            with stack_c:
                raise ki
        assert exc_c.value is gt

        # Escalates SystemExit body to GracefulTermination from close().
        stack_d = TeardownStack("se-vs-gt")
        stack_d.callback("gt", lambda: (_ for _ in ()).throw(gt))
        with pytest.raises(GracefulTermination) as exc_d:
            with stack_d:
                raise se
        assert exc_d.value is gt

        # Preserves RuntimeError when close() raises SystemExit.
        stack_e = TeardownStack("err-vs-se")
        stack_e.callback("se", lambda: (_ for _ in ()).throw(se))
        with pytest.raises(RuntimeError, match="body boom") as exc_e:
            with stack_e:
                raise err
        assert exc_e.value is err

    assert "Suppressed KeyboardInterrupt during gt-vs-ki teardown" in caplog.text
    assert "Suppressed SystemExit during gt-vs-se teardown" in caplog.text
    assert "Suppressed SystemExit during err-vs-se teardown" in caplog.text


def test_second_keyboard_interrupt_on_final_callback_marks_closed() -> None:
    ki1 = KeyboardInterrupt("one")
    ki2 = KeyboardInterrupt("two")
    stack = TeardownStack("ki2-final")
    stack.callback("last", lambda: (_ for _ in ()).throw(ki2))
    stack.callback("first", lambda: (_ for _ in ()).throw(ki1))

    with pytest.raises(KeyboardInterrupt) as exc_info:
        stack.close()
    assert exc_info.value is ki1
    assert stack.closed is True
    with pytest.raises(RuntimeError, match="already closed"):
        stack.callback("late", lambda: None)


def test_callback_rejected_after_partial_second_interrupt_teardown() -> None:
    events: list[str] = []
    ki1 = KeyboardInterrupt("one")
    ki2 = KeyboardInterrupt("two")
    stack = TeardownStack("partial-ki2")
    stack.callback("remaining", lambda: events.append("remaining"))
    stack.callback("p2", lambda: (_ for _ in ()).throw(ki2))
    stack.callback("p3", lambda: (_ for _ in ()).throw(ki1))

    with pytest.raises(KeyboardInterrupt) as exc_info:
        stack.close()
    assert exc_info.value is ki1
    assert stack.closed is False

    with pytest.raises(RuntimeError, match="already started closing"):
        stack.callback("late", lambda: events.append("late"))

    assert stack.close() == []
    assert stack.closed is True
    assert events == ["remaining"]


def test_context_manager_closes_on_exit_and_preserves_body_exception() -> None:
    events: list[str] = []
    with pytest.raises(ValueError, match="body boom"):
        with TeardownStack("cm") as stack:
            stack.callback("cleanup", lambda: events.append("cleanup"))
            raise ValueError("body boom")
    assert events == ["cleanup"]


def test_sigterm_guard_converts_and_restores_handler() -> None:
    original = signal.getsignal(signal.SIGTERM)
    with sigterm_guard() as received:
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        with pytest.raises(GracefulTermination) as exc_info:
            handler(signal.SIGTERM, None)
        assert isinstance(exc_info.value, KeyboardInterrupt)
        assert exc_info.value.signum == signal.SIGTERM
        assert received == [signal.SIGTERM]
    assert signal.getsignal(signal.SIGTERM) is original


def test_sigterm_guard_noop_on_worker_thread() -> None:
    outcome: list[list[int]] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            with sigterm_guard() as received:
                outcome.append(list(received))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=_worker)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert errors == []
    assert outcome == [[]]
