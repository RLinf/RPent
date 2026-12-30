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

"""Unit tests for ``rpent.utils.lifecycle``."""

from __future__ import annotations

import logging
import signal
import threading
import time

import pytest

from rpent.utils.lifecycle import CleanupError, LifecycleScope, sigterm_guard


class _FakeResource:
    def __init__(self, log: list[str], label: str) -> None:
        self._log = log
        self._label = label
        self.not_callable = 42

    def close(self) -> None:
        self._log.append(f"{self._label}.close")

    def shutdown(self) -> None:
        self._log.append(f"{self._label}.shutdown")


# ---------------------------------------------------------------------------
# T-01: LIFO ordering, defer, dedupe_key, register guards, idempotent close
# ---------------------------------------------------------------------------


def test_lifo_order_defer_and_dedupe() -> None:
    log: list[str] = []
    scope = LifecycleScope("test")
    res_a = _FakeResource(log, "a")
    res_b = _FakeResource(log, "b")

    assert scope.defer(res_a) is res_a
    # Duplicate (obj, method) is ignored.
    assert scope.defer(res_a) is res_a
    # Same object with a different method is registered and runs.
    assert scope.defer(res_a, method="shutdown") is res_a
    assert scope.defer(res_b, name="custom-b") is res_b
    scope.register("manual-1", lambda: log.append("manual-1"), dedupe_key="k1")
    scope.register("manual-dup", lambda: log.append("manual-dup"), dedupe_key="k1")
    scope.register("manual-2", lambda: log.append("manual-2"))

    assert not scope.closed
    errors = scope.close()
    assert errors == []
    assert scope.closed
    assert scope.errors == ()
    assert log == [
        "manual-2",
        "manual-1",
        "b.close",
        "a.shutdown",
        "a.close",
    ]

    # Repeated close is idempotent and does not re-run callbacks.
    assert scope.close() == []
    assert len(log) == 5


def test_defer_fails_fast_on_missing_or_non_callable() -> None:
    scope = LifecycleScope("defer-err")
    res = _FakeResource([], "x")

    with pytest.raises(AttributeError):
        scope.defer(res, method="missing_method")

    with pytest.raises(TypeError, match="not callable"):
        scope.defer(res, method="not_callable")


def test_register_after_close_or_while_closing_raises() -> None:
    scope = LifecycleScope("guard")
    closing_error: list[BaseException] = []

    def _cb() -> None:
        try:
            scope.register("late", lambda: None)
        except BaseException as exc:
            closing_error.append(exc)

    scope.register("during", _cb)
    assert scope.close() == []
    assert len(closing_error) == 1
    assert isinstance(closing_error[0], RuntimeError)

    with pytest.raises(RuntimeError, match="closing or closed"):
        scope.register("after", lambda: None)


# ---------------------------------------------------------------------------
# T-02: Exception collection & CleanupError formatting
# ---------------------------------------------------------------------------


def test_exception_collection_and_format(caplog: pytest.LogCaptureFixture) -> None:
    log: list[str] = []
    scope = LifecycleScope("errs", logger=logging.getLogger("test.lifecycle"))

    scope.register("first", lambda: log.append("first"))
    scope.register(
        "boom-crit",
        lambda: (_ for _ in ()).throw(ValueError("bad value")),
        critical=True,
    )
    scope.register("middle", lambda: log.append("middle"))
    scope.register(
        "boom-noncrit",
        lambda: (_ for _ in ()).throw(RuntimeError("oops")),
    )

    with caplog.at_level(logging.WARNING, logger="test.lifecycle"):
        errors = scope.close()

    # Remaining callbacks still ran in LIFO order.
    assert log == ["middle", "first"]
    assert len(errors) == 2
    assert errors[0].name == "boom-noncrit"
    assert isinstance(errors[0].error, RuntimeError)
    assert errors[0].critical is False
    assert errors[0].format() == "boom-noncrit: RuntimeError: oops"

    assert errors[1].name == "boom-crit"
    assert isinstance(errors[1].error, ValueError)
    assert errors[1].critical is True
    assert errors[1].format() == "boom-crit: ValueError: bad value"

    # Snapshot property matches returned list and is immutable tuple.
    assert scope.errors == tuple(errors)
    assert isinstance(scope.errors, tuple)
    assert isinstance(errors[0], CleanupError)
    assert len(caplog.records) == 2


def test_cleanup_error_default_critical() -> None:
    err = CleanupError("res.close", RuntimeError("fail"))
    assert err.critical is False
    assert err.format() == "res.close: RuntimeError: fail"


# ---------------------------------------------------------------------------
# T-03: BaseException propagation & double KeyboardInterrupt escape hatch
# ---------------------------------------------------------------------------


def test_base_exception_runs_remaining_then_reraises() -> None:
    log: list[str] = []
    scope = LifecycleScope("base-exc")

    def _raise_exit() -> None:
        log.append("exit")
        raise SystemExit(7)

    scope.register("last", lambda: log.append("last"))
    scope.register("exit", _raise_exit)
    scope.register("first", lambda: log.append("first"))

    with pytest.raises(SystemExit) as exc_info:
        scope.close()

    assert exc_info.value.code == 7
    assert log == ["first", "exit", "last"]
    assert scope.closed
    assert len(scope.errors) == 1
    assert scope.errors[0].name == "exit"
    assert isinstance(scope.errors[0].error, SystemExit)


def test_normal_exit_double_keyboard_interrupt_aborts_remaining() -> None:
    log: list[str] = []
    scope = LifecycleScope("double-kb")

    def _kb(label: str) -> None:
        log.append(label)
        raise KeyboardInterrupt(label)

    scope.register("never-runs", lambda: log.append("never-runs"))
    scope.register("kb-2", lambda: _kb("kb-2"))
    scope.register("ok-mid", lambda: log.append("ok-mid"))
    scope.register("kb-1", lambda: _kb("kb-1"))

    with pytest.raises(KeyboardInterrupt, match="kb-1"):
        with scope:
            pass

    assert log == ["kb-1", "ok-mid", "kb-2"]
    assert scope.closed
    assert [e.name for e in scope.errors] == ["kb-1", "kb-2"]


def test_body_keyboard_interrupt_plus_one_callback_interrupt_aborts() -> None:
    log: list[str] = []
    scope = LifecycleScope("body-kb")

    def _kb_cb() -> None:
        log.append("kb-cb")
        raise KeyboardInterrupt("cb")

    scope.register("skipped", lambda: log.append("skipped"))
    scope.register("kb-cb", _kb_cb)
    scope.register("runs-first", lambda: log.append("runs-first"))

    with pytest.raises(KeyboardInterrupt, match="body"):
        with scope:
            raise KeyboardInterrupt("body")

    assert log == ["runs-first", "kb-cb"]
    assert scope.closed
    assert [e.name for e in scope.errors] == ["kb-cb"]


# ---------------------------------------------------------------------------
# T-04: Primary exception preservation in __exit__
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cleanup_exc",
    [RuntimeError("cleanup boom"), SystemExit(99), KeyboardInterrupt("cleanup kb")],
)
def test_primary_exception_preserved_over_cleanup_errors(
    cleanup_exc: BaseException,
) -> None:
    scope = LifecycleScope("primary")

    def _fail() -> None:
        raise cleanup_exc

    scope.register("fail", _fail)

    with pytest.raises(ValueError, match="primary boom"):
        with scope:
            raise ValueError("primary boom")

    assert scope.closed
    assert len(scope.errors) == 1
    assert scope.errors[0].error is cleanup_exc


# ---------------------------------------------------------------------------
# T-05: Concurrency & re-entrancy
# ---------------------------------------------------------------------------


def test_same_thread_reentrant_close_does_not_deadlock() -> None:
    log: list[str] = []
    reentrant_results: list[list[CleanupError]] = []
    scope = LifecycleScope("reentrant")

    def _reenter() -> None:
        log.append("enter")
        reentrant_results.append(scope.close())
        log.append("exit")

    scope.register("base", lambda: log.append("base"))
    scope.register("reenter", _reenter)

    errors = scope.close()
    assert errors == []
    assert reentrant_results == [[]]
    assert log == ["enter", "exit", "base"]


def test_cross_thread_concurrent_close_waits_and_returns_same_errors() -> None:
    started = threading.Event()
    release = threading.Event()
    scope = LifecycleScope("concurrent-close")

    def _slow_fail() -> None:
        started.set()
        release.wait(timeout=5.0)
        raise RuntimeError("shared failure")

    scope.register("slow", _slow_fail)

    results: dict[str, list[CleanupError]] = {}

    def _closer(tag: str) -> None:
        results[tag] = scope.close()

    t1 = threading.Thread(target=_closer, args=("t1",))
    t2 = threading.Thread(target=_closer, args=("t2",))
    t1.start()
    assert started.wait(timeout=5.0)
    t2.start()
    # Give t2 a moment to block inside _cond.wait().
    time.sleep(0.05)
    assert t2.is_alive()
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive()
    assert not t2.is_alive()
    assert len(results["t1"]) == 1
    assert results["t1"] == results["t2"]
    assert results["t1"][0].format() == "slow: RuntimeError: shared failure"


def test_concurrent_bidirectional_transfer_no_deadlock() -> None:
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def _worker(src: LifecycleScope, dst: LifecycleScope, iters: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(iters):
                src.transfer_to(dst)
        except BaseException as exc:
            errors.append(exc)

    a = LifecycleScope("a")
    b = LifecycleScope("b")
    a.register("r1", lambda: None, dedupe_key="k1")
    b.register("r2", lambda: None, dedupe_key="k2")

    t1 = threading.Thread(target=_worker, args=(a, b, 200))
    t2 = threading.Thread(target=_worker, args=(b, a, 200))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive()
    assert not t2.is_alive()
    assert errors == []


# ---------------------------------------------------------------------------
# T-06: Two-phase initialization() handoff & rollback
# ---------------------------------------------------------------------------


def test_initialization_transfers_to_parent_on_success() -> None:
    log: list[str] = []
    parent = LifecycleScope("parent")
    parent.register("parent-0", lambda: log.append("parent-0"))

    with parent.initialization("phase1") as child:
        child.register("c1", lambda: log.append("c1"), dedupe_key="shared")
        child.register("c2", lambda: log.append("c2"))
        # Self-transfer is a no-op.
        assert child.transfer_to(child) == 0

    # Child has nothing left to close.
    assert child.close() == []
    assert log == []

    # Duplicate key already in parent is skipped on transfer.
    with parent.initialization("phase2") as child2:
        child2.register("c1-dup", lambda: log.append("c1-dup"), dedupe_key="shared")
        child2.register("c3", lambda: log.append("c3"))

    assert parent.close() == []
    assert log == ["c3", "c2", "c1", "parent-0"]


def test_initialization_rolls_back_child_on_exception_and_interrupt() -> None:
    log: list[str] = []
    parent = LifecycleScope("parent")
    parent.register("parent-res", lambda: log.append("parent-res"))

    with pytest.raises(RuntimeError, match="init failed"):
        with parent.initialization("bad") as child:
            child.register("c1", lambda: log.append("c1"))
            child.register(
                "c2-fail",
                lambda: (_ for _ in ()).throw(ValueError("rollback err")),
            )
            raise RuntimeError("init failed")

    assert child.closed
    assert len(child.errors) == 1
    assert log == ["c1"]
    assert not parent.closed

    log.clear()
    with pytest.raises(KeyboardInterrupt, match="ctrl-c"):
        with parent.initialization("kb") as child_kb:
            child_kb.register("skipped", lambda: log.append("skipped"))
            child_kb.register(
                "kb-cb",
                lambda: (_ for _ in ()).throw(KeyboardInterrupt("cb")),
            )
            raise KeyboardInterrupt("ctrl-c")

    assert child_kb.closed
    assert log == []
    assert not parent.closed

    assert parent.close() == []
    assert log == ["parent-res"]


def test_initialization_into_closed_parent_rolls_back_child() -> None:
    log: list[str] = []
    parent = LifecycleScope("parent")
    parent.close()

    with pytest.raises(RuntimeError, match="closing or closed"):
        with parent.initialization("late") as child:
            child.register("c1", lambda: log.append("c1"))
            child.register("c2", lambda: log.append("c2"))

    assert child.closed
    assert log == ["c2", "c1"]


# ---------------------------------------------------------------------------
# T-07: sigterm_guard
# ---------------------------------------------------------------------------


def test_sigterm_guard_main_thread_installs_and_restores() -> None:
    previous = signal.getsignal(signal.SIGTERM)
    received: list[int] = []

    with sigterm_guard(received.append) as installed:
        assert installed is True
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)

    assert received == [signal.SIGTERM]
    assert signal.getsignal(signal.SIGTERM) == previous

    # Also restores on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with sigterm_guard(received.append) as installed:
            assert installed is True
            raise RuntimeError("boom")

    assert signal.getsignal(signal.SIGTERM) == previous


def test_sigterm_guard_worker_thread_is_noop() -> None:
    previous = signal.getsignal(signal.SIGTERM)
    result: list[bool] = []
    handler_during: list[object] = []

    def _worker() -> None:
        with sigterm_guard(lambda _s: None) as installed:
            result.append(installed)
            handler_during.append(signal.getsignal(signal.SIGTERM))

    t = threading.Thread(target=_worker)
    t.start()
    t.join(timeout=5.0)

    assert not t.is_alive()
    assert result == [False]
    assert handler_during == [previous]
    assert signal.getsignal(signal.SIGTERM) == previous


def test_broken_logger_still_records_errors_and_runs_remaining() -> None:
    class _BrokenLogger:
        def warning(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            raise OSError("log handler broke")

    log: list[str] = []
    scope = LifecycleScope("broken-log", logger=_BrokenLogger())  # type: ignore[arg-type]

    def _boom_exc() -> None:
        log.append("boom-exc")
        raise ValueError("regular")

    def _boom_base() -> None:
        log.append("boom-base")
        raise SystemExit(3)

    scope.register("last", lambda: log.append("last"))
    scope.register("boom-base", _boom_base)
    scope.register("middle", lambda: log.append("middle"))
    scope.register("boom-exc", _boom_exc)

    with pytest.raises(SystemExit) as exc_info:
        scope.close()

    assert exc_info.value.code == 3
    assert log == ["boom-exc", "middle", "boom-base", "last"]
    assert scope.closed
    assert [e.name for e in scope.errors] == ["boom-exc", "boom-base"]
    assert isinstance(scope.errors[0].error, ValueError)
    assert isinstance(scope.errors[1].error, SystemExit)


def test_sigterm_guard_skips_restore_when_previous_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, object]] = []

    def _fake_signal(sig: int, handler: object) -> object:
        calls.append((sig, handler))
        return None

    monkeypatch.setattr(signal, "signal", _fake_signal)
    with sigterm_guard(lambda _s: None) as installed:
        assert installed is True

    assert len(calls) == 1
    assert calls[0][0] == signal.SIGTERM
