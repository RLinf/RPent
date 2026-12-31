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

"""Background cancellation watchers for stdin/TUI queues and Dashboard sessions."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.dashboard.interaction import DashboardInteractionPort

logger = get_logger("stateless.planner")

_CANCEL_ONLY_TOKENS = frozenset({"/interrupt", "/stop", "/cancel"})


def _cancel_tokens() -> frozenset[str]:
    from rpent.utils.terminal_input import QUIT_TOKENS as tui_quit_tokens

    return _CANCEL_ONLY_TOKENS | tui_quit_tokens


def _start_input_queue_watcher(
    input_queue: queue.Queue[str | None],
    *,
    stop_event: threading.Event,
    on_cancel: Callable[[], None],
) -> tuple[threading.Event, threading.Thread]:
    """Watch stdin/TUI queue for EOF (``None``) or quit/interrupt commands."""
    watcher_stop = threading.Event()
    cancel_tokens = _cancel_tokens()

    def _watch() -> None:
        while not watcher_stop.is_set() and not stop_event.is_set():
            try:
                item = input_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                on_cancel()
                return
            stripped = item.strip()
            first_token = stripped.split(None, 1)[0].lower() if stripped else ""
            if first_token in cancel_tokens:
                on_cancel()
                return
            logger.info(
                "Stateless mode ignores interactive follow-up input %r; "
                "use /interrupt or EOF to cancel.",
                item[:64],
            )

    thread = threading.Thread(
        target=_watch,
        name="stateless-input-watcher",
        daemon=True,
    )
    thread.start()
    return watcher_stop, thread


def _start_dashboard_interaction_watcher(
    dashboard_interaction: DashboardInteractionPort,
    *,
    stop_event: threading.Event,
    on_cancel: Callable[[], None],
    on_interrupt_claimed: Callable[[], None] | None = None,
) -> tuple[threading.Event, threading.Thread | None]:
    """Watch Dashboard interaction port for stop, replacement, or interrupt signals."""
    watcher_stop = threading.Event()

    def _should_cancel() -> bool:
        if dashboard_interaction.task_replacement_requested:
            return True
        if dashboard_interaction.planner_activity == "ended":
            return True
        if dashboard_interaction.claim_interrupt_request():
            if on_interrupt_claimed is not None:
                on_interrupt_claimed()
            return True
        return False

    def _watch() -> None:
        version = dashboard_interaction.interaction_version
        while not watcher_stop.is_set() and not stop_event.is_set():
            if _should_cancel():
                on_cancel()
                return
            try:
                version = dashboard_interaction.wait_for_interaction_change(
                    version, timeout=0.1
                )
            except Exception as exc:
                logger.warning("Stateless dashboard watcher failed: %s", exc)
                watcher_stop.wait(0.1)

    if _should_cancel():
        on_cancel()
        return watcher_stop, None

    thread = threading.Thread(
        target=_watch,
        name="stateless-dashboard-watcher",
        daemon=True,
    )
    thread.start()
    return watcher_stop, thread


def _stop_watcher(
    watcher_stop: threading.Event | None,
    watcher_thread: threading.Thread | None,
    *,
    join_timeout_s: float = 0.2,
) -> None:
    """Signal a watcher to stop and join its thread with a bounded timeout."""
    if watcher_stop is not None:
        watcher_stop.set()
    if watcher_thread is not None:
        watcher_thread.join(timeout=join_timeout_s)
