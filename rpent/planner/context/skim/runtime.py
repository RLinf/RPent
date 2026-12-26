# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""An owned Skim process keeps model loading cancellable by the planner."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from rpent.evaluation.result import write_json_atomic
from rpent.tools import Toolkit, ToolResult
from rpent.utils.daemon import ProcessDaemon, watch_parent_death
from rpent.utils.logging import get_logger

from .config import SkimConfig


class SkimProcess:
    """Own a proxy and CPU encoder for one Codex session, using main's daemon."""

    def __init__(
        self,
        config: SkimConfig,
        robot: str,
        *,
        log_path: Path,
        toolkit: Toolkit | None = None,
        capture_dir: Path | None = None,
    ) -> None:
        self.config, self.robot = config, robot
        self.toolkit = toolkit
        self.log_path, self.capture_dir = log_path, capture_dir
        self.stats: list[dict[str, Any]] = []
        self._results = 0
        self._stop_lock = asyncio.Lock()
        self._daemon: ProcessDaemon | None = None
        self._directory: TemporaryDirectory | None = None

    def observe_result(self, result: ToolResult) -> None:
        """Record MCP evidence in the session-private directory before the next turn."""
        from .evidence import publish_result

        if self._directory is not None:
            path = Path(self._directory.name) / f"result-{self._results}.json"
            try:
                if publish_result(path, result):
                    self._results += 1
            except (OSError, TypeError, ValueError):
                get_logger("skim").warning("Cannot record MCP evidence", exc_info=True)

    async def start(self, *, cancelled: Callable[[], bool] | None = None) -> str | None:
        """Wait for readiness inside the caller's timeout and cancellation scope."""
        self._directory = TemporaryDirectory(prefix="rpent-skim-")
        try:
            root = Path(self._directory.name)
            ready = root / "ready.json"
            write_json_atomic(root / "config.json", asdict(self.config))
            cmd = [
                sys.executable,
                "-m",
                __name__,
                "--config",
                str(root / "config.json"),
                "--robot",
                self.robot,
                "--ready",
                str(ready),
                "--stats",
                str(root / "stats.json"),
                "--parent-watch",
            ]
            # The child does not inherit the parent's parsed robot configuration.
            from rpent.robots import get_robot_spec

            factory = get_robot_spec(self.robot).skim_adapter
            adapter = factory() if factory else None
            ranges = getattr(adapter, "action_ranges", None)
            names = getattr(adapter, "reference_tools", set)()
            if self.toolkit is not None and any(
                self.toolkit.get_tool(name) is not None for name in names
            ):
                from .cache_prefix import tool_reference

                reference = tool_reference(self.toolkit.list_tools(), names)
                write_json_atomic(root / "reference.json", reference)
            if ranges:
                cmd.extend(["--action-ranges", json.dumps(ranges)])
            if self.capture_dir is not None:
                cmd.extend(["--capture-dir", str(self.capture_dir.resolve())])
            daemon = ProcessDaemon(
                "skim", cmd, log_path=str(self.log_path), prepend_rlinf=False
            )
            self._daemon = daemon
            daemon.start()
            while True:
                if self._daemon is None:
                    raise asyncio.CancelledError
                if cancelled is not None and cancelled():
                    await self.stop()
                    return None
                if daemon.poll() is not None:
                    raise RuntimeError(
                        f"Skim process exited during startup; see {self.log_path}"
                    )
                if ready.is_file():
                    return json.loads(ready.read_text(encoding="utf-8"))["url"]
                await asyncio.sleep(0.05)
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        """Stop only the owned process, then release temporary configuration."""
        async with self._stop_lock:
            daemon, self._daemon = self._daemon, None
            try:
                if daemon is not None:
                    await asyncio.to_thread(daemon.stop, timeout=1.0)
                if self._directory is not None:
                    stats = Path(self._directory.name) / "stats.json"
                    if stats.exists():
                        self.stats = json.loads(stats.read_text(encoding="utf-8"))[
                            "requests"
                        ]
            finally:
                if self._directory is not None:
                    self._directory.cleanup()
                    self._directory = None


async def _serve(args: argparse.Namespace) -> None:
    from rpent.install.require import require
    from rpent.robots import get_robot_spec

    from .capture import ForwardedRequests
    from .strategy import SkimSelectionStrategy

    require("infra-skim", "websockets.asyncio.client")
    from .proxy import SkimProxy

    factory = get_robot_spec(args.robot).skim_adapter
    if factory is None:
        raise ValueError(f"Robot {args.robot!r} has no Skim observation adapter")
    config = SkimConfig.from_file(args.config)
    if not config.selects_history:
        raise ValueError("Skim proxy requires at least one active history channel")
    adapter = factory()
    if args.action_ranges:
        adapter.action_ranges = {
            key: tuple(value) for key, value in json.loads(args.action_ranges).items()
        }
    root = Path(args.config).parent
    reference = root / "reference.json"
    strategy = SkimSelectionStrategy(
        config,
        adapter,
        evidence_dir=root,
        tool_reference=json.loads(reference.read_text(encoding="utf-8"))
        if reference.exists()
        else None,
    )
    capture = ForwardedRequests(Path(args.capture_dir)) if args.capture_dir else None
    proxy = SkimProxy(strategy, stats_path=Path(args.stats), capture=capture)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    with contextlib.closing(
        watch_parent_death(lambda: loop.call_soon_threadsafe(stop.set))
    ):
        start = time.perf_counter()
        strategy.features.warmup()
        proxy.warmup_s = time.perf_counter() - start
        async with proxy.serve() as url:
            write_json_atomic(Path(args.ready), {"url": url})
            await stop.wait()


def main() -> None:
    """Run the planner-owned proxy process; public task options remain on RPent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--ready", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--capture-dir")
    parser.add_argument("--action-ranges")
    parser.add_argument("--parent-watch", action="store_true", required=True)
    asyncio.run(_serve(parser.parse_args()))


if __name__ == "__main__":
    main()
