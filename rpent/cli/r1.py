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

"""Serve one simulator for R1 sessions."""

from __future__ import annotations

import argparse
import math
import queue
import signal
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from functools import partial
from typing import Any


class _SimulatorThread(Executor):
    """Run native operations on the process main thread, including Kit startup.

    As with MainThreadServeMixin, the transport runs on a background thread.
    Keep HTTP health checks responsive during long simulator resets.
    """

    def __init__(self):
        self._pending: queue.SimpleQueue = queue.SimpleQueue()

    def submit(self, fn, /, *args, **kwargs) -> Future:
        future = Future()
        self._pending.put((future, partial(fn, *args, **kwargs)))
        return future

    def serve(self, server: Any) -> None:
        """Drive the simulator until the HTTP server finishes its lifespan."""
        previous = {
            sig: signal.signal(sig, server.handle_exit)
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            with ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rpent-http"
            ) as pool:
                transport = pool.submit(server.run)
                transport.add_done_callback(lambda _: self._pending.put(None))
                while (item := self._pending.get()) is not None:
                    future, operation = item
                    if not future.set_running_or_notify_cancel():
                        continue
                    try:
                        future.set_result(operation())
                    except BaseException as exc:
                        future.set_exception(exc)
                transport.result()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main() -> None:
    """Serve one simulator instance using the selected robot's episode factory."""
    parser = argparse.ArgumentParser(prog="rpent-r1")
    commands = parser.add_subparsers(required=True)
    serve = commands.add_parser("serve", help="Run a single simulator endpoint")
    serve.add_argument("--robot", required=True, help="Robot with R1 tools")
    serve.add_argument(
        "--host", default="127.0.0.1", help="Bind address on a trusted network"
    )
    serve.add_argument("--port", required=True, type=int)
    serve.add_argument(
        "--session-timeout",
        type=float,
        default=600.0,
        metavar="SECONDS",
        help="Close abandoned sessions after this idle time",
    )
    serve.add_argument(
        "--sam3-endpoint", help="Existing HTTP or socket endpoint for segmentation"
    )
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("--port must be between 1 and 65535")
    if not math.isfinite(args.session_timeout) or args.session_timeout <= 0:
        parser.error("--session-timeout must be finite and positive")

    import uvicorn

    from rpent.r1.server import create_app
    from rpent.robots.base import enumerate_robots, get_robot_spec

    if args.robot not in enumerate_robots():
        parser.error(f"Unknown robot {args.robot!r}")
    spec = get_robot_spec(args.robot)
    if spec.open_episode is None or spec.is_real_robot:
        parser.error(f"{args.robot} does not provide simulated R1 episodes")
    simulator = _SimulatorThread()
    app = create_app(
        args.robot,
        spec.open_episode,
        timeout_s=args.session_timeout,
        executor=simulator,
        sam3_endpoint=args.sam3_endpoint,
    )
    simulator.serve(
        uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, workers=1))
    )


if __name__ == "__main__":
    main()
