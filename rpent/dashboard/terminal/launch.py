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

"""Launch a private local Dashboard or attach to a running one."""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path


@contextmanager
def backend(args: list[str]) -> Iterator[str]:
    """Start the ordinary Dashboard command and stop only this child on exit."""
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "rpent.cli.main",
        "--dashboard",
        *args,
        "--dashboard-host",
        "127.0.0.1",
    ]
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / "dashboard.log"
        with log.open("wb") as output, log.open(errors="replace") as reader:
            child = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=output,
                start_new_session=True,
            )
            try:
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    line = reader.readline()
                    if line:
                        match = re.fullmatch(
                            r"Dashboard: (http://127\.0\.0\.1:\d+)", line.strip()
                        )
                        if match:
                            yield match[1]
                            if child.poll() not in (None, 0):
                                raise RuntimeError("Dashboard exited unexpectedly")
                            return
                        print(line.rstrip(), file=sys.stderr)
                    elif child.poll() is not None:
                        raise RuntimeError(f"Dashboard exited ({child.returncode})")
                    else:
                        time.sleep(0.05)
                raise RuntimeError("Dashboard startup timed out")
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                    child.wait()


def main(argv: list[str]) -> int:
    """Run a terminal client without altering legacy --tui behavior."""
    parser = argparse.ArgumentParser(
        prog="rpent tui",
        allow_abbrev=False,
        description="Attach with --connect URL or pass --robot NAME and standard Dashboard options.",
    )
    parser.add_argument(
        "--connect",
        metavar="URL",
        help="Attach to a trusted Dashboard (read only by default)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Allow commands on an attached Dashboard",
    )
    parser.add_argument(
        "--status", action="store_true", help="Print a snapshot and exit"
    )
    parser.add_argument(
        "--plain", action="store_true", help="Use a line prompt without graphics"
    )
    parser.add_argument("--no-intro", action="store_true", help="Skip the opening logo")
    args, rest = parser.parse_known_args(argv)
    if args.connect and rest:
        parser.error("Backend arguments require local launch")
    if not args.connect and not any(
        x.split("=")[0] in ("--robot", "--env") for x in rest
    ):
        parser.error("Specify --connect URL or --robot NAME")
    if not args.connect and (
        args.status or not sys.stdin.isatty() or not sys.stdout.isatty()
    ):
        parser.error("Local launch needs a terminal. Use --connect for snapshots.")
    plain = (
        args.plain
        or os.name != "posix"
        or os.getenv("TERM", "") in ("", "dumb", "unknown")
        or "utf" not in (sys.stdout.encoding or "").lower()
    )
    try:
        import httpx

        from .client import Client
        from .controls import Controls
        from .terminal_format import clean

        if not plain and not args.status:
            from .view import display
    except ImportError as exc:
        parser.error(f"{exc}. Install the tui extra.")
    try:
        with nullcontext(args.connect) if args.connect else backend(rest) as url:
            session = Client(url, interactive=args.interactive or not args.connect)
            try:
                if args.status or not sys.stdin.isatty() or not sys.stdout.isatty():
                    print(clean(session.state))
                elif plain:
                    ui = Controls(session)
                    try:
                        while not ui.done:
                            print(clean(ui.hint))
                            ui.submit(input("> ").strip())
                            while ui.job:
                                time.sleep(0.1)
                                ui.tick()
                            ui.tick()
                            for row in ui.info(ui.view):
                                print(clean(row))
                            print(clean(ui.note))
                    finally:
                        ui.close()
                else:
                    session.listen()
                    display(session, no_intro=args.no_intro)
            finally:
                session.close()
    except (KeyboardInterrupt, EOFError):
        return 0
    except (httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
        print(clean(exc), file=sys.stderr)
        return 1
    return 0
