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

"""Sign in to the DeepSeek Harness ChatGPT route using a device code."""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import TextIO

from rpent.install.require import MissingComponentError, require
from rpent.planner.deepseek_config import redact_diagnostics, require_dsh_versions

_MARKER = "RPENT_DSH_LOGIN "


def _read_events(
    stream: TextIO, events: queue.Queue[str | None], diagnostics: deque[str]
) -> None:
    try:
        for line in stream:
            if line.startswith(_MARKER):
                events.put(line[len(_MARKER) :])
            else:
                diagnostics.append(redact_diagnostics(line.rstrip())[:500])
    finally:
        events.put(None)


def login(dsh_home: Path, *, timeout_s: float = 960) -> bool:
    """Authorize ChatGPT access and retain the grant in the DSH credential store.

    Args:
        dsh_home: Explicit Harness home shared with subsequent planner runs.
        timeout_s: Maximum elapsed seconds for runtime startup and device login.

    Returns:
        Whether the Harness confirmed that it stored the new grant.

    Raises:
        ValueError: If the timeout is not positive.
        RuntimeError: If the runtime exits or cannot complete authorization.
        TimeoutError: If authorization does not finish before the deadline.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("--timeout-s must be a finite positive number")
    runtime = require("infra-dsh", "deepseek_harness_runtime")
    require_dsh_versions()

    dsh_home = dsh_home.expanduser().resolve()
    dsh_home.mkdir(parents=True, mode=0o700, exist_ok=True)
    plugin = Path(__file__).resolve().parents[1] / "planner" / "deepseek_login.mjs"
    env = os.environ.copy()
    env["DSH_HOME"] = str(dsh_home)
    env["DSH_PRIMARY_RUNTIME"] = ""
    env["DSH_TELEMETRY_DISABLED"] = "1"
    with tempfile.TemporaryDirectory(prefix="rpent-dsh-login-") as temporary:
        patch = Path(temporary) / "login.patch.json"
        patch.write_text(
            json.dumps(
                [
                    {"id": "agent-loop", "config": {"agents": []}},
                    {"id": "session-telemetry-otel", "disabled": True},
                    {"id": "llm-pi-ai", "config": {"providers": {"openai-codex": {}}}},
                    {"insert": [{"id": "rpent-login", "name": str(plugin)}]},
                ]
            )
        )
        process = subprocess.Popen(
            [
                *runtime.resolve_bundled_launch_args(),
                "--profile",
                "sdk",
                "--patch",
                str(patch),
            ],
            cwd=temporary,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        events: queue.Queue[str | None] = queue.Queue()
        diagnostics: deque[str] = deque(maxlen=8)
        assert process.stderr is not None
        reader = threading.Thread(
            target=_read_events,
            args=(process.stderr, events, diagnostics),
            name="dsh-login-stderr",
            daemon=True,
        )
        reader.start()
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    line = events.get(timeout=min(remaining, 0.5))
                except queue.Empty:
                    continue
                if line is None:
                    try:
                        exit_code = process.wait(timeout=min(remaining, 0.2))
                    except subprocess.TimeoutExpired:
                        exit_code = "still running"
                    detail = "\n".join(diagnostics)
                    raise RuntimeError(
                        "DeepSeek Harness exited before authorization "
                        f"(exit status: {exit_code})"
                        + (f"\n{detail}" if detail else "")
                    )
                event = json.loads(line)
                if event.get("event") == "device_code":
                    print(f"Open {event['url']}", flush=True)
                    print(f"Enter code: {event['code']}", flush=True)
                elif event.get("event") == "settled":
                    return event.get("status") == "authorized"
                elif event.get("event") == "error":
                    code = event.get("code")
                    if code == "AUTH_FLOW_UNAVAILABLE":
                        raise RuntimeError(
                            "DeepSeek Harness could not find the openai-codex "
                            "sign-in method (AUTH_FLOW_UNAVAILABLE)."
                        )
                    if code == "DEVICE_CODE_UNAVAILABLE":
                        raise RuntimeError(
                            "The provider did not offer device-code sign-in "
                            "(DEVICE_CODE_UNAVAILABLE)."
                        )
                    raise RuntimeError(
                        "DeepSeek Harness authorization failed "
                        f"({event.get('name')}: {event.get('code')})"
                    )
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stdin is not None:
                process.stdin.close()
            reader.join(timeout=1)
            process.stderr.close()
        detail = "\n".join(diagnostics)
        raise TimeoutError(
            f"DeepSeek Harness login timed out (exit status after cleanup: {process.returncode})"
            + (f"\n{detail}" if detail else "")
        )


def main() -> int:
    """Run the ``rpent-dsh-login`` console command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dsh-home",
        default=os.environ.get("DSH_HOME"),
        help="Harness credential home; defaults to DSH_HOME and must be explicit",
    )
    parser.add_argument("--timeout-s", type=float, default=960)
    args = parser.parse_args()
    if not args.dsh_home or not args.dsh_home.strip():
        parser.error("pass --dsh-home or set DSH_HOME")
    try:
        authorized = login(Path(args.dsh_home), timeout_s=args.timeout_s)
    except MissingComponentError as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Login interrupted.\n")
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if not authorized:
        parser.exit(1, "Authorization cancelled.\n")
    print("Authorized. Reuse this --dsh-home when configuring Harness clients.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
