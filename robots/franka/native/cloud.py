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

"""Launch the Franka Lento worker from the robot host over SSH."""

import argparse
import json
import math
import os
import select
import shlex
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from robots.franka.native import wire
from robots.franka.native.server import open_native
from rpent.utils.rpc.http_rpc import _from_json, _NumpyEncoder
from rpent.utils.rpc.rpc_facade import make_error_response


def worker_command(args, path):
    """Build the GPU-side RPent command without forwarding hardware flags."""
    command = [
        ".venv-franka-real/bin/rpent",
        "--robot",
        "franka",
        "--robot-config",
        args.worker_config,
        "--env-endpoint",
        "unix:" + path,
        "--planner",
        "stateless",
        "--policy-mode",
        "code",
        "--stateless-backend",
        "api",
        "--no-am",
        "--ruainfer-url",
        args.ruainfer_url,
        "--franka-task=" + args.franka_task,
        "--async-observer" if args.async_observer else "--no-async-observer",
    ]
    if args.async_observer:
        if args.observer_mid_act:
            command.extend(
                [
                    "--observer-mid-act-poll-interval-s",
                    str(args.observer_mid_act_poll_interval_s),
                    "--observer-mid-act-min-steps",
                    str(args.observer_mid_act_min_steps),
                ]
            )
        else:
            command.append("--no-observer-mid-act")
    if args.franka_reference_image:
        command.extend(["--franka-reference-image", args.franka_reference_image])
    return command


@contextmanager
def ssh(args, command, *, terminal):
    """Own one outbound SSH child for the duration of this run."""
    remote = (
        f"cd {shlex.quote(args.worker_root)} && "
        'export PATH="$PWD/.venv-franka-real/bin:$HOME/.local/bin:$PATH" '
        'OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}" && exec ' + shlex.join(command)
    )
    child = subprocess.Popen(
        [
            "ssh",
            "-t" if terminal else "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=3",
            "--",
            args.worker,
            remote,
        ],
        stdin=None if terminal else subprocess.PIPE,
        stdout=None if terminal else subprocess.PIPE,
    )
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
        child.wait()
        if not terminal:
            child.stdin.close()
            child.stdout.close()


def serve(channel, worker, facade, *, overlap=True):
    """Dispatch ordinary calls in order, with independent observation and stop lanes."""
    write_lock = threading.Lock()
    failed = threading.Event()
    closing = threading.Event()

    last_meta = None

    def send(payload):
        try:
            with write_lock:
                if closing.is_set():
                    return
                view = memoryview(payload)
                while view:
                    view = view[os.write(channel.stdin.fileno(), view) :]
        except OSError:
            if not closing.is_set():
                failed.set()

    def observation(seq):
        nonlocal last_meta
        try:
            result = facade._dispatch("env.get_observation", (), {})
            meta = facade._dispatch("env.get_camera_meta", (), {})
            signature = json.dumps(meta, sort_keys=True, cls=_NumpyEncoder)
            response = {"ok": True, "result": result}
            if signature != last_meta:
                response["calibration"] = meta
            data = wire.FULL.encode(seq, response)
            last_meta = signature
            return data
        except Exception as exc:
            return wire.FULL.encode(seq, make_error_response(exc))

    def reply(seq, method, args, kwargs):
        if method == "env.get_observation" and not args and not kwargs:
            send(observation(seq))
            return
        try:
            result = facade._dispatch(
                method, tuple(_from_json(args)), _from_json(kwargs)
            )
            response = {"ok": True, "result": result}
            if (
                overlap
                and method
                in {
                    "env.move_delta",
                    "env.move_pose",
                    "env.rotate_delta",
                    "env.set_gripper",
                }
                and isinstance(result, dict)
                and result.get("ok") is True
                and result.get("command_completed") is True
                and result.get("target_reached", True) is True
                and not any(
                    result.get(k)
                    for k in ("aborted", "interrupted", "recovery", "error")
                )
            ):
                response["preview"] = True
            codec = wire.LIVE if method == "env.get_live_frames" else wire.FULL
            payload = codec.encode(seq, response)
        except Exception as exc:
            send(wire.FULL.encode(seq, make_error_response(exc)))
            return
        send(payload)
        # Start capturing at the confirmed endpoint while the worker processes
        # the receipt. Never wait for a second round trip to request this view.
        if response.get("preview") and not failed.is_set() and not closing.is_set():
            send(observation(-seq))

    eof = False
    buf = b""
    with (
        ThreadPoolExecutor(1) as actions,
        ThreadPoolExecutor(1) as frames,
        ThreadPoolExecutor(1) as stops,
    ):
        try:
            while worker.poll() is None and not failed.is_set():
                if not select.select([channel.stdout], [], [], 0.2)[0]:
                    continue
                data = os.read(channel.stdout.fileno(), 65536)
                if not data:
                    eof = True
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    seq, method, args, kwargs = json.loads(line)
                    pool = {
                        "env.abort_motion": stops,
                        "env.get_live_frames": frames,
                    }.get(method, actions)
                    pool.submit(reply, seq, method, args, kwargs)
                if len(buf) > 65536:
                    raise ValueError("Oversized Franka request")
        finally:
            closing.set()
            facade._backend.abort_motion()
            facade._backend.shutdown()
            if eof and channel.wait(timeout=5) != 0:
                failed.set()
            if channel.poll() is None:
                channel.terminate()
    if failed.is_set():
        raise ConnectionError("Lost Franka RPC channel")
    return worker.wait(timeout=10)


def parse_args(argv=None):
    """Parse robot-side options and the worker's inference settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, help="SSH host or configured alias")
    parser.add_argument(
        "--worker-root",
        default="RPent",
        help="Remote checkout relative to SSH home or absolute",
    )
    parser.add_argument("--worker-config", default="~/franka-native.yaml")
    parser.add_argument(
        "--robot-config", type=Path, default=Path.home() / "franka-native.yaml"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs") / datetime.now().strftime("%Y%m%d-%H%M%S_franka_native"),
    )
    parser.add_argument("--ruainfer-url", default="http://127.0.0.1:8080")
    parser.add_argument("--franka-task", required=True)
    parser.add_argument("--franka-record-femto", action="store_true")
    parser.add_argument("--franka-pen-calibration", type=Path)
    parser.add_argument("--franka-board-z-m", type=float)
    parser.add_argument(
        "--franka-reference-image", help="Reference image on the worker"
    )
    parser.add_argument(
        "--async-observer", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--observer-mid-act", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--observer-mid-act-poll-interval-s", type=float, default=0.1)
    parser.add_argument("--observer-mid-act-min-steps", type=int, default=1)
    parser.add_argument(
        "--franka-observation-overlap",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    if not args.worker or args.worker.startswith("-") or not args.franka_task.strip():
        parser.error("Provide an SSH host and a nonempty task")
    interval = args.observer_mid_act_poll_interval_s
    if (
        not math.isfinite(interval)
        or interval < 0
        or args.observer_mid_act_min_steps < 1
    ):
        parser.error("Invalid observer interval or minimum step count")
    return args


def _relay_path(hello: str) -> str:
    if not hello:
        raise ConnectionError(
            f"Expected worker relay {wire.VERSION!r}, got EOF. Check SSH and the remote Python environment."
        )
    if not hello.startswith(wire.VERSION + " "):
        raise ConnectionError(
            f"Expected worker relay {wire.VERSION!r}, got {hello!r}. Check RPent versions on both hosts."
        )
    path = hello.split(" ", 1)[1]
    if not path.startswith("/") or not path.endswith("/env.sock"):
        raise ConnectionError("Expected a private worker socket")
    return path


def main():
    """Keep operator input on the worker TTY and data on a separate pipe."""
    args = parse_args()
    if not sys.stdin.isatty():
        raise SystemExit("Run from an operator terminal")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with ssh(
        args,
        [".venv-franka-real/bin/python", "-m", "robots.franka.native.stream"],
        terminal=False,
    ) as channel:
        if not select.select([channel.stdout], [], [], 30)[0]:
            raise TimeoutError("Worker relay did not start")
        path = _relay_path(
            channel.stdout.readline(512).decode(errors="replace").strip()
        )
        print(f"Franka hardware logs: {args.output_dir.resolve()}")
        with (
            open_native(args) as facade,
            ssh(args, worker_command(args, path), terminal=True) as worker,
        ):
            return serve(
                channel, worker, facade, overlap=args.franka_observation_overlap
            )


if __name__ == "__main__":
    raise SystemExit(main())
