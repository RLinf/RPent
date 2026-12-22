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

"""Wrist-camera link soak test for the SO-101.

Two modes, both run by hand (pytest does not collect this file):

``--device``
    Stream the camera directly with OpenCV for a while and report the frame
    rate and every read failure. Use it to check the cable, the extension and
    the port without the robot stack running.

``--endpoint``
    Ask a running environment server for its cached native-resolution frames
    while moving the arm, which is how the preview sees them. If frames go
    missing exactly when the wrist moves, the link is intermittent rather than
    the software being slow. Stop the preview window first so only this client
    polls.

Examples::

    python -m tests.e2e_tests.so101.camera_soak --device /dev/video2 --seconds 60
    python -m tests.e2e_tests.so101.camera_soak --endpoint http://127.0.0.1:18200 \\
        --seconds 60 --sweep
"""

from __future__ import annotations

import argparse
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np


def _emit(lines: list[str], directory: Path | None) -> None:
    """Print report lines and save them under ``directory`` when given."""
    for line in lines:
        print(line)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "report.txt").write_text("\n".join(lines) + "\n")


def _report(
    label: str,
    frames: list[float],
    failures: list[float],
    *,
    directory: Path | None = None,
    errors: list[str] | None = None,
) -> int:
    """Print the soak summary and return a process exit code."""
    errors = errors or []
    lines: list[str] = []
    if not frames:
        lines.append(f"{label}: no frames at all in the window")
        code = 1
    else:
        intervals = np.diff(frames) if len(frames) > 1 else np.array([0.0])
        lines.append(
            f"{label}: {len(frames)} frames, {len(failures)} failures, "
            f"mean {1 / statistics.fmean(intervals) if intervals.any() else 0:.1f} fps, "
            f"worst gap {intervals.max() * 1000:.0f} ms"
        )
        if failures:
            lines.append(f"  first failure at {failures[0] - frames[0]:.1f} s")
            lines.append(
                "  Intermittent: suspect the cable, an extension, or the port."
            )
            code = 1
        elif errors:
            code = 1
        else:
            lines.append("  No failures. Link held for the whole window.")
            code = 0
    for error in errors:
        lines.append(f"  motion error: {error}")
    _emit(lines, directory)
    return code


def _open_device(device: str, cv2: object) -> object | None:
    capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return capture


def soak_device(device: str, seconds: float, *, directory: Path | None = None) -> int:
    """Stream one camera directly and report every failed read."""
    import cv2

    capture = _open_device(device, cv2)
    if capture is None:
        message = f"cannot open {device}; is another process holding it?"
        _emit([message], directory)
        return 1
    frames: list[float] = []
    failures: list[float] = []
    errors: list[str] = []
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline:
            ok, _frame = capture.read()
            (frames if ok else failures).append(time.monotonic())
            if not ok:
                # A failed read leaves the device needing a reopen, as RLinf does.
                capture.release()
                capture = _open_device(device, cv2)
                if capture is None:
                    errors.append(f"could not reopen {device}")
                    break
    finally:
        if capture is not None:
            capture.release()
    return _report(
        f"device {device}", frames, failures, directory=directory, errors=errors
    )


def soak_endpoint(
    endpoint: str, seconds: float, sweep: bool, *, directory: Path | None = None
) -> int:
    """Poll cached frames while optionally moving the arm, and report gaps.

    Polling runs in its own thread so a move does not hide the frames that
    arrive during it: the point of the sweep is to see whether the link drops
    exactly while the wrist turns.
    """
    import threading

    from rpent.utils.rpc.http_rpc import HttpRpcClient

    client = HttpRpcClient(endpoint)
    # A separate client for polling: one client serialises requests, so a
    # multi-second move would otherwise starve the frame samples.
    poller = HttpRpcClient(endpoint)
    state = client.call("env.get_robot_state", timeout_s=10)
    if isinstance(state, dict) and state.get("error"):
        label = f"{endpoint}{' while sweeping the arm' if sweep else ', arm still'}"
        return _report(
            label,
            [],
            [],
            directory=directory,
            errors=[str(state["error"])],
        )
    rest = np.asarray(state["joint_position"], dtype=np.float64)
    targets = [
        rest,
        rest + np.array([0.4, 0.0, 0.0, 0.0, 0.0]),
        rest + np.array([-0.4, 0.0, 0.0, 0.0, 0.0]),
    ]
    frames: list[float] = []
    failures: list[float] = []
    errors: list[str] = []
    stop = threading.Event()

    def move(method: str, args: tuple = (), kwargs: dict | None = None) -> str | None:
        result = client.call(method, args=args, kwargs=kwargs, timeout_s=60)
        if isinstance(result, dict) and result.get("ok") is False:
            return f"{method} refused: {result.get('refused') or 'no reason'}"
        return None

    def poll() -> None:
        while not stop.is_set():
            try:
                polled = poller.call("env.get_raw_frames", timeout_s=10)
            except Exception:  # noqa: BLE001 - a dead server is a failure too
                polled = {}
            (frames if polled else failures).append(time.monotonic())
            time.sleep(0.05)

    if sweep:
        error = move("env.go_to_rest")
        if error:
            label = f"{endpoint} while sweeping the arm"
            return _report(label, [], [], directory=directory, errors=[error])
        state = client.call("env.get_robot_state", timeout_s=10)
        if isinstance(state, dict) and state.get("error"):
            return _report(
                f"{endpoint} while sweeping the arm",
                [],
                [],
                directory=directory,
                errors=[str(state["error"])],
            )
        rest = np.asarray(state["joint_position"], dtype=np.float64)
        targets = [
            rest,
            rest + np.array([0.4, 0.0, 0.0, 0.0, 0.0]),
            rest + np.array([-0.4, 0.0, 0.0, 0.0, 0.0]),
        ]
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    deadline = time.monotonic() + seconds
    step = 0
    try:
        while sweep and time.monotonic() < deadline:
            error = move(
                "env.goto_joints",
                args=(targets[step % len(targets)],),
                kwargs={"gripper": None},
            )
            if error:
                errors.append(error)
                break
            step += 1
        while not sweep and time.monotonic() < deadline:
            time.sleep(0.2)
    finally:
        stop.set()
        thread.join(timeout=5)
        if sweep:
            error = move("env.go_to_rest")
            if error:
                errors.append(error)
    return _report(
        f"{endpoint}{' while sweeping the arm' if sweep else ', arm still'}",
        frames,
        failures,
        directory=directory,
        errors=errors,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--device", help="camera node to stream directly")
    source.add_argument("--endpoint", help="running SO-101 env server")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="with --endpoint, turn the shoulder back and forth during the soak",
    )
    parser.add_argument("--out", default="logs/camera_soak")
    args = parser.parse_args(argv)
    directory = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.endpoint is None:
        return soak_device(args.device, args.seconds, directory=directory)
    return soak_endpoint(args.endpoint, args.seconds, args.sweep, directory=directory)


if __name__ == "__main__":
    raise SystemExit(main())
