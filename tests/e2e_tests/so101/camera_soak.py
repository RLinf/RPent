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

import numpy as np

#: Wrist camera node used when ``--device`` is not given.
DEFAULT_DEVICE = "/dev/v4l/by-id/usb-icSpring_icspring_camera-video-index0"


def _report(label: str, frames: list[float], failures: list[float]) -> int:
    """Print the soak summary and return a process exit code."""
    if not frames:
        print(f"{label}: no frames at all in the window")
        return 1
    intervals = np.diff(frames) if len(frames) > 1 else np.array([0.0])
    print(
        f"{label}: {len(frames)} frames, {len(failures)} failures, "
        f"mean {1 / statistics.fmean(intervals) if intervals.any() else 0:.1f} fps, "
        f"worst gap {intervals.max() * 1000:.0f} ms"
    )
    if failures:
        print(f"  first failure at {failures[0] - frames[0]:.1f} s")
        print("  Intermittent: suspect the cable, an extension, or the port.")
        return 1
    print("  No failures. Link held for the whole window.")
    return 0


def soak_device(device: str, seconds: float) -> int:
    """Stream one camera directly and report every failed read."""
    import cv2

    capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not capture.isOpened():
        print(f"cannot open {device}; is another process holding it?")
        return 1
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    frames: list[float] = []
    failures: list[float] = []
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline:
            ok, _frame = capture.read()
            (frames if ok else failures).append(time.monotonic())
            if not ok:
                # A failed read leaves the device needing a reopen, as RLinf does.
                capture.release()
                capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
    finally:
        capture.release()
    return _report(f"device {device}", frames, failures)


def soak_endpoint(endpoint: str, seconds: float, sweep: bool) -> int:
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
    rest = np.asarray(state["joint_position"], dtype=np.float64)
    targets = [
        rest,
        rest + np.array([0.4, 0.0, 0.0, 0.0, 0.0]),
        rest + np.array([-0.4, 0.0, 0.0, 0.0, 0.0]),
    ]
    frames: list[float] = []
    failures: list[float] = []
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            try:
                polled = poller.call("env.get_raw_frames", timeout_s=10)
            except Exception:  # noqa: BLE001 - a dead server is a failure too
                polled = {}
            (frames if polled else failures).append(time.monotonic())
            time.sleep(0.05)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    deadline = time.monotonic() + seconds
    step = 0
    if sweep:
        client.call("env.go_to_rest", timeout_s=60)
        state = client.call("env.get_robot_state", timeout_s=10)
        rest = np.asarray(state["joint_position"], dtype=np.float64)
        targets = [
            rest,
            rest + np.array([0.4, 0.0, 0.0, 0.0, 0.0]),
            rest + np.array([-0.4, 0.0, 0.0, 0.0, 0.0]),
        ]
    try:
        while sweep and time.monotonic() < deadline:
            client.call(
                "env.goto_joints",
                args=(targets[step % len(targets)],),
                kwargs={"gripper": None},
                timeout_s=60,
            )
            step += 1
        while not sweep and time.monotonic() < deadline:
            time.sleep(0.2)
    finally:
        stop.set()
        thread.join(timeout=5)
        if sweep:
            client.call("env.go_to_rest", timeout_s=60)
    return _report(
        f"{endpoint}{' while sweeping the arm' if sweep else ', arm still'}",
        frames,
        failures,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--device",
        nargs="?",
        const=DEFAULT_DEVICE,
        help=f"camera node to stream directly (default {DEFAULT_DEVICE})",
    )
    source.add_argument("--endpoint", help="running SO-101 env server")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="with --endpoint, turn the shoulder back and forth during the soak",
    )
    args = parser.parse_args(argv)
    if args.endpoint is None:
        return soak_device(args.device or DEFAULT_DEVICE, args.seconds)
    return soak_endpoint(args.endpoint, args.seconds, args.sweep)


if __name__ == "__main__":
    raise SystemExit(main())
