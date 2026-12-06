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

"""Live SO-101 camera window for an operator watching a run.

The window reads the same env server as the planner and the VLA, so it needs
no extra camera handle and cannot steal frames from the control loop. It shows
the wrist camera at native resolution, the 128x128 centre crop the policy
receives, any external views, and the latest policy-mask preview written by a
masking task.

RPent starts this module automatically with a task when a display is available
(see ``SO101_RobotSpec.init_runtime``); pass ``--no-preview`` to the run to
turn it off. It can also be started by hand:

    python -m robots.so101.preview --env http://127.0.0.1:18200 \
      --mask-dir logs/<run>/policy_mask

Press ``q`` or Esc to close the window. A headless machine has no window; use
``view_env_state`` and the per-step images instead.
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from robots.so101.env_client import SO101EnvClient
from rpent.utils.rpc.http_rpc import HttpRpcClient

WINDOW = "SO-101 cameras (q to quit)"
MAIN_CAMERA = "wrist_1"
PANE_H = 480
WRIST_W = 640
EXTERNAL_W = 640
MASK_W = 256
LABEL_H = 24


def _label(pane: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(pane, (0, 0), (pane.shape[1], LABEL_H), (0, 0, 0), -1)
    cv2.putText(
        pane,
        text,
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    return pane


def _placeholder(text: str, width: int) -> np.ndarray:
    pane = np.full((PANE_H, width, 3), 32, np.uint8)
    cv2.putText(
        pane,
        text,
        (12, PANE_H // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )
    return pane


def _wrist_pane(image: np.ndarray, status: str) -> np.ndarray:
    height, width = image.shape[:2]
    if (width, height) == (WRIST_W, PANE_H):
        pane = image.copy()
    else:
        pane = cv2.resize(image, (WRIST_W, PANE_H), interpolation=cv2.INTER_LINEAR)
    return _label(pane, f"WRIST {width}x{height} native 1:1 {status}")


def _vla_pane(image: np.ndarray) -> np.ndarray:
    """The 128x128 centre crop the policy gets, shown at 2x."""
    crop = crop_like_rlinf(image, 128)
    inset = cv2.resize(crop, (MASK_W, MASK_W), interpolation=cv2.INTER_NEAREST)
    pane = np.full((PANE_H, MASK_W, 3), 32, np.uint8)
    pane[:MASK_W] = inset
    return _label(pane, "VLA input 128x128")


def _external_pane(frame: np.ndarray | None, status: str) -> np.ndarray:
    if frame is None:
        return _label(_placeholder("external view not configured", EXTERNAL_W), status)
    height, width = frame.shape[:2]
    if (width, height) == (EXTERNAL_W, PANE_H):
        pane = frame.copy()
    else:
        pane = cv2.resize(frame, (EXTERNAL_W, PANE_H), interpolation=cv2.INTER_LINEAR)
    return _label(pane, f"EXTERNAL {width}x{height} native 1:1 {status}")


def build_canvas(
    wrist: np.ndarray | None,
    external: np.ndarray | None,
    status: str,
    rate: float,
    age: float,
) -> np.ndarray:
    """Compose one frame; ``wrist is None`` means no frame arrived yet."""
    if wrist is None:
        panes = [_placeholder(status, WRIST_W)]
        if external is not None:
            panes.append(_external_pane(external, status))
        canvas = np.hstack(panes)
    else:
        panes = [_wrist_pane(wrist, status), _vla_pane(wrist)]
        if external is not None:
            panes.append(_external_pane(external, status))
        canvas = np.hstack(panes)
    text = f"{rate:4.1f} fps  {age:4.1f}s old"
    (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(
        canvas,
        text,
        (canvas.shape[1] - width - 10, canvas.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return canvas


def crop_like_rlinf(frame: np.ndarray, size: int = 128) -> np.ndarray:
    """Mirror ``SO101Env._crop_frame``: centre-crop to a square, then resize."""
    height, width, _ = frame.shape
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return cv2.resize(frame[top : top + side, left : left + side], (size, size))


def read_frames(env: SO101EnvClient) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the native wrist frame and the first external view, if any."""
    frames = env.get_raw_frames()
    if MAIN_CAMERA not in frames:
        raise RuntimeError(
            f"env server did not return {MAIN_CAMERA}; got {sorted(frames)}"
        )
    wrist = np.asarray(frames[MAIN_CAMERA], np.uint8)
    names = sorted(name for name in frames if name != MAIN_CAMERA)
    external = np.asarray(frames[names[0]], np.uint8) if names else None
    return wrist, external


def read_mask_preview(
    mask_dir: Path | None, max_age: float = 15.0
) -> np.ndarray | None:
    """The latest masked policy image, or ``None`` when absent or stale."""
    if mask_dir is None:
        return None
    latest = Path(mask_dir) / "latest.png"
    if not latest.is_file():
        return None
    if time.time() - latest.stat().st_mtime > max_age:
        return None
    image = cv2.imread(str(latest))
    if image is None:
        return None
    pane = np.full((PANE_H, MASK_W, 3), 32, np.uint8)
    pane[:MASK_W] = cv2.resize(image, (MASK_W, MASK_W), interpolation=cv2.INTER_NEAREST)
    return _label(pane, "POLICY MASK (VLA input)")


def _first_line(exc: BaseException) -> str:
    return str(exc).splitlines()[0][:80]


class FrameSource:
    """Fetch frames off the UI thread, reconnecting when the server goes away."""

    def __init__(self, url: str, interval: float) -> None:
        self._url = url
        self._interval = max(interval, 0.01)
        self._lock = threading.Lock()
        self._wrist: np.ndarray | None = None
        self._external: np.ndarray | None = None
        self._status = "starting"
        self._updated_at = 0.0
        self._failures = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="frames", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    def snapshot(self) -> tuple[np.ndarray | None, np.ndarray | None, str, float]:
        with self._lock:
            return self._wrist, self._external, self._status, self._updated_at

    def _publish(
        self,
        wrist: np.ndarray | None = None,
        external: np.ndarray | None = None,
        status: str | None = None,
    ) -> None:
        with self._lock:
            if wrist is not None:
                self._wrist = wrist
                self._external = external
                self._updated_at = time.monotonic()
            if status is not None:
                self._status = status

    def _run(self) -> None:
        env: SO101EnvClient | None = None
        while not self._stop.is_set():
            started = time.monotonic()
            if env is None:
                try:
                    env = SO101EnvClient(
                        HttpRpcClient(self._url), reset_on_connect=False
                    )
                except Exception as exc:  # noqa: BLE001 - keep the window alive
                    self._publish(status="waiting for env server")
                    print(f"env server not ready: {_first_line(exc)}")
                else:
                    self._failures = 0
                    self._publish(status="")
            else:
                try:
                    wrist, external = read_frames(env)
                except Exception as exc:  # noqa: BLE001 - keep the window alive
                    # A stale frame right after a camera reopen is normal; only
                    # reconnect when reads keep failing.
                    self._failures += 1
                    if self._failures == 1:
                        print(f"frame read failed: {_first_line(exc)}")
                    if self._failures >= 5:
                        print("reconnecting to the env server")
                        env = None
                        self._failures = 0
                        self._publish(status="env server lost, reconnecting")
                    else:
                        self._publish(status=f"frame read failed x{self._failures}")
                else:
                    self._failures = 0
                    self._publish(wrist=wrist, external=external, status="")
            self._stop.wait(max(0.0, self._interval - (time.monotonic() - started)))


def main() -> int:
    """Open the live window until the operator closes it."""
    parser = argparse.ArgumentParser(description="SO-101 live camera window")
    parser.add_argument("--env", default="http://127.0.0.1:18200")
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=None,
        help="run's policy_mask directory for the latest masked policy image",
    )
    parser.add_argument("--interval", type=float, default=0.1, help="frame interval, s")
    args = parser.parse_args()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, WRIST_W + MASK_W, PANE_H + 8)

    source = FrameSource(args.env, args.interval)
    source.start()
    frames_shown = 0
    shown_width = 0
    started = time.monotonic()
    last_updated = 0.0
    try:
        while True:
            wrist, external, status, updated_at = source.snapshot()
            if updated_at != last_updated:
                last_updated = updated_at
                frames_shown += 1
            now = time.monotonic()
            rate = frames_shown / max(now - started, 1e-6)
            age = now - updated_at if updated_at else 0.0
            canvas = build_canvas(wrist, external, status, rate, age)
            mask = read_mask_preview(args.mask_dir)
            if mask is not None:
                canvas = np.hstack([canvas, mask])
            if canvas.shape[1] != shown_width:
                shown_width = canvas.shape[1]
                cv2.resizeWindow(WINDOW, shown_width, canvas.shape[0])
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(50) & 0xFF
            if key in (27, ord("q")):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
