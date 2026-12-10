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

"""Serve synchronized RealSense RGB-D and passive ARX5 J6 feedback on the edge."""

from __future__ import annotations

import argparse
import json
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from itertools import product
from pathlib import Path
from threading import Condition, Event
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from robots.arx5.motion import make_kinematics
from robots.arx5.observation import CAMERAS, ArxConfig, CameraConfig
from rpent.utils.logging import get_logger

logger = get_logger("arx5.cameras")


@dataclass
class _Frame:
    rgb: np.ndarray
    depth: np.ndarray
    metadata: dict

    @property
    def stamp(self) -> float:
        return self.metadata["host_exposure_ns"] / 1e9


class _Capture:
    def __init__(self) -> None:
        self.changed = Condition()
        self.frames = {camera: deque(maxlen=4) for camera in CAMERAS}
        self.poses = {side: deque(maxlen=12) for side in ("left", "right")}

    def add(self, buffer: deque, value) -> None:
        with self.changed:
            buffer.append(value)
            self.changed.notify_all()

    def select(self) -> tuple[dict, dict, float]:
        deadline = time.monotonic() + 0.5
        with self.changed:
            while (now := time.monotonic()) < deadline:
                groups = [
                    [
                        frame
                        for frame in self.frames[camera]
                        if 0 <= now - frame.stamp <= 0.35
                    ]
                    for camera in CAMERAS
                ]
                latest, best = -1.0, None
                for triplet in product(*groups):
                    stamps = [frame.stamp for frame in triplet]
                    skew_ms = (max(stamps) - min(stamps)) * 1000
                    if skew_ms > 50 or min(stamps) <= latest:
                        continue
                    wrists = dict(zip(("left", "right"), triplet[1:], strict=True))
                    if not all(self.poses.values()):
                        continue
                    poses = {
                        side: min(
                            self.poses[side],
                            key=lambda pose: abs(
                                pose["state"]["observed_at_s"] - frame.stamp
                            ),
                        )
                        for side, frame in wrists.items()
                    }
                    if any(
                        abs(poses[side]["state"]["observed_at_s"] - frame.stamp) > 0.10
                        for side, frame in wrists.items()
                    ):
                        continue
                    latest = min(stamps)
                    best = (dict(zip(CAMERAS, triplet, strict=True)), poses, skew_ms)
                if best is not None:
                    return best
                self.changed.wait(deadline - now)
        raise RuntimeError("No synchronized RealSense and J6 observation")


def _read_camera(
    capture: _Capture, name: str, profile: CameraConfig, stop: Event
) -> None:
    import pyrealsense2 as rs

    width, height = profile.size
    depth_size = profile.depth_size or ((640, 480) if name == "head" else profile.size)
    config = rs.config()
    config.enable_device(profile.serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, 15)
    config.enable_stream(rs.stream.depth, *depth_size, rs.format.z16, 15)
    while not stop.is_set():
        pipeline = rs.pipeline()
        started = False
        try:
            pipeline.start(config)
            started = True
            align = rs.align(rs.stream.color)
            while not stop.is_set():
                pair = pipeline.wait_for_frames(3500)
                offset = time.monotonic_ns() - time.time_ns()
                pair = align.process(pair)
                color, depth = pair.get_color_frame(), pair.get_depth_frame()
                if not color or not depth:
                    continue
                if any(
                    frame.get_frame_timestamp_domain()
                    != rs.timestamp_domain.global_time
                    for frame in (color, depth)
                ):
                    continue
                color_stamp, depth_stamp = color.get_timestamp(), depth.get_timestamp()
                if abs(color_stamp - depth_stamp) > 30:
                    continue
                intr = color.profile.as_video_stream_profile().get_intrinsics()
                frame = _Frame(
                    np.asanyarray(color.get_data()).copy(),
                    np.asanyarray(depth.get_data()).copy(),
                    {
                        "size": [width, height],
                        "serial": profile.serial,
                        "color_timestamp_ms": color_stamp,
                        "depth_timestamp_ms": depth_stamp,
                        "timestamp_domain": "global_time",
                        "depth_timestamp_domain": "global_time",
                        "host_exposure_ns": round(color_stamp * 1e6) + offset,
                        "depth_scale_m": depth.get_units(),
                        "depth_aligned_to": "color",
                        "intrinsics": {
                            "fx": intr.fx,
                            "fy": intr.fy,
                            "cx": intr.ppx,
                            "cy": intr.ppy,
                            "model": str(intr.model).split(".")[-1],
                            "coeffs": list(intr.coeffs),
                        },
                    },
                )
                capture.add(capture.frames[name], frame)
        except RuntimeError as exc:
            logger.warning("%s camera unavailable: %s", name, exc)
            with capture.changed:
                capture.frames[name].clear()
            stop.wait(1)
        finally:
            if started:
                with suppress(RuntimeError):
                    pipeline.stop()


def _listen_j6(
    capture: _Capture, side: str, channel: str, arm_type: int, stop: Event
) -> None:
    import can
    from bimanual.core.model import get_arm_model
    from bimanual.hardware.can_bus import CANBus
    from bimanual.hardware.motors import make_motor

    model = get_arm_model({"type": arm_type})
    kinematics = make_kinematics(arm_type)
    # The SDK decoder registers callbacks but never opens its transmit path.
    decoder = CANBus(channel)
    motors = [
        make_motor(joint.motor_type, joint.motor_id, decoder) for joint in model.joints
    ]
    last = 0.0
    with can.Bus(
        interface="socketcan",
        channel=channel,
        ignore_config=True,
        receive_own_messages=False,
    ) as receiver:
        while not stop.is_set():
            packet = receiver.recv(0.05)
            if (
                packet is None
                or not packet.is_rx
                or packet.is_error_frame
                or packet.is_extended_id
            ):
                continue
            stamp = packet.timestamp + time.monotonic() - time.time()
            for callback in decoder._subs.get(packet.arbitration_id, ()):
                callback(packet.arbitration_id, bytes(packet.data), stamp)
            now = time.monotonic()
            if now - last < 0.02:
                continue
            feedback = [motor.feedback for motor in motors]
            if any(
                value.error or not 0 <= now - value.ts <= 0.03 for value in feedback
            ):
                continue
            angles = np.array(
                [
                    joint.direction * value.position
                    for joint, value in zip(model.joints, feedback, strict=True)
                ]
            )
            pose = kinematics.fk_xyzrpy(angles)
            capture.add(
                capture.poses[side],
                {
                    "arm": side,
                    "tcp_frame": f"{side}_sdk_zero",
                    "can_port": channel,
                    "state": {
                        "observed_at_s": float(
                            np.mean([value.ts for value in feedback])
                        ),
                        "tcp_xyz_m": pose[:3].tolist(),
                        "tcp_quaternion_xyzw": Rotation.from_euler("xyz", pose[3:])
                        .as_quat()
                        .tolist(),
                    },
                },
            )
            last = now


def _snapshot(capture: _Capture) -> bytes:
    frames, poses, skew_ms = capture.select()
    with BytesIO() as output:
        with ZipFile(output, "w") as archive:
            for camera, frame in frames.items():
                with BytesIO() as rgb:
                    Image.fromarray(frame.rgb).save(rgb, format="PNG", compress_level=1)
                    archive.writestr(f"{camera}-rgb.png", rgb.getvalue())
                archive.writestr(
                    f"{camera}-depth.u16.zlib",
                    zlib.compress(frame.depth.astype("<u2", copy=False).tobytes(), 1),
                )
            for side, pose in poses.items():
                archive.writestr(
                    f"pico-{side}-pose.json", json.dumps(pose, allow_nan=False)
                )
            archive.writestr(
                "capture.json",
                json.dumps(
                    {
                        "observation_id": f"arx-{time.time_ns()}",
                        "sync_clock": "realsense_global_time",
                        "color_skew_ms": skew_ms,
                        "views": {
                            camera: frame.metadata for camera, frame in frames.items()
                        },
                    }
                ),
            )
        return output.getvalue()


class _SnapshotHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, capture: _Capture, token: str | None, **kwargs) -> None:
        self._capture, self._token = capture, token
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        """Return one synchronized triplet with a short acquisition deadline."""
        if self.path != "/snapshot":
            self.send_error(404)
            return
        if self._token is not None and not compare_digest(
            self.headers.get("Authorization", "").encode(), self._token.encode()
        ):
            self.send_error(403)
            return
        try:
            payload = _snapshot(self._capture)
        except RuntimeError as exc:
            self.send_error(503, str(exc))
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> None:
    """Start a loopback snapshot server without claiming motor command ownership."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    for side in ("left", "right"):
        parser.add_argument(f"--{side}-can", required=True)
        parser.add_argument(f"--{side}-arm-type", type=int, choices=(0, 2), default=0)
    parser.add_argument("--port", type=int, default=55127)
    args = parser.parse_args()
    config = ArxConfig.load(args.config)
    token = None
    if config.snapshot_token_file is not None:
        secret = config.snapshot_token_file.read_text().strip()
        if not secret:
            raise ValueError("Snapshot token file is empty")
        token = f"Bearer {secret}"
    capture, stop = _Capture(), Event()
    handler = partial(_SnapshotHandler, capture=capture, token=token)
    with (
        ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server,
        ThreadPoolExecutor(max_workers=5) as pool,
    ):
        jobs = [
            pool.submit(_read_camera, capture, name, profile, stop)
            for name, profile in config.cameras.items()
        ]
        jobs += [
            pool.submit(
                _listen_j6,
                capture,
                side,
                getattr(args, f"{side}_can"),
                getattr(args, f"{side}_arm_type"),
                stop,
            )
            for side in ("left", "right")
        ]
        try:
            server.timeout = 0.2
            while True:
                for job in jobs:
                    if job.done():
                        job.result()
                server.handle_request()
        finally:
            stop.set()


if __name__ == "__main__":
    main()
