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

"""Record controller feedback around native Cartesian faults, outside the servo thread."""

import json
import socket
import struct
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from rpent.utils.logging import get_logger


def motion_event(path: Path, event: str, **fields: Any) -> None:
    """Append a timestamped native motion event."""
    with path.open("a") as stream:
        stream.write(
            json.dumps({"event": event, "monotonic_ns": time.monotonic_ns(), **fields})
            + "\n"
        )


# Nominal FR3 FCI limits. Compare only consecutive 1 ms feedback samples.
JOINT_JERK = 9000.0
TRANSLATION_JERK = 10000.0
ROTATION_JERK = 8500.0


def sample(raw: Any) -> dict[str, Any]:
    """Extract feedback channels from a Franky controller sample."""
    acceleration = raw.O_ddP_EE_c
    return {
        "time_ms": raw.time.to_msec(),
        "q_rad": list(raw.q),
        "dq_rad_s": list(raw.dq),
        "ddq_d_rad_s2": list(raw.ddq_d),
        "linear_acceleration_c_m_s2": list(acceleration.linear),
        "angular_acceleration_c_rad_s2": list(acceleration.angular),
        "command_success_rate": raw.control_command_success_rate,
        "current_errors": str(raw.current_errors),
        "last_motion_errors": str(raw.last_motion_errors),
        "fault": any(
            getattr(raw.current_errors, k) is True
            for k in dir(raw.current_errors)
            if not k.startswith("_")
        ),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute derivative peaks using consecutive one-millisecond samples."""
    joint_peaks = np.zeros(7)
    linear_peak = angular_peak = 0.0
    pairs = 0
    for prev, cur in zip(rows, rows[1:]):
        if cur["time_ms"] - prev["time_ms"] != 1:
            continue
        pairs += 1
        for field, key in (
            ("ddq_d_rad_s2", "joint_jerk_rad_s3"),
            ("linear_acceleration_c_m_s2", "linear_jerk_m_s3"),
            ("angular_acceleration_c_rad_s2", "angular_jerk_rad_s3"),
        ):
            cur[key] = ((np.asarray(cur[field]) - prev[field]) * 1000.0).tolist()
        joint_peaks = np.maximum(joint_peaks, np.abs(cur["joint_jerk_rad_s3"]))
        linear_peak = max(linear_peak, np.linalg.norm(cur["linear_jerk_m_s3"]))
        angular_peak = max(angular_peak, np.linalg.norm(cur["angular_jerk_rad_s3"]))
    return {
        "samples": len(rows),
        "adjacent_1ms_pairs": pairs,
        "nonconsecutive_pairs": max(0, len(rows) - 1 - pairs),
        "peak_abs_joint_jerk_rad_s3_J1_to_J7": joint_peaks.tolist() if pairs else None,
        "observed_joints_at_or_above_9000_rad_s3": (
            np.flatnonzero(joint_peaks >= JOINT_JERK) + 1
        ).tolist()
        if pairs
        else None,
        "peak_linear_jerk_m_s3": float(linear_peak) if pairs else None,
        "peak_angular_jerk_rad_s3": float(angular_peak) if pairs else None,
        "nominal_limits": {
            "joint_rad_s3": JOINT_JERK,
            "linear_m_s3": TRANSLATION_JERK,
            "angular_rad_s3": ROTATION_JERK,
        },
    }


# Packed RobotState in libfranka 0.19.0 common/include/research_interface/robot/rbk_types.h.
# Bind incoming telemetry to the SDK state by controller timestamp AND vector values before use.
def decode_feedback(payload: bytes) -> dict[str, Any]:
    """Decode one packed libfranka 0.19 controller feedback payload."""
    acceleration = struct.unpack_from("<6f", payload, 1064)
    return {
        "time_ms": struct.unpack_from("<Q", payload)[0],
        "q_rad": list(struct.unpack_from("<7f", payload, 596)),
        "dq_rad_s": list(struct.unpack_from("<7f", payload, 652)),
        "ddq_d_rad_s2": list(struct.unpack_from("<7f", payload, 708)),
        "linear_acceleration_c_m_s2": list(acceleration[:3]),
        "angular_acceleration_c_rad_s2": list(acceleration[3:]),
        "command_success_rate": struct.unpack_from("<f", payload, 1373)[0],
        "fault": any(payload[1290:1331]),
    }


class MotionTrace:
    """Collect passive feedback for one native Cartesian trajectory."""

    def __init__(self, motion_log: Path, host: str) -> None:
        self.motion_log = motion_log
        self.packets = deque(maxlen=1024)
        self.checks = deque(maxlen=64)
        self.socket = None
        self.capture_error = None
        try:
            self.socket = socket.socket(
                socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_UDP
            )
            self.socket.connect(
                (
                    host,
                    0,
                )
            )  # Local peer filter only. Never sends a packet.
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            self.socket.setblocking(False)
        except (OSError, TypeError) as exc:
            self.capture_error = str(exc)
            self.close()

    def close(self) -> None:
        """Close the optional passive feedback socket."""
        if self.socket is not None:
            self.socket.close()
            self.socket = None

    def drain(self) -> None:
        """Read pending UDP feedback without blocking the motion owner."""
        if self.socket is None:
            return
        try:
            for _ in range(2048):
                packet = self.socket.recv(2048)
                start = (packet[0] & 15) * 4 + 8  # IPv4 header and UDP header
                if len(packet) == start + 1377:
                    self.packets.append(packet[start:])
        except BlockingIOError:
            pass
        except OSError as exc:
            self.capture_error = str(exc)
            self.close()

    def observe(self, raw: Any) -> None:
        """Record an SDK sample alongside pending controller packets."""
        self.checks.append(raw)
        self.drain()

    def feedback(self) -> tuple[str, list[dict[str, Any]]]:
        """Select validated UDP samples or fall back to SDK polling."""
        indexed = {raw.time.to_msec(): sample(raw) for raw in self.checks}
        packets = {struct.unpack_from("<Q", p)[0]: p for p in self.packets}
        for t in indexed.keys() & packets.keys():
            probe = decode_feedback(packets[t])
            if all(
                indexed[t][k] == probe[k]
                for k in (
                    "q_rad",
                    "dq_rad_s",
                    "ddq_d_rad_s2",
                    "linear_acceleration_c_m_s2",
                    "angular_acceleration_c_rad_s2",
                    "command_success_rate",
                )
            ):
                start = min(indexed)
                rows = [
                    decode_feedback(packets[k]) for k in sorted(packets) if k >= start
                ]
                return "fci_udp_verified", rows
        return "sdk_poll_only", [indexed[k] for k in sorted(indexed)]

    def write(self, error: BaseException | None, robot: Any) -> None:
        """Persist the measured feedback window after motion has stopped."""
        try:
            self.drain()
            if error is None:
                # Keep the successful path lightweight; no per-cycle JSON conversion.
                motion_event(
                    self.motion_log,
                    "native_feedback_window",
                    udp_packets=len(self.packets),
                    sdk_checks=len(self.checks),
                    capture_error=self.capture_error,
                )
                return
            source, rows = self.feedback()
            # Stop at the first controller fault; braking after the stop is a different trajectory.
            fault = next((i for i, row in enumerate(rows) if row["fault"]), None)
            end = len(rows) if fault is None else fault + 1
            rows = rows[max(0, end - 256) : end]
            details = summarize(rows)
            path = self.motion_log.with_name(f"franka_fault_{time.time_ns()}.json")
            if fault is not None:
                first = rows[-1]
                details["first_fault"] = {
                    k: first.get(k)
                    for k in (
                        "time_ms",
                        "ddq_d_rad_s2",
                        "joint_jerk_rad_s3",
                        "linear_acceleration_c_m_s2",
                        "linear_jerk_m_s3",
                        "angular_acceleration_c_rad_s2",
                        "angular_jerk_rad_s3",
                        "command_success_rate",
                    )
                }
            document = {
                "error": str(error),
                "source": source,
                "capture_error": self.capture_error,
                "udp_packets": len(self.packets),
                "summary": details,
                "feedback": rows,
                "first_fault_time_ms": rows[-1]["time_ms"]
                if fault is not None
                else None,
            }
            try:
                document["after_stop"] = sample(robot.state)
            except Exception as exc:
                document["after_stop_read_error"] = str(exc)
            with path.open("x") as stream:
                json.dump(document, stream, allow_nan=False)
            motion_event(
                self.motion_log,
                "motion_fault_trace",
                file=path.name,
                source=source,
                **details,
            )
        except Exception:
            get_logger("franka_fault_trace").exception(
                "Could not save Franka fault feedback"
            )
