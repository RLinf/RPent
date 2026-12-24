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

"""Attach to each 2F-85 without moving it and reuse its measured stroke."""

import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

from rlinf.robotics.parts.end_effectors.grippers.robotiq import (
    RobotiqGripper,
    _create_modbus_client,
)


class Robotiq2F85(RobotiqGripper):
    """Keep stroke, serial I/O and command completion on the owning Ray worker."""

    _stroke: tuple[int, int] | None = None
    _error = "Empty stroke has not been verified"

    @property
    def _stroke_path(self) -> Path:
        # The rig uses stable /dev/serial/by-id names, not ttyUSB enumeration.
        name = f"{Path(self._port).name}-{self._slave_id}.json"
        return Path.home() / ".local/state/rpent/robotiq" / name

    def _save_stroke(self, lo: int, hi: int) -> None:
        path = self._stroke_path
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "port": self._port,
            "slave_id": self._slave_id,
            "open_raw": lo,
            "closed_raw": hi,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n", encoding="utf-8")
        tmp.replace(path)

    def _load_stroke(self) -> tuple[int, int]:
        data = json.loads(self._stroke_path.read_text(encoding="utf-8"))
        if data["port"] != self._port or data["slave_id"] != self._slave_id:
            raise ValueError(f"Stroke record does not match {self._port}")
        lo, hi = data["open_raw"], data["closed_raw"]
        if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= 255:
            raise ValueError(f"Invalid saved stroke: {lo}..{hi}")
        return lo, hi

    def _open(self) -> Any:
        # RLinf's default _open deactivates the hand before reconnecting.
        self._claim.acquire()
        try:
            self._client = _create_modbus_client(self._port, self._baudrate)
            if not self._client.connect():
                raise ConnectionError(f"Cannot open Robotiq port {self._port}")
            params = inspect.signature(self._client.write_registers).parameters
            self._slave_kwarg = "device_id" if "device_id" in params else "slave"
        except BaseException:
            self._release(self._client)
            raise

        self._stroke = None
        self._activated = False
        try:
            status = self._status()
            self._stroke = self._load_stroke()
            self._feedback(status)
            self._is_open_flag = status["position_echo"] == 0 and status["gOBJ"] == 3
            self._activated = True
            self._error = ""
            self._logger.info("Attached to %s without moving the gripper", self._port)
        except Exception as exc:
            # Preserve the serial owner for an explicit empty-hand calibration.
            self._stroke = None
            self._error = f"Read-only attach failed on {self._port}: {exc}"
            self._logger.error(self._error)
        return self._client

    def _status(self) -> dict[str, int]:
        for attempt in range(4):
            status = self._read_status()
            if status is None:
                raise RuntimeError("Missing Robotiq status")
            # A first poll after idle can report the communication watchdog.
            # Retry reads only. Never replay a motion on a lost reply.
            if status["fault"] != 9 or attempt == 3:
                break
            time.sleep(0.08)
        if status["fault"]:
            raise RuntimeError(f"Robotiq fault 0x{status['fault']:02x}")
        if status["gACT"] != 1 or status["gSTA"] != 3:
            raise RuntimeError("Robotiq activation incomplete")
        return status

    def _wait(self, target: int | None) -> dict[str, int]:
        deadline = time.monotonic() + 5
        previous = None
        s = None
        while time.monotonic() < deadline:
            time.sleep(0.06)
            s = self._status()
            if target is None:
                # gSTA=3 can precede the automatic opening. gOBJ is not
                # meaningful until the first go-to command (gGTO=1).
                done = s["current"] == 0
            else:
                done = (
                    s["gGTO"] == 1 and s["position_echo"] == target and s["gOBJ"] != 0
                )
            key = (s["position"], s["gOBJ"])
            if done and key == previous:
                return s
            previous = key if done else None
        raise TimeoutError(
            f"Robotiq did not settle for target {target}, last status {s}"
        )

    def reactivate_empty(self) -> dict[str, Any]:
        """Recalibrate this empty hand once, after operator confirmation."""
        self._stroke = None
        self._activated = False
        try:
            # A failed or interrupted calibration invalidates the old endpoints.
            self._stroke_path.unlink(missing_ok=True)
            super()._activate()
            self._wait(None)
            self._goto(position=255, speed=0.3, force=0.0)
            closed = self._wait(255)
            if closed["gOBJ"] != 3:
                raise RuntimeError(f"Unexpected contact during empty close: {closed}")
            self._goto(position=0, speed=0.3, force=0.0)
            opened = self._wait(0)
            lo, hi = opened["position"], closed["position"]
            if opened["gOBJ"] != 3 or lo >= hi:
                raise RuntimeError(
                    f"Invalid empty stroke: open={opened}, closed={closed}"
                )
            self._save_stroke(lo, hi)
            self._stroke = (lo, hi)
            self._is_open_flag = True
            self._error = ""
        except Exception as exc:
            self._activated = False
            self._error = str(exc)
            self._logger.error("Stroke check failed on %s: %s", self._port, exc)
        return self.read_feedback()

    def _feedback(self, status: dict[str, int]) -> dict[str, Any]:
        if self._stroke is None:
            raise RuntimeError(self._error)
        lo, hi = self._stroke
        pos = status["position"]
        if not status["gGTO"]:
            raise RuntimeError("Missing go-to status, gripper feedback unconfirmed")
        obj = status["gOBJ"]
        # Keep the raw position even when it falls outside the calibrated span.
        # Only the opening estimate is bounded by the physical stroke.
        fraction = min(1.0, max(0.0, (hi - pos) / (hi - lo)))
        return {
            **status,
            "ok": True,
            "open_raw": lo,
            "closed_raw": hi,
            "width_m": self.max_width * fraction,
            "contact": {1: "opening", 2: "closing"}.get(obj),
        }

    def read_feedback(self) -> dict[str, Any]:
        """Read one fresh sample. Return failures as data across the Ray boundary."""
        try:
            return self._feedback(self._status())
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @property
    def position(self) -> float:
        """Return metres for RLinf observations, never the cached command."""
        return self.read_feedback().get("width_m", math.nan)

    def command_width(self, width_m: float) -> dict[str, Any]:
        """Send one request and return settled feedback, including any contact."""
        try:
            if self._stroke is None:
                raise RuntimeError(self._error)
            if not 0 <= width_m <= self.max_width:
                raise ValueError("Invalid 2F-85 opening")
            # Only the new command needs a matching go-to acknowledgement.
            self._status()
            lo, hi = self._stroke
            target = round(hi - (hi - lo) * width_m / self.max_width)
            if width_m == 0:
                super().close()
                target = 255
            elif width_m == self.max_width:
                super().open()
                target = 0
            else:
                self._goto(position=target, speed=0.3, force=0.5)
            return self._feedback(self._wait(target))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
