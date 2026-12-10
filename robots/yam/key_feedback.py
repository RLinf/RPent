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

"""Read one press on a dedicated local Linux keyboard."""

from __future__ import annotations

import os
import select
import struct
import time
from collections.abc import Callable
from pathlib import Path

_EVENT = struct.Struct("@llHHi")  # Linux input_event on the YAMBox native ABI.


def observe_press(
    device: Path,
    expected_code: int,
    press: Callable[[], None],
    *,
    settle_seconds: float = 0.2,
) -> dict:
    """Open the device before the bounded press/retract callback and collect its events."""
    if not 0 <= settle_seconds <= 2 or not 1 <= expected_code <= 0x2FF:
        raise ValueError(
            "expected a Linux key code and a settle interval of 0 to 2 seconds"
        )
    events = []
    with device.open("rb", buffering=0) as stream:
        os.set_blocking(stream.fileno(), False)
        press()
        deadline = time.monotonic() + settle_seconds
        while True:
            ready, _, _ = select.select(
                [stream], [], [], max(0, deadline - time.monotonic())
            )
            if not ready:
                break
            block = os.read(stream.fileno(), 64 * _EVENT.size)
            if not block or len(block) % _EVENT.size:
                raise OSError("incomplete keyboard event stream")
            for _, _, kind, code, value in _EVENT.iter_unpack(block):
                if kind == 0 and code == 3:
                    raise OSError("keyboard event queue overflow")
                if kind == 1:
                    events.append((code, value))
            if time.monotonic() >= deadline and len(block) == 64 * _EVENT.size:
                raise OSError("keyboard observation exceeded its bounded read window")
            if time.monotonic() >= deadline:
                break
    return {
        "events": events,
        "matched": events == [(expected_code, 1), (expected_code, 0)],
    }
