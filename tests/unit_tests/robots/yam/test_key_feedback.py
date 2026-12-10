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

import os
import struct
from pathlib import Path
from unittest.mock import Mock

import pytest

from robots.yam.key_feedback import observe_press


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        ([(38, 1), (38, 0)], True),
        ([(38, 1), (38, 2), (38, 0)], False),
        ([(38, 1), (46, 1), (46, 0), (38, 0)], False),
        ([(38, 1), (38, 0), (38, 1), (38, 0)], False),
        ([], False),
    ],
)
def test_local_press_window(pairs, expected):
    reader, writer = os.pipe()
    try:
        device = Path(f"/proc/self/fd/{reader}")
        emit = Mock(
            side_effect=lambda: os.write(
                writer,
                b"".join(
                    struct.pack("@llHHi", 0, 0, 1, code, value) for code, value in pairs
                ),
            )
        )
        assert observe_press(device, 38, emit, settle_seconds=0) == {
            "events": pairs,
            "matched": expected,
        }
        emit.assert_called_once_with()
    finally:
        os.close(reader)
        os.close(writer)
