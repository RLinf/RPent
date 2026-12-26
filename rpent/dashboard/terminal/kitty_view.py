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

"""Inline Kitty graphics for the terminal dashboard."""

import base64
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence


@lru_cache(maxsize=2)
def frames(name):
    with Image.open(Path(__file__).with_name(name + ".gif")) as gif:
        return [
            cv2.cvtColor(np.asarray(f.convert("RGB")), cv2.COLOR_RGB2BGR)
            for f in ImageSequence.Iterator(gif)
        ]


def command(options, data=""):
    return "\033_G" + options + ";" + data + "\033\\"


def clear():
    return "".join(command(f"a=d,d=I,i={i},q=2") for i in range(101, 105))


class Pane:
    def __init__(self, first):
        self.first = first
        self.slot = 0

    def render(self, frame, x, y, w, h):
        # Upload into the hidden slot, then swap placements in one short write.
        old = self.first + self.slot
        self.slot ^= 1
        new = self.first + self.slot
        png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
        payload = base64.b64encode(png).decode("ascii")
        parts = []
        for start in range(0, len(payload), 4096):
            more = int(start + 4096 < len(payload))
            opts = f"a=t,f=100,i={new}," if not start else ""
            parts.append(command(opts + f"q=2,m={more}", payload[start : start + 4096]))
        parts.append(
            f"\033[?2026h\033[{y};{x}H"
            + command(f"a=p,i={new},p=1,c={w},r={h},C=1,q=2")
            + command(f"a=d,d=I,i={old},q=2")
            + "\033[?2026l"
        )
        return "".join(parts)


camera = Pane(101)
logo = Pane(103)
