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

import base64
import unicodedata

E = "\x1b"


def col(hexcode, bg=False):
    return (
        E
        + "["
        + ("48" if bg else "38")
        + ";2;"
        + ";".join(str(x) for x in bytes.fromhex(hexcode))
        + "m"
    )


def pos(r, c):
    return f"{E}[{r};{c}H"


def cw(ch):
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def clean(s):
    return "".join(ch if ch.isprintable() else " " for ch in str(s))


def wrap(s, w):
    for line in str(s).splitlines():
        cur = ""
        n = 0
        for ch in clean(line):
            if n + cw(ch) > w:
                yield cur
                cur = ""
                n = 0
            cur += ch
            n += cw(ch)
        yield cur


def fit(s, w):
    s = next(wrap(s, w), "")
    return s + " " * (w - sum(map(cw, s)))


def encode(img):
    import cv2

    buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 83])[1]
    return base64.b64encode(buf).decode()


def image(r, c, w, h, data, *, preserve=True):
    return (
        pos(r, c)
        + f"{E}]1337;File=inline=1;width={w};height={h};preserveAspectRatio={int(preserve)}:"
        + data
        + "\a"
    )
