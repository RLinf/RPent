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

"""Mouse-resizable terminal panes, stored separately from robot configuration."""

import json
import os
import tempfile
import time
from pathlib import Path


class Layout:
    def __init__(self):
        root = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state"
        self.path = Path(root) / "rpent" / "terminal-layout.json"
        self.width = self.height = None
        self.drag = self.click = self.bounds = None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for key in ("width", "height"):
                value = data.get(key) if isinstance(data, dict) else None
                if type(value) in (float, int) and 0 < value < 1:
                    setattr(self, key, value)
        except (OSError, ValueError):
            pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self.path.parent, delete=False, mode="w"
        ) as f:
            try:
                json.dump({"width": self.width, "height": self.height}, f)
                f.close()
                os.replace(f.name, self.path)
            finally:
                Path(f.name).unlink(missing_ok=True)

    def panes(self, cols, last, aspect):
        left = max(37, min(cols - 35, round(cols * (self.width or 0.53))))
        if self.height is None:
            height = min(round((cols - left - 3) / aspect), last - 10)
        else:
            height = min(round((last - 5) * self.height), last - 8)
        height = max(4, height)
        self.bounds = cols, last, left + 1, height + 5
        return left, height

    def pointer(self, button, x, y, released):
        if not self.bounds:
            return False
        cols, last, line, row = self.bounds
        if self.drag and (released or button == 32):
            axis, start, offset = self.drag
            pos = (x if axis == "width" else y) - offset
            if pos != start or self.click is None:
                self.click = None
                if axis == "width":
                    self.width = max(37, min(cols - 35, pos - 1)) / cols
                else:
                    self.height = max(4, min(last - 8, pos - 5)) / (last - 5)
            if released:
                self.drag = None
                if self.click is None:
                    self.save()
            return True
        if button != 0 or released:
            return False
        self.drag = None
        if line <= x <= line + 1 and 3 <= y <= last:
            axis, start, offset = "width", line, x - line
        elif y == row and line + 2 <= x <= cols:
            axis, start, offset = "height", row, 0
        else:
            self.click = None
            return False
        now = time.monotonic()
        if self.click and self.click[:3] == (axis, x, y) and now - self.click[3] <= 0.4:
            self.width = self.height = self.click = None
            self.save()
        else:
            self.click = axis, x, y, now
            self.drag = axis, start, offset
        return True
