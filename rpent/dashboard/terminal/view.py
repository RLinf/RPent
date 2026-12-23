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

"""POSIX terminal renderer and keyboard/mouse input loop."""

import base64
import codecs
import fcntl
import io
import keyword
import math
import os
import re
import select
import struct
import sys
import termios
import time
import tokenize
import tty
from functools import lru_cache
from pathlib import Path

import cv2
import httpx

from . import client as api
from . import kitty_view
from . import terminal_format as run
from .controls import Controls
from .layout import Layout
from .terminal_format import cw as width
from .terminal_format import fit

E = "\033"
term = os.getenv("TERM", "")

color = "NO_COLOR" not in os.environ
native = (
    os.getenv("TERM_PROGRAM") == "iTerm.app"
    and not any(os.getenv(s) for s in ("TMUX", "STY", "SSH_CONNECTION"))
    and not term.startswith(("screen", "tmux"))
)
true = native or os.getenv("COLORTERM", "") in ("truecolor", "24bit")
indexed = "256" in term
mode = os.getenv("RPENT_IMAGES", "auto")
if (
    mode == "auto"
    and term == "xterm-kitty"
    and not (os.getenv("TMUX") or os.getenv("STY"))
):
    mode = "kitty"
if mode == "auto":
    mode = "iterm" if native else ("blocks" if color and (true or indexed) else "ascii")
if mode == "blocks" and not (color and (true or indexed)):
    mode = "ascii"


def ink(rgb, i, basic, bg=False):
    if not color:
        return ""
    if true:
        return run.col(rgb, bg)
    if indexed:
        return f"{E}[{48 if bg else 38};5;{i}m"
    return f"{E}[{basic}m"


bg = ink("0b0b0b", 232, 40, True)
card = ink("161616", 234, 40, True)
composer = ink("1e1e1e", 235, 40, True)
focus = ink("213044", 24, 44, True)
fg = ink("e4e4e4", 254, 37)
dim = ink("999999", 246, 37)
rule = ink("343434", 237, 37)
blue = ink("80bdff", 75, 36)
purple = ink("b4a1ff", 147, 35)
mint = ink("69ddbb", 79, 32)
accent = ink("263c57", 24, 44, True)
chip = ink("24252a", 235, 40, True)
active = ink("193931", 23, 40, True)

reset = E + "[0m"
sand = ink("e8b78a", 180, 33)
sage = ink("a9d0b3", 151, 32)
rose = ink("f09497", 210, 31)
soft = ink("b6bec9", 250, 37)


def status_color(state):
    if state in ("failed", "fatal", "offline"):
        return rose
    if state in ("running", "succeeded"):
        return mint
    return sand if state in ("starting", "cancelled", "switch_pending") else dim


def dot_color(state, seconds):
    if state != "running" or not color:
        return status_color(state)
    # One gentle pulse every 1.8 s. Keep the dimmest green visible.
    t = 0.5 + 0.5 * math.cos(math.tau * seconds / 1.8)
    rgb = bytes(
        round(a + (b - a) * t) for a, b in zip((17, 80, 50), (112, 255, 164))
    ).hex()
    palette = (22, 28, 35, 41, 42, 48, 84, 120)
    return ink(rgb, palette[round(t * (len(palette) - 1))], 32)


def spectrum(text, shift=-2, brightness=1):
    ends = (
        (175, 113, 255),
        (114, 155, 255),
        (65, 143, 242),
        (142, 157, 255),
        (151, 94, 245),
    )
    chunks = []
    last = None
    for i, c in enumerate(text):
        f = i / max(1, len(text) - 1)
        z = f * 3.999
        j = int(z)
        glow = max(0, 1 - abs(f - shift) * 8)
        rgb = [
            min(255, round(brightness * (a + (b - a) * (z - j)) + glow * 35))
            for a, b in zip(ends[j], ends[j + 1])
        ]
        tone = ink(
            bytes(rgb).hex(),
            16 + sum(round(v / 51) * m for v, m in zip(rgb, (36, 6, 1))),
            [35, 34, 36, 35][j],
        )
        if tone != last:
            chunks.append(tone)
            last = tone
        chunks.append(c)
    return "".join(chunks)


def cell_ratio():
    if not sys.stdout.isatty():
        return 2.0
    rows, cols, px, py = struct.unpack(
        "HHHH", fcntl.ioctl(1, termios.TIOCGWINSZ, bytes(8))
    )
    if rows and px and py and cols:
        ratio = py * cols / (rows * px)
        if 1.2 <= ratio <= 3.5:
            return ratio
    return 2.43


@lru_cache(maxsize=2)
def animation(name):
    return base64.b64encode(
        Path(__file__).with_name(name + ".gif").read_bytes()
    ).decode()


def splash(w, h, phase):
    out = [bg, run.pos(1, 1)]
    if mode in ("iterm", "kitty"):
        ih = min(17, h - 4, int((w - 4) / cell_ratio()))
        iw = round(ih * cell_ratio())
        if mode == "kitty":
            frames = kitty_view.frames("opening")
            # Skip the still hold between the last stroke and the fade.
            index = round(phase * 91)
            frame = frames[min(len(frames) - 1, index if index < 80 else index + 16)]
            return kitty_view.logo.render(
                frame, (w - iw) // 2 + 1, (h - ih) // 2 + 1, iw, ih
            )
        out.append(
            run.image(
                (h - ih) // 2 + 1,
                (w - iw) // 2 + 1,
                iw,
                ih,
                animation("opening"),
                preserve=False,
            )
        )
    else:
        art = ["  ╭╮  ", "╭─╯╰─╮", "╰╮∞ ╭╯", " ╰──╯ "]
        y = (h - len(art)) // 2 + 1
        for j, line in enumerate(art):
            out.extend(
                [
                    run.pos(y + j, (w - len(line)) // 2 + 1),
                    spectrum(line, phase * 1.4 - 0.2 - j * 0.018),
                ]
            )
    return "".join(out) + reset


def python_styles(text):
    """Color original source by token before wrapping, without executing it."""
    lines = text.splitlines()
    colors = [[fg] * len(line) for line in lines]
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            row, start = tok.start
            last, stop = tok.end
            if not 1 <= row <= len(lines):
                continue
            tone = None
            if tok.type == tokenize.NAME:
                if keyword.iskeyword(tok.string):
                    tone = purple
                elif tok.line[stop:].lstrip().startswith("("):
                    tone = blue
            elif tok.type == tokenize.STRING:
                tone = soft if tok.line[stop:].lstrip().startswith((":", "]")) else sage
            elif tok.type == tokenize.NUMBER:
                tone = sand
            elif tok.type == tokenize.COMMENT:
                tone = dim
            elif tok.type == tokenize.OP:
                tone = soft
            if tone is not None:
                for i in range(row - 1, min(last, len(lines))):
                    left = start if i == row - 1 else 0
                    right = stop if i == last - 1 else len(lines[i])
                    colors[i][left:right] = [tone] * (right - left)
    except (tokenize.TokenError, IndentationError):
        pass
    yield from zip(lines, colors, strict=True)


def styled_rows(kind, text, w):
    padding = "  " if kind in ("python", "receipt") else ""
    if kind == "python":
        source = python_styles(text)
    else:
        main = {"receipt": dim, "cell": purple, "status": soft}.get(kind, fg)
        source = [(line, [main] * len(line)) for line in text.splitlines() or [""]]
    for line, colors in source:
        if kind in ("receipt", "status", "help"):
            for match in re.finditer(
                r"↳|/\w+|\b(?:True|False|success|finish|error|failed|\d+(?:\.\d+)?s?)\b",
                line,
            ):
                token = match.group()
                tone = sand
                if token in ("True", "success", "↳", "finish"):
                    tone = mint
                elif token in ("error", "failed"):
                    tone = rose
                elif token == "False":
                    tone = soft
                elif token.startswith("/"):
                    tone = blue
                colors[match.start() : match.end()] = [tone] * len(token)
        elif kind in ("calls", "observer"):
            for m in re.finditer(
                r'"(?:tool|tool_name|status|event|anomaly|summary)"|\b(?:true|false|null)\b',
                line,
            ):
                tone = blue if m.group().startswith('"') else purple
                colors[m.start() : m.end()] = [tone] * len(m.group())
        offset = 0
        for part in run.wrap(line, w - len(padding)) if line else [""]:
            tones = colors[offset : offset + len(part)]
            offset += len(part)
            if not color:
                yield "", padding + part
                continue
            chunks = [padding]
            prior = None
            for ch, tone in zip(part, tones, strict=True):
                if prior != tone:
                    chunks.append(tone)
                    prior = tone
                chunks.append(ch)
            yield fg, "".join(chunks)


def video_frame(frame, available):
    """Align LIBERO policy recordings with the calibrated Agentview camera."""
    if available.get("agentview_policy") and (
        available.get("agentview_high") or available.get("agentview")
    ):
        return cv2.flip(frame, 1)
    return frame


def picture(frame, x, y, w, h):
    # Letterbox instead of stretching cameras of different aspect ratios.
    fh, fw = frame.shape[:2]
    target = w / (h * cell_ratio())
    dy = max(0, round((fw / target - fh) / 2))
    dx = max(0, round((fh * target - fw) / 2))
    if dy or dx:
        frame = cv2.copyMakeBorder(
            frame, dy, dy, dx, dx, cv2.BORDER_CONSTANT, value=(11, 11, 11)
        )
    if mode == "kitty":
        return kitty_view.camera.render(frame, x, y, w, h)
    if mode == "iterm":
        return run.image(y, x, w, h, run.encode(frame))
    if mode == "off":
        return ""
    pix = cv2.resize(frame, (w, h * 2), interpolation=cv2.INTER_AREA)
    if mode == "ascii":
        levels = "  .:;-=+*#%@"
        mono = cv2.cvtColor(pix, cv2.COLOR_BGR2GRAY).reshape(h, 2, w).mean(1)
        return "".join(
            run.pos(y + i, x)
            + bg
            + fg
            + "".join(levels[int(p) * len(levels) // 256] for p in line)
            for i, line in enumerate(mono)
        )
    rgb = pix[:, :, ::-1].tolist()

    def tone(p, b):
        r, g, a = p
        if true:
            return f"{E}[{b};2;{r};{g};{a}m"
        v = 16 + 36 * round(r / 51) + 6 * round(g / 51) + round(a / 51)
        return f"{E}[{b};5;{v}m"

    return (
        "".join(
            run.pos(y + i, x)
            + "".join(
                tone(p, 38) + tone(q, 48) + "▀"
                for p, q in zip(rgb[i * 2], rgb[i * 2 + 1])
            )
            for i in range(h)
        )
        + reset
    )


@lru_cache(maxsize=64)
def loading_mark(index, brightness):
    """Sweep the existing five stroke tips over a steady logo, without pulsing."""
    frames = kitty_view.frames("running")
    base = cv2.addWeighted(
        frames[0], 1 - brightness, frames[len(frames) // 2], brightness, 0
    )
    # Only the moving specular highlights exceed the completed stroke colors.
    return cv2.add(base, cv2.subtract(frames[index], frames[len(frames) // 2]))


def logo_readiness(session):
    """Count task-local services only while a task owns them."""
    state = session.state
    runtime = state["runtime"]
    phase = state["session_state"]
    if (
        session.error
        or state["error"]
        or phase == "fatal"
        or any(item["status"] == "failed" for item in runtime.values())
    ):
        return 0.0, False
    active = phase in ("task_starting", "running", "switch_pending")
    statuses = [
        runtime[c["name"]]["status"]
        for c in session.spec["runtime_components"]
        if c["name"] in runtime and (active or c.get("scope") != "unique")
    ]
    loading = (
        phase in ("starting_shared_services", "task_starting", "switch_pending")
        or "starting" in statuses
    )
    if not statuses:
        return float(not loading), loading
    return statuses.count("ready") / len(statuses), loading


class Dashboard(Controls):
    """Render changed areas while keeping static images in place."""

    supports_video = True

    def __init__(self, session):
        super().__init__(session)
        self.layout = Layout()
        self.cached_frame = None
        # Never replay historical actions on attachment.
        self.action_cursor = len(session.timeline)
        self.loading_since = None
        self.action_generation = session.state["task_generation"]
        self.action_job = None
        self.clip = None
        self.clip_step = None

    def live(self):
        super().live()
        self.action_cursor = len(self.session.timeline)
        if self.action_job is not None:

            def discard(job):
                if not job.cancelled() and job.exception() is None:
                    job.result().close()

            self.action_job.add_done_callback(discard)
            self.action_job.cancel()
            self.action_job = None
        if self.clip is not None:
            self.clip.close()
            self.clip = None
            self.imagekey = None
        self.clip_step = None

    def follow_actions(self, visible):
        """Play new Agentview clips in timeline order, without blocking input."""
        session = self.session
        if self.action_generation != session.state["task_generation"]:
            self.live()
            self.action_generation = session.state["task_generation"]
            self.action_cursor = 0
        if (
            not visible
            or self.cam != "agentview"
            or self.movie
            or session.error
            or (self.job and self.job_name == "video")
        ):
            if not self.movie:
                self.live()
            else:
                self.action_cursor = len(session.timeline)
            return
        if self.clip is not None:
            return
        if self.action_job is not None:
            if not self.action_job.done():
                return
            job, self.action_job = self.action_job, None
            try:
                self.clip = job.result()
                self.clip.start = time.monotonic()
                return
            except (httpx.HTTPError, OSError, ValueError, cv2.error):
                self.clip_step = None
        while self.action_cursor < len(session.timeline):
            item = session.timeline[self.action_cursor]
            self.action_cursor += 1
            if item.get("has_action_video"):
                self.clip_step = item["step"]
                self.action_job = self.pool.submit(session.movie, self.clip_step)
                return

    def mouse(self, button, x, y, released=False):
        if self.intro is not None:
            self.key(" ")
            return
        try:
            if self.layout.pointer(button, x, y, released):
                return
        except OSError:
            self.note = "Layout changed, but could not save preferences"
            return
        if released:
            return
        if button in (64, 65):
            self.key(E + ("[A" if button == 64 else "[B"))
            return
        if button != 0:
            return
        for row, lo, hi, action in reversed(self.hits):
            if y == row and lo <= x <= hi:
                if action == "@edit":
                    self.cursor = self.text_start
                    px = lo
                    while self.cursor < len(self.buf) and px < x:
                        px += width(self.buf[self.cursor])
                        self.cursor += 1
                elif action == "@commands":
                    self.key("\r" if self.buf else "/")
                elif action.startswith("@pick:"):
                    self.select(action[6:])
                else:
                    self.submit(action)
                return

    def key(self, k):
        task_spec = self.task_spec
        if self.intro is not None:
            self.intro = None
            self.last = None
            self.started = time.monotonic()
            if k in ("\r", "\n", " ", E):
                return
        m = self.matches()
        self.choice %= max(1, len(m))
        if k == E:
            if self.movie or self.clip or self.action_job:
                self.live()
            elif (
                not self.buf
                and self.view == "trace"
                and self.session.interactive
                and self.session.state["interaction"]["planner_activity"] == "busy"
            ):
                self.submit("/interrupt")
                return
            self.view = "trace"
            self.note = ""
            self.offset = 0
            self.buf = ""
            self.cursor = self.choice = 0
        elif k in ("\x03", "\x04"):
            self.done = True
        elif k in (E + "[A", E + "[B"):
            d = 1 if k[-1] == "B" else -1
            if m:
                self.choice = (self.choice + d) % len(m)
            else:
                self.offset = max(
                    0, self.offset + (d if self.view != "trace" else -d) * 3
                )
        elif k in (E + "[C", E + "[D"):
            self.cursor = max(
                0, min(len(self.buf), self.cursor + (1 if k[-1] == "C" else -1))
            )
        elif k == "\t" and m:
            self.buf = "/" + m[self.choice]
            if self.buf == task_spec["command"] and task_spec["fields"]:
                self.buf += " "
            self.cursor = len(self.buf)
            self.choice = 0
        elif k in ("\n", "\r"):
            if m and (
                self.buf.strip() != "/" + m[self.choice]
                or (self.buf == task_spec["command"] and task_spec["fields"])
            ):
                self.select("/" + m[self.choice])
                return
            self.submit(self.buf.strip())
            self.buf = ""
            self.cursor = self.choice = 0
        elif k in ("\x7f", "\b"):
            if self.cursor:
                self.buf = self.buf[: self.cursor - 1] + self.buf[self.cursor :]
                self.cursor -= 1
            self.choice = 0
        elif k == "\x15":
            self.buf = ""
            self.cursor = self.choice = 0
        elif k.isprintable() and len(self.buf) < 2000:
            self.buf = self.buf[: self.cursor] + k + self.buf[self.cursor :]
            self.cursor += 1
            self.choice = 0
            self.note = ""

    def lines(self, w):
        session = self.session
        if self.view == "trace":
            items = api.trace(session.events)
        else:
            rows = (
                [self.draft or "No draft yet."]
                if self.view == "draft"
                else self.info(self.view)
            )
            items = [(self.view, row) for row in rows]
        self.call_rows = {}
        lines = []
        if self.view == "trace":
            state = session.state["state"]
            pending = (
                "offline"
                if session.error
                else state
                if state in ("running", "failed", "fatal", "cancelled")
                else "idle"
            )
            statuses = iter(api.call_states(session.events, pending))
        for kind, text in items:
            if kind == "cell":
                self.call_rows[len(lines)] = next(statuses)
            lines.extend(styled_rows(kind, text, w))
        return lines

    def draw(self, W, H):
        session = self.session
        W -= 1
        if self.intro is not None:
            phase = (time.monotonic() - self.intro) / 2.25
            if phase < 1 and H >= 13 and W >= 33:
                wipe = ""
                if self.splash_size != (W, H):
                    self.splash_size = (W, H)
                    wipe = (
                        E
                        + "[2J"
                        + "".join(run.pos(y, 1) + bg + " " * W for y in range(1, H + 1))
                    )
                if mode == "iterm" and not wipe:
                    return ""
                return wipe + splash(W, H, phase)
            self.last = None
            self.intro = None
            self.started = time.monotonic()

        self.tick()
        commands = self.commands
        task_spec = self.task_spec
        k = session.rev
        if self.cam not in session.cameras:
            self.cam = next(iter(session.cameras), "")
        if W < 75 or H < 19 or mode == "off":
            self.layout.bounds = self.layout.drag = self.layout.click = None
        if W < 37 or H < 12:
            self.last = None
            self.hits = []
            return (
                E
                + "[2J"
                + run.pos(1, 1)
                + fg
                + fit("RPent", W)
                + run.pos(2, 1)
                + fit("Expand window    Ctrl+C exit", W)
            )
        out = []

        def txt(y, x, size, text="", tone=fg, base=bg):
            if size > 0 and 1 <= y <= H:
                out.append(
                    run.pos(y, x) + base + tone + fit(text, min(W - x + 1, size))
                )

        def button(y, x, label, action, selected=False):
            name = f" {label} "
            if selected and not color:
                name = f"[{label}]"
            txt(
                y,
                x,
                len(name),
                name,
                blue if selected else fg,
                accent if selected else chip,
            )
            self.hits.append((y, x, x + len(name) - 1, action))
            return x + len(name) + 1

        side = W >= 75 and H >= 19 and mode != "off"
        self.follow_actions(side)
        lastrow = H - 6
        aspect = cell_ratio() * (16 / 9 if self.movie else 1)
        w, h = self.layout.panes(W, lastrow, aspect) if side else (W, 0)
        right = W - w - 3
        x = w + 3
        iw = min(right, round(h * aspect))
        ix = x + (right - iw) // 2
        key = (
            W,
            H,
            k,
            self.view,
            self.offset,
            self.cam,
            self.buf,
            self.cursor,
            self.note,
            self.choice,
            self.draft,
            self.clip_step,
            (w, h),
            bool(self.layout.drag),
        )
        repaint = self.last != key
        if repaint:
            full = (
                self.last is None or self.last[:2] != (W, H) or self.last[5] != self.cam
            )
            moved = not full and self.last[-2] != (w, h)
            self.last = key
            self.hits = []
            if full:
                self.imagekey = None
                out.append(E + "[2J")
                for y in range(1, H + 1):
                    txt(y, 1, W)
            elif moved:
                self.imagekey = None
                for y in range(3, lastrow + 1):
                    txt(y, 1, W)
            self.hits.extend([(1, 2, 6, "/logo"), (2, 2, 6, "/logo")])
            if full:
                self.badge_frame = None
            title = " · ".join(c["label"] for c in self.components(False)) or "RPent"
            txt(1, 8, W - 8, title, fg)
            if W > 59:
                txt(1, 22, W - 44, str(session.config.get("planner") or ""), dim)

            tag = "Interactive" if session.interactive else "Live · read only"
            if W > 48:
                txt(1, W - 22, 21, tag, mint if session.interactive else dim)
            else:
                txt(
                    1,
                    W - 11,
                    10,
                    "Control" if session.interactive else "Read only",
                    dim,
                )
            for y in range(3, lastrow + 1):
                txt(y, 1, w)
                if side:
                    txt(
                        y,
                        w + 1,
                        1,
                        "│",
                        blue
                        if self.layout.drag and self.layout.drag[0] == "width"
                        else rule,
                    )
            bx = 3
            for name, label in (
                ("trace", "Agent"),
                ("calls", "Calls"),
                ("observer", "Observer"),
                ("status", "Status"),
            ):
                if bx + len(label) + 2 < w:
                    bx = button(3, bx, label, "/" + name, self.view == name)
            status_x = w - 19 if w >= bx + 20 else None
            if status_x is not None:
                status = "offline" if session.error else session.state["state"]
                txt(3, status_x + 2, 16, status, status_color(status))
            if self.view not in ("trace", "calls", "observer", "status") and bx + len(
                self.view
            ) + 3 < (status_x or w):
                button(3, bx, "/" + self.view, "/" + self.view, True)
            top = 5
            if self.view == "trace":
                for s in run.wrap(self.task_text(), w - 6):
                    if top >= lastrow - 2:
                        break
                    txt(top, 2, w - 2, "  " + s, fg, card)
                    txt(top, 2, 1, "│", blue, card)
                    top += 1
                top += 1
            m = self.matches()
            menuheight = min(len(m), 6, max(1, lastrow - 4))
            capacity = max(0, lastrow - top + 1 - menuheight)
            self.pulsing_rows = []
            if capacity:
                lines = self.lines(w - 5)
                self.offset = min(self.offset, max(0, len(lines) - capacity))
                i = (
                    max(0, len(lines) - capacity - self.offset)
                    if self.view == "trace"
                    else self.offset
                )
                for j, (tone, s) in enumerate(lines[i : i + capacity]):
                    # styled_rows strips control characters before adding our ANSI codes.
                    out.append(run.pos(top + j, 3) + bg + tone + s + reset)
                    result = self.call_rows.get(i + j)
                    if result == "running":
                        self.pulsing_rows.append(top + j)
                    elif result:
                        txt(top + j, 3, 1, "●", status_color(result))
            if m:
                base = min(max(0, self.choice - menuheight + 2), len(m) - menuheight)
                for j, name in enumerate(m[base : base + menuheight]):
                    self.hits.append(
                        (lastrow - menuheight + 1 + j, 2, w - 1, "@pick:/" + name)
                    )
                    sel = j + base == self.choice
                    txt(
                        lastrow - menuheight + 1 + j,
                        2,
                        w - 2,
                        (" › " if sel else "   ")
                        + ("/" + name).ljust(19)
                        + "  "
                        + (
                            commands.get(name, "Dashboard")
                            .removeprefix(task_spec["command"])
                            .strip()
                            or "Dashboard"
                        ),
                        blue if sel else dim,
                        focus if sel else card,
                    )
            if side:
                title = "Video" if self.movie else "Camera"
                if self.clip_step is not None:
                    title = f"Clip {self.clip_step:02d}"
                txt(3, x, right, title, fg)
                bx = x + 9 if right >= 37 else x
                for cam in session.cameras:
                    label = cam.title()
                    if bx + len(label) + 2 > W:
                        break
                    bx = button(3, bx, label, "/camera " + cam, self.cam == cam)
                start = 5 + h
                for y in range(start, lastrow + 1):
                    txt(y, x, right)
                txt(
                    start,
                    x,
                    right,
                    "─" * right,
                    blue
                    if self.layout.drag and self.layout.drag[0] == "height"
                    else rule,
                )
                txt(start + 1, x, right, "Action timeline", fg)
                if session.state["has_video"]:
                    button(start + 1, W - 10, "Episode", "/video", bool(self.movie))
                limit = max(0, lastrow - start - 2)
                for j, c in enumerate(session.timeline[-limit:] if limit else []):
                    y = start + 3 + j
                    txt(y, x, 4, f"{c['step']:02d}", dim)
                    self.hits.append((y, x, x + right - 1, f"/step {c['step']}"))
                    if c.get("has_action_video"):
                        button(y, x + 4, "▶", f"/video {c['step']}")
                        txt(y, x + 8, right - 20, c["action"], fg)
                    else:
                        txt(y, x + 4, right - 16, c["action"], fg)
                    result = c.get("result")
                    ok = result.get("ok") if isinstance(result, dict) else None
                    elapsed = c.get("elapsed_s")
                    icon = "✓" if ok is True else "!" if ok is False else "·"
                    txt(
                        y,
                        x + right - 11,
                        11,
                        icon + (f" {elapsed:.2f} s" if elapsed is not None else ""),
                        mint if ok is True else sand if ok is False else dim,
                    )
            txt(
                H - 5,
                2,
                W - 2,
                session.error
                or session.state.get("control_error")
                or self.note
                or self.hint,
                dim,
            )
            for row in range(H - 4, H):
                txt(row, 2, W - 2, "", fg, composer)
                txt(row, 2, 1, "│", blue, composer)
            txt(H - 1, 5, 9, "Send" if session.interactive else "Draft", blue, composer)
            self.hits.append((H - 1, 4, 12, "/draft"))
            self.hits.append((H - 1, 14, 25, "/planner"))
            self.hits.append((H - 1, 40, 49, "/am"))
            am = self.component("action_model")
            am_text = am.get(
                "label",
                "",
            )
            txt(
                H - 1,
                14,
                W - 16,
                fit(
                    self.model()
                    if len(self.model()) <= 24
                    else self.model()[:23] + "…",
                    min(24, max(1, W - 50)),
                )
                + "  "
                + am_text,
                dim,
                composer,
            )
            if W > 85:
                txt(
                    H - 1,
                    W - 33,
                    32,
                    session.state["session_state"],
                    dim,
                    composer,
                )
            before = self.buf[: self.cursor]
            span = W - 21 if W >= 60 else W - 7
            while sum(map(width, before)) >= span - 1:
                before = before[1:]
            self.text_start = self.cursor - len(before)
            self.hits.append((H - 3, 5, 4 + span, "@edit"))
            if W >= 60:
                button(
                    H - 3,
                    W - 15,
                    "Commands /"
                    if not self.buf
                    else (
                        "Select ↵"
                        if self.buf.startswith("/")
                        else "Send"
                        if session.interactive
                        else "Save draft"
                    ),
                    "@commands",
                    bool(self.buf),
                )
            txt(
                H - 3,
                5,
                span,
                self.buf[self.text_start :]
                if self.buf
                else (
                    "  " + task_spec["usage"]
                    if session.interactive
                    and session.state["interaction"]["input_mode"] == "command_only"
                    else "  Message or / for commands"
                    if session.interactive
                    else "  Draft a task or type / for commands"
                ),
                fg if self.buf else dim,
                composer,
            )
            self.caret_x = 5 + sum(map(width, before))
            self.caret_dirty = True
            txt(
                H,
                2,
                W - 2,
                "↑↓ navigate   Tab complete   Esc return   Ctrl+C quit",
                dim,
            )
            if W > 80:
                txt(H, W - 20, 20, "/help for shortcuts", dim)
                self.hits.append((H, W - 20, W, "/help"))
        # Only visible, outstanding tool calls pulse. Scrolling rebuilds their rows.
        if self.pulsing_rows:
            tone = dot_color("running", time.monotonic() - self.started)
            if repaint or tone != self.dot_tone:
                for row in self.pulsing_rows:
                    txt(row, 3, 1, "●", tone)
                self.dot_tone = tone
        level, loading = logo_readiness(session)
        if not loading:
            self.loading_since = None
        elif self.loading_since is None:
            self.loading_since = time.monotonic()
        if mode in ("kitty", "iterm") and color:
            frames = kitty_view.frames("running")
            if loading:
                # Drive the sweep by elapsed time even when no SSE events arrive.
                index = int((time.monotonic() - self.loading_since) * 36) % 56
                brightness = 0.5 + 0.4 * level
                badge_frame = (index, brightness)
            else:
                badge_frame = round(level * (len(frames) // 2))
        else:
            badge_frame = int(level == 1)
        if badge_frame != self.badge_frame:
            if mode in ("kitty", "iterm") and color:
                mark = loading_mark(*badge_frame) if loading else frames[badge_frame]
                if mode == "kitty":
                    out.append(kitty_view.logo.render(mark, 2, 1, 5, 2))
                else:
                    png = cv2.imencode(".png", mark)[1]
                    data = base64.b64encode(png).decode("ascii")
                    out.append(run.image(1, 2, 5, 2, data, preserve=False))
            else:
                txt(1, 2, 5, "  ∞  ", purple if badge_frame else dim)
            self.badge_frame = badge_frame
        # A steady block stays at the insertion point during video updates.
        if self.caret_dirty:
            glyph = self.buf[self.cursor : self.cursor + 1] or " "
            out.append(
                run.pos(H - 3, self.caret_x)
                + composer
                + blue
                + E
                + "[7m"
                + glyph
                + reset
            )
            self.caret_dirty = False

        if self.movie and not side:
            self.live()
            self.note = (
                "Video needs at least 76 columns and 19 rows with images enabled"
            )
        if side and self.movie:
            frame = self.movie.frame()
            if frame is None:
                self.live()
                self.note = ""
            elif self.imagekey != self.movie.index:
                self.imagekey = self.movie.index
                frame = video_frame(frame, session.state["frame_available"])
                out.append(picture(frame, ix, 5, iw, h))
        elif side and self.clip:
            frame = self.clip.frame()
            if frame is None:
                self.clip.close()
                self.clip = None
                self.clip_step = None
                self.imagekey = None
            elif self.imagekey != (self.clip_step, self.clip.index):
                self.imagekey = (self.clip_step, self.clip.index)
                frame = video_frame(frame, session.state["frame_available"])
                out.append(picture(frame, ix, 5, iw, h))
        elif side and self.cam and self.action_job is None:
            ik = (
                session.camera_sources[self.cam],
                session.state["task_generation"],
                session.state["frame_idx"],
            )
            if self.imagekey != ik and not session.error:
                try:
                    if self.cached_frame and self.cached_frame[0] == ik:
                        frame = self.cached_frame[1]
                    else:
                        frame = session.frame(self.cam)
                        if frame is not None:
                            self.cached_frame = (ik, frame)
                    if frame is not None:
                        self.imagekey = ik
                        out.append(picture(frame, ix, 5, iw, h))
                except httpx.HTTPError as exc:
                    session.error = str(exc)
                    session.rev += 1
        if out:
            out.append(reset + run.pos(H - 3, 5))
        return "".join(out)


def display(session: api.Client, *, no_intro: bool = False) -> None:
    """Enter the alternate screen, restoring terminal settings even on failure."""
    d = Dashboard(session)
    if color and not no_intro and not os.getenv("RPENT_NO_INTRO"):
        if mode == "kitty":
            kitty_view.frames("opening")
            kitty_view.frames("running")
        d.intro = time.monotonic()
    old = termios.tcgetattr(0)
    decode = codecs.getincrementaldecoder("utf8")("ignore")
    try:
        tty.setcbreak(0)
        sys.stdout.write(E + "[?1049h" + E + "[?25l" + E + "[?7l" + E + "[?2004h")
        mouse = not os.environ.get("RPENT_NO_MOUSE")
        if mouse:
            sys.stdout.write(E + "[?1002h" + E + "[?1006h")
        pending = ""
        while not d.done:
            t = time.monotonic()
            update = d.draw(*os.get_terminal_size())
            if update:
                if mode == "kitty" and E + "[2J" in update:
                    sys.stdout.write(kitty_view.clear())
                sys.stdout.write(update)
                sys.stdout.flush()
            if select.select(
                [0],
                [],
                [],
                max(
                    0.01,
                    (
                        (1 / 60 if mode == "kitty" else 0.052)
                        if d.intro is not None
                        else (
                            (
                                1 / 60
                                if d.movie or d.clip or d.loading_since is not None
                                else 0.033
                            )
                            if mode == "kitty"
                            else 0.1
                            if mode == "iterm"
                            else 0.2
                        )
                    )
                    - (time.monotonic() - t),
                ),
            )[0]:
                raw = os.read(0, 8192)
                if not raw:
                    break
                data = pending + decode.decode(raw)
                pending = ""
                partial = re.search(r"\x1b\[<?[0-9;]*$", data)
                if partial:
                    pending = data[partial.start() :]
                    data = data[: partial.start()]
                for key in re.findall(r"\x1b\[<?[0-9;]*[A-Za-z~]|.", data, re.DOTALL):
                    if key.startswith(E + "[<"):
                        if (
                            mouse
                            and not d.pasting
                            and re.fullmatch(r"\x1b\[<\d{1,4};\d{1,5};\d{1,5}[Mm]", key)
                        ):
                            d.mouse(
                                *map(int, key[3:-1].split(";")),
                                released=key.endswith("m"),
                            )
                        continue
                    if key == E + "[200~":
                        d.pasting = True
                    elif key == E + "[201~":
                        d.pasting = False
                    elif d.pasting and not key.isprintable():
                        d.key(" ")
                    else:
                        d.key(key)
    except KeyboardInterrupt:
        pass
    finally:
        if not os.environ.get("RPENT_NO_MOUSE"):
            sys.stdout.write(E + "[?1006l" + E + "[?1002l")
        if mode == "kitty":
            sys.stdout.write(kitty_view.clear())
        termios.tcsetattr(0, termios.TCSADRAIN, old)
        sys.stdout.write(
            reset + E + "[?2004l" + E + "[?7h" + E + "[?25h" + E + "[?1049l"
        )
        sys.stdout.flush()
        d.close()
