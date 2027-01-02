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

"""Dashboard commands, operator prompts and read-only views."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from . import client as api
from . import terminal_format as run

local_commands = {
    "task": "Show task or draft a new one",
    "env": "Environment components",
    "am": "Action model",
    "planner": "Model and configuration",
    "status": "Run and component statistics",
    "camera": "Cycle available cameras",
    "calls": "Tool calls and results",
    "observer": "Observer events",
    "trace": "Return to agent thread",
    "draft": "Show the draft",
    "clear": "Discard the draft",
    "help": "Keyboard shortcuts",
    "logo": "Show the RPent logo",
    "quit": "Exit RPent",
    "messages": "Queue and delivery status",
    "step": "Action details · /step N",
    "video": "Play episode or /video N for a clip",
    "live": "Return to camera",
    "primitives": "Show manual action schemas",
    "timeline": "All actions",
}
writes = {
    "interrupt": "Interrupt busy planner",
    "withdraw": "Withdraw pending message by ID",
    "model": "Set next task model",
    "check": "Check LLM connectivity",
    "primitive": "Execute · /primitive NAME {JSON}",
}
replies = {"done", "abort", "continue", "success", "failure"}


class Controls:
    """Share command dispatch between text and full-screen clients."""

    supports_video = False

    def __init__(self, session: api.Client):
        self.session = session
        self.task_spec = session.spec["task"]
        self.movie = None
        self.detail = []
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.context = session.context
        self.view = "trace"
        self.cam = next(iter(session.cameras), "")
        self.buf = ""
        self.cursor = 0
        self.draft = ""
        self.offset = 0
        self.choice = 0
        self.note = ""
        self.done = False
        self.last = None
        self.imagekey = None
        self.started = time.monotonic()
        self.pasting = False
        self.intro = None
        self.splash_size = None
        self.badge_frame = None
        self.pulsing_rows = []
        self.dot_tone = None
        self.hits = []
        self.text_start = 0

    @property
    def commands(self) -> dict:
        """Only suggest replies that apply to the current operator request."""
        s = self.session
        result = {self.task_spec["command"].lstrip("/"): self.task_spec["usage"]}
        result.update({k: v for k, v in local_commands.items() if k not in result})
        if s.interactive:
            result.update(writes)
            result.update(
                {
                    k.lstrip("/"): v or "Operator command"
                    for k, v in s.spec.get("operator_commands", {}).items()
                }
            )
            op = s.state["operator"]
            kind = (op["pending"] or {}).get("kind")
            if s.state["session_state"] != "switch_pending":
                options = {
                    "reset": ["done", "abort"],
                    "verdict": ["success", "failure", "continue"],
                }.get(kind, [])
                if op["active"] and op["exploration"] and kind != "reset":
                    options.extend(["failure", "abort"])
                result.update(dict.fromkeys(options, "Operator reply"))
        return result

    @property
    def hint(self) -> str:
        """Expose queue and operator status without opening a menu."""
        state = self.session.state
        interaction = state["interaction"]
        prompt = (state["operator"]["pending"] or {}).get("prompt")
        if prompt:
            return (
                prompt + "  " + " ".join("/" + k for k in self.commands if k in replies)
            )
        if interaction.get("interrupt_requested"):
            return "Interrupt requested"
        pending = [
            m
            for m in interaction["messages"]
            if m["status"] in ("pending", "sending", "failed", "unsent")
        ]
        if pending:
            return f"{len(pending)} messages · /messages · " + pending[-1]["status"]
        if interaction["planner_activity"] == "busy" and self.session.interactive:
            return "Working · Esc to interrupt"
        return (
            state.get("error")
            or " ".join(state["control_feedback"])
            or (
                self.task_spec["usage"]
                if interaction["input_mode"] == "command_only"
                else ""
            )
        )

    def live(self) -> None:
        """Release playback and restore the current camera."""
        if self.movie:
            self.movie.close()
            self.movie = None
            self.last = None

    def close(self) -> None:
        """Finish outstanding work before closing the shared HTTP client."""
        self.live()
        self.pool.shutdown(wait=True)
        if self.job and self.job_name == "video" and not self.job.exception():
            self.job.result().close()

    def tick(self) -> None:
        """Consume background results only in the originating session."""
        self.session.tick()
        current = self.session.context
        if current != self.context:
            self.live()
            self.detail = []
            self.view = "trace"
            if self.buf:
                self.draft = self.buf
                self.buf = ""
                self.cursor = self.choice = 0
                self.note = "Request changed · draft saved"
            else:
                self.note = ""
            self.context = current
        if self.job and self.job.done():
            job, self.job = self.job, None
            self.note = ""
            try:
                result = job.result()
                if self.job_name == "video":
                    if self.job_context != current:
                        result.close()
                    else:
                        self.live()
                        self.movie = result
                        self.note = "Playing · Esc to return"
                        self.last = None
                elif self.job_context == current:
                    self.view = self.job_name
                    self.detail = [api.pretty(result)]
                    self.note = (
                        "Check failed"
                        if result.get("ok") is False
                        else "Response received"
                    )
                    self.last = None
            except Exception as exc:
                self.note = str(exc)

    def background(self, name, fn, *args):
        if self.job:
            raise ValueError("Wait for the previous request")
        self.job_name = name
        self.job_context = self.context
        self.job = self.pool.submit(fn, *args)
        self.note = name + "…"

    def task_text(self):
        session = self.session
        return (session.state.get("current_task") or {}).get("label") or next(
            (
                e["text"]
                for e in session.events
                if e.get("type") == "initial_prompt" and e.get("text")
            ),
            "",
        )

    def model(self):
        session = self.session
        return (session.config.get("model") or "").split("/")[-1]

    def component(self, role):
        session = self.session
        return next(
            (c for c in session.spec["runtime_components"] if c.get("role") == role), {}
        )

    def components(self, am):
        session = self.session
        return [
            c
            for c in session.spec["runtime_components"]
            if (c.get("role") == "action_model") == am
        ]

    def info(self, name):
        session = self.session
        commands = self.commands
        task_spec = self.task_spec
        if name == "help":
            return ["/" + k + "  " + v for k, v in commands.items()] + [
                "Tab complete   Esc return   Ctrl+C exit"
            ]
        if name == "task":
            return [self.task_text(), task_spec["usage"]]
        if name == "planner":
            return [
                "Planner   " + str(session.config.get("planner") or "—"),
                "Model     " + self.model(),
            ]
        if name in ("env", "am"):
            return [
                c["label"] + "  " + api.pretty(session.state["runtime"].get(c["name"]))
                for c in self.components(name == "am")
            ] or ["No component configured"]
        if name == "calls":
            return [
                api.pretty(e)
                for e in session.events
                if e.get("type") in ("tool_call", "tool_result")
            ]

        if name == "observer":
            return [
                api.pretty(e)
                for e in session.events
                if "observer" in str(e.get("type"))
            ]
        if name == "messages":
            return [
                f"{m['message_id']}  {m['status']}  {m['text']}  {m.get('error') or ''}"
                for m in session.state["interaction"]["messages"]
            ] or ["No messages"]
        if name == "timeline":
            return [api.pretty(c) for c in session.timeline]
        if name == "status":
            return [
                k + "  " + api.pretty(v)
                for k, v in session.state.items()
                if k not in ("frame_available", "interaction")
            ] + [self.hint]
        if name == "draft":
            return [self.draft or "No draft"]
        if name == "trace":
            return [text for _, text in api.trace(session.events)]
        return self.detail

    def matches(self):
        commands = self.commands
        task_spec = self.task_spec
        if not self.buf.startswith("/"):
            return []
        if self.session.interactive and self.buf.startswith("/withdraw "):
            return [
                "withdraw " + m["message_id"]
                for m in self.session.state["interaction"]["messages"]
                if m["status"] == "pending"
                and ("/withdraw " + m["message_id"]).startswith(self.buf)
            ]
        if " " not in self.buf:
            return [n for n in commands if ("/" + n).startswith(self.buf)]
        if not self.buf.startswith(task_spec["command"] + " "):
            return []
        prefix, _, partial = self.buf.rpartition(" ")
        idx = len(prefix.split()) - 1
        if not 0 <= idx < len(task_spec["fields"]):
            return []
        field = task_spec["fields"][idx]
        choices = field.get("suggestions") or field.get("choices", [])
        return [
            prefix[1:] + " " + str(x)
            for x in choices
            if str(x).startswith(partial) and str(x) != partial
        ]

    def select(self, value):
        if (
            value.split()[0][1:] not in local_commands
            or value == self.task_spec["command"]
        ):
            self.buf = value + (" " if value == self.task_spec["command"] else "")
            self.cursor = len(self.buf)
            self.choice = 0
            return
        self.submit(value)
        self.buf = ""
        self.cursor = self.choice = 0

    def submit(self, s: str) -> None:
        """Route commands through the same endpoints as the browser."""
        self.note = ""
        self.offset = 0
        try:
            self.dispatch(s)
        except (ValueError, httpx.HTTPError) as exc:
            self.draft = s
            self.note = str(exc)

    def dispatch(self, s: str) -> None:
        session = self.session
        state = session.state
        interaction = state["interaction"]
        if not s:
            return
        name, _, arg = s[1:].partition(" ") if s.startswith("/") else ("", "", "")
        arg = arg.strip()
        if name in writes and not session.interactive:
            raise ValueError("Read only")
        if name == "interrupt":
            if (
                interaction["planner_activity"] != "busy"
                or interaction["interrupt_requested"]
            ):
                raise ValueError("No interrupt available")
            result = session.write("/api/session/interrupt")
            self.note = (
                "Interrupt requested"
                if result.get("interrupt_requested")
                else "Planner idle"
            )
        elif name == "model":
            if not arg:
                raise ValueError("/model NAME")
            session.config = session.write("/api/session/config", {"model": arg})
            self.note = "Next task · " + arg
        elif name == "check":
            self.background(name, session.write, "/api/llm/check", {})
        elif name == "withdraw":
            if not any(
                m["message_id"] == arg and m["status"] == "pending"
                for m in interaction["messages"]
            ):
                raise ValueError("Expected a pending message ID")
            session.withdraw(arg)
            self.note = "Withdrawn"
        elif name == "primitives":
            self.detail = [
                api.pretty(x)
                for x in session.get("/api/session/primitives")["primitives"]
            ]
            self.view = name
        elif name == "primitive":
            if not state["primitives_available"]:
                raise ValueError("Manual execution unavailable")
            action, _, raw = arg.partition(" ")
            args = json.loads(raw)
            if not action or not isinstance(args, dict):
                raise ValueError("/primitive NAME {JSON}")
            self.background(
                name,
                session.write,
                "/api/session/primitive",
                {"name": action, "arguments": args},
            )
        elif name == "step":
            step = int(arg)
            record = next((c for c in session.timeline if c["step"] == step), None)
            if not record:
                raise ValueError("Unknown step")
            self.detail = [
                *([f"/video {step}"] if record.get("has_action_video") else []),
                *[k + "  " + api.pretty(v) for k, v in record.items()],
            ]
            self.view = name
            self.last = None
        elif name == "video":
            if not self.supports_video:
                raise ValueError("Video requires a full-screen terminal")
            if not arg and not state["has_video"]:
                raise ValueError("No episode video available")
            self.background(name, session.movie, int(arg) if arg else None)
        elif name == "live":
            self.live()
        elif (
            not name
            or name == self.task_spec["command"].lstrip("/")
            or name in replies
            or "/" + name in session.spec.get("operator_commands", {})
        ):
            if not session.interactive:
                self.draft = s
                self.view = "draft"
                self.note = "Read only · draft saved, nothing sent"
                return
            if name in replies and name not in self.commands:
                raise ValueError("No matching operator request")
            if interaction["input_mode"] == "disabled" or (
                not name and interaction["input_mode"] == "command_only"
            ):
                raise ValueError("Input unavailable · " + self.task_spec["usage"])
            session.send(s)
            self.view = "trace"
        elif name in ("quit", "exit"):
            self.done = True
        elif name == "logo":
            self.intro = time.monotonic()
            self.splash_size = None
        elif name == "camera":
            self.live()
            cams = session.cameras
            if not cams:
                return
            if arg and arg not in cams:
                self.note = "Available · " + ", ".join(cams)
            else:
                self.cam = (
                    arg or cams[(cams.index(self.cam) + 1) % len(cams)]
                    if self.cam in cams
                    else cams[0]
                )
        elif name == "clear":
            self.draft = ""
            self.view = "trace"
            self.note = "Draft cleared"
        elif name == "task" and arg:
            self.draft = run.clean(arg)
            self.view = "draft"
            self.note = "Draft saved in this session only · nothing sent"
        elif name in self.commands:
            self.view = name
        else:
            self.note = "Unknown command · /help"
