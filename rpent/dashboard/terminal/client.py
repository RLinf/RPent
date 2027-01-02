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

"""Dashboard HTTP transport and incremental session state."""

from __future__ import annotations

import json
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from urllib.parse import quote

import httpx


class Client:
    """Monitor one Dashboard. The server owns all command validation and execution."""

    def __init__(self, url: str, *, interactive: bool = False):
        self.interactive = interactive
        self.http = httpx.Client(base_url=url.rstrip("/"), timeout=3, trust_env=False)
        self.changed = threading.Event()
        # SSE delivers complete state projections. Coalesce bursts without losing
        # transcript or timeline entries, which have their own server cursors.
        self.snapshots = deque(maxlen=1)
        self.closed = threading.Event()
        self.timeline = []
        self._orientation = None
        self.events = []
        self.state = {}
        self.error = ""
        self.rev = 0
        self.last_poll = 0.0
        self.config = {}
        self.worker = None
        try:
            self.spec = self.get("/api/commands")
            self.refresh()
        except Exception:
            self.http.close()
            raise

    def get(self, path: str, **params):
        """Read a JSON resource."""
        return self.http.get(path, params=params).raise_for_status().json()

    def listen(self) -> None:
        """Watch snapshot notifications with polling as a fallback."""
        if self.worker is None:
            self.worker = threading.Thread(target=self._watch, daemon=True)
            self.worker.start()

    def _watch(self):
        while not self.closed.is_set():
            try:
                with self.http.stream(
                    "GET", "/api/session/stream", timeout=22
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if self.closed.is_set():
                            return
                        if line.startswith("data:"):
                            self.snapshots.append(json.loads(line[5:]))
            except (httpx.HTTPError, RuntimeError, ValueError):
                self.changed.set()
            self.closed.wait(1)

    def refresh(self, snapshot: dict | None = None) -> None:
        """Apply an incremental update, resetting both cursors on task changes."""
        self.last_poll = time.monotonic()
        if snapshot is None:
            self.changed.clear()
            self.snapshots.clear()
            state = self.get("/api/session/state", timeline_since=len(self.timeline))
        elif snapshot["task_generation"] != self.state["task_generation"] or snapshot[
            "n_steps"
        ] != len(self.timeline):
            state = self.get("/api/session/state", timeline_since=len(self.timeline))
        else:
            state = snapshot
        reset = bool(self.state) and (
            state["task_generation"] != self.state["task_generation"]
            or state["n_steps"] < len(self.timeline)
            or state["n_events"] < len(self.events)
        )
        if reset:
            state = self.get("/api/session/state")
        events = [] if reset else self.events
        timeline = [] if reset else self.timeline
        count = state["n_events"] - len(events)
        batch = (
            self.get("/api/session/transcript", since=len(events))["events"][:count]
            if count
            else []
        )
        if len(batch) != count:
            if not self.state:
                raise ValueError("Task changed during initial connection")
            self.changed.set()
            return
        if (
            not self.config
            or reset
            or self.error
            or time.monotonic() - self.last_config > 3
        ):
            self.config = self.get("/api/session/config")
            self.last_config = time.monotonic()
        events.extend(batch)
        timeline.extend(state.pop("timeline", []))
        self.events = events
        self.timeline = timeline
        self.state = state
        self.rev += 1
        self.error = ""

    def tick(self) -> None:
        """Reconnect after a failed read without resending writes."""
        try:
            if self.changed.is_set() or time.monotonic() - self.last_poll > 3:
                self.refresh()
            elif self.snapshots:
                self.refresh(self.snapshots.pop())
        except httpx.HTTPError as exc:
            self.error = str(exc)
            self.rev += 1

    @property
    def camera_sources(self) -> dict[str, str]:
        """Group Dashboard frame variants by view, preferring high resolution."""
        available = self.state["frame_available"]
        sources = {}
        for kind, ready in available.items():
            if ready:
                view = kind.removesuffix("_high").removesuffix("_policy")
                if available.get(view + "_high"):
                    sources[view] = view + "_high"
                elif available.get(view):
                    sources[view] = view
                else:
                    sources[view] = kind
        return sources

    @property
    def cameras(self) -> list[str]:
        """Logical views in backend order, shared by tabs and /camera."""
        return list(self.camera_sources)

    def frame(self, cam: str):
        """Decode a camera PNG, tolerating disappearance during task changes."""
        return self._frame(self.camera_sources[cam])

    def _frame(self, kind: str):
        import cv2
        import numpy as np

        response = self.http.get("/api/session/frame", params={"kind": kind})
        if response.status_code == 404:
            return None
        return cv2.imdecode(
            np.frombuffer(response.raise_for_status().content, np.uint8),
            cv2.IMREAD_COLOR,
        )

    def _mirror_policy_video(self) -> bool:
        """Compare paired Dashboard images before mirroring a policy recording."""
        import cv2

        state = self.state
        available = state["frame_available"]
        if not (available.get("agentview_policy") and available.get("agentview")):
            return False
        generation = state["task_generation"]
        if self._orientation and self._orientation[0] == generation:
            return self._orientation[1]
        try:
            policy = self._frame("agentview_policy")
            camera = self._frame("agentview")
        except (httpx.HTTPError, cv2.error):
            return False
        if (
            policy is None
            or camera is None
            or self.state["task_generation"] != generation
        ):
            return False
        if policy.shape != camera.shape:
            policy = cv2.resize(
                policy, camera.shape[1::-1], interpolation=cv2.INTER_AREA
            )
        direct = cv2.norm(policy, camera, cv2.NORM_L1)
        flipped = cv2.norm(cv2.flip(policy, 1), camera, cv2.NORM_L1)
        mirror = flipped < direct * 0.8
        self._orientation = generation, mirror
        return mirror

    def movie(self, step: int | None):
        """Stream one episode or action into a private temporary file."""
        path = "/api/session/video" if step is None else "/api/session/action-video"
        tmp = tempfile.TemporaryDirectory()
        try:
            target = Path(tmp.name) / "video.mp4"
            with self.http.stream(
                "GET", path, params={} if step is None else {"step": step}, timeout=20
            ) as r:
                r.raise_for_status()
                with target.open("wb") as f:
                    for block in r.iter_bytes():
                        f.write(block)
            return Movie(tmp, target, mirror=self._mirror_policy_video())
        except Exception:
            tmp.cleanup()
            raise

    def write(
        self, path: str, payload: dict | None = None, *, method: str = "POST"
    ) -> dict:
        """Submit once, propagating server error messages without automatic retries."""
        if not self.interactive or self.error:
            raise ValueError("Read only or disconnected · nothing sent")
        r = self.http.request(
            method,
            path,
            json=payload,
            timeout=120 if path.endswith(("/primitive", "/check")) else 5,
        )
        self.changed.set()
        if not r.is_success:
            raise ValueError(r.json().get("error", r.reason_phrase))
        return r.json()

    @property
    def context(self) -> dict:
        """Generation and operator prompt that the user is responding to."""
        pending = self.state["operator"]["pending"] or {}
        return {
            "generation": self.state["task_generation"],
            "request_id": pending.get("id"),
        }

    def send(self, text: str) -> dict:
        """Send a task command, an operator reply or a steering message."""
        return self.write(
            "/api/session/messages", {"text": text, "operator_context": self.context}
        )

    def withdraw(self, message_id: str) -> None:
        """Withdraw a queued message by its immutable backend identifier."""
        self.write(
            "/api/session/messages/" + quote(message_id, safe=""), method="DELETE"
        )

    def close(self) -> None:
        """Release only client resources."""
        self.closed.set()
        self.http.close()


class Movie:
    """Clock-driven playback that never steps the connected environment."""

    def __init__(self, tmp, target, *, mirror=False):
        import cv2

        self.mirror = mirror
        self.tmp = tmp
        self.capture = cv2.VideoCapture(str(target))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not self.capture.isOpened() or self.fps <= 0 or self.count <= 0:
            self.capture.release()
            raise ValueError("Cannot decode this video")
        self.start = time.monotonic()
        self.index = -1
        self.last = None

    def frame(self):
        """Return a frame, or None once playback finishes."""
        import cv2

        n = int((time.monotonic() - self.start) * self.fps)
        if n >= self.count:
            return None
        if n != self.index:
            if n > self.index + 10:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, n)
            else:
                for _ in range(n - self.index - 1):
                    self.capture.grab()
            ok, self.last = self.capture.read()
            if not ok:
                return None
            if self.mirror:
                self.last = cv2.flip(self.last, 1)
            self.index = n
        return self.last

    def close(self) -> None:
        """Release the decoder and remove the downloaded file."""
        self.capture.release()
        self.tmp.cleanup()


def pretty(v):
    return json.dumps(v, ensure_ascii=False, default=str)


def call_states(events, pending="running"):
    """Use explicit call IDs where available, otherwise pair by tool in event order."""
    waiting = defaultdict(deque)
    states = {}
    for i, event in enumerate(events):
        kind = event.get("type")
        if kind not in ("tool_call", "tool_result"):
            continue
        call_id = event.get("tool_call_id") or event.get("call_id")
        key = ("id", call_id) if call_id else ("tool", event.get("tool"))
        if kind == "tool_call":
            waiting[key].append(i)
            states[i] = pending
        elif waiting[key]:
            index = waiting[key].popleft()
            r = event.get("result")
            r = r if isinstance(r, dict) else {}
            reason = r.get("stop_reason") or r.get("status")
            if (
                event.get("is_error")
                or event.get("error")
                or r.get("is_error")
                or r.get("exception")
                or r.get("error")
                or r.get("ok") is False
                or reason
                in (
                    "failed",
                    "failure",
                    "error",
                    "timeout",
                    "execution_state_unknown",
                    "host_error",
                )
            ):
                states[index] = "failed"
            elif reason in ("cancelled", "interrupted", "aborted"):
                states[index] = "cancelled"
            else:
                states[index] = "succeeded"
    return list(states.values())


def trace(events):
    for event in events:
        kind = event.get("type")
        if kind == "initial_prompt":
            continue
        if kind == "tool_call":
            args = event.get("args") or {}
            yield "cell", "● " + str(event.get("tool", ""))
            if isinstance(args, dict) and "code" in args:
                yield "python", str(args["code"])
            else:
                yield "text", pretty(args)
        elif kind == "tool_result":
            result = event.get("result")
            if isinstance(result, dict) and "cell_id" in result:
                yield (
                    "receipt",
                    "↳ "
                    + "  ".join(
                        str(result[k])
                        for k in ("cell_id", "stop_reason", "exception")
                        if result.get(k)
                    ),
                )
            else:
                yield "receipt", "↳ " + pretty(result)
        else:
            yield "text", str(event.get("text", pretty(event)))
