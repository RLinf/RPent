# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.
"""Instructions and task-specific feedback for the real YAM robot."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from pathlib import Path

    import httpx

    from robots.yam.primitives import YamPrimitives
    from robots.yam.toolkit import YamToolkit
    from rpent.tools import ToolResult

SORT_BLOCKS = 3
TYPE_LENTO = 4
LENTO_KEY_CODES = (38, 18, 49, 20, 24)
SORT_COLORS = ("pink", "green", "blue")
SORT_QUESTION = (
    "Inspect only this final wrist image. For each pink, green and blue block, "
    "is the entire block inside its matching plate? Reply ONLY with a JSON object "
    "with keys pink, green and blue. Values must be IN, OUT or UNKNOWN. "
    "Start every color as UNKNOWN. Mark IN only if you can distinguish both the "
    "solid toy block and its own plate rim, with the whole block inside. Mark OUT "
    "only if both are visible and you can see the block outside that plate. "
    "An absent plate, colored packaging, or a similarly colored object is not "
    "evidence of OUT. If there are no identifiable plates, all three are UNKNOWN."
)

TASK_INSTRUCTIONS = {
    0: "Inspect the current state, then exercise one small translation, one small wrist rotation, and the gripper controls for each arm in turn. Move only one arm per call. Keep translations at or below 0.02 metres and wrist rotations at or below 5 degrees per call. Use basic primitives only, without VLA actions. Stop if observations or feedback indicate unsafe motion. Finish only after the onsite operator confirms the result.",
    1: "Tidy up the table. Left and right refer to the top camera view. Sort all three bottles by brand. Place all Pepsi bottles in the bag on the left and all Coca-Cola bottles in the bag on the right. Move the bowls to uncover the spoons, place the white spoon in the white bowl and the pink spoon in the pink bowl, and return both bowls to their original marked positions: white bowl on the left and pink bowl on the right.",
    2: "Tidy up the table. Left and right refer to the top camera view. Sort all three bottles by brand. Place all Coca-Cola bottles in the bag on the left and all Pepsi bottles in the bag on the right. Move the bowls to uncover the spoons, place the white spoon in the white bowl and the pink spoon in the pink bowl, and return both bowls to their original marked positions: white bowl on the left and pink bowl on the right.",
    SORT_BLOCKS: (
        "Use only the right arm. From an observation pose where all three plates are visible, "
        "identify each block and matching plate. In pink, green, blue order, close the right gripper on one block with set_gripper(val=0), "
        "verify the grasp, carry it above its matching plate, then call release once and retract. "
        "Continue after each release. After all three, return to the observation pose, clear the "
        "gripper from the view and call verify_sorted_blocks once. Report its per-color result."
    ),
    TYPE_LENTO: (
        "Use only the right arm and an empty gripper. Type L E N T O on the dedicated physical "
        "keyboard. Localize each keycap in a fresh wrist image with segment and confirm "
        "a calibrated safe press and retraction path. Before the first press call "
        "keyboard_feedback(phase='begin'). Tap and retract once per letter, in order. "
        "If a safe press depth cannot be established, stop and ask the operator. "
        "After the final retraction call keyboard_feedback(phase='finish') and report the result."
    ),
}


def resolve_task_language(task_id: int, task_language: str | None = None) -> str:
    """Resolve the same task instruction for the Agent and ENV server."""
    if type(task_id) is not int or task_id not in TASK_INSTRUCTIONS:
        raise ValueError(
            f"unknown YAM task {task_id!r}; choices are {tuple(TASK_INSTRUCTIONS)}"
        )
    language = str(task_language).strip() if task_language else ""
    return language or TASK_INSTRUCTIONS[task_id]


def classify_episode(status: dict) -> dict:
    """Use fresh server facts; never infer success or clear a stop."""
    if status.get("eval_success") is True:
        reason = "success"
    elif status.get("terminal_event") in {"failure", "abort"}:
        reason = status["terminal_event"]
    elif status.get("stop_requested") is not False:
        reason = "stopped"
    elif int(status.get("take_action_cnt", 0)) >= int(status.get("step_lim", 0)):
        reason = "budget_exhausted"
    elif status.get("ready_for_motion") is not True or not status.get("episode_id"):
        reason = "awaiting_ready"
    else:
        reason = "ready"
    return {
        "reason": reason,
        "can_continue": reason == "ready",
        **status,
    }


def sort_verdict(answer: str) -> dict:
    """Score only explicit per-color evidence from the final observer reply."""
    answer = re.sub(
        r"^\s*<think>.*?</think>", "", answer, count=1, flags=re.S | re.I
    ).strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, flags=re.S | re.I)
    try:
        values = json.loads(fence.group(1) if fence else answer)
    except ValueError:
        values = None
    if not isinstance(values, dict) or set(values) != set(SORT_COLORS):
        values = {}
    colors = {
        color: values.get(color) if values.get(color) in ("IN", "OUT") else "UNKNOWN"
        for color in SORT_COLORS
    }
    outcome = (
        "misplaced"
        if "OUT" in colors.values()
        else ("verified" if all(v == "IN" for v in colors.values()) else "unknown")
    )
    return {"colors": colors, "outcome": outcome}


def read_lento_events(fd: int) -> list[dict]:
    """Drain the dedicated nonblocking Linux keyboard for this attempt."""
    event = struct.Struct("@llHHi")
    events = []
    for _ in range(8):
        try:
            block = os.read(fd, 64 * event.size)
        except BlockingIOError:
            return events
        if not block or len(block) % event.size:
            raise OSError("incomplete keyboard input")
        for _, _, kind, code, value in event.iter_unpack(block):
            if kind == 0 and code == 3:
                raise OSError("keyboard input overflow")
            if kind == 1:
                events.append({"code": code, "value": value})
    raise ValueError("too many key events for LENTO")


def lento_verdict(events: list[dict]) -> dict:
    """Require five clean Linux down/up pairs, including no extra events."""
    expected = [(code, edge) for code in LENTO_KEY_CODES for edge in (1, 0)]
    matched = [(event["code"], event["value"]) for event in events] == expected
    return {"outcome": "verified" if matched else "mismatch", "events": events}


@dataclass
class YamTask:
    """Default YAM actions for tasks that need no additional feedback."""

    toolkit: YamToolkit
    episode_id: str | None = field(init=False, default=None)
    result: dict | None = field(init=False, default=None)

    def run_action(self, primitives: YamPrimitives, name: str, kwargs: dict) -> dict:
        return getattr(primitives, name)(**kwargs)

    def close(self) -> None:
        """Release resources owned by the task."""

    def sync_episode(self, episode_id: str | None) -> None:
        if self.episode_id != episode_id:
            self.close()
            self.result = None
            self.episode_id = episode_id

    def observation_feedback(self, episode_id: str | None, result: dict) -> dict:
        self.sync_episode(episode_id)
        return {"demo_result": result["demo_result"]} if "demo_result" in result else {}


def _is_loopback_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme in {"unix", "http+unix"}:
        return True
    return (parsed.hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True)
class ObserverEndpointConfig:
    """OpenAI-compatible observer endpoint for final YAM block-sorting inspection."""

    url: str
    model_id: str
    api_key: str | None = None
    timeout_s: float = 60.0


def _resolve_observer(observer: Any) -> ObserverEndpointConfig:
    if isinstance(observer, ObserverEndpointConfig):
        url, model_id = observer.url, observer.model_id
        api_key, timeout_s = observer.api_key, observer.timeout_s
    elif isinstance(observer, Mapping):
        url = observer.get("url") or observer.get("base_url")
        model_id = observer.get("model_id") or observer.get("model")
        api_key = observer.get("api_key")
        timeout_s = observer.get("timeout_s") or 60.0
    elif observer is not None:
        url = getattr(observer, "url", None) or getattr(observer, "base_url", None)
        model_id = getattr(observer, "model_id", None) or getattr(
            observer, "model", None
        )
        api_key = getattr(observer, "api_key", None)
        timeout_s = getattr(observer, "timeout_s", None) or 60.0
    else:
        url = model_id = api_key = None
        timeout_s = 60.0
    if not url or not model_id:
        raise ValueError("configure an observer URL and model ID for final inspection")
    return ObserverEndpointConfig(
        url=str(url),
        model_id=str(model_id),
        api_key=str(api_key) if api_key else None,
        timeout_s=float(timeout_s),
    )


@dataclass
class SortBlocksTask(YamTask):
    observer: Any | None = None
    _pick_release_cycles: int = field(init=False, default=0)
    _awaiting_release: bool = field(init=False, default=False)
    _inspection_sent: bool = field(init=False, default=False)

    def close(self) -> None:
        self._pick_release_cycles = 0
        self._awaiting_release = False
        self._inspection_sent = False

    def run_action(self, primitives: YamPrimitives, name: str, kwargs: dict) -> dict:
        jaw = kwargs.get("val", kwargs.get("gripper"))
        track_jaw = kwargs.get("arm") == "right" and jaw is not None
        previous_episode = self.episode_id
        was_closed = self._awaiting_release
        # A failed or partial jaw command leaves the grip uncertain.
        if track_jaw or name == "pi05_act":
            self._awaiting_release = False
        payload = super().run_action(primitives, name, kwargs)
        if not track_jaw:
            return payload
        episode = payload.get("episode_status", {}).get("episode_id", previous_episode)
        self.sync_episode(episode)
        executed = payload.get("executed_steps", payload.get("executed_actions"))
        if executed == 0:
            self._awaiting_release = was_closed and episode == previous_episode
        elif payload.get("success") is True and episode is not None:
            if name != "release" and jaw == 0:
                self._awaiting_release = True
            elif jaw == 1 and was_closed and episode == previous_episode:
                self._pick_release_cycles += 1
        return payload

    def verify_sorted_blocks(self) -> ToolResult:
        """Capture one final wrist view after the three releases and return the visual verdict."""
        import httpx

        from robots.yam.tools import view_env_state

        status = self.toolkit.status().data
        self.sync_episode(status.get("episode_id"))
        if self.result is not None:
            view = view_env_state(self.result["step"], state=self.toolkit.state)
            view.data["demo_result"] = self.result
            return view
        if self._inspection_sent:
            raise ValueError(
                "final inspection already sent for this episode; no committed verdict"
            )
        if not status.get("episode_id") or self._pick_release_cycles < 3:
            raise ValueError(
                "three completed right-arm close/release cycles are required"
            )
        obs = _resolve_observer(self.observer)
        url = httpx.URL(obs.url.rstrip("/") + "/chat/completions")
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError("observer requires an absolute HTTP(S) URL")
        view = self.toolkit.get_env_state(
            command={"action": "verify_sorted_blocks"},
            result={},
            elapsed_s=0.0,
            evaluate=partial(self._inspect_step, status["episode_id"], obs, url),
        )

        self.result = view.data["demo_result"]
        self.sync_episode(self.toolkit.status().data.get("episode_id"))
        if self.episode_id != status["episode_id"]:
            raise ValueError("episode changed during final inspection")
        self.toolkit._publish_step(self.toolkit.state.get(view.data["step"]))
        return view

    def _inspect_step(
        self,
        episode: str,
        observer: ObserverEndpointConfig,
        url: httpx.URL,
        step: int,
    ) -> dict:
        import httpx

        if self.episode_id != episode:
            raise ValueError("episode changed during final observation")
        png = self.toolkit.state.load_bytes("right_rgb.png", step=step)
        digest = hashlib.sha256(png).hexdigest()
        answer = error = None
        image_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        headers = {}
        if observer.api_key and observer.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {observer.api_key}"
        content = [
            {"type": "text", "text": SORT_QUESTION},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
        message = {"role": "user", "content": content}
        with httpx.Client(
            timeout=observer.timeout_s or 60, trust_env=not _is_loopback_url(str(url))
        ) as client:
            request = client.build_request(
                "POST",
                url,
                headers=headers,
                json={"model": observer.model_id, "messages": [message]},
            )
            self._inspection_sent = True
            try:
                response = client.send(request)
                response.raise_for_status()
                answer = response.json()["choices"][0]["message"]["content"]
                if not isinstance(answer, str) or not answer.strip():
                    answer, error = None, "observer returned no text"
            except httpx.HTTPStatusError as exc:
                error = f"observer HTTP {exc.response.status_code}"
            except httpx.RequestError as exc:
                error = f"observer request failed: {type(exc).__name__}"
            except (LookupError, TypeError, ValueError) as exc:
                error = f"invalid observer response: {type(exc).__name__}"
        # Check inside record_step so a stale reply rolls back the frame and verdict together.
        self.sync_episode(self.toolkit.status().data.get("episode_id"))
        if self.episode_id != episode:
            raise ValueError("episode changed during final inspection")
        verdict = {
            **sort_verdict(answer or ""),
            "step": step,
            "sha256": digest,
            "answer": answer,
        }
        if error:
            verdict["error"] = error
        return {"demo_result": verdict}


@dataclass
class LentoTask(YamTask):
    operator_config_path: Path | str | None
    _keyboard_fd: int | None = field(init=False, default=None)

    def close(self) -> None:
        fd, self._keyboard_fd = self._keyboard_fd, None
        if fd is not None:
            os.close(fd)

    def keyboard_feedback(self, phase: Literal["begin", "finish"]) -> ToolResult:
        """Begin or finish recording a single LENTO attempt on the dedicated local keyboard."""
        from robots.yam.runtime_config import load_mapping
        from rpent.tools import ToolResult

        status = self.toolkit.status().data
        self.sync_episode(status.get("episode_id"))
        if not status.get("episode_id"):
            raise ValueError("a live episode is required")
        if self.result is not None:
            return ToolResult(data={"demo_result": self.result})
        if phase == "begin":
            if self._keyboard_fd is None:
                path = load_mapping(self.operator_config_path).get(
                    "demo_keyboard_device"
                )
                if not path:
                    raise ValueError(
                        "set demo_keyboard_device to the dedicated keyboard before the run"
                    )
                self._keyboard_fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            return ToolResult(data={"demo_result": {"outcome": "listening"}})
        if self._keyboard_fd is None:
            raise ValueError("begin keyboard feedback before pressing L")
        self.result = {"outcome": "unknown"}
        try:
            self.result = lento_verdict(read_lento_events(self._keyboard_fd))
        finally:
            self.close()
        return ToolResult(data={"demo_result": self.result})


def bind_task(
    task_id: int,
    toolkit: YamToolkit,
    observer: Any | None,
    operator_config_path: Path | str | None,
) -> YamTask:
    from rpent.tools import tool

    if task_id == SORT_BLOCKS:
        task = SortBlocksTask(toolkit, observer)
        toolkit.add_tool(
            tool(
                task.verify_sorted_blocks, capture_after=False, uncertain_on_error=False
            )
        )
        return task
    if task_id == TYPE_LENTO:
        keyboard = LentoTask(toolkit, operator_config_path)
        toolkit.add_tool(tool(keyboard.keyboard_feedback))
        return keyboard
    return YamTask(toolkit)
