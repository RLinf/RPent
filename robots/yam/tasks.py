# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.
"""YAM task registration and deterministic exploration rules."""

import json
import os
import struct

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


def matches_key_press(expected_code: int, events: list[dict]) -> bool:
    """Check that one tap produced exactly one matching Linux key down and up."""
    return [(event["code"], event["value"]) for event in events] == [
        (expected_code, 1),
        (expected_code, 0),
    ]


def sort_verdict(answer: str) -> dict:
    """Score only explicit per-color evidence from the final observer reply."""
    try:
        values = json.loads(answer)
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
    matched = len(events) == 10 and all(
        matches_key_press(code, events[i * 2 : i * 2 + 2])
        for i, code in enumerate(LENTO_KEY_CODES)
    )
    return {"outcome": "verified" if matched else "mismatch", "events": events}
