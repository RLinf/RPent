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

"""Fill the packaged RoboTwin task descriptions from the current scene."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping
from typing import Any

_MAT_COLOR_TASKS = {"stamp_seal", "place_fan", "place_mouse_pad", "move_stapler_pad"}
# These templates refer to an unnamed target. Use the same slot as the task.
_TARGETS = {
    "place_object_basket": ("A", "object"),
    "place_object_stand": ("A", "object"),
    "put_object_cabinet": ("A", "object"),
    "place_object_scale": ("B", "object"),
    "place_container_plate": ("B", "container"),
}


def sanitize_full_description(raw: str) -> str:
    """Strip RoboTwin template brackets, editorial notes, and known upstream typos."""
    text = str(raw or "").strip()
    # Remove upstream editorial note in place_fan
    text = re.sub(r"\s*\(THIS MUST BE REFERRED TO\)?", "", text)
    # Unwrap <...> emphasis markers while keeping their inner text
    text = text.replace("<", "").replace(">", "")
    # Fix upstream typos / emphatic punctuation
    text = re.sub(r"\bgeen\b", "green", text)
    text = re.sub(r"\bBOTH!+", "both", text)
    text = re.sub(r"\bsimultaneously!+", "simultaneously", text)
    text = re.sub(r"!+", ".", text)
    text = re.sub(r"\.\s*,", ",", text)
    text = re.sub(r"\.([A-Za-z])", r". \1", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def _object_phrase(value: str, seed: int, loader: Any) -> str:
    """Prefer a seeded seen description while preserving existing articles."""
    if not value:
        return value
    if loader is not None:
        data = loader(value)
    else:
        from importlib.resources import files

        try:
            path = files("robotwin.description").joinpath(
                "objects_description", f"{value}.json"
            )
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ImportError, OSError, ValueError):
            return value
    if not isinstance(data, dict):
        return value
    names = data.get("seen") or data.get("unseen")
    if not names:
        return value
    name = str(random.Random(int(seed)).choice(names)).strip()
    return name if name.lower().startswith(("the ", "a ", "an ")) else f"the {name}"


def resolve_robotwin_full_description(
    task_name: str,
    *,
    task_info: Mapping[str, Any] | None = None,
    seed: int = 0,
    raw_full_description: str | None = None,
    object_loader: Any = None,
) -> str:
    """Build a complete, dynamic-scene-instantiated RoboTwin instruction from ``full_description``."""
    if raw_full_description is None:
        from robotwin.description.instructions import load_task_instructions

        task_data = load_task_instructions(task_name)
        raw_full_description = task_data.get("full_description") or ""
    text = sanitize_full_description(raw_full_description)
    if not text:
        return ""
    info = task_info or {}
    if isinstance(info.get("info"), Mapping):
        info = info["info"]

    def value(key: str) -> str | None:
        raw = info.get(f"{{{key}}}", info.get(key))
        return (str(raw).strip() or None) if raw is not None else None

    def substitute(match: re.Match[str]) -> str:
        key = match.group(1)
        raw = value(key)
        if len(key) == 1 and "a" <= key <= "z":
            return "one arm" if raw is None else f"the {raw} arm"
        return key if raw is None else _object_phrase(raw, seed, object_loader)

    text = re.sub(r"\{([^}]+)\}", substitute, text)
    suffix = ""
    if task_name in ("place_a2b_left", "place_a2b_right"):
        for offset, key in enumerate(("A", "B")):
            raw = value(key)
            if raw is not None:
                phrase = _object_phrase(raw, seed + offset, object_loader)
                text = re.sub(rf"\bobject {key}\b", lambda _: phrase, text)
    elif task_name in _MAT_COLOR_TASKS:
        color = value("B")
        if color:
            changed = re.sub(
                r"\b(?:a colored|the specific color)\s+mat\b",
                f"the {color} mat",
                text,
                flags=re.IGNORECASE,
            )
            if changed == text:
                suffix = f"Target mat color: {color}."
            text = changed
    elif task_name in _TARGETS:
        key, noun = _TARGETS[task_name]
        raw = value(key)
        if raw is not None:
            suffix = f"Target {noun}: {_object_phrase(raw, seed, object_loader)}."
    elif task_name == "adjust_bottle" and (arm := value("a")):
        text = re.sub(
            r"\bthe correct arm\b", f"the {arm} arm", text, flags=re.IGNORECASE
        )

    if suffix:
        sep = "" if text.endswith((".", "!", "?")) else "."
        text = f"{text}{sep} {suffix}"
    return re.sub(r"\s+", " ", text).strip()
