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

"""Rich ``full_description`` instruction resolution with dynamic scene instantiation for RoboTwin 2.0."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping
from typing import Any

_MAT_COLOR_TASKS = frozenset(
    {"stamp_seal", "place_fan", "place_mouse_pad", "move_stapler_pad"}
)
_TARGET_OBJ_A_TASKS = frozenset(
    {"place_object_basket", "place_object_stand", "put_object_cabinet"}
)
_TARGET_OBJ_B_TASKS = frozenset({"place_object_scale"})
_TARGET_CONTAINER_B_TASKS = frozenset({"place_container_plate"})
_A2B_TASKS = frozenset({"place_a2b_left", "place_a2b_right"})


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


def _resolve_object_phrase(
    value: str,
    *,
    seed: int = 0,
    object_loader: Any = None,
) -> str:
    """Resolve an object asset path (e.g. ``047_mouse/base0``) to a natural phrase."""
    val = str(value).strip()
    if not val:
        return val
    if object_loader is not None:
        data = object_loader(val)
    else:
        data = None
        try:
            from importlib.resources import files

            path = files("robotwin.description").joinpath(
                "objects_description", f"{val}.json"
            )
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = None
    if isinstance(data, dict):
        descs = data.get("seen") or data.get("unseen") or []
        if descs:
            rng = random.Random(int(seed))
            chosen = str(rng.choice(descs)).strip()
            if chosen.lower().startswith(("the ", "a ", "an ")):
                return chosen
            return f"the {chosen}"
    return val


def _expand_placeholder_value(
    key: str,
    raw_value: Any,
    *,
    seed: int = 0,
    object_loader: Any = None,
) -> str:
    val = str(raw_value).strip()
    if len(key) == 1 and "a" <= key <= "z":
        return f"the {val} arm"
    return _resolve_object_phrase(val, seed=seed, object_loader=object_loader)


def _lookup_info(task_info: Mapping[str, Any], key: str) -> Any:
    if f"{{{key}}}" in task_info:
        return task_info[f"{{{key}}}"]
    if key in task_info:
        return task_info[key]
    return None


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
    if task_info and isinstance(task_info.get("info"), Mapping):
        info = dict(task_info["info"])
    else:
        info = dict(task_info) if task_info else {}

    # 1. Expand explicit {x} placeholders inside full_description (e.g., put_object_cabinet's {a}).
    def _replace_match(match: re.Match[str]) -> str:
        key = match.group(1)
        val = _lookup_info(info, key)
        if val is None:
            return "one arm" if (len(key) == 1 and "a" <= key <= "z") else key
        return _expand_placeholder_value(
            key, val, seed=seed, object_loader=object_loader
        )

    text = re.sub(r"\{([^}]+)\}", _replace_match, text)

    # 2. Inject dynamic scene identities for tasks whose full_description uses generic nouns.
    if task_name in _A2B_TASKS:
        val_a = _lookup_info(info, "A")
        val_b = _lookup_info(info, "B")
        if val_a is not None:
            phrase_a = _expand_placeholder_value(
                "A", val_a, seed=seed, object_loader=object_loader
            )
            text = re.sub(r"\bobject A\b", phrase_a, text)
        if val_b is not None:
            phrase_b = _expand_placeholder_value(
                "B", val_b, seed=seed + 1, object_loader=object_loader
            )
            text = re.sub(r"\bobject B\b", phrase_b, text)
    elif task_name in _MAT_COLOR_TASKS:
        color = _lookup_info(info, "B")
        if color is not None and str(color).strip():
            color_str = str(color).strip()
            replaced = re.sub(
                r"\b(?:a colored|the specific color)\s+mat\b",
                f"the {color_str} mat",
                text,
                flags=re.IGNORECASE,
            )
            if replaced == text:
                sep = "" if text.endswith((".", "!", "?")) else "."
                text = f"{text}{sep} Target mat color: {color_str}."
            else:
                text = replaced
    elif task_name in _TARGET_OBJ_A_TASKS:
        val_a = _lookup_info(info, "A")
        if val_a is not None:
            phrase_a = _expand_placeholder_value(
                "A", val_a, seed=seed, object_loader=object_loader
            )
            sep = "" if text.endswith((".", "!", "?")) else "."
            text = f"{text}{sep} Target object: {phrase_a}."
    elif task_name in _TARGET_OBJ_B_TASKS:
        val_b = _lookup_info(info, "B")
        if val_b is not None:
            phrase_b = _expand_placeholder_value(
                "B", val_b, seed=seed, object_loader=object_loader
            )
            sep = "" if text.endswith((".", "!", "?")) else "."
            text = f"{text}{sep} Target object: {phrase_b}."
    elif task_name in _TARGET_CONTAINER_B_TASKS:
        val_b = _lookup_info(info, "B")
        if val_b is not None:
            phrase_b = _expand_placeholder_value(
                "B", val_b, seed=seed, object_loader=object_loader
            )
            sep = "" if text.endswith((".", "!", "?")) else "."
            text = f"{text}{sep} Target container: {phrase_b}."
    elif task_name == "adjust_bottle":
        arm = _lookup_info(info, "a")
        if arm is not None and str(arm).strip():
            text = re.sub(
                r"\bthe correct arm\b",
                f"the {str(arm).strip()} arm",
                text,
                flags=re.IGNORECASE,
            )

    text = re.sub(r"\s+", " ", text).strip()
    return text
