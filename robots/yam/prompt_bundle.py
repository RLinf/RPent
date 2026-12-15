# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""YAM prompt bundle assembly."""

from __future__ import annotations

from collections.abc import Mapping

from robots.yam.prompts import system as system_parts
from robots.yam.prompts import user as user_parts
from rpent.prompt.utils import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    policy = (
        system_parts.VLA
        if (variables or {}).get("vla_enabled", False)
        else system_parts.PRIMITIVES_ONLY
    )
    return {
        "ROLE": system_parts.ROLE,
        "READ ORDER": system_parts.READ_ORDER,
        **(
            {"REAL-ROBOT EXPLORE": system_parts.EXPLORE}
            if (variables or {}).get("mode", "eval") == "explore"
            else {}
        ),
        "RUNTIME": system_parts.RUNTIME,
        "PERCEPTION": system_parts.PERCEPTION,
        "CONTROL": system_parts.CONTROL,
        "POLICY AVAILABILITY": policy,
        "SUCCESS": system_parts.SUCCESS,
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    if (variables or {}).get("policy_mode") == "code":
        return {"CELL": user_parts.CELL}
    return {"CELL": user_parts.CELL, "BEGIN": user_parts.BEGIN}


def code_system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """Return YAM's robot-specific operating rules for Python cells."""
    policy = (
        system_parts.VLA
        if (variables or {}).get("vla_enabled", False)
        else system_parts.PRIMITIVES_ONLY
    )
    return {
        "ROLE": system_parts.ROLE,
        "RUNTIME SAFETY": system_parts.RUNTIME_SAFETY,
        "PERCEPTION": system_parts.PERCEPTION,
        "CONTROL": (
            "Call all robot tools as methods on `robo` (for example "
            "`robo.move_to`, `robo.rotate_wrist`, `robo.set_gripper`, "
            "`robo.release`, `robo.render`, and when enabled `robo.pi05_act`).\n\n"
            + system_parts.CONTROL
        ),
        "POLICY AVAILABILITY": policy,
    }


__all__ = ["code_system_prompt", "system_prompt", "user_prompt"]
